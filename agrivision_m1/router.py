import logging
from urllib.parse import urlparse

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from sqlalchemy import select

from agrivision_m1.assistant import Assistant
from agrivision_m1.config import settings
from agrivision_m1.database import ensure_schema, session_scope
from agrivision_m1.models import Conversation, Message
from agrivision_m1.ollama import LocalModelUnavailable, OllamaClient
from agrivision_m1.schemas import AssistantChatRequest, AssistantChatResponse, CropRecommendationRequest
from tabular_models import recommend_crop

log = logging.getLogger("uvicorn.error")
router = APIRouter()
assistant = Assistant()
client = OllamaClient()
MAX_IMAGE_BYTES = 8 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}


@router.get("/health")
async def assistant_health():
    base_url = settings.ollama_base_url.strip()
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").casefold()
    is_cloud = parsed.scheme == "https" and (
        host == "ollama.com" or host.endswith(".ollama.com")
    )
    credentials_configured = bool(settings.ollama_api_key.strip()) if is_cloud else True
    return {
        "provider": "ollama_cloud" if is_cloud else "self_hosted_ollama",
        "model": settings.ollama_model,
        "model_available": await client.health(),
        "model_check": "not_run_to_avoid_paid_inference" if is_cloud else "local_model_inventory",
        "credentials_configured": credentials_configured,
        "ollama_configured": bool(base_url) and credentials_configured,
        "deployment_note": (
            "Add OLLAMA_API_KEY as a server-side environment variable."
            if is_cloud and not credentials_configured
            else "Ollama Cloud credentials are configured; first chat verifies model access."
            if is_cloud
            else "Set OLLAMA_BASE_URL to a network-reachable Ollama server."
            if not base_url
            else "Self-hosted Ollama endpoint is configured; model availability is checked separately."
        ),
        "external_llm_api": is_cloud,
        "conversation_memory": True,
        "languages": ["en", "hi", "hinglish"],
        "image_assistant": True,
    }


def _load_history(conversation_id: int | None) -> list[dict[str, str]]:
    if conversation_id is None:
        return []
    ensure_schema()
    with session_scope() as db:
        if db.get(Conversation, conversation_id) is None:
            raise HTTPException(status_code=404, detail="Conversation does not exist.")
        rows = db.execute(
            select(Message).where(Message.conversation_id == conversation_id)
            .order_by(Message.id.desc()).limit(8)
        ).scalars().all()
        return [
            {"role": row.role, "content": row.content}
            for row in reversed(rows) if row.role in {"user", "assistant"}
        ]


def _persist_turn(conversation_id: int | None, user_message: str,
                  assistant_message: str) -> tuple[int | None, str]:
    try:
        ensure_schema()
        with session_scope() as db:
            if conversation_id is None:
                conversation = Conversation(title=user_message[:190])
                db.add(conversation)
                db.flush()
                conversation_id = conversation.id
            elif db.get(Conversation, conversation_id) is None:
                raise ValueError("Conversation does not exist.")
            db.add_all([
                Message(conversation_id=conversation_id, role="user", content=user_message),
                Message(conversation_id=conversation_id, role="assistant", content=assistant_message),
            ])
        return conversation_id, "saved"
    except Exception as exc:
        log.exception("AI conversation persistence unavailable: %s", type(exc).__name__)
        return conversation_id, "unavailable"


async def _chat(message: str, crop: str | None, region: str | None,
                conversation_id: int | None, language: str = "auto",
                image_prediction: dict | None = None):
    try:
        history = _load_history(conversation_id)
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("Could not load conversation history: %s", type(exc).__name__)
        history = []

    try:
        result = await assistant.reply(
            message, crop, region, history=history,
            language=language, image_prediction=image_prediction,
        )
    except LocalModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    stored_message = message
    if image_prediction:
        stored_message += (
            f"\n[Experimental image suggestion: {image_prediction.get('crop')} — "
            f"{image_prediction.get('condition')} ({float(image_prediction.get('score', 0)):.1%} model score)]"
        )
    new_id, persistence = _persist_turn(conversation_id, stored_message, result["answer"])
    return {**result, "conversation_id": new_id, "persistence": persistence}


@router.post("/chat", response_model=AssistantChatResponse)
async def assistant_chat(payload: AssistantChatRequest):
    result = await _chat(
        payload.message, payload.crop, payload.region, payload.conversation_id,
        payload.language, payload.image_prediction.model_dump() if payload.image_prediction else None,
    )
    return AssistantChatResponse(**result)


async def _read_image(file: UploadFile) -> bytes:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG or WebP image.")
    raw = await file.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 8 MB or smaller.")
    return raw


def _predict(raw: bytes, crop: str | None):
    # Keep optional PyTorch imports out of the default Vercel deployment.
    try:
        from vision_model import predict_plant_image
        predictions = predict_plant_image(raw, crop=crop, top_n=3)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Server-side image inference is optional. Use the browser ONNX scanner or install requirements-vision.txt.",
        ) from exc
    if predictions is None:
        raise HTTPException(
            status_code=503,
            detail="Server-side image model or optional dependencies are unavailable. Use the browser ONNX scanner.",
        )
    return predictions


@router.post("/chat-with-image")
async def assistant_chat_with_image(
    file: UploadFile = File(...),
    message: str = Form(default="Please assess this plant image and explain the available local guidance."),
    crop: str | None = Form(default=None),
    region: str | None = Form(default=None),
    conversation_id: int | None = Form(default=None),
    language: str = Form(default="auto"),
):
    raw = await _read_image(file)
    predictions = _predict(raw, crop)
    if not predictions:
        raise HTTPException(status_code=422, detail="The image model returned no predictions.")
    if language not in {"auto", "en", "hi", "hinglish"}:
        raise HTTPException(status_code=422, detail="language must be auto, en, hi or hinglish.")
    result = await _chat(
        message, crop or predictions[0]["crop"], region, conversation_id,
        language, predictions[0],
    )
    return {
        **result,
        "vision_predictions": predictions,
        "vision_warning": (
            "Experimental model output. Validation accuracy was approximately 50.4%; "
            "the score is not a calibrated probability or a confirmed diagnosis. "
            "Confirm with a KVK or qualified agricultural expert."
        ),
    }


@router.post("/diagnose")
async def assistant_diagnose(file: UploadFile = File(...), crop: str | None = None):
    predictions = _predict(await _read_image(file), crop)
    return {
        "predictions": predictions,
        "warning": (
            "Experimental model output, not a confirmed diagnosis. Validation accuracy "
            "was approximately 50.4%; confirm with a KVK or qualified agricultural expert."
        ),
    }


@router.post("/recommend-crop")
def assistant_recommend_crop(payload: CropRecommendationRequest):
    result = recommend_crop(payload.model_dump(), top_n=3)
    if result is None:
        raise HTTPException(status_code=503, detail="Crop recommendation model is not available.")
    return {
        "recommendations": result,
        "warning": "Model scores are not guaranteed probabilities or a guarantee of field success.",
    }
