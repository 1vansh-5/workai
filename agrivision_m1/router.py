
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from agrivision_m1.assistant import Assistant
from agrivision_m1.database import ensure_schema, session_scope
from agrivision_m1.models import Conversation, Message
from agrivision_m1.ollama import LocalModelUnavailable, OllamaClient
from agrivision_m1.schemas import (
    AssistantChatRequest,
    AssistantChatResponse,
    CropRecommendationRequest
)
from agrivision_m1.config import settings

from tabular_models import recommend_crop
from vision_model import predict_plant_image


log = logging.getLogger("uvicorn.error")

router = APIRouter()

assistant = Assistant()
client = OllamaClient()


@router.get("/health")
async def assistant_health():
    return {
        "provider": "local_ollama",
        "model": settings.ollama_model,
        "model_available": await client.health(),
        "external_llm_api": False
    }


@router.post("/chat", response_model=AssistantChatResponse)
async def assistant_chat(payload: AssistantChatRequest):

    try:
        result = await assistant.reply(
            payload.message,
            payload.crop,
            payload.region
        )

    except LocalModelUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc

    cid = payload.conversation_id
    persistence = "unavailable"

    try:
        ensure_schema()

        with session_scope() as db:

            conversation = (
                db.get(Conversation, cid)
                if cid is not None
                else None
            )

            # Start a new conversation if no valid ID exists.
            if conversation is None:

                if cid is not None:
                    log.info(
                        "Conversation ID %s not found. "
                        "Starting a new conversation.",
                        cid
                    )

                conversation = Conversation(
                    title=payload.message[:190]
                )

                db.add(conversation)
                db.flush()

                cid = conversation.id

            db.add_all([
                Message(
                    conversation_id=cid,
                    role="user",
                    content=payload.message
                ),
                Message(
                    conversation_id=cid,
                    role="assistant",
                    content=result["answer"]
                )
            ])

        # Reached only after the transaction commits.
        persistence = "saved"

    except Exception:
        log.exception(
            "AI conversation persistence failed."
        )

    return AssistantChatResponse(
        **result,
        conversation_id=cid,
        persistence=persistence
    )


@router.post("/diagnose")
async def assistant_diagnose(
    file: UploadFile = File(...),
    crop: str | None = None
):

    if file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp"
    }:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPG, PNG or WebP image."
        )

    raw = await file.read(8 * 1024 * 1024 + 1)

    if len(raw) > 8 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image must be 8 MB or smaller."
        )

    try:
        predictions = predict_plant_image(
            raw,
            crop=crop,
            top_n=3
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    if predictions is None:
        raise HTTPException(
            status_code=503,
            detail="The trained image model is not available."
        )

    return {
        "predictions": predictions,
        "warning": (
            "Experimental model output, not a confirmed diagnosis. "
            "Confirm with a KVK or qualified agricultural expert."
        )
    }


@router.post("/recommend-crop")
def assistant_recommend_crop(
    payload: CropRecommendationRequest
):

    result = recommend_crop(
        payload.model_dump(),
        top_n=3
    )

    if result is None:
        raise HTTPException(
            status_code=503,
            detail="Crop recommendation model is not available."
        )

    return {
        "recommendations": result,
        "warning": (
            "Model scores are not guaranteed probabilities "
            "or a guarantee of field success."
        )
    }
