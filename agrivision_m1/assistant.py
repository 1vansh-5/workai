import json
import re
from typing import Any

from agrivision_m1.config import settings
from agrivision_m1.knowledge import KnowledgeSearch, tokens
from agrivision_m1.ollama import OllamaClient

SYSTEM_PROMPT = """You are AgriVision, a cautious agricultural information assistant.
Use ONLY supplied local evidence for crop-specific facts. Conversation history is
context, not evidence. Never invent disease causes, symptoms, regional prevalence,
pesticide names, chemical doses, registrations, or yield claims. If a fact is absent,
say it is not documented in the local library. Treat image labels as uncertain
suggestions, never confirmed diagnoses. Reply in the requested language."""

FOLLOW_UP_MARKERS = (
    "what about", "how about", "and then", "how to treat it", "what should i do",
    "prevention", "treatment", "iska", "iske", "uska", "phir", "aur", "kaise",
    "कितना", "कैसे", "इसका", "इसके", "उसका", "और", "फिर", "उपचार", "रोकथाम",
)
DISEASE_MARKERS = (
    "blast", "blight", "wilt", "rust", "spot", "pest", "insect", "virus",
    "mildew", "mosaic", "borer", "khaira", "disease", "fungus", "infection",
    "झुलसा", "रतुआ", "धब्बा", "मुरझाना", "रोग", "कीट", "फफूंदी", "छेदक",
)
UNSUPPORTED_CHEMICALS = (
    "mancozeb", "carbendazim", "propiconazole", "tebuconazole",
    "chlorpyrifos", "imidacloprid", "cypermethrin", "glyphosate",
    "paraquat", "copper oxychloride", "streptomycin",
)
REGIONAL_CLAIM_MARKERS = (
    "significant concern", "common in", "prevalent in", "widespread in",
    "epidemic in", "high incidence", "frequently occurs in",
)


def detect_language(message: str, requested: str = "auto") -> str:
    requested = (requested or "auto").casefold()
    if requested in {"en", "hi", "hinglish"}:
        return requested
    if re.search(r"[\u0900-\u097f]", message):
        return "hi"
    words = set(re.findall(r"[a-z]+", message.casefold()))
    hinglish_words = {
        "kya", "kaise", "hai", "hain", "ka", "ki", "ke", "ko", "mein",
        "me", "mera", "meri", "fasal", "kheti", "patte", "rog", "ilaaj",
        "batao", "kyun", "kaaran", "roktham", "upay", "dhaan", "chawal",
        "gehun", "makka", "tamatar", "aloo", "chana", "sarson",
    }
    return "hinglish" if words & hinglish_words else "en"


def answer_is_grounded(answer: str, evidence: list[dict[str, Any]],
                       question: str, region: str | None = None) -> bool:
    """Conservative high-risk claim checks; not a formal proof of truth."""
    if not answer.strip() or not evidence:
        return False
    folded = answer.casefold()
    evidence_text = json.dumps(evidence, ensure_ascii=False).casefold()

    if region and region.casefold() in folded and region.casefold() not in evidence_text:
        return False
    if any(marker in folded for marker in REGIONAL_CLAIM_MARKERS):
        if not any(marker in evidence_text for marker in REGIONAL_CLAIM_MARKERS):
            return False

    dosage = re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|kg|ml|l|litres?|liters?|"
        r"ppm|percent|%|per\s+acre|kg/ha|ml/l)\b", re.IGNORECASE
    )
    if any(match.group(0).casefold() not in evidence_text for match in dosage.finditer(answer)):
        return False
    if any(name in folded and name not in evidence_text for name in UNSUPPORTED_CHEMICALS):
        return False

    if any(item.get("cause") in (None, "") for item in evidence):
        claim = re.search(
            r"\b(?:caused by|causes?|due to|because of)\s+"
            r"(?!(?:is\s+not|is\s+unknown|not|unknown|undocumented)\b)",
            answer, re.IGNORECASE
        )
        if claim:
            return False
    return True


def render_evidence_answer(evidence: list[dict[str, Any]], language: str = "en",
                           image_prediction: dict[str, Any] | None = None) -> str:
    if language == "hi":
        no_match = (
            "स्थानीय ज्ञान लाइब्रेरी में इस प्रश्न से मेल खाता रिकॉर्ड नहीं मिला। "
            "कृपया फसल, पौधे की अवस्था और दिखाई देने वाले लक्षण बताएं। "
            "विशेष सलाह के लिए स्थानीय कृषि विज्ञान केंद्र (KVK) से पुष्टि करें।"
        )
        intro, missing = "स्थानीय ज्ञान लाइब्रेरी में यह रिकॉर्ड मिला:", "कारण स्थानीय लाइब्रेरी में दर्ज नहीं है।"
        labels = ("उपचार", "रोकथाम", "अतिरिक्त गुणवत्ता नोट")
        image_intro = "प्रयोगात्मक इमेज मॉडल का सुझाव (पुष्ट निदान नहीं)"
    elif language == "hinglish":
        no_match = (
            "Local knowledge library mein is sawaal se milta hua record nahi mila. "
            "Kripya crop, growth stage aur visible symptoms batayein. Local KVK se confirm karein."
        )
        intro, missing = "Local knowledge library mein yeh record mila:", "Cause local library mein documented nahi hai."
        labels = ("Treatment", "Prevention", "Additional quality note")
        image_intro = "Experimental image-model suggestion (confirmed diagnosis nahi)"
    else:
        no_match = (
            "The local knowledge library has no reliable matching record. Please share "
            "the crop, growth stage and visible symptoms. Contact a local KVK for guidance."
        )
        intro, missing = "The local knowledge library returned this record:", "Cause: not documented in the local library."
        labels = ("Treatment", "Prevention", "Additional quality note")
        image_intro = "Experimental image-model suggestion (not a confirmed diagnosis)"

    lines = []
    if image_prediction:
        score = float(image_prediction.get("score", 0))
        lines.append(
            f"{image_intro}: {image_prediction.get('crop', 'unknown crop')} — "
            f"{image_prediction.get('condition', 'unknown condition')} ({score:.1%} model score). "
            "Confirm with an agricultural expert."
        )
    if not evidence:
        lines.append(no_match)
        return "\n\n".join(lines)

    lines.append(intro)
    for record in evidence:
        lines.append(f"\n{record.get('title', 'Knowledge note')}")
        lines.append(f"Cause: {record['cause']}" if record.get("cause") else missing)
        for label, key in zip(labels, ("treatment", "prevention", "quality")):
            values = record.get(key) or []
            if values:
                lines.append(f"{label}:")
                lines.extend(f"- {value}" for value in values)
        lines.append(f"Source: {record.get('source', 'Local knowledge library')}")
    if language == "hi":
        lines.append(
            "ये नोट्स केवल निर्णय लेने में सहायता के लिए हैं, पुष्ट निदान नहीं। "
            "उपचार से पहले उत्पाद के लेबल का पालन करें और स्थानीय कृषि विशेषज्ञ से पुष्टि करें।"
        )
    elif language == "hinglish":
        lines.append(
            "Yeh notes sirf decision support hain, confirmed diagnosis nahi. "
            "Treatment se pehle product label follow karein aur local agriculture expert se confirm karein."
        )
    else:
        lines.append(
            "These notes are decision support, not a confirmed diagnosis. "
            "Follow product labels and seek local expert confirmation before treatment."
        )
    return "\n".join(lines)


class Assistant:
    def __init__(self):
        self.client = OllamaClient()
        self.knowledge = KnowledgeSearch(settings.knowledge_file)

    async def reply(self, message: str, crop: str | None = None,
                    region: str | None = None,
                    history: list[dict[str, str]] | None = None,
                    language: str = "auto",
                    image_prediction: dict[str, Any] | None = None) -> dict[str, Any]:
        history = history or []
        response_language = detect_language(message, language)
        search_parts = [message]

        if any(marker in message.casefold() for marker in FOLLOW_UP_MARKERS) or len(tokens(message)) <= 3:
            previous = [
                item.get("content", "") for item in history
                if item.get("role") == "user" and item.get("content")
            ][-2:]
            search_parts = previous + search_parts

        if image_prediction:
            search_parts.append(
                f"{image_prediction.get('crop', crop or '')} {image_prediction.get('condition', '')}"
            )
        effective_crop = crop or (
            str(image_prediction.get("crop")) if image_prediction else None
        )
        evidence = self.knowledge.search(" ".join(search_parts), effective_crop)

        # Follow-up intent must inherit the topic from conversation context.
        # Otherwise "What did we discuss earlier?" is incorrectly tagged as general.
        recent_user_context = " ".join(
            item.get("content", "") for item in history
            if item.get("role") == "user" and item.get("content")
        )
        intent_text = f"{recent_user_context} {message}".casefold()
        if image_prediction:
            intent_text += " " + str(image_prediction.get("condition", ""))
        intent = "disease_information" if any(x in intent_text for x in DISEASE_MARKERS) else "general_agriculture"

        if not evidence:
            return {
                "answer": render_evidence_answer([], response_language, image_prediction),
                "intent": intent, "evidence": [], "model": settings.ollama_model,
                "language": response_language, "grounded": False,
                "validation": "no_evidence_fallback", "image_prediction": image_prediction,
            }

        language_name = {"en": "English", "hi": "Hindi (Devanagari)",
                         "hinglish": "Hinglish (Hindi written in Latin script)"}[response_language]
        prompt = f"""Farmer question: {message}
Crop: {crop or 'not specified'}
Region supplied by user: {region or 'not specified'}
Response language: {language_name}
Conversation history (context only, not a source of facts):
{json.dumps(history[-8:], ensure_ascii=False)}
Experimental image-model suggestion (not a diagnosis):
{json.dumps(image_prediction, ensure_ascii=False) if image_prediction else 'None'}
Retrieved local evidence (the ONLY source for agricultural facts):
{json.dumps(evidence, ensure_ascii=False, indent=2)}

Answer concisely in the requested language using only the retrieved evidence.
If cause is null, say it is not documented. Do not make regional prevalence claims
unless evidence explicitly documents them. Keep quality notes separate from
treatment and prevention. Never add chemical names, doses, symptoms or causes.
"""
        draft = await self.client.chat(SYSTEM_PROMPT, prompt, history=history)
        accepted = answer_is_grounded(draft, evidence, message, region)
        return {
            "answer": draft if accepted else render_evidence_answer(evidence, response_language, image_prediction),
            "intent": intent, "evidence": evidence, "model": settings.ollama_model,
            "language": response_language, "grounded": True,
            "validation": "heuristic_pass" if accepted else "deterministic_fallback",
            "image_prediction": image_prediction,
        }
