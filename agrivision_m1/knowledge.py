import json
import re
from pathlib import Path

from agrivision_m1.config import settings

STOP = {
    "the", "and", "for", "with", "from", "this", "that", "are", "you", "your",
    "how", "what", "can", "has", "have", "into", "about", "plant", "plants",
    "crop", "crops", "leaf", "leaves", "symptom", "symptoms", "disease", "diseases",
    "manage", "management", "control", "treat", "treatment", "cure", "prevent",
    "prevention", "please", "tell", "show", "give", "need", "want", "help", "use",
    "using", "during", "after", "before", "but", "not", "was", "were", "is", "in",
    "on", "at", "to", "of", "a", "an", "me", "my", "it", "its", "they", "them",
    "their", "there", "then", "than", "also", "more", "very", "paddy",
    "mein", "me", "ka", "ki", "ke", "hai", "hain", "kya", "kaise", "ko", "mera",
    "meri", "fasal", "kheti", "patte", "rog", "ilaaj", "batao", "kyun", "kaaran",
    "roktham", "upay", "dhaan", "chawal", "gehun", "makka", "tamatar", "aloo",
    "chana", "sarson", "baingan", "gobhi", "pyaz", "aam", "rokein", "roko", "jhulsa",
    "में", "है", "हैं", "क्या", "कैसे", "का", "की", "के", "को", "से", "और",
    "मुझे", "बताएं", "बताइए", "रोकें", "रोकथाम", "करें", "करना", "धान", "चावल",
    # Common question and assistant-prompt words must not drown out disease terms.
    "ask", "asking", "asked", "discuss", "discussed", "earlier", "explain",
    "explaining", "experimental", "image", "model", "suggestion", "relevant",
    "local", "guidance", "farmer", "farmers", "information", "details",
    "specific", "record", "records", "library", "please", "could", "would",
    "should", "does", "did", "do", "am", "cause", "causes", "caused",
    "because", "which", "when", "where", "why", "who", "some", "any", "is", "are",
    "गेहूं", "गेहूँ", "मक्का", "टमाटर", "आलू", "चना", "मसूर", "अरहर", "सरसों",
    "बैंगन", "गोभी", "प्याज", "आम", "लीची", "जीवाणु", "झुलसा", "रोग", "पत्ती", "फसल",
}

TERM_EXPANSIONS = {
    "धान": "rice paddy", "चावल": "rice", "गेहूं": "wheat", "गेहूँ": "wheat",
    "मक्का": "maize corn", "टमाटर": "tomato", "आलू": "potato",
    "चना": "chickpea gram", "मसूर": "lentil", "अरहर": "pigeonpea",
    "सरसों": "mustard", "बैंगन": "brinjal eggplant", "गोभी": "cabbage cauliflower",
    "प्याज": "onion", "आम": "mango", "लीची": "litchi",
    "जीवाणु झुलसा": "bacterial blight", "बैक्टीरियल लीफ ब्लाइट": "bacterial leaf blight",
    "पत्ती झुलसा": "leaf blight", "भूरा धब्बा": "brown spot",
    "भूरे धब्बे": "brown spot", "पीला रतुआ": "yellow rust", "रतुआ": "rust",
    "मुरझाना": "wilt", "उकठा": "wilt", "फल छेदक": "fruit borer",
    "फली छेदक": "pod borer", "तना छेदक": "stem borer", "खैरा": "khaira zinc",
    "पाउडरी मिल्ड्यू": "powdery mildew", "आर्मीवर्म": "armyworm",
    "dhaan": "rice paddy", "chawal": "rice", "gehun": "wheat",
    "makka": "maize corn", "tamatar": "tomato", "aloo": "potato",
    "chana": "chickpea gram", "masoor": "lentil", "arhar": "pigeonpea",
    "sarson": "mustard", "baingan": "brinjal eggplant", "gobhi": "cabbage",
    "pyaz": "onion", "aam": "mango", "jhulsa": "blight", "bhura dhabbaa": "brown spot",
    "peela ratuwa": "yellow rust", "murjhana": "wilt", "phal chedak": "fruit borer",
    "phali chedak": "pod borer", "tana chedak": "stem borer", "khaira": "khaira zinc",
}


def expand_terms(value: str) -> str:
    text = str(value or "").casefold()
    additions = [
        target for source, target in sorted(TERM_EXPANSIONS.items(), key=lambda item: len(item[0]), reverse=True)
        if source in text
    ]
    return " ".join([text, *additions])


def tokens(value: str) -> set[str]:
    expanded = expand_terms(value)
    return {
        word for word in re.findall(r"[a-zA-Z][a-zA-Z-]{1,}|[\u0900-\u097f]+", expanded)
        if len(word) > 2 and word not in STOP
    }


def as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if item not in (None, "")]
    if isinstance(value, str):
        return [value]
    return []


class KnowledgeSearch:
    def __init__(self, path: str | None = None):
        self.path = Path(path or settings.knowledge_file)

    def search(self, query: str, crop: str | None = None, limit: int = 4) -> list[dict]:
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(rows, list):
            return []

        query_tokens = tokens(query)
        crop_tokens = tokens(crop or "")
        ranked = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            aliases = as_list(row.get("c"))
            alias_tokens = tokens(" ".join(aliases))
            # Notes tagged "any" apply to every crop and must not be
            # discarded just because the user selected a specific crop.
            universal_note = any(alias.strip().casefold() == "any" for alias in aliases)
            crop_matches = (
                crop_tokens & alias_tokens
                or any(crop.casefold() in alias.casefold() for alias in aliases)
            )
            if crop_tokens and aliases and not universal_note and not crop_matches:
                continue

            detected_crop_tokens = set()
            for alias in aliases:
                words = tokens(alias)
                if alias.strip().casefold() != "any" and words and words.issubset(query_tokens):
                    detected_crop_tokens.update(words)
            disease_tokens = query_tokens - detected_crop_tokens - crop_tokens
            if not disease_tokens:
                continue

            title_words = tokens(str(row.get("n", "")))
            keyword_words = tokens(" ".join(as_list(row.get("k"))))
            detail_words = tokens(" ".join(
                as_list(row.get("cure"))
                + as_list(row.get("prev"))
                + as_list(row.get("q"))
                + as_list(row.get("cause"))
            ))
            core_words = title_words | keyword_words
            score = (
                4 * len(disease_tokens & title_words)
                + 3 * len(disease_tokens & keyword_words)
                + len(disease_tokens & detail_words)
            )
            # Real farmer questions and image prompts contain filler words.
            # Rank on positive disease/title overlap instead of requiring every
            # query token to occur in the disease title (which caused false misses).
            # A question may contain extra symptom/context words that are
            # absent from the short note. One strong title/keyword match is
            # enough to retain a candidate; the crop filter still constrains it.
            minimum_score = 3 if len(disease_tokens) > 1 else 1
            if score >= minimum_score:
                ranked.append((score, row))

        ranked.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, row in ranked[:limit]:
            results.append({
                "title": row.get("n", "Knowledge note"),
                "crop_aliases": as_list(row.get("c")),
                "keywords": as_list(row.get("k")),
                "cause": row.get("cause"),
                "treatment": as_list(row.get("cure")),
                "prevention": as_list(row.get("prev")),
                "quality": as_list(row.get("q")),
                "source": row.get("source") or (
                    "AgriVision local knowledge library; original source metadata not recorded"
                ),
                "match_score": score,
            })
        return results
