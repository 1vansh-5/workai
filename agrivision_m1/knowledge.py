
import json
import re
from pathlib import Path

from agrivision_m1.config import settings


STOP = {
    "the", "and", "for", "with", "from", "this", "that",
    "are", "you", "your", "how", "what", "can", "has",
    "have", "into", "about", "plant", "crop", "leaf",
    "leaves", "symptom", "symptoms", "disease", "diseases",
    "farmer", "farmers", "please", "tell", "me", "is",
    "in", "on", "of", "to", "a", "an", "do", "does",
    "prevent", "prevention", "treat", "treatment",
    "control", "cure", "cause", "causes","manage", "management", "control", "treat",
"treatment", "cure", "prevent", "prevention", "paddy"
}


def tokens(value: str) -> set[str]:
    return {
        word
        for word in re.findall(
            r"[a-zA-Z][a-zA-Z-]{1,}|[\u0900-\u097f]+",
            str(value).casefold()
        )
        if len(word) > 2 and word not in STOP
    }


def as_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if item is not None]
    if isinstance(value, str):
        return [value]
    return []


class KnowledgeSearch:
    def __init__(self, path: str | None = None):
        self.path = Path(path or settings.knowledge_file)

    def search(
        self,
        query: str,
        crop: str | None = None,
        limit: int = 4
    ) -> list[dict]:

        try:
            rows = json.loads(
                self.path.read_text(encoding="utf-8-sig")
            )
        except (OSError, json.JSONDecodeError):
            return []

        if not isinstance(rows, list):
            return []

        query_tokens = tokens(query)

        # Identify crop words appearing in the query.
        # Crop overlap should not make unrelated diseases relevant.
        crop_tokens = set()

        for row in rows:
            if not isinstance(row, dict):
                continue

            for alias in as_list(row.get("c")):
                alias_words = tokens(alias)

                if alias_words and alias_words.issubset(query_tokens):
                    crop_tokens.update(alias_words)

        disease_tokens = query_tokens - crop_tokens

        # A query containing only a crop name is not enough
        # to identify a particular disease.
        if not disease_tokens:
            return []

        ranked = []

        for row in rows:
            if not isinstance(row, dict):
                continue

            aliases = as_list(row.get("c"))

            # Apply an explicitly supplied crop filter.
            if crop and aliases:
                crop_words = tokens(crop)

                matching_crop = any(
                    crop.casefold() in alias.casefold()
                    or alias.casefold() in crop.casefold()
                    or bool(crop_words & tokens(alias))
                    for alias in aliases
                )

                if not matching_crop:
                    continue

            title_words = tokens(row.get("n", ""))

            keyword_words = tokens(
                " ".join(as_list(row.get("k")))
            )

            detail_text = " ".join(
                [
                    str(row.get("cause") or ""),
                    *as_list(row.get("cure")),
                    *as_list(row.get("prev")),
                    *as_list(row.get("q"))
                ]
            )

            detail_words = tokens(detail_text)

            # Disease name is strongest, keywords second,
            # treatment/prevention details are supporting matches.
            score = (
                4 * len(disease_tokens & title_words)
                + 3 * len(disease_tokens & keyword_words)
                + len(disease_tokens & detail_words)
            )

            minimum_score = (
                10 if len(disease_tokens) >= 3
                else 5 if len(disease_tokens) == 2
                else 1
            )

            if (
                score >= minimum_score
                and (
                    len(disease_tokens) < 2
                    or disease_tokens.issubset(title_words | keyword_words)
                )
            ):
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
                "source": row.get("source") or
                    "AgriVision local knowledge library; original source metadata not recorded",
                "match_score": score
            })

        return results
