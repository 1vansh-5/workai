
import json

from agrivision_m1.knowledge import KnowledgeSearch
from agrivision_m1.ollama import OllamaClient
from agrivision_m1.config import settings


SYSTEM_PROMPT = """
You are AgriVision, a cautious agricultural information assistant.

Your primary responsibility is to provide useful agricultural guidance
using the retrieved local knowledge supplied in the user message.

STRICT EVIDENCE RULES:

1. Use retrieved evidence as the source for specific agricultural claims.
2. Never invent a disease cause, symptom, pesticide, chemical dose,
   product registration, treatment or yield guarantee.
3. Do not fill missing information using your pretrained knowledge.
4. If a record has cause=null, explicitly say that the local library
   does not specify the cause.
5. Do not claim that a recommendation is proven or guaranteed unless
   the retrieved evidence explicitly supports that statement.
6. Do not invent Bihar-specific or other regional recommendations.
7. Clearly distinguish retrieved information from missing information.
8. Mention the relevant knowledge record title when giving advice.
9. Never recommend random chemicals or pesticide doses.
10. If evidence is empty, say that no matching local evidence was found.

RESPONSE STYLE:

- Be concise, practical and easy for farmers to understand.
- Use the user's language when possible.
- Avoid repeating the same warning or recommendation.
- Use short bullet points for treatment and prevention.
- Ask for missing crop, growth stage, location and symptoms when needed.
- Recommend contacting a local Krishi Vigyan Kendra (KVK) when
  specific expert guidance is required.
- Do not claim to be an agronomist.

Image model predictions are experimental and must be confirmed
by a qualified agricultural expert.
"""


class Assistant:

    def __init__(self):
        self.client = OllamaClient()
        self.knowledge = KnowledgeSearch(settings.knowledge_file)

    async def reply(
        self,
        message: str,
        crop: str | None = None,
        region: str | None = None
    ):

        evidence = self.knowledge.search(message, crop)

        context = json.dumps(
            evidence,
            ensure_ascii=False,
            indent=2
        ) if evidence else (
            "No matching evidence was retrieved "
            "from the local knowledge library."
        )

        prompt = f"""
Farmer question:
{message}

Crop:
{crop or "Not specified"}

Region:
{region or "Not specified"}

Retrieved local evidence:
{context}

Instructions:
Answer the farmer using the retrieved evidence.

If a requested fact is absent from the evidence,
say that it is not documented in the local library.

Do not invent missing facts from general model knowledge.

If the question cannot be answered reliably,
ask a relevant follow-up question and recommend KVK guidance.
"""

        answer = await self.client.chat(
            SYSTEM_PROMPT,
            prompt
        )

        lowered = message.casefold()

        disease_terms = (
            "disease", "diseases", "blast", "blight",
            "wilt", "rust", "spot", "yellowing",
            "pest", "insect", "infection", "fungus"
        )

        intent = (
            "disease_information"
            if any(term in lowered for term in disease_terms)
            else "general_agriculture"
        )

        return {
            "answer": answer,
            "intent": intent,
            "evidence": evidence,
            "model": settings.ollama_model
        }