from agrivision_m1.knowledge import KnowledgeSearch
from agrivision_m1.ollama import OllamaClient
from agrivision_m1.config import settings
SYSTEM_PROMPT="""You are AgriVision, a cautious agricultural information assistant. Use retrieved evidence as the primary source. Never invent a disease diagnosis, pesticide dose, product registration or yield guarantee. Distinguish evidence from uncertainty. If evidence is empty or does not answer the question, say the local library has no reliable match, ask for crop, growth stage, location, symptoms, duration and field conditions, and recommend contacting a local Krishi Vigyan Kendra (KVK). Do not claim to be an agronomist. Image model predictions are experimental and must be confirmed by an expert. Be concise and use the user's language when possible."""
class Assistant:
 def __init__(self): self.client=OllamaClient(); self.knowledge=KnowledgeSearch(settings.knowledge_file)
 async def reply(self,message:str,crop:str|None=None,region:str|None=None):
  evidence=self.knowledge.search(message,crop)
  context="\\n".join(f"Evidence {i+1}: {x['title']}\\nTreatment notes: {x['treatment']}\\nPrevention: {x['prevention']}\\nSource: {x['source']}" for i,x in enumerate(evidence)) or "No matching evidence was retrieved from the local knowledge library."
  prompt=f"Farmer question: {message}\\nCrop: {crop or 'not specified'}\\nRegion: {region or 'not specified'}\\nRetrieved evidence:\\n{context}\\nAnswer with uncertainty clearly stated."
  answer=await self.client.chat(SYSTEM_PROMPT,prompt)
  lowered=message.casefold(); intent="disease_information" if any(w in lowered for w in ("disease","spot","blight","wilt","yellow","rust","pest","insect")) else "general_agriculture"
  return {"answer":answer,"intent":intent,"evidence":evidence,"model":settings.ollama_model}
