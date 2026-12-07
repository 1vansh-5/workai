import httpx
from agrivision_m1.config import settings
class LocalModelUnavailable(RuntimeError): pass
class OllamaClient:
 async def health(self)->bool:
  try:
   async with httpx.AsyncClient(timeout=3) as c:
    r=await c.get(settings.ollama_base_url.rstrip("/")+"/api/tags"); r.raise_for_status()
    return any(x.get("name")==settings.ollama_model or x.get("name","").startswith(settings.ollama_model+":") for x in r.json().get("models",[]))
  except (httpx.HTTPError,ValueError): return False
 async def chat(self,system_prompt:str,user_prompt:str)->str:
  payload={"model":settings.ollama_model,"stream":False,"messages":[{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}],"options":{"temperature":0.2}}
  try:
   async with httpx.AsyncClient(timeout=settings.ollama_timeout_seconds) as c:
    r=await c.post(settings.ollama_base_url.rstrip("/")+"/api/chat",json=payload); r.raise_for_status()
    answer=r.json().get("message",{}).get("content","").strip()
    if not answer: raise LocalModelUnavailable("The local model returned an empty response.")
    return answer
  except httpx.ConnectError as e: raise LocalModelUnavailable("Ollama is not running. Start it and download the configured model.") from e
  except httpx.TimeoutException as e: raise LocalModelUnavailable("Local model request timed out. Try a smaller model or increase OLLAMA_TIMEOUT_SECONDS.") from e
  except httpx.HTTPStatusError as e: raise LocalModelUnavailable(f"Ollama returned HTTP {e.response.status_code}. Check the model name.") from e
  except (httpx.HTTPError,ValueError) as e: raise LocalModelUnavailable("Could not read a valid response from Ollama.") from e
