import httpx

from agrivision_m1.config import settings


class LocalModelUnavailable(RuntimeError):
    pass


def build_messages(system_prompt: str, user_prompt: str, history=None) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt}]
    for item in (history or [])[-8:]:
        if not isinstance(item, dict):
            continue
        role, content = item.get("role"), item.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content[-3000:]})
    messages.append({"role": "user", "content": user_prompt})
    return messages


class OllamaClient:
    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                response = await client.get(settings.ollama_base_url.rstrip("/") + "/api/tags")
                response.raise_for_status()
                return any(
                    item.get("name") == settings.ollama_model
                    or item.get("name", "").startswith(settings.ollama_model + ":")
                    for item in response.json().get("models", [])
                )
        except (httpx.HTTPError, ValueError):
            return False

    async def chat(self, system_prompt: str, user_prompt: str, history=None) -> str:
        payload = {
            "model": settings.ollama_model,
            "stream": False,
            "messages": build_messages(system_prompt, user_prompt, history),
            "options": {"temperature": 0.1},
        }
        try:
            async with httpx.AsyncClient(timeout=settings.ollama_timeout_seconds) as client:
                response = await client.post(
                    settings.ollama_base_url.rstrip("/") + "/api/chat", json=payload
                )
                response.raise_for_status()
                answer = response.json().get("message", {}).get("content", "").strip()
                if not answer:
                    raise LocalModelUnavailable("The local model returned an empty response.")
                return answer
        except httpx.ConnectError as exc:
            raise LocalModelUnavailable("Ollama is not running. Start it and download the configured model.") from exc
        except httpx.TimeoutException as exc:
            raise LocalModelUnavailable("Local model request timed out. Try a smaller model or increase OLLAMA_TIMEOUT_SECONDS.") from exc
        except httpx.HTTPStatusError as exc:
            raise LocalModelUnavailable(f"Ollama returned HTTP {exc.response.status_code}. Check the model name.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise LocalModelUnavailable("Could not read a valid response from Ollama.") from exc
