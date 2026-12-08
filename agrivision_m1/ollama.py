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
    @staticmethod
    def _base_url() -> str:
        return str(settings.ollama_base_url or "").strip().rstrip("/")

    async def health(self) -> bool:
        base_url = self._base_url()
        if not base_url:
            return False
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                response = await client.get(base_url + "/api/tags")
                response.raise_for_status()
                payload = response.json()
                models = payload.get("models", []) if isinstance(payload, dict) else []
                configured = settings.ollama_model.strip()
                return any(
                    isinstance(item, dict)
                    and str(item.get("name", "")) == configured
                    for item in models
                )
        except (httpx.HTTPError, ValueError, TypeError):
            return False

    async def chat(self, system_prompt: str, user_prompt: str, history=None) -> str:
        base_url = self._base_url()
        if not base_url:
            raise LocalModelUnavailable(
                "Ollama is not configured for this deployment. Set OLLAMA_BASE_URL "
                "to a network-reachable Ollama server; 127.0.0.1 on Vercel is not your PC."
            )

        payload = {
            "model": settings.ollama_model,
            "stream": False,
            "keep_alive": "10m",
            "messages": build_messages(system_prompt, user_prompt, history),
            "options": {"temperature": 0.1, "top_p": 0.9, "num_predict": 512},
        }
        try:
            async with httpx.AsyncClient(timeout=settings.ollama_timeout_seconds) as client:
                response = await client.post(base_url + "/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
                answer = (
                    data.get("message", {}).get("content", "").strip()
                    if isinstance(data, dict) and isinstance(data.get("message"), dict)
                    else ""
                )
                if not answer:
                    detail = data.get("error") if isinstance(data, dict) else None
                    suffix = f" Ollama said: {detail}" if detail else ""
                    raise LocalModelUnavailable("The configured Ollama model returned no answer." + suffix)
                return answer
        except LocalModelUnavailable:
            raise
        except httpx.ConnectError as exc:
            raise LocalModelUnavailable(
                "Cannot connect to Ollama. Start Ollama and ensure OLLAMA_BASE_URL is reachable from this backend."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LocalModelUnavailable(
                "Ollama timed out. Try a smaller model or increase OLLAMA_TIMEOUT_SECONDS."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise LocalModelUnavailable(
                f"Ollama returned HTTP {exc.response.status_code}. Check OLLAMA_MODEL and server logs. {detail}"
            ) from exc
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            raise LocalModelUnavailable(
                "Could not read a valid response from Ollama. Check the server endpoint and response."
            ) from exc
