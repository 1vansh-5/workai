from urllib.parse import urlparse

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

    @staticmethod
    def _is_cloud(base_url: str) -> bool:
        parsed = urlparse(base_url)
        host = (parsed.hostname or "").casefold()
        return parsed.scheme == "https" and (host == "ollama.com" or host.endswith(".ollama.com"))

    @staticmethod
    def _chat_url(base_url: str) -> str:
        # Supports both https://ollama.com and https://ollama.com/api.
        return base_url + "/chat" if base_url.endswith("/api") else base_url + "/api/chat"

    @staticmethod
    def _headers() -> dict[str, str]:
        key = str(settings.ollama_api_key or "").strip()
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def health(self) -> bool | None:
        base_url = self._base_url()
        if not base_url:
            return False
        if self._is_cloud(base_url):
            # Do not trigger a potentially billable inference just to report health.
            return None
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                response = await client.get(base_url + "/api/tags")
                response.raise_for_status()
                payload = response.json()
                models = payload.get("models", []) if isinstance(payload, dict) else []
                configured = settings.ollama_model.strip()
                return any(
                    isinstance(item, dict) and str(item.get("name", "")) == configured
                    for item in models
                )
        except (httpx.HTTPError, ValueError, TypeError):
            return False

    async def chat(self, system_prompt: str, user_prompt: str, history=None) -> str:
        base_url = self._base_url()
        if not base_url:
            raise LocalModelUnavailable(
                "Ollama is not configured. Set OLLAMA_BASE_URL to a network-reachable Ollama server."
            )

        is_cloud = self._is_cloud(base_url)
        headers = self._headers()
        if is_cloud and not headers:
            raise LocalModelUnavailable(
                "OLLAMA_API_KEY is required when using Ollama Cloud. Add it as a server-side environment variable."
            )

        payload = {
            "model": settings.ollama_model,
            "stream": False,
            "messages": build_messages(system_prompt, user_prompt, history),
            "options": {"temperature": 0.1, "top_p": 0.9, "num_predict": 512},
        }
        # keep_alive is useful for local daemons; cloud API controls lifecycle.
        if not is_cloud:
            payload["keep_alive"] = "10m"

        try:
            async with httpx.AsyncClient(timeout=settings.ollama_timeout_seconds) as client:
                response = await client.post(
                    self._chat_url(base_url), json=payload, headers=headers
                )
                response.raise_for_status()
                data = response.json()
                answer = (
                    data.get("message", {}).get("content", "").strip()
                    if isinstance(data, dict) and isinstance(data.get("message"), dict)
                    else ""
                )
                if not answer:
                    raise LocalModelUnavailable("The configured Ollama model returned no answer.")
                return answer
        except LocalModelUnavailable:
            raise
        except httpx.ConnectError as exc:
            raise LocalModelUnavailable(
                "Cannot connect to Ollama. Check OLLAMA_BASE_URL and backend network access."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LocalModelUnavailable(
                "Ollama timed out. Try a smaller model or increase OLLAMA_TIMEOUT_SECONDS."
            ) from exc
        except httpx.HTTPStatusError as exc:
            if is_cloud and exc.response.status_code in {401, 403}:
                message = "Ollama Cloud authentication failed. Check OLLAMA_API_KEY in your hosting environment."
            elif exc.response.status_code == 404:
                message = "Ollama could not find the configured model or API route. Check OLLAMA_MODEL."
            else:
                message = f"Ollama returned HTTP {exc.response.status_code}. Check the model and server logs."
            raise LocalModelUnavailable(message) from exc
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            raise LocalModelUnavailable(
                "Could not read a valid response from Ollama. Check the endpoint and response."
            ) from exc
