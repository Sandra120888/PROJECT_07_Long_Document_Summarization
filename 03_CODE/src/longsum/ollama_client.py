"""Minimal client for the local Ollama chat API."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaClient:
    """Send deterministic chat requests to an Ollama server on the same computer."""

    def __init__(
        self,
        model: str = "llama3",
        base_url: str = "http://localhost:11434",
        context_window: int = 8192,
        temperature: float = 0.0,
        seed: int = 42,
        timeout: int = 300,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.context_window = context_window
        self.temperature = temperature
        self.seed = seed
        self.timeout = timeout

    def chat(self, prompt: str) -> str:
        """Return one non-streaming assistant reply or a clear setup error."""
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "num_ctx": self.context_window,
                "temperature": self.temperature,
                "seed": self.seed,
            },
        }
        request = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(
                "Cannot reach Ollama at " + self.base_url + ". Start Ollama and pull the model first."
            ) from exc
        except TimeoutError as exc:
            raise RuntimeError("Ollama did not answer before the request timed out.") from exc
        message = result.get("message", {}).get("content", "").strip()
        if not message:
            raise RuntimeError("Ollama returned an empty response.")
        return message
