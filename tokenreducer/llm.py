"""Optional chat client for the accuracy harness.

The compressor itself is completely offline: it never imports this module and
never calls a model. Only ``tokenreducer eval`` uses it, because measuring
whether a compressed document is still understandable requires *some* model.

The client speaks the common ``/chat/completions`` JSON shape used by OpenAI,
vLLM, Ollama, LM Studio, OpenRouter and others. It uses only the standard
library, has no SDK dependency, and an API key is optional so local endpoints
can be used without one.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol


class LLMClient(Protocol):
    def complete(self, prompt: str, system: str | None = None) -> str: ...


class ChatCompletionsClient:
    """Minimal client for any ``/chat/completions`` endpoint.

    Pass ``base_url`` for a local server, for example::

        ChatCompletionsClient("llama3", base_url="http://localhost:11434/v1")

    ``api_key`` is optional. When it is empty (the default for local servers),
    no ``Authorization`` header is sent.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 120.0,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        endpoint = (
            base_url
            or os.environ.get("TOKENREDUCER_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
        )
        if not endpoint:
            raise ValueError(
                "no chat-completions endpoint: pass base_url/--base-url or set "
                "TOKENREDUCER_BASE_URL"
            )
        self.base_url = endpoint.rstrip("/")
        self.api_key = api_key or os.environ.get(api_key_env) or ""
        self.timeout = timeout
        self.temperature = temperature

    def complete(self, prompt: str, system: str | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"]


# Backwards-compatible name for code written before the client was made
# provider-neutral.
OpenAICompatibleClient = ChatCompletionsClient


class CallableClient:
    """Wrap a plain function for tests or custom providers."""

    def __init__(self, fn) -> None:
        self._fn = fn

    def complete(self, prompt: str, system: str | None = None) -> str:
        try:
            return self._fn(prompt, system)
        except TypeError:
            return self._fn(prompt)
