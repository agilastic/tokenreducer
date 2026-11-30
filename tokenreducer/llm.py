"""Pluggable LLM clients for the evaluation harness.

Only the standard library is used. Any OpenAI-compatible chat-completions
endpoint works (OpenAI, vLLM, Ollama, LM Studio, OpenRouter, ...).
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol


class LLMClient(Protocol):
    def complete(self, prompt: str, system: str | None = None) -> str: ...


class OpenAICompatibleClient:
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
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get(api_key_env)
        if not self.api_key:
            raise ValueError(
                f"no API key: pass api_key or set ${api_key_env}"
            )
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
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"]


class CallableClient:
    """Wrap a plain function for tests or custom providers."""

    def __init__(self, fn) -> None:
        self._fn = fn

    def complete(self, prompt: str, system: str | None = None) -> str:
        try:
            return self._fn(prompt, system)
        except TypeError:
            return self._fn(prompt)
