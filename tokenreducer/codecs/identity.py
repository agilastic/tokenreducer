"""The identity codec: always available, zero risk, zero savings."""

from __future__ import annotations

from typing import Any

from ..model import Encoding
from .base import Codec


class IdentityCodec(Codec):
    name = "identity"
    risk = 0.0
    direct = True
    hint_tokens = 0

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        return Encoding(self.name, raw, {}, self.risk, True)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        return text
