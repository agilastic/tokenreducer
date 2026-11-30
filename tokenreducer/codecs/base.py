"""Codec interface."""

from __future__ import annotations

from typing import Any

from ..model import Encoding


class Codec:
    """A reversible text-to-text transform.

    ``encode`` returns ``None`` when the input is not suitable. Every accepted
    encoding is round-tripped by the optimizer before it can be selected, so a
    codec may be optimistic as long as ``decode`` is correct.
    """

    name: str = ""
    risk: float = 0.0
    direct: bool = True
    hint_tokens: int = 0

    def available(self) -> bool:
        return True

    def encode(self, raw: str, ctx: Any) -> Encoding | None:  # pragma: no cover
        raise NotImplementedError

    def decode(self, text: str, meta: dict[str, Any]) -> str:  # pragma: no cover
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<Codec {self.name}>"
