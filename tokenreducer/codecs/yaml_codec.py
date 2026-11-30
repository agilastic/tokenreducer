"""Optional YAML codec (requires PyYAML)."""

from __future__ import annotations

import json
from typing import Any

from ..model import Encoding
from .base import Codec


class YamlCodec(Codec):
    name = "yaml"
    risk = 0.05

    def available(self) -> bool:
        try:
            import yaml  # noqa: F401
        except Exception:
            return False
        return True

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        try:
            import yaml
        except Exception:
            return None
        try:
            data = json.loads(raw)
        except Exception:
            return None
        try:
            text = yaml.safe_dump(
                data,
                sort_keys=False,
                allow_unicode=True,
                default_flow_style=False,
                width=10**9,
            )
        except Exception:
            return None
        return Encoding(self.name, text, {}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        import yaml

        data = yaml.safe_load(text)
        return json.dumps(
            data, ensure_ascii=False, separators=(",", ":"), allow_nan=True
        )
