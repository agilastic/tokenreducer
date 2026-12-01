"""Codec registry."""

from __future__ import annotations

from .abbrev import AbbreviationCodec
from .base import Codec
from .dictionary import DictionaryCodec
from .identity import IdentityCodec
from .json_codec import (
    CompactJsonCodec,
    FencedJsonCodec,
    JsonLinesCodec,
    JsonlCompactCodec,
    JsonlTableCodec,
    JsonlTypedTableCodec,
    MarkdownTableCodec,
    TableCodec,
    TableTypedCodec,
)
from .logs import LogPrefixCodec
from .toml_codec import TomlCodec
from .transport import BrotliCodec, GzipCodec, LzmaCodec, ZstdCodec
from .yaml_codec import YamlCodec

_REGISTRY: dict[str, Codec] = {}


def register(codec: Codec) -> None:
    _REGISTRY[codec.name] = codec


for _codec in (
    IdentityCodec(),
    CompactJsonCodec(),
    FencedJsonCodec(),
    JsonLinesCodec(),
    JsonlCompactCodec(),
    JsonlTableCodec(),
    JsonlTypedTableCodec(),
    TableCodec(),
    TableTypedCodec(),
    MarkdownTableCodec(),
    TomlCodec(),
    YamlCodec(),
    DictionaryCodec(),
    AbbreviationCodec(),
    LogPrefixCodec(),
    GzipCodec(),
    LzmaCodec(),
    ZstdCodec(),
    BrotliCodec(),
):
    register(_codec)


def get_codec(name: str) -> Codec:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown codec {name!r}") from None


def all_codecs() -> list[Codec]:
    return list(_REGISTRY.values())


def codec_names() -> list[str]:
    return list(_REGISTRY)


__all__ = [
    "Codec",
    "all_codecs",
    "codec_names",
    "get_codec",
    "register",
]
