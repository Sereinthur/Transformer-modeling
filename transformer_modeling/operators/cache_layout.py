"""Physical cache-layout byte helpers shared by sparse attention operators."""

from __future__ import annotations

from .base import blocked_bytes, storage_bytes


def mixed_cache_bytes(config, elements: int, head_dim: int, nope_dim: int,
                      rope_dim: int, nope_dtype: str, rope_dtype: str,
                      nope_format: str) -> int:
    """Return bytes for a cache split into NoPE and RoPE sub-vectors."""

    if not nope_dim and not rope_dim:
        return blocked_bytes(config, elements, nope_dtype)
    vectors = elements // max(1, head_dim)
    nope_elements = vectors * nope_dim
    nope_bytes = (
        storage_bytes(nope_elements, nope_format, nope_dtype)
        if nope_format else blocked_bytes(config, nope_elements, nope_dtype)
    )
    return nope_bytes + blocked_bytes(config, vectors * rope_dim, rope_dtype)


def formatted_cache_bytes(config, elements: int, dtype: str, layout: str) -> int:
    return storage_bytes(elements, layout, dtype) if layout else blocked_bytes(config, elements, dtype)
