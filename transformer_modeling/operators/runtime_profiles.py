"""Runtime profiles translate verified implementation facts into MemoryItems.

The shared estimators consume only WorkItem and MemoryItem.  Profiles are the
sole location where framework-specific allocation facts are named.
"""

from __future__ import annotations

from math import ceil

from .base import MemoryItem


def enabled(ctx) -> bool:
    return ctx.config.execution.runtime_framework == "vllm"


def max_tokens(ctx) -> int | None:
    return ctx.config.execution.runtime_max_num_batched_tokens


def missing_runtime_bound(profile: str, ctx) -> list[str]:
    if enabled(ctx) and max_tokens(ctx) is None:
        return [f"{profile}需要execution.runtime.max_num_batched_tokens；未计入其静态runtime预留。"]
    return []


def vllm_msa_sm100(ctx, local_index_heads: int, topk_blocks: int) -> list[MemoryItem]:
    tokens = max_tokens(ctx)
    if not enabled(ctx) or tokens is None:
        return []
    padded = ceil(tokens / 4) * 4
    return [
        MemoryItem("vllm_msa_unified_scores_bytes", tokens * local_index_heads * 8192 * 4,
                   "runtime_reservation", "per_device", "vllm_msa_unified_scores"),
        MemoryItem("vllm_msa_topk_indices_bytes", padded * local_index_heads * topk_blocks * 4,
                   "runtime_reservation", "per_device", "vllm_msa_topk_indices"),
        MemoryItem("vllm_msa_metadata_bytes", tokens * 8,
                   "runtime_reservation", "per_device", "vllm_msa_metadata"),
    ]


def vllm_dsv4(ctx, index_topk: int, include_indexer: bool, flashinfer: bool) -> list[MemoryItem]:
    tokens = max_tokens(ctx)
    if not enabled(ctx) or tokens is None:
        return []
    items = [MemoryItem("vllm_dsv4_topk_indices_bytes", tokens * index_topk * 4,
                        "runtime_reservation", "per_device", "vllm_dsv4_topk_indices")]
    if include_indexer:
        # EagerScratchPool reuses auxiliary storage; its FP4/global/compressor
        # alternatives are therefore represented as one max-overlap group.
        fp4 = tokens * (64 * 128 + 64 * 4 + 64 * 4)
        global_topk = tokens * (index_topk * 4 + 4)
        compressor = tokens * 512 * 4
        items.append(MemoryItem("vllm_dsv4_eager_scratch_bytes", max(fp4, global_topk, compressor),
                                "runtime_reservation", "per_device", "vllm_dsv4_eager_scratch"))
    if flashinfer:
        items.append(MemoryItem("flashinfer_sparse_mla_workspace_bytes", 128 * 1024 * 1024,
                                "runtime_reservation", "per_device", "flashinfer_dsv4_workspace"))
    return items


def vllm_dsv4_flashmla_workspace(ctx, compressed_entries: int, head_dim: int) -> list[MemoryItem]:
    """FlashMLA prefill gathers compressed/SWA K rows in fixed request chunks."""

    if not enabled(ctx) or ctx.phase != "prefill":
        return []
    # V4 FlashMLA uses PREFILL_CHUNK_SIZE=4 requests. The gathered rows are
    # BF16 head_dim vectors; this is a request workspace, not static reserve.
    requests = min(ctx.batch_size, 4)
    return [MemoryItem(
        "flashmla_dsv4_gathered_kv_bytes",
        requests * max(1, compressed_entries) * head_dim * 2,
        "request_workspace", "per_device", "flashmla_dsv4_gathered_kv",
        "flashmla_dsv4_prefill",
    )]


def vllm_dsa(ctx, index_topk: int, indexer_workspace_bytes: int) -> list[MemoryItem]:
    tokens = max_tokens(ctx)
    if not enabled(ctx) or tokens is None:
        return []
    return [
        MemoryItem("vllm_dsa_topk_indices_bytes", tokens * index_topk * 4,
                   "runtime_reservation", "per_device", "vllm_dsa_topk_indices"),
        MemoryItem("vllm_dsa_topk_workspace_bytes", 1024 * 1024,
                   "runtime_reservation", "per_device", "vllm_dsa_topk_workspace"),
        MemoryItem("vllm_dsa_indexer_gather_bytes", indexer_workspace_bytes,
                   "request_workspace", "per_device", "vllm_dsa_indexer_gather",
                   "vllm_dsa_indexer"),
    ]
