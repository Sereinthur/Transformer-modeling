"""关键rank容量汇总：参数、持久状态与工作区峰值。"""

from __future__ import annotations

from math import ceil
from typing import Any

from ..operators.base import blocked_bytes
from .composed_phase import balanced_layer_partition, build_estimates


def _extra_local_parameters(config) -> int:
    model, parallel = config.model, config.parallelism
    divisor = {
        "replicated": 1,
        "tp": parallel.tensor_parallel,
        "ep": parallel.expert_parallel,
        "tp_ep": parallel.tensor_parallel * parallel.expert_parallel,
    }[model.extra_parameter_sharding]
    # 未归属参数视为分布在全部层中，因此除声明的TP/EP外还随PP Stage切分。
    return ceil(model.extra_parameters / (divisor * parallel.pipeline_parallel))


def _accumulate_dtype(buckets: dict[str, int], item, default_dtype: str, sign: int = 1) -> None:
    """把单个算子的本地参数按权重精度分桶累加；空映射表示全部按模型精度。"""

    by_dtype = item.local_parameters_by_dtype or {default_dtype: item.local_parameters}
    for dtype, value in by_dtype.items():
        buckets[dtype] = buckets.get(dtype, 0) + sign * int(value)


def _memory_summary(estimates) -> tuple[int, int, int, dict[str, int], dict[str, int], dict[str, int]]:
    """Aggregate declared physical allocations without runtime-specific rules.

    Legacy operator fields remain supported while operators migrate to
    ``MemoryItem``. Shared keys are counted once; workspace groups peak via
    ``max`` and independent groups are additive.
    """

    sequence_state = sum(item.persistent_state_bytes for item in estimates)
    sequence_breakdown: dict[str, int] = {}
    for item in estimates:
        for name, value in item.state_breakdown.items():
            sequence_breakdown[name] = sequence_breakdown.get(name, 0) + value

    seen: set[tuple[str, str]] = set()
    reservations: dict[str, int] = {}
    workspaces: dict[str, int] = {}
    reservation_breakdown: dict[str, int] = {}
    workspace_breakdown: dict[str, int] = {}
    for estimate in estimates:
        for memory in estimate.memory_items:
            if memory.category not in {"sequence_state", "request_workspace", "runtime_reservation"}:
                raise ValueError(f"unknown MemoryItem category: {memory.category}")
            if memory.scope not in {"per_layer", "per_layer_type", "per_model", "per_device"}:
                raise ValueError(f"unknown MemoryItem scope: {memory.scope}")
            key = (memory.category, memory.share_key or f"{id(memory)}")
            if memory.share_key and key in seen:
                continue
            seen.add(key)
            if memory.category == "sequence_state":
                sequence_state += memory.bytes
                sequence_breakdown[memory.name] = sequence_breakdown.get(memory.name, 0) + memory.bytes
            elif memory.category == "runtime_reservation":
                reservations[memory.share_key or memory.name] = memory.bytes
                reservation_breakdown[memory.name] = reservation_breakdown.get(memory.name, 0) + memory.bytes
            else:
                group = memory.overlap_group or memory.share_key or memory.name
                workspaces[group] = max(workspaces.get(group, 0), memory.bytes)
                workspace_breakdown[memory.name] = max(workspace_breakdown.get(memory.name, 0), memory.bytes)
    return (
        sequence_state,
        sum(workspaces.values()),
        sum(reservations.values()),
        sequence_breakdown,
        workspace_breakdown,
        reservation_breakdown,
    )


def capacity_summary(config, stages: list[list[object]] | None = None) -> dict[str, Any]:
    """按算子参数、持久状态和最大临时缓冲汇总关键rank容量。"""

    model, serving = config.model, config.serving
    if stages is None:
        stages = balanced_layer_partition(config, model.expanded_layers())
    stage_results = []
    logical_parameters = 0
    tied = bool(model.embedding.get("tied_lm_head", True))
    prefix_cache = serving.prefix_cache
    microbatches = config.parallelism.pipeline_microbatches
    micro_batch = serving.batch_size // microbatches
    layer_start = 0
    for index, layers in enumerate(stages):
        # Persistent request state (notably KV cache) is retained for the full
        # batch. Temporary tensors and communication buffers exist per microbatch.
        estimates = build_estimates(
            config, layers, "prefill", serving.batch_size, serving.prompt_length,
            serving.prompt_length, index == 0, index == len(stages) - 1,
            layer_start,
        )
        workspace_estimates = build_estimates(
            config, layers, "prefill", micro_batch, serving.prompt_length,
            serving.prompt_length, index == 0, index == len(stages) - 1,
            layer_start,
        )
        local_parameters = sum(item.local_parameters for item in estimates)
        global_parameters = sum(item.global_parameters for item in estimates)
        buckets: dict[str, int] = {}
        for item in estimates:
            _accumulate_dtype(buckets, item, model.weight_dtype)
        # 单Stage且Embedding/LM Head共享时，物理容量和逻辑参数都只保留一份。
        if tied and len(stages) == 1:
            head = next((item for item in estimates if item.type_id == "lm_head"), None)
            if head:
                local_parameters -= head.local_parameters
                global_parameters -= head.global_parameters
                _accumulate_dtype(buckets, head, model.weight_dtype, -1)
        extra = _extra_local_parameters(config)
        local_parameters += extra
        if extra:
            buckets[model.weight_dtype] = buckets.get(model.weight_dtype, 0) + extra
        weights_by_dtype = {
            dtype: blocked_bytes(config, count, dtype)
            for dtype, count in sorted(buckets.items()) if count > 0
        }
        weights = sum(weights_by_dtype.values())
        state_types = {item.type_id for item in estimates}
        prefix_metadata = 0
        if "kda" in state_types:
            prefix_metadata += (
                serving.batch_size
                * ceil(prefix_cache.kda_cached_prefix_tokens / prefix_cache.block_tokens)
                * prefix_cache.metadata_bytes_per_block
            )
        if "gated_mla" in state_types:
            prefix_metadata += (
                serving.batch_size
                * ceil(prefix_cache.mla_average_matched_tokens / prefix_cache.block_tokens)
                * prefix_cache.metadata_bytes_per_block
            )
        (states, declared_workspace, runtime_reservations, state_results,
         workspace_results, reservation_results) = _memory_summary(estimates)
        (_, declared_workspace, _, _, workspace_results, _) = _memory_summary(
            workspace_estimates
        )
        states += prefix_metadata
        activations = max(
            (item.temporary_bytes for item in workspace_estimates), default=0
        )
        communication = max(
            (
                request.payload_bytes
                for item in workspace_estimates
                for request in item.communication_requests
            ),
            default=0,
        )
        if index < len(stages) - 1:
            boundary_width = model.state_width_after_layer(layer_start + len(layers) - 1)
            pipeline_payload = (
                micro_batch * serving.prompt_length * boundary_width
                * model.activation_bytes
            )
            communication = max(communication, pipeline_payload)
        else:
            pipeline_payload = 0
        # 峰值按同一算子的临时空间与通信buffer共同存活来估计，避免把
        # 不同执行时刻的两个独立最大值直接相加。
        workspace = max((
            item.temporary_bytes + max(
                (request.payload_bytes for request in item.communication_requests),
                default=0,
            )
            for item in workspace_estimates
        ), default=0)
        # Without a runtime allocator trace, reserve this stage's per-microbatch
        # workspace for every configured in-flight microbatch. This is conservative
        # when buffers are recycled early, but avoids reporting a single-microbatch
        # footprint for a pipelined batch.
        workspace = microbatches * (max(workspace, pipeline_payload) + declared_workspace)
        total = (
            weights + states + ceil(workspace)
            + runtime_reservations
            + config.hardware.runtime_reserved_bytes
            + config.hardware.baseline_unavailable_bytes
        )
        breakdown: dict[str, int] = {}
        for item in estimates:
            for name, value in item.parameter_breakdown.items():
                breakdown[name] = breakdown.get(name, 0) + value
        if model.extra_parameters:
            breakdown["unmodeled_parameters"] = extra
        if prefix_metadata:
            state_results["prefix_cache_metadata_bytes"] = prefix_metadata
        stage_results.append({
            "stage_index": index,
            "layer_count": len(layers),
            "local_parameters": local_parameters,
            "weights_bytes": weights,
            "weights_by_dtype": weights_by_dtype,
            "weights_by_operator": breakdown,
            "sequence_state_bytes": states,
            "persistent_state_bytes": states,
            "states_by_operator": state_results,
            "activations_peak_bytes": activations,
            "communication_buffer_peak_bytes": ceil(communication),
            "pipeline_state_payload_bytes": ceil(pipeline_payload),
            "pipeline_state_width_elements": boundary_width if index < len(stages) - 1 else 0,
            "pipeline_workspace_microbatch_residency": microbatches,
            "combined_workspace_peak_bytes": ceil(workspace),
            "request_workspace_declared_bytes": declared_workspace,
            "request_workspace_by_item": workspace_results,
            "runtime_reservation_bytes": runtime_reservations,
            "runtime_reservation_by_item": reservation_results,
            "hardware_runtime_reserved_bytes": config.hardware.runtime_reserved_bytes,
            "baseline_unavailable_bytes": config.hardware.baseline_unavailable_bytes,
            "peak_total_bytes": total,
            "headroom_bytes": config.hardware.device_memory_capacity_bytes - total,
        })
        logical_parameters += global_parameters
        layer_start += len(layers)
    # PP物理复制不应重复计入模型的逻辑参数量。
    if tied and len(stages) > 1:
        logical_parameters -= model.padded_vocab_size * model.hidden_size
    logical_parameters += model.extra_parameters
    critical = max(stage_results, key=lambda item: item["peak_total_bytes"])
    capacity = config.hardware.device_memory_capacity_bytes
    return {
        "capacity_feasible": critical["peak_total_bytes"] <= capacity,
        "performance_is_theoretical": critical["peak_total_bytes"] > capacity,
        "scope": "critical_rank",
        "model_logical_parameters": logical_parameters,
        "critical_stage_index": critical["stage_index"],
        "required_bytes_per_critical_rank": critical["peak_total_bytes"],
        "available_bytes_per_rank": capacity,
        "capacity_shortfall_bytes": max(0, critical["peak_total_bytes"] - capacity),
        "headroom_bytes": capacity - critical["peak_total_bytes"],
        "per_stage": stage_results,
        "notes": [
            "权重与sequence state求和；工作区按单算子临时空间与其通信buffer的共同峰值近似。",
            "PP工作区按每个微批大小计算，并保守预留全部配置微批数的在途空间。",
            "MemoryItem以share_key去重；同一overlap_group的request workspace取峰值，不同组相加。",
            "算子级权重精度只改变权重字节数（容量与HBM流量），峰值算力仍按模型计算精度选取。",
            "容量不足不阻止理论性能估算。",
        ],
    }
