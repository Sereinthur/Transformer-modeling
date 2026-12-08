"""算子组合、通信重叠与PP阶段汇总。"""

from __future__ import annotations

from typing import Any

from ..communication import collective_profile
from ..core import OperatorCostModel
from ..operators import OperatorContext, OperatorEstimate, get_operator
from ..parallel.pipeline.schedule import pipeline_schedule


def build_estimates(config, layers, phase: str, batch_size: int,
                    token_length: int, attention_length: int,
                    include_embedding: bool, include_output: bool,
                    layer_start: int = 0) -> list[OperatorEstimate]:
    estimates: list[OperatorEstimate] = []

    def add(spec, count=1, *, start=0, output=False):
        context = OperatorContext(
            config, phase, batch_size, token_length, attention_length, count,
            start, output,
        )
        operator = get_operator(spec.type)
        estimates.append(
            operator.prefill_cost(spec, context)
            if phase == "prefill" else operator.decode_cost(spec, context)
        )

    if include_embedding:
        add(config.model.embedding)
    # Preserve literal operation order.  This is deliberately not a fixed-slot
    # estimator: inserting or moving a card changes the evaluated sequence.
    for index, layer in enumerate(layers):
        for spec in layer.main_operators:
            add(
                spec, 1, start=layer_start + index,
                output=include_output and index == len(layers) - 1 and spec.type in {"attnres", "mhc"},
            )
    if include_output:
        add(config.model.output.norm)
        add(config.model.output.head)
        add(config.model.output.sampling)
    return estimates


def _operator_result(config, estimate: OperatorEstimate, phase: str) -> dict[str, Any]:
    roofline = OperatorCostModel(config)
    local_costs = [roofline.estimate(item, phase) for item in estimate.work_items]
    local_time = sum(item["time_seconds"]["estimated"] for item in local_costs)
    communication = [
        collective_profile(config, request)
        for request in estimate.communication_requests
    ]
    comm_time = sum(item["time_seconds"]["estimated"] for item in communication)
    if comm_time:
        tp_time = sum(
            item["time_seconds"]["estimated"] for item in communication
            if item["collective"]["group"] == "tp"
        )
        ep_time = comm_time - tp_time
        weighted_rho = (
            (
                tp_time * (
                    config.execution.prefill_tp_overlap_rho
                    if phase == "prefill" else config.execution.decode_tp_overlap_rho
                )
                + ep_time * config.execution.ep_overlap_rho
            ) / comm_time
        )
        estimated_time = max(local_time, comm_time) + weighted_rho * min(local_time, comm_time)
    else:
        estimated_time = local_time
    logical_ops = sum(item["ops"]["logical"] for item in local_costs)
    executed_ops = sum(item["ops"]["executed"] for item in local_costs)
    hbm = sum(item["hbm_payload_bytes"] for item in local_costs)
    return {
        "type": estimate.type_id,
        "中文名称": estimate.chinese_name,
        "occurrences": estimate.occurrence_count,
        "capacity": {
            "global_parameters": estimate.global_parameters,
            "local_parameters": estimate.local_parameters,
            "parameter_breakdown": estimate.parameter_breakdown,
            "persistent_state_bytes": estimate.persistent_state_bytes,
            "state_breakdown": estimate.state_breakdown,
            "temporary_bytes": estimate.temporary_bytes,
            "memory_items": [
                {
                    "name": item.name, "bytes": item.bytes,
                    "category": item.category, "scope": item.scope,
                    "share_key": item.share_key, "overlap_group": item.overlap_group,
                }
                for item in estimate.memory_items
            ],
        },
        "work": {
            "logical_ops": logical_ops, "executed_ops": executed_ops,
            "hbm_payload_bytes": hbm,
        },
        "time_seconds": {
            "local": local_time, "communication": comm_time,
            "estimated": estimated_time,
        },
        "suboperators": local_costs,
        "communication": communication,
        "confidence": estimate.confidence,
        "performance_complete": estimate.performance_complete,
        "assumptions": estimate.assumptions,
    }


def summarize_stage(config, layers, phase: str, batch_size: int,
                    token_length: int, attention_length: int,
                    include_embedding: bool, include_output: bool,
                    details: bool = True, layer_start: int = 0) -> dict[str, Any]:
    estimates = build_estimates(
        config, layers, phase, batch_size, token_length, attention_length,
        include_embedding, include_output, layer_start,
    )
    results = [_operator_result(config, item, phase) for item in estimates]
    latency = sum(item["time_seconds"]["estimated"] for item in results)
    known = all(item["performance_complete"] for item in results)
    resource_candidates = {"compute": 0.0, "memory": 0.0, "launch": 0.0}
    for operator in results:
        for item in operator["suboperators"]:
            for resource in resource_candidates:
                resource_candidates[resource] += item["time_seconds"][resource]
    summary = {
        "latency_seconds": latency,
        "modeled_proxy_latency_seconds": latency,
        "performance_complete": known,
        "ops": {
            "logical": sum(item["work"]["logical_ops"] for item in results),
            "executed": sum(item["work"]["executed_ops"] for item in results),
        },
        "hbm_payload_bytes": sum(item["work"]["hbm_payload_bytes"] for item in results),
        "communication_seconds": sum(
            item["time_seconds"]["communication"] for item in results
        ),
        # Candidate times are additive resource demands before Roofline and
        # collective-overlap composition, not independent wall-clock slices.
        "resource_candidate_seconds": resource_candidates,
    }
    if details:
        summary["operators"] = results
    return summary


def _layer_weights(config, layers) -> list[float]:
    """用当前请求的Prefill+全部Decode近似成本平衡异构层。"""

    weights = []
    micro_batch = config.serving.batch_size // config.parallelism.pipeline_microbatches
    # 相同签名的层成本一致，只估算一次。
    cache: dict[tuple, float] = {}
    for layer_index, layer in enumerate(layers):
        key = (
            tuple(operator.signature() for operator in layer.main_operators),
            layer_index if any(op.type in {"attnres", "mhc"} for op in layer.main_operators) else None,
        )
        if key not in cache:
            prefill = summarize_stage(
                config, [layer], "prefill", micro_batch, config.serving.prompt_length,
                config.serving.prompt_length, False, False, False, layer_index,
            )["latency_seconds"]
            decode = summarize_stage(
                config, [layer], "decode", micro_batch, 1,
                config.serving.prompt_length, False, False, False, layer_index,
            )["latency_seconds"]
            cache[key] = prefill + max(0, config.serving.output_length - 1) * decode
        weights.append(cache[key])
    return weights


def balanced_layer_partition(config, layers) -> list[list[object]]:
    """连续贪心分段；粗粒度模型中优先保证简单和可解释。"""

    pp = config.parallelism.pipeline_parallel
    boundaries = config.parallelism.pipeline_stage_boundaries
    if boundaries is not None:
        points = (0, *boundaries, len(layers))
        return [list(layers[points[index]:points[index + 1]]) for index in range(pp)]
    if pp == 1:
        return [list(layers)]
    if not config.hardware.performance_supported:
        base, remainder = divmod(len(layers), pp)
        partitions, start = [], 0
        for stage in range(pp):
            count = base + (1 if stage < remainder else 0)
            partitions.append(list(layers[start:start + count]))
            start += count
        return partitions
    weights = _layer_weights(config, layers)
    remaining_weight, start = sum(weights), 0
    partitions: list[list[object]] = []
    for stage in range(pp - 1):
        stages_left = pp - stage
        target = remaining_weight / stages_left
        end, accumulated = start, 0.0
        max_end = len(layers) - (stages_left - 1)
        while end < max_end:
            candidate = accumulated + weights[end]
            if end > start and candidate > target:
                break
            accumulated, end = candidate, end + 1
        partitions.append(list(layers[start:end]))
        remaining_weight -= accumulated
        start = end
    partitions.append(list(layers[start:]))
    return partitions


def _active_ep_ranks(config, rows: int) -> int:
    """Use the same token-to-expert assignment count as the MoE cost model."""

    if config.parallelism.expert_parallel == 1:
        return 1
    assignments = 0
    for layer in config.model.expanded_layers():
        for spec in layer.main_operators:
            if spec.type == "moe":
                assignments = max(assignments, rows * int(spec.get("experts_per_token", 1)))
    return min(config.parallelism.expert_parallel, assignments)


def summarize_parallel_phase(config, phase: str, attention_length: int,
                             details: bool = True,
                             stages: list[list[object]] | None = None) -> dict[str, Any]:
    if stages is None:
        stages = balanced_layer_partition(config, config.model.expanded_layers())
    microbatches = config.parallelism.pipeline_microbatches
    micro_batch = config.serving.batch_size // microbatches
    token_length = config.serving.prompt_length if phase == "prefill" else 1
    active_ep = _active_ep_ranks(config, micro_batch * token_length)
    stage_results = []
    layer_start = 0
    for index, stage_layers in enumerate(stages):
        stage_results.append(summarize_stage(
            config, stage_layers, phase, micro_batch, token_length, attention_length,
            index == 0, index == len(stages) - 1, details, layer_start,
        ))
        layer_start += len(stage_layers)
    pp = len(stages)
    if pp > 1:
        bandwidth = float(config.hardware.interconnect.effective_pipeline_bandwidth)
        alpha = float(config.hardware.interconnect.effective_pipeline_latency)
        cumulative = 0
        sends = []
        for stage_layers in stages[:-1]:
            cumulative += len(stage_layers)
            width = config.model.state_width_after_layer(cumulative - 1)
            payload = micro_batch * token_length * width * config.model.activation_bytes
            sends.append(alpha + payload / bandwidth)
        sends.append(0.0)
    else:
        sends = [0.0]
    schedule = pipeline_schedule(
        [stage["latency_seconds"] for stage in stage_results], sends, microbatches
    )
    latency = schedule["makespan_seconds"]
    traffic = microbatches * sum(stage["hbm_payload_bytes"] for stage in stage_results)
    resource_candidates = {
        resource: microbatches * sum(
            stage["resource_candidate_seconds"][resource] for stage in stage_results
        )
        for resource in ("compute", "memory", "launch")
    }
    collective_seconds = microbatches * sum(
        stage["communication_seconds"] for stage in stage_results
    )
    pipeline_transfer_seconds = sum(sends)
    return {
        "latency_seconds": latency,
        "modeled_proxy_latency_seconds": latency,
        "performance_complete": all(stage["performance_complete"] for stage in stage_results),
        "ops": {
            "logical": microbatches * sum(stage["ops"]["logical"] for stage in stage_results),
            "executed": microbatches * sum(stage["ops"]["executed"] for stage in stage_results),
        },
        "hbm_payload_bytes": traffic,
        "hbm": {
            "payload_bytes": traffic,
            "aggregate_payload_rate_bytes_per_second": traffic / latency if latency else None,
        },
        "communication_seconds": collective_seconds + pipeline_transfer_seconds,
        "resource_time_seconds": {
            "compute_candidate": resource_candidates["compute"],
            "memory_candidate": resource_candidates["memory"],
            "launch_candidate": resource_candidates["launch"],
            "collective": collective_seconds,
            "pipeline_transfer": pipeline_transfer_seconds,
            "wall_clock": latency,
            "note": (
                "compute/memory/launch 是算子候选时间；算子内按 Roofline 重叠，"
                "collective 按 TP/EP 重叠，PP 按流水调度组合，不能直接相加为 TTFT。"
            ),
        },
        "active_ep_ranks": active_ep,
        "ep_utilization": active_ep / config.parallelism.expert_parallel,
        "pipeline_schedule": schedule,
        "stages": stage_results if details else [],
    }
