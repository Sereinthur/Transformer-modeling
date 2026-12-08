"""压缩注意力算子：CSA（压缩稀疏）与HCA（重度压缩）共享同一账单骨架。"""

from __future__ import annotations

from math import ceil

from ..core.work_item import WorkItem
from ..parallel.tensor import require_divisible, tp_all_reduce_hidden
from .base import (
    MemoryItem, OperatorEstimate, TransformerOperator, blocked_bytes, bool_param, effective_element_bytes,
    gemm, int_param, local_kv_heads, optional_int, paged_kv_tokens,
    resolve_kv_cache_dtype, resolve_weight_dtype, windowed_tokens,
)
from .cache_layout import formatted_cache_bytes, mixed_cache_bytes
from .runtime_profiles import (
    enabled as runtime_enabled, missing_runtime_bound, vllm_dsv4,
    vllm_dsv4_flashmla_workspace,
)

SELECTORS = {"indexer", "uniform"}
class CompressedAttentionOperator(TransformerOperator):
    """Compressor把每m个token压成一个entry，再按Indexer或等距采样选k个entry。"""

    type_id, chinese_name, slot = "compressed_attention", "压缩注意力", "attention"
    implementations = {"default", "compressed_kv", "vllm_dsv4_flashmla", "vllm_dsv4_flashinfer"}
    defaults: dict[str, object] = {
        "kv_heads": 1, "compress_ratio": 4, "compress_overlap": 2,
        "selected_entries": 1024, "sliding_window": 128, "selector": "indexer",
        "indexer_heads": 128, "indexer_head_dim": 128, "qk_rope_head_dim": 64,
    }

    def _int(self, spec, name: str) -> int:
        return optional_int(spec, name, int(self.defaults.get(name, 0)))

    def _selector(self, spec) -> str:
        return str(spec.get("selector", self.defaults["selector"])).lower()

    def validate(self, spec, config):
        super().validate(spec, config)
        qh = int_param(spec, "query_heads")
        kvh = self._int(spec, "kv_heads")
        dim = int_param(spec, "head_dim")
        if kvh <= 0 or qh % kvh:
            raise ValueError(f"{self.type_id} query_heads must be divisible by kv_heads")
        require_divisible(f"{self.type_id} query_heads", qh, config.parallelism.tensor_parallel)
        if self._int(spec, "qk_rope_head_dim") > dim:
            raise ValueError(f"{self.type_id} qk_rope_head_dim cannot exceed head_dim")
        for field in ("compress_ratio", "compress_overlap", "selected_entries"):
            if self._int(spec, field) <= 0:
                raise ValueError(f"{self.type_id}.{field} must be greater than zero")
        self._int(spec, "sliding_window")
        for field in ("q_lora_rank", "o_lora_rank"):
            optional_int(spec, field)
        groups = int(spec.get("o_groups", 1))
        if groups <= 0 or qh % groups:
            raise ValueError(f"{self.type_id}.o_groups must divide query_heads")
        if groups > 1 and groups % config.parallelism.tensor_parallel:
            raise ValueError(
                f"{self.type_id}.o_groups must be divisible by tensor_parallel"
            )
        selector = self._selector(spec)
        if selector not in SELECTORS:
            choices = ", ".join(sorted(SELECTORS))
            raise ValueError(f"{self.type_id}.selector must be one of: {choices}")
        if selector == "indexer":
            for field in ("indexer_heads", "indexer_head_dim"):
                if self._int(spec, field) <= 0:
                    raise ValueError(f"{self.type_id}.{field} must be greater than zero")
        bool_param(spec, "shared_kv_projection", True)
        bool_param(spec, "attention_sink", False)
        if (optional_int(spec, "cache_nope_dim") or optional_int(spec, "cache_rope_dim")) and (
            optional_int(spec, "cache_nope_dim") + optional_int(spec, "cache_rope_dim") != dim
        ):
            raise ValueError(f"{self.type_id} cache_nope_dim + cache_rope_dim must equal head_dim")
        for field in ("cache_nope_dtype", "cache_rope_dtype"):
            value = spec.get(field)
            if value not in {None, ""}:
                effective_element_bytes(config, str(value).lower())
        for field in ("indexer_cache_format", "cache_nope_format"):
            layout = str(spec.get(field, "")).lower()
            if layout and layout not in {"plain", "fp8_scale_per_128", "mxfp4_scale_per_32"}:
                raise ValueError(f"{self.type_id}.{field} is invalid")
        resolve_weight_dtype(config, spec)
        resolve_kv_cache_dtype(config, spec)

    def estimate(self, spec, ctx):
        model, count, h = ctx.model, ctx.occurrence_count, ctx.model.hidden_size
        qh, kvh = int_param(spec, "query_heads"), self._int(spec, "kv_heads")
        dim = int_param(spec, "head_dim")
        ratio, overlap = self._int(spec, "compress_ratio"), self._int(spec, "compress_overlap")
        selected, window = self._int(spec, "selected_entries"), self._int(spec, "sliding_window")
        rope_dim = self._int(spec, "qk_rope_head_dim")
        qr, orank = optional_int(spec, "q_lora_rank"), optional_int(spec, "o_lora_rank")
        groups = int(spec.get("o_groups", 1))
        shared_kv = bool_param(spec, "shared_kv_projection", True)
        attention_sink = bool_param(spec, "attention_sink", False)
        selector = self._selector(spec)
        idx_heads, idx_dim = self._int(spec, "indexer_heads"), self._int(spec, "indexer_head_dim")
        wdtype = resolve_weight_dtype(ctx.config, spec)
        kv_dtype = resolve_kv_cache_dtype(ctx.config, spec)
        local_qh, local_kvh = qh // ctx.tp, local_kv_heads(kvh, ctx.tp)
        q, kv, rows = local_qh * dim, local_kvh * dim, ctx.rows
        # ``compress_overlap`` describes source/state overlap for C4A.  It
        # does not widen the final compressed KV entry stored by attention.
        entry, global_entry = kv, kvh * dim
        cache_components = 1 if shared_kv else 2
        ba = effective_element_bytes(ctx.config, model.activation_dtype)
        bkv = effective_element_bytes(ctx.config, kv_dtype)
        local_idx = idx_heads // ctx.tp if idx_heads and idx_heads % ctx.tp == 0 else idx_heads

        items = []
        if qr:
            items.append(gemm("layers.csa_q_a", rows, h, qr, ctx, weight_dtype=wdtype))
            items.append(gemm("layers.csa_q_b", rows, qr, q, ctx, weight_dtype=wdtype))
        else:
            items.append(gemm("layers.csa_q_projection", rows, h, q, ctx, weight_dtype=wdtype))
        # Compressor：wkv与wgate合并成一次投影，再由门控池化写出压缩entry。
        # wkv与wgate各自产生coff×head_dim；写入cache的是共享K=V压缩向量。
        items.append(gemm(
            "layers.csa_compress_kv_gate", rows, h, 2 * entry,
            ctx, weight_dtype=wdtype,
        ))
        pool_ops = 5 * rows * entry * count
        items.append(WorkItem(
            "layers.csa_compress_pool", "vector", pool_ops,
            (2 * rows * entry * ba + ceil(rows / ratio) * entry * bkv) * count,
            count, pool_ops,
        ))
        entries_total = ceil(max(1, ctx.attention_length) / ratio)
        # Prefill每个query平均只能看到一半的历史entry，Decode能看到全部。
        entries_avg = ceil(entries_total / 2) if ctx.phase == "prefill" else entries_total
        if selector == "indexer":
            items.append(gemm(
                "layers.csa_indexer_q", rows, qr or h,
                local_idx * idx_dim, ctx, weight_dtype=wdtype
            ))
            items.append(gemm(
                "layers.csa_indexer_weights", rows, h, local_idx,
                ctx, weight_dtype=wdtype
            ))
            items.append(gemm(
                "layers.csa_indexer_compress_kv_gate", rows, h, 4 * idx_dim,
                ctx, weight_dtype=wdtype
            ))
            score_ops = 2 * rows * entries_avg * local_idx * idx_dim * count
            items.append(WorkItem(
                "layers.csa_indexer_score", "attention", score_ops,
                (rows * local_idx * idx_dim * ba
                 + ctx.batch_size * entries_total * idx_dim * bkv
                 + rows * entries_avg * ba) * count,
                count, score_ops,
            ))
            topk_ops = 4 * rows * entries_avg * count
            items.append(WorkItem(
                "layers.csa_topk_select", "vector", topk_ops,
                2 * rows * entries_avg * ba * count, count, topk_ops,
            ))
        # 滑窗在压缩注意力里是叠加的局部分支，0表示不开这条分支（而非退化为全局）。
        visible_window = windowed_tokens(ctx.attention_length, window) if window else 0
        # C4A is sparse via the Lightning Indexer. C128A/HCA has no selector:
        # it attends every causally visible compressed entry plus its SWA path.
        compressed_attended = (
            min(selected, entries_avg) if selector == "indexer" else entries_avg
        )
        attended = compressed_attended + visible_window
        attn_ops = 4 * rows * q * attended * count
        core_entries = entries_total if selector == "uniform" else (
            entries_total if ctx.phase == "prefill" else min(selected, entries_total)
        )
        entries_read = ctx.batch_size * core_entries
        items.append(WorkItem(
            "layers.csa_attention", "attention", attn_ops,
            (2 * rows * q * ba + entries_read * cache_components * entry * bkv
             + cache_components * ctx.batch_size * visible_window * kv * bkv) * count,
            count, attn_ops,
        ))
        if rope_dim and not ctx.config.execution.rope_kv_write_fused:
            rope_ops = 3 * rows * (local_qh + local_kvh) * rope_dim * count
            items.append(WorkItem(
                "layers.csa_rope", "vector", rope_ops,
                2 * rows * (local_qh + local_kvh) * rope_dim * ba * count, count, rope_ops,
            ))
        if orank:
            local_groups = groups // ctx.tp if groups % ctx.tp == 0 else 1
            items.append(gemm("layers.csa_o_a", rows, q, orank, ctx, weight_dtype=wdtype))
            items.append(gemm(
                "layers.csa_o_b", rows, local_groups * orank, h,
                ctx, weight_dtype=wdtype,
            ))
        else:
            items.append(gemm("layers.csa_o_projection", rows, q, h, ctx, weight_dtype=wdtype))

        # 低秩输入/输出侧与Compressor、Indexer-key在TP rank间复制，Q/O按头切分。
        q_global = h * qr + qr * qh * dim if qr else h * qh * dim
        q_local = h * qr + qr * q if qr else h * q
        local_groups = groups // ctx.tp if groups % ctx.tp == 0 else 1
        o_global = (
            qh * dim * orank + groups * orank * h
            if orank else qh * dim * h
        )
        o_local = q * orank + local_groups * orank * h if orank else q * h
        compress_global = h * 2 * global_entry + ratio * global_entry
        compress_local = h * 2 * entry + ratio * entry
        index_global = index_local = 0
        if selector == "indexer":
            index_global = (
                (qr or h) * idx_heads * idx_dim + h * idx_heads
                + h * 4 * idx_dim + 2 * idx_dim * ratio
            )
            index_local = (
                (qr or h) * local_idx * idx_dim + h * local_idx
                + h * 4 * idx_dim + 2 * idx_dim * ratio
            )
        misc_global = (qr if qr else 0) + kvh * dim + (qh if attention_sink else 0)
        misc_local = (qr if qr else 0) + kv + (local_qh if attention_sink else 0)
        global_params = count * (
            q_global + o_global + compress_global + index_global + misc_global
        )
        local_params = count * (
            q_local + o_local + compress_local + index_local + misc_local
        )

        stored = paged_kv_tokens(
            ctx.config,
            ctx.config.serving.prompt_length + ctx.config.serving.output_length - 1,
        )
        stored_entries = ceil(stored / ratio)
        cache_bytes = lambda elements: mixed_cache_bytes(
            ctx.config, elements, dim, optional_int(spec, "cache_nope_dim"),
            optional_int(spec, "cache_rope_dim"),
            str(spec.get("cache_nope_dtype", kv_dtype)).lower(),
            str(spec.get("cache_rope_dtype", kv_dtype)).lower(),
            str(spec.get("cache_nope_format", "")).lower(),
        )

        state_breakdown = {
            "compressed_kv_cache_bytes": cache_bytes(
                ctx.batch_size * count * stored_entries * cache_components * entry
            ),
            "sliding_window_kv_cache_bytes": cache_bytes(
                ctx.batch_size * count * (windowed_tokens(stored, window) if window else 0)
                * cache_components * kv
            ),
        }
        if selector == "indexer":
            state_breakdown["indexer_key_cache_bytes"] = formatted_cache_bytes(
                ctx.config, ctx.batch_size * count * stored_entries * idx_dim,
                kv_dtype, str(spec.get("indexer_cache_format", "")).lower(),
            )
        state = sum(state_breakdown.values())
        # The compressor retains source-window state independently from the
        # final compressed KV cache. C4A's overlap requires two state vectors;
        # C128A uses one. This is request sequence state, not model state.
        # ``compress_overlap`` controls how many source windows the C4
        # compressor must retain.  It is intentionally separate from entry.
        coff = overlap if ratio == 4 else 1
        compressor_window = coff * ratio
        compressor_state = blocked_bytes(
            ctx.config,
            ctx.batch_size * count * compressor_window * 2 * coff * dim,
            "fp32",
        )
        memory_items = [MemoryItem(
            name="compressor_state_cache_bytes",
            bytes=compressor_state,
            category="sequence_state",
        )]
        if spec.implementation in {"vllm_dsv4_flashmla", "vllm_dsv4_flashinfer"}:
            memory_items.extend(vllm_dsv4(
                ctx, selected, selector == "indexer",
                spec.implementation == "vllm_dsv4_flashinfer",
            ))
        if spec.implementation == "vllm_dsv4_flashmla":
            memory_items.extend(vllm_dsv4_flashmla_workspace(
                ctx, entries_total + visible_window, dim,
            ))
        assumptions = [
            "Compressor与Indexer Key按每token摊销，不单独建模跨token的重复压缩。",
            (
                "CSA的Top-K命中数按当前可见entry的平均值取min(k, entries)。"
                if selector == "indexer" else
                "HCA无Lightning Indexer；核心注意力读取全部因果可见compressed entries。"
            ),
            "位置等距采样与Top-K选择的成本按同一量级计。",
            "Indexer的Hadamard变换与低精度量化按等效GEMM近似。",
            "本地滑窗与压缩KV分支合并后执行稀疏Attention。",
            "K与V共享单个MQA cache向量；输出采用分组低秩投影。",
            f"Compressor source/state overlap按coff={coff}的FP32 sequence state计，独立于compressed KV entry。",
        ]
        if spec.implementation in {"vllm_dsv4_flashmla", "vllm_dsv4_flashinfer"}:
            assumptions.extend(missing_runtime_bound(spec.implementation, ctx))
            assumptions.append("vLLM DeepSeek-V4 shared top-k/eager scratch按per-device allocation计；不会按层数重复累计。")
        return OperatorEstimate(
            self.type_id, self.chinese_name, count, global_params, local_params,
            {f"{self.type_id}_parameters": local_params}, state, state_breakdown,
            ceil(max(rows * (q + 2 * entry) * ba, rows * h * ba)), items,
            tp_all_reduce_hidden(ctx, self.type_id), assumptions, "low",
            local_parameters_by_dtype={wdtype: local_params},
            memory_items=memory_items,
        )
class CSAOperator(CompressedAttentionOperator):
    """细粒度压缩（m小、entry重叠）配Lightning Indexer做Top-K稀疏选择。"""

    type_id, chinese_name = "csa_attention", "CSA压缩稀疏注意力"
    defaults = dict(
        CompressedAttentionOperator.defaults,
        compress_ratio=4, compress_overlap=2, selector="indexer",
    )


class HCAOperator(CompressedAttentionOperator):
    """重度压缩（m大、无重叠）用位置等距采样替代Indexer。"""

    type_id, chinese_name = "hca_attention", "HCA重度压缩注意力"
    defaults = dict(
        CompressedAttentionOperator.defaults,
        compress_ratio=128, compress_overlap=1, selector="uniform", sliding_window=128,
    )
