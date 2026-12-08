import copy
import unittest

from transformer_modeling import Config, estimate
from transformer_modeling.models import get_preset

from helpers import example, parallel


def config_for(preset, *, max_tokens=None):
    data = example()
    data["model"] = get_preset(preset)["model"]
    data["execution"]["runtime"] = {"framework": "vllm"}
    if max_tokens is not None:
        data["execution"]["runtime"]["max_num_batched_tokens"] = max_tokens
    return parallel(data, tp=1, ep=1, pp=1)


class RuntimeProfileTests(unittest.TestCase):
    def test_msa_runtime_allocations_are_shared_and_bound_by_scheduler_tokens(self):
        small = estimate(Config.from_dict(config_for("minimax-m3", max_tokens=128)), False)
        large = estimate(Config.from_dict(config_for("minimax-m3", max_tokens=256)), False)
        small_stage = small["capacity"]["per_stage"][0]
        large_stage = large["capacity"]["per_stage"][0]
        self.assertGreater(small_stage["runtime_reservation_bytes"], 0)
        self.assertGreater(large_stage["runtime_reservation_bytes"], small_stage["runtime_reservation_bytes"])
        score = small_stage["runtime_reservation_by_item"]["vllm_msa_unified_scores_bytes"]
        self.assertEqual(score, 128 * 4 * 8192 * 4)

    def test_dsv4_flashmla_and_flashinfer_reservations_are_profile_scoped(self):
        flashmla = estimate(Config.from_dict(config_for("deepseek-v4-flash", max_tokens=64)), False)
        flashinfer_data = config_for("deepseek-v4-flash", max_tokens=64)
        for segment in (*flashinfer_data["model"]["layer_prefix"], *flashinfer_data["model"]["layer_pattern"]):
            for operation in segment["operations"]:
                if operation["operator"]["type"] in {"csa_attention", "hca_attention"}:
                    operation["operator"]["implementation"] = "vllm_dsv4_flashinfer"
        flashinfer = estimate(Config.from_dict(flashinfer_data), False)
        mla_bytes = flashmla["capacity"]["per_stage"][0]["runtime_reservation_bytes"]
        infer_stage = flashinfer["capacity"]["per_stage"][0]
        self.assertEqual(infer_stage["runtime_reservation_bytes"] - mla_bytes, 128 * 1024 * 1024)

    def test_dsa_uses_packed_indexer_storage_and_shared_runtime_buffers(self):
        data = config_for("glm-5.2", max_tokens=128)
        result = estimate(Config.from_dict(data), False)
        stage = result["capacity"]["per_stage"][0]
        self.assertIn("vllm_dsa_topk_indices_bytes", stage["runtime_reservation_by_item"])
        self.assertEqual(stage["runtime_reservation_by_item"]["vllm_dsa_topk_workspace_bytes"], 1024 * 1024)

        plain = copy.deepcopy(data)
        for segment in (*plain["model"]["layer_prefix"], *plain["model"]["layer_pattern"]):
            for operation in segment["operations"]:
                if operation["operator"]["type"] == "dsa_attention":
                    operation["operator"]["indexer_cache_format"] = "plain"
        self.assertGreater(
            estimate(Config.from_dict(plain), False)["capacity"]["per_stage"][0]["sequence_state_bytes"],
            stage["sequence_state_bytes"],
        )

    def test_missing_vllm_scheduler_bound_does_not_invent_reservation(self):
        result = estimate(Config.from_dict(config_for("minimax-m3")), True)
        stage = result["capacity"]["per_stage"][0]
        self.assertEqual(stage["runtime_reservation_bytes"], 0)
        assumptions = [
            assumption
            for operator in result["performance"]["prefill"]["stages"][0]["operators"]
            for assumption in operator["assumptions"]
        ]
        self.assertTrue(any("max_num_batched_tokens" in item for item in assumptions))

    def test_portable_runtime_ignores_profile_specific_storage_and_reservations(self):
        profiled = config_for("glm-5.2", max_tokens=128)
        portable = copy.deepcopy(profiled)
        portable["execution"]["runtime"] = {"framework": "portable"}
        profiled_stage = estimate(Config.from_dict(profiled), False)["capacity"]["per_stage"][0]
        portable_stage = estimate(Config.from_dict(portable), False)["capacity"]["per_stage"][0]
        self.assertGreater(profiled_stage["runtime_reservation_bytes"], 0)
        self.assertEqual(portable_stage["runtime_reservation_bytes"], 0)
        self.assertGreater(portable_stage["sequence_state_bytes"], profiled_stage["sequence_state_bytes"])

    def test_flashmla_gather_is_request_workspace_not_runtime_reservation(self):
        data = config_for("deepseek-v4-flash", max_tokens=64)
        data["serving"]["prompt_length"] = {"distribution": "fixed", "value": 8192}
        data["serving"]["max_sequence_length"] = 16384
        result = estimate(Config.from_dict(data), False)
        stage = result["capacity"]["per_stage"][0]
        self.assertGreater(stage["request_workspace_declared_bytes"], 0)
        self.assertIn("flashmla_dsv4_gathered_kv_bytes", stage["request_workspace_by_item"])


if __name__ == "__main__":
    unittest.main()
