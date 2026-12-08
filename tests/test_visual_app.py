import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from transformer_modeling.visual_app.desktop import WINDOW_TITLE, _show_startup_error, build_parser as desktop_parser
from transformer_modeling.visual_app.server import FlowchartHandler, start_local_server


ROOT = Path(__file__).resolve().parents[1]


class VisualAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FlowchartHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def get_json(self, route):
        with urlopen(f"{self.base_url}{route}", timeout=3) as response:
            return json.loads(response.read().decode("utf-8"))

    def post_json(self, route, payload):
        request = Request(
            f"{self.base_url}{route}", data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    def test_visual_entry_and_api_are_served(self):
        with urlopen(f"{self.base_url}/", timeout=3) as response:
            page = response.read().decode("utf-8")
        self.assertIn('id="sidebar-tabs"', page)
        self.assertNotIn('data-tab="model"', page)
        self.assertIn('id="btn-model-settings"', page)
        self.assertEqual(page.count('data-tab="hardware"'), 1)
        self.assertIn('js/app.js', page)
        schemas = self.get_json("/api/operator-schemas")
        self.assertEqual(schemas["schema_version"], 3)
        kv_dtype = schemas["operators"]["standard_attention"]["params"]["kv_cache_dtype"]
        self.assertEqual(kv_dtype["effect"], "performance")
        self.assertEqual(kv_dtype["inherit_from"], "model.dtype.kv_cache")
        self.assertTrue(kv_dtype["performance_impact"])
        self.assertEqual(schemas["operators"]["mhc"]["params"]["eps"]["effect"], "numerical")

    def test_hardware_profiles_are_editable_dense_peak_specs(self):
        sidebar = (ROOT / "transformer_modeling" / "visual_app" / "static" / "js" / "sidebar.js").read_text(encoding="utf-8")
        for accelerator in (
            "NVIDIA A100 SXM4 80GB",
            "NVIDIA L40S 48GB",
            "NVIDIA H100 SXM 80GB",
            "NVIDIA H200 SXM 141GB",
            "NVIDIA B200 HGX 180GB",
            "AMD Instinct MI300X OAM 192GB",
        ):
            self.assertIn(accelerator, sidebar)
        self.assertIn("profile_id = 'custom'", sidebar)
        self.assertIn("mxfp4_dense_ops_per_second", sidebar)
        self.assertIn("mxfp8_dense_ops_per_second", sidebar)

    def test_model_switch_preserves_runtime_sidebar_configuration(self):
        app = (ROOT / "transformer_modeling" / "visual_app" / "static" / "js" / "app.js").read_text(encoding="utf-8")
        self.assertIn("applyConfig(config, getSidebarConfig())", app)
        self.assertIn("configToFlowchart(mergedConfig)", app)
        self.assertIn("const merged = hasRuntime ? { ...config, ...runtimeConfig } : config", app)

    def test_parallelism_edits_sync_device_count(self):
        sidebar = (ROOT / "transformer_modeling" / "visual_app" / "static" / "js" / "sidebar.js").read_text(encoding="utf-8")
        self.assertIn("syncDeviceCountForParallelism(config, targetPath)", sidebar)
        self.assertIn("setPath(config, 'hardware.device_count', count)", sidebar)
        self.assertIn("parallelism.tensor_parallel", sidebar)
        self.assertIn("parallelism.expert_parallel", sidebar)
        self.assertIn("parallelism.pipeline_parallel", sidebar)

    def test_results_do_not_render_missing_metrics_as_zero(self):
        results = (ROOT / "transformer_modeling" / "visual_app" / "static" / "js" / "results.js").read_text(encoding="utf-8")
        self.assertIn("if (value == null || value === '') return null", results)

    def test_preset_flowchart_round_trip_keeps_model_dimensions(self):
        resolved = self.post_json("/api/resolve-preset", {"preset_id": "glm-5.2"})
        config = resolved["config"]
        flowchart = self.post_json("/api/config-to-flowchart", {"config": config})
        self.assertEqual(flowchart["model_info"]["hidden_size"], 6144)
        self.assertTrue(all("residual_connections" not in node for node in flowchart["nodes"] if node["type"] == "layer_group"))
        flowchart["model_info"]["hidden_size"] = 5120
        flowchart["model_info"]["intermediate_size"] = 16384
        rebuilt = self.post_json("/api/flowchart-to-config", {
            "flowchart": flowchart, "base_config": config,
        })["config"]
        self.assertEqual(rebuilt["model"]["dimensions"]["hidden_size"], 5120)
        self.assertEqual(rebuilt["model"]["dimensions"]["intermediate_size"], 16384)

    def test_flowchart_edits_preserve_operator_and_model_parameters(self):
        resolved = self.post_json("/api/resolve-preset", {"preset_id": "deepseek-v4-pro"})
        config = resolved["config"]
        flowchart = self.post_json("/api/config-to-flowchart", {"config": config})
        pattern = next(node for node in flowchart["nodes"] if node.get("group_kind") == "pattern")
        attention = next(child for child in pattern["children"] if child["type"] == "hca_attention")
        attention["params"].update({
            "attention_sink": False,
            "selected_entries": 512,
            "compress_ratio": 64,
        })
        pattern["repeat"] = 2
        flowchart["model_info"]["dtype"]["kv_cache"] = "fp8"
        flowchart["model_info"]["quantization"]["scale_bytes"] = 2
        flowchart["model_info"]["inference"]["prefill_logits_mode"] = "all_prompt_tokens"

        rebuilt = self.post_json("/api/flowchart-to-config", {
            "flowchart": flowchart, "base_config": config,
        })["config"]
        rebuilt_pattern = rebuilt["model"]["layer_pattern"][0]
        rebuilt_attention = next(
            item["operator"] for item in rebuilt_pattern["operations"]
            if item["operator"]["type"] == "hca_attention"
        )
        self.assertEqual(rebuilt_pattern["repeat"], 2)
        self.assertFalse(rebuilt_attention["attention_sink"])
        self.assertEqual(rebuilt_attention["selected_entries"], 512)
        self.assertEqual(rebuilt_attention["compress_ratio"], 64)
        self.assertEqual(rebuilt["model"]["dtype"]["kv_cache"], "fp8")
        self.assertEqual(rebuilt["model"]["quantization"]["scale_bytes"], 2)
        self.assertEqual(rebuilt["model"]["inference"]["prefill_logits_mode"], "all_prompt_tokens")
        self.post_json("/api/estimate", {"config": rebuilt})

    def test_preset_scenario_round_trip_drops_preset_reference(self):
        scenario = json.loads((ROOT / "examples" / "moe_qwen3_30b_a3b.json").read_text(encoding="utf-8"))
        flowchart = self.post_json("/api/config-to-flowchart", {"config": scenario})
        rebuilt = self.post_json("/api/flowchart-to-config", {
            "flowchart": flowchart, "config": scenario,
        })["config"]
        self.assertNotIn("preset_id", rebuilt)
        result = self.post_json("/api/estimate", {"config": rebuilt})
        self.assertEqual(result["model"]["id"], "qwen3-30b-a3b")

    def test_flowchart_layer_count_reaches_estimator(self):
        resolved = self.post_json("/api/resolve-preset", {"preset_id": "minimax-m3"})
        config = resolved["config"]
        flowchart = self.post_json("/api/config-to-flowchart", {"config": config})
        self.assertGreater(flowchart["model_info"]["structure"]["full_cycle_count"], 0)

        flowchart["model_info"]["layer_count"] = 300
        rebuilt = self.post_json("/api/flowchart-to-config", {
            "flowchart": flowchart, "base_config": config,
        })["config"]
        self.assertEqual(rebuilt["model"]["dimensions"]["layer_count"], 300)

        baseline = self.post_json("/api/estimate", {"config": config})
        changed = self.post_json("/api/estimate", {"config": rebuilt})
        self.assertGreater(changed["model"]["parameters"], baseline["model"]["parameters"] * 5)
        self.assertGreater(
            changed["performance"]["prefill"]["latency_seconds"],
            baseline["performance"]["prefill"]["latency_seconds"] * 5,
        )

    def test_old_api_and_schema_are_not_available(self):
        for route in ("/api/local-devices", "/api/model-definitions/resolve"):
            with self.subTest(route=route), self.assertRaises(HTTPError) as caught:
                urlopen(f"{self.base_url}{route}", timeout=3)
            self.assertEqual(caught.exception.code, 404)
            caught.exception.close()
        expired = json.loads((ROOT / "examples" / "single_chip_gqa.json").read_text(encoding="utf-8"))
        expired["schema_version"] = 2
        with self.assertRaises(HTTPError) as caught:
            self.post_json("/api/estimate", expired)
        caught.exception.close()

    def test_desktop_shell_uses_an_ephemeral_local_server(self):
        self.assertEqual(desktop_parser().parse_args([]).debug, False)
        self.assertEqual(WINDOW_TITLE, "Transformer Modeling")
        server, url = start_local_server()
        try:
            self.assertTrue(url.startswith("http://127.0.0.1:"))
            with urlopen(url, timeout=3) as response:
                self.assertEqual(response.status, 200)
        finally:
            server.shutdown()
            server.server_close()

    def test_desktop_startup_error_reporting_is_safe_outside_windows(self):
        if sys.platform != "win32":
            self.assertIsNone(_show_startup_error("test"))


if __name__ == "__main__":
    unittest.main()
