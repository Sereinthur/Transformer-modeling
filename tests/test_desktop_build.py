import unittest
from pathlib import Path

from scripts import build_desktop


ROOT = Path(__file__).resolve().parents[1]


class DesktopBuildTests(unittest.TestCase):
    def test_build_script_bundles_required_portable_resources(self):
        source = (ROOT / "scripts" / "build_desktop.py").read_text(encoding="utf-8")
        for relative in (
            "transformer_modeling/visual_app/static",
            "examples",
            "single_chip_gqa.json",
            "TransformerModeling.exe",
        ):
            self.assertIn(relative, source)
        self.assertEqual(build_desktop.DIST, ROOT / "dist")


if __name__ == "__main__":
    unittest.main()
