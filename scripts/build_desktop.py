"""Build a Windows desktop executable with the bundled visual UI resources."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def main() -> int:
    if sys.platform != "win32":
        raise SystemExit("当前打包脚本只支持 Windows。")
    separator = ";"
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name",
        "TransformerModeling",
        "--collect-all",
        "webview",
        "--add-data",
        f"{ROOT / 'transformer_modeling' / 'visual_app' / 'static'}{separator}transformer_modeling/visual_app/static",
        "--add-data",
        f"{ROOT / 'examples'}{separator}examples",
        "--distpath",
        str(DIST),
        "--workpath",
        str(ROOT / "build" / "pyinstaller"),
        "--specpath",
        str(ROOT / "build" / "pyinstaller"),
        str(ROOT / "scripts" / "desktop_entry.py"),
    ]
    subprocess.run(command, check=True, cwd=ROOT)
    app = DIST / "TransformerModeling"
    required = (
        app / "TransformerModeling.exe",
        app / "_internal" / "transformer_modeling" / "visual_app" / "static" / "index.html",
        app / "_internal" / "transformer_modeling" / "visual_app" / "static" / "styles.css",
        app / "_internal" / "transformer_modeling" / "visual_app" / "static" / "js" / "app.js",
        app / "_internal" / "examples" / "single_chip_gqa.json",
    )
    missing = [str(path.relative_to(app)) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(f"打包失败，缺少运行时资源: {', '.join(missing)}")
    print(f"桌面程序已生成：{app / 'TransformerModeling.exe'}")
    print("请分发整个 TransformerModeling 目录。目标机器需要同为 64 位 Windows 和 WebView2 Runtime。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
