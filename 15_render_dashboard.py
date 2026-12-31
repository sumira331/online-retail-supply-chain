#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""15｜用本机 Chrome/Edge 无头模式把 dashboard/index.html 渲染为 PNG，并更新manifest。

不安装/不下载任何东西；仅调用本机浏览器。窗口1560×2100覆盖完整看板。

运行：
  python 15_render_dashboard.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "dashboard" / "index.html"
MANIFEST_PATH = ROOT / "dashboard" / "dashboard_manifest.json"
SHOT_PATH = ROOT / "screenshots" / "dashboard.png"
PROFILE_PATH = ROOT / ".tmp_dashboard_chrome"

CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest().upper()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    browser = next((p for p in CANDIDATES if p.exists()), None)
    if browser is None:
        raise FileNotFoundError("未找到Chrome/Edge浏览器，无法渲染截图。")
    if not HTML_PATH.exists() or not MANIFEST_PATH.exists():
        raise FileNotFoundError("请先运行 python 14_build_dashboard.py")
    SHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # 用明确临时profile避免污染用户浏览器个人配置。
    with tempfile.TemporaryDirectory(prefix="dsh_dashboard_render_") as tmp:
        args = [
            str(browser), "--headless=new", "--disable-gpu", "--hide-scrollbars",
            "--no-first-run", "--no-default-browser-check", "--disable-extensions",
            "--disable-background-networking", f"--user-data-dir={tmp}",
            "--window-size=1560,2100", "--force-device-scale-factor=1",
            f"--screenshot={str(SHOT_PATH)}", HTML_PATH.as_uri(),
        ]
        proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        if proc.returncode != 0 or not SHOT_PATH.exists():
            raise RuntimeError(f"浏览器渲染失败 rc={proc.returncode}: {proc.stderr.decode('utf-8','replace')[-1000:]}")
    with SHOT_PATH.open("rb") as f:
        sig = f.read(24)
    if sig[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("截图不是有效PNG")
    width, height = struct.unpack(">II", sig[16:24])
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["generated_at_utc"] = utc_now()
    manifest.setdefault("outputs", {})["screenshot"] = {
        "path": SHOT_PATH.relative_to(ROOT).as_posix(),
        "sha256": sha256_file(SHOT_PATH),
        "bytes": SHOT_PATH.stat().st_size,
        "width": int(width),
        "height": int(height),
        "rendered_from_html_sha256": sha256_file(HTML_PATH),
        "browser": browser.name,
        "viewport": "1560x2100",
    }
    manifest["render_command"] = "python 15_render_dashboard.py"
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    # 清理旧脚本版本在同工作区留下的临时Chrome profile（不在D项目内）。
    if PROFILE_PATH.exists():
        shutil.rmtree(PROFILE_PATH, ignore_errors=True)
    print(f"截图完成：{SHOT_PATH} {width}x{height}，{SHOT_PATH.stat().st_size:,} bytes")
    print(f"manifest已更新：{MANIFEST_PATH}")


if __name__ == "__main__":
    main()
