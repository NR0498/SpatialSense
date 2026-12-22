"""Capture real headless-Chrome screenshots of the SpatialSense Dashboard and PPT viewer.

Starts the FastAPI dashboard server in-process on localhost, renders each dashboard
tab and the engineering review presentation viewer in headless Chrome/Edge, saves
PNG screenshots under assets/screenshots/, and shuts down cleanly.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from PIL import Image
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.server import app  # noqa: E402

OUT_DIR = ROOT / "assets" / "screenshots"
PPT_DIR = ROOT / "docs" / "presentations" / "engineering-review-2026-10-15"


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if Path(c).is_file():
            return c
    raise FileNotFoundError("Could not find Chrome or Edge for headless screenshot capture")


def capture_url(browser: str, url: str, out_path: Path, width: int = 1440, height: int = 960) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        "--force-device-scale-factor=1",
        "--virtual-time-budget=6000",
        f"--screenshot={out_path}",
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"Screenshot failed for {url}: rc={proc.returncode} stderr={proc.stderr[:400]}")
    with Image.open(out_path) as im:
        print(f"Captured {out_path.relative_to(ROOT)} ({im.size[0]}x{im.size[1]})")


def main() -> None:
    browser = find_browser()
    print(f"Using browser: {browser}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    port = 8765
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for server startup
    for _ in range(40):
        if server.started:
            break
        time.sleep(0.1)

    base = f"http://127.0.0.1:{port}"
    try:
        shots = [
            (f"{base}/?tab=overview", OUT_DIR / "dashboard-overview.png", 1480, 1020),
            (f"{base}/?tab=vision", OUT_DIR / "dashboard-vision-studio.png", 1480, 1080),
            (f"{base}/?tab=simulation", OUT_DIR / "dashboard-simulation.png", 1480, 1140),
            (f"{base}/?tab=benchmarks&sub=sub-model", OUT_DIR / "dashboard-model-v2.png", 1480, 1180),
            (f"{base}/?tab=benchmarks&sub=sub-datasets", OUT_DIR / "dashboard-benchmarks.png", 1480, 1280),
            (f"{base}/?tab=connect", OUT_DIR / "dashboard-robot-connect.png", 1480, 1340),
            (
                f"{base}/docs/presentations/engineering-review-2026-10-15/index.html",
                OUT_DIR / "ppt-viewer-overview.png",
                1440,
                920,
            ),
        ]
        for url, dest, w, h in shots:
            capture_url(browser, url, dest, w, h)
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    # Also save crisp direct PPT slide visuals alongside the live PPT viewer capture
    slide_copies = [
        (PPT_DIR / "previews" / "slide-01.png", OUT_DIR / "ppt-slide-01-overview.png"),
        (PPT_DIR / "previews" / "slide-03.png", OUT_DIR / "ppt-slide-03-architecture.png"),
        (PPT_DIR / "previews" / "slide-22.png", OUT_DIR / "ppt-slide-22-paired-results.png"),
        (PPT_DIR / "contact-sheet.jpg", OUT_DIR / "ppt-contact-sheet.jpg"),
    ]
    for src, dst in slide_copies:
        if src.is_file():
            shutil.copy2(src, dst)
            print(f"Saved PPT visual: {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
