"""Live Streamlit server + Playwright UI smoke check and screenshot capture for CohortMint."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(proxy_var, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/dashboard.py",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    sess = requests.Session()
    sess.trust_env = False
    try:
        ready = False
        for _ in range(40):
            try:
                r = sess.get(f"{base_url}/_stcore/health", timeout=2.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            proc.terminate()
            out, _ = proc.communicate(timeout=5)
            raise RuntimeError(f"Streamlit failed to start:\n{out}")

        from playwright.sync_api import sync_playwright

        chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        launch_kwargs: dict = {"headless": True, "args": ["--no-proxy-server", "--disable-gpu"]}
        if chrome_exe.exists():
            launch_kwargs["executable_path"] = str(chrome_exe)

        errors: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1440, "height": 1050})
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.goto(base_url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_selector("[data-testid='stMetric']", timeout=20000)
            page.wait_for_timeout(3500)
            metrics_cnt = page.locator("[data-testid='stMetric']").count()
            charts_cnt = page.locator("[data-testid='stPlotlyChart']").count()
            screenshot_path = ROOT / "reports" / "ui_dashboard.png"
            page.screenshot(path=str(screenshot_path), full_page=True)
            browser.close()

        if errors:
            raise RuntimeError(f"Browser page errors: {errors}")
        print(f"Streamlit UI verified: metrics={metrics_cnt}, plotly_charts={charts_cnt}, screenshot={screenshot_path}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
