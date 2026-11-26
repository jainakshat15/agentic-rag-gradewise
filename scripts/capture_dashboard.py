"""
╭──────────────────────────────────────────────────────────────────────╮
│  📸 scripts/capture_dashboard.py: the week 6 dashboard screenshots   │
│                                                                      │
│  Drives a hidden (headless) Chrome through every dashboard page in   │
│  🧪 demo mode and saves full-page PNGs to assets/week6/, the images  │
│  the week 6 notebooks show.                                          │
│                                                                      │
│  First start both servers (demo mode: free, no API key):             │
│    uv run python -m gradewise.api --demo                             │
│    uv run python -m streamlit run gradewise/ui/app.py                │
│  Then:                                                               │
│    uv run --with websocket-client python scripts/capture_dashboard.py│
╰──────────────────────────────────────────────────────────────────────╯
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket  # pip/uv: websocket-client

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "week6"
APP = os.environ.get("DASHBOARD_URL", "http://localhost:8501")
PORT = 9444
WIDTH = 1440


def find_chrome() -> str:
    for path in (
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        if path and Path(path).exists():
            return path
    raise SystemExit("Chrome not found: set it on PATH.")


class Tab:
    def __init__(self, ws_url: str) -> None:
        self.ws = websocket.create_connection(ws_url, timeout=60)
        self.n = 0

    def call(self, method: str, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def js(self, expr: str):
        res = self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        return res.get("result", {}).get("value")

    def wait_text(self, text: str, timeout: float = 60) -> None:
        end = time.time() + timeout
        while time.time() < end:
            if self.js(f"document.body && document.body.innerText.includes({json.dumps(text)})"):
                return
            time.sleep(0.5)
        raise TimeoutError(f"never saw {text!r}")

    def idle(self, settle: float = 1.5) -> None:
        """Wait until Streamlit stops running the script (its status widget disappears)."""
        end = time.time() + 90
        time.sleep(0.8)
        while time.time() < end:
            if not self.js("!!document.querySelector('[data-testid=\"stStatusWidget\"]')"):
                break
            time.sleep(0.4)
        time.sleep(settle)

    def click_text(self, text: str, selector: str = "button, a, label, [role=tab]") -> None:
        ok = self.js(
            f"(() => {{ const el = [...document.querySelectorAll({json.dumps(selector)})]"
            f".find(e => e.innerText.trim().endsWith({json.dumps(text)}));"
            " if (!el) return false; el.click(); return true; })()"
        )
        if not ok:
            raise RuntimeError(f"nothing to click with text {text!r}")

    def nav(self, title: str) -> None:
        self.click_text(title, "[data-testid=stSidebarNavLink]")
        self.idle()

    def shot(self, name: str) -> None:
        self.js("document.activeElement && document.activeElement.blur()")
        h = self.js(
            "(() => { const m = document.querySelector('[data-testid=stMain]') || document.body;"
            " return Math.ceil(m.scrollHeight); })()"
        )
        h = max(800, min(int(h or 1000), 6000))
        self.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=h, deviceScaleFactor=1, mobile=False)
        time.sleep(1.2)
        data = self.call("Page.captureScreenshot", format="png", captureBeyondViewport=False)["data"]
        (OUT / name).write_bytes(base64.b64decode(data))
        self.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=900, deviceScaleFactor=1, mobile=False)
        print(f"  saved {name}  ({WIDTH}x{h})")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    profile = tempfile.mkdtemp(prefix="gw-shots-")
    chrome = subprocess.Popen(
        [find_chrome(), "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={profile}",
         "--hide-scrollbars", "--no-first-run", "--no-default-browser-check", f"--window-size={WIDTH},900",
         "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        for _ in range(40):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                page = next(t for t in tabs if t.get("type") == "page")
                break
            except Exception:
                time.sleep(0.25)
        tab = Tab(page["webSocketDebuggerUrl"])
        tab.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=900, deviceScaleFactor=1, mobile=False)
        tab.call("Page.navigate", url=APP)
        tab.wait_text("Grade a batch")
        tab.idle(3)

        tab.nav("Knowledge base")
        tab.wait_text("Add documents")
        tab.wait_text("Collections", 60)
        tab.shot("02_knowledge_base.png")

        tab.nav("Exams")
        tab.wait_text("Extract the exam")
        tab.idle()
        tab.click_text("Extract the exam")
        tab.wait_text("Total marks", 120)
        tab.idle()
        tab.shot("03_exams.png")

        tab.nav("Grade a batch")
        tab.wait_text("Start grading")
        tab.idle()
        tab.click_text("Start grading")
        tab.wait_text("Open the review queue", 180)
        tab.idle(2)
        tab.shot("04_grade_batch.png")

        tab.nav("Review queue")
        tab.wait_text("Approve and continue")
        tab.idle(2)
        tab.shot("05_review_queue.png")

        tab.nav("Reports")
        tab.wait_text("Report card")
        tab.idle(4)
        tab.shot("06_reports.png")

        tab.nav("Chat with results")
        tab.wait_text("Which question did the class struggle with most?")
        tab.idle()
        tab.click_text("Which question did the class struggle with most?")
        tab.wait_text("Thinking", 20)
        for _ in range(120):  # 💡 wait for the answer, not the spinner
            if not tab.js("document.body.innerText.includes('Thinking')"):
                break
            time.sleep(0.5)
        tab.idle(2)
        tab.shot("07_chat.png")

        tab.nav("Home")
        tab.wait_text("From a pile of scripts")
        tab.wait_text("Your first run", 60)
        tab.wait_text("Recent batches", 60)
        tab.idle(2)
        tab.shot("01_home.png")
    finally:
        chrome.terminate()
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    main()
