"""Drive the interview page in a real (headless) Chrome with a fake microphone.

Starts the server in-process with a tone voice and a scripted "ears" (no models needed), opens
``/interview`` in Chrome over the DevTools protocol, fills the form, starts the interview and checks that

* the page loads without script errors,
* the orb canvas actually draws and reacts to the agent's voice (level > 0),
* progress, captions and the end screen work, and no score is shown to the candidate.

    python tools/browser_check.py [--shots /tmp/shots]
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pvap.backends.tts import ToneTTS  # noqa: E402
from pvap.config import Config  # noqa: E402
from pvap.interview.engine import Phase  # noqa: E402
from pvap.interview.store import Store  # noqa: E402
from pvap.web.interview_routes import InterviewHub  # noqa: E402
from pvap.web.server import CallServer  # noqa: E402
from pvap.web.ws import accept_key  # noqa: E402

RATE = 16_000
ANSWER = ("ابتدا مسئله را دقیق تعریف می‌کنم و با یک مدل ساده شروع می‌کنم و نتیجه را با معیار مناسب اندازه می‌گیرم "
          "و اگر مدل بیش‌برازش کند از رگولاریزیشن و اعتبارسنجی متقابل استفاده می‌کنم")


class Ears:
    name = "scripted"
    hub = None

    def transcribe(self, pcm, sr):
        runs = list(self.hub.active.values()) if self.hub else []
        phase = runs[0].engine.phase if runs else Phase.GREETING
        return {Phase.GREETING: "بله، آماده‌ام", Phase.CANDIDATE_Q: "نه، ممنون"}.get(phase, ANSWER)


def fake_mic_wav(path: str) -> None:
    """3 s of voice-like sound, 4 s of silence, looped by Chrome."""
    t = np.arange(RATE * 3) / RATE
    sig = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((140, 280, 420, 840), 1))
    voice = (0.25 * 32767 * sig / 2.1 * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.int16)
    pcm = np.concatenate([np.zeros(RATE, np.int16), voice, np.zeros(RATE * 4, np.int16)])
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


class CDP:
    """A very small DevTools-protocol client (text frames only)."""

    def __init__(self, r, w) -> None:
        self.r, self.w, self.n, self.pending, self.events = r, w, 0, {}, []
        self.task = asyncio.create_task(self._read())

    @classmethod
    async def connect(cls, url: str):
        host, rest = url.split("://", 1)[1].split("/", 1)
        h, p = host.split(":")
        r, w = await asyncio.open_connection(h, int(p))
        key = base64.b64encode(os.urandom(16)).decode()
        w.write((f"GET /{rest} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                 f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        await w.drain()
        head = await r.readuntil(b"\r\n\r\n")
        assert b"101" in head.split(b"\r\n")[0]
        return cls(r, w)

    async def _read(self) -> None:
        try:
            while True:
                b0, b1 = await self.r.readexactly(2)
                n = b1 & 0x7F
                if n == 126:
                    (n,) = struct.unpack("!H", await self.r.readexactly(2))
                elif n == 127:
                    (n,) = struct.unpack("!Q", await self.r.readexactly(8))
                data = await self.r.readexactly(n)
                if b0 & 0x0F != 1:
                    continue
                m = json.loads(data)
                if "id" in m and m["id"] in self.pending:
                    self.pending.pop(m["id"]).set_result(m)
                else:
                    self.events.append(m)
        except (asyncio.IncompleteReadError, ConnectionError):
            return

    async def call(self, method: str, **params):
        self.n += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending[self.n] = fut
        payload = json.dumps({"id": self.n, "method": method, "params": params}).encode()
        mask = os.urandom(4)
        ln = len(payload)
        hdr = bytes([0x81]) + (bytes([0x80 | ln]) if ln < 126 else bytes([0x80 | 126]) + struct.pack("!H", ln)
                               if ln < 65536 else bytes([0x80 | 127]) + struct.pack("!Q", ln))
        self.w.write(hdr + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
        await self.w.drain()
        res = await asyncio.wait_for(fut, 30)
        if "error" in res:
            raise RuntimeError(f"{method}: {res['error']}")
        return res["result"]

    async def js(self, expr: str):
        res = await self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in res:
            raise RuntimeError(f"js error: {res['exceptionDetails'].get('text')} {res['exceptionDetails'].get('exception', {}).get('description', '')}")
        return res["result"].get("value")


async def main_async(args) -> int:
    cfg = Config(interviews_dir=tempfile.mkdtemp(prefix="pvap-br-"), company="کاربن", interview_endpoint_ms=900)
    ears = Ears()
    hub = InterviewHub(cfg, ears, ToneTTS(sample_rate=RATE, ms_per_char=18), object(), Store(cfg.interviews_dir, ""))
    ears.hub = hub
    server = CallServer(cfg, ears, ToneTTS(sample_rate=RATE), None, {}, interviews=hub)
    srv = await asyncio.start_server(server.handle, "127.0.0.1", 0)
    port = srv.sockets[0].getsockname()[1]
    tmp = tempfile.mkdtemp(prefix="pvap-chrome-")
    wav = os.path.join(tmp, "mic.wav")
    fake_mic_wav(wav)
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    proc = subprocess.Popen([
        chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=9333",
        f"--user-data-dir={tmp}/profile", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
        f"--use-file-for-fake-audio-capture={wav}", "--autoplay-policy=no-user-gesture-required",
        "--window-size=900,1000", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    failures: list[str] = []
    shots = Path(args.shots)
    shots.mkdir(parents=True, exist_ok=True)

    def check(cond: bool, msg: str) -> None:
        print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
        if not cond:
            failures.append(msg)

    try:
        for _ in range(100):
            try:
                tabs = json.load(urlopen("http://127.0.0.1:9333/json"))
                page = next(t for t in tabs if t["type"] == "page")
                break
            except Exception:  # noqa: BLE001
                await asyncio.sleep(0.2)
        cdp = await CDP.connect(page["webSocketDebuggerUrl"])
        for dom in ("Page", "Runtime", "Log"):
            await cdp.call(f"{dom}.enable")
        await cdp.call("Page.navigate", url=f"http://localhost:{port}/interview?role=general")
        await asyncio.sleep(2)

        async def shot(name: str) -> None:
            res = await cdp.call("Page.captureScreenshot", format="png")
            (shots / f"{name}.png").write_bytes(base64.b64decode(res["data"]))

        check(await cdp.js("document.title") != "", "page loads")
        check(await cdp.js("document.getElementById('role').options.length") >= 4, "roles listed")
        check(await cdp.js("document.getElementById('start').disabled") is True, "start disabled before consent")
        await shot("1-intro")
        await cdp.js("""(() => { const n = document.getElementById('name'); n.value = 'سارا رضایی'; n.dispatchEvent(new Event('input'));
                         const c = document.getElementById('consent'); c.checked = true; c.dispatchEvent(new Event('change')); })()""")
        check(await cdp.js("document.getElementById('start').disabled") is False, "start enabled after name + consent")
        await cdp.js("document.getElementById('start').click()")
        await asyncio.sleep(1.5)
        check(await cdp.js("!document.getElementById('stage').classList.contains('hidden')"), "stage visible after start")
        max_level, seen_status, seen_prog, shots_taken = 0.0, set(), set(), 0
        t0 = time.time()
        ended = False
        while time.time() - t0 < args.seconds:
            st = await cdp.js("""({lv: level, mic: micLevel, status: document.getElementById('status').textContent,
                               prog: document.getElementById('pnum').textContent + '|' + document.getElementById('ptopic').textContent,
                               caps: document.getElementById('caps').textContent, done: !document.getElementById('done').classList.contains('hidden')})""")
            max_level = max(max_level, st["lv"])
            seen_status.add(st["status"])
            seen_prog.add(st["prog"])
            if st["lv"] > 0.15 and shots_taken == 0:
                await shot("2-speaking"); shots_taken = 1
            if st["caps"] and shots_taken == 1 and st["status"] != "مصاحبه‌گر صحبت می‌کند":
                await shot("3-listening"); shots_taken = 2
            if st["done"]:
                ended = True
                break
            await asyncio.sleep(0.25)
        print("  statuses:", sorted(seen_status))
        print("  progress:", sorted(seen_prog))
        check(max_level > 0.1, f"orb level follows the agent's voice (max {max_level:.2f})")
        check(any("صحبت" in s for s in seen_status) and any("گوش" in s or "نوبت" in s for s in seen_status),
              "status switches between speaking and listening")
        check(any(p.startswith("سؤال") for p in seen_prog), "progress counter shown")
        # pixels: the canvas is not blank while the stage is up
        px = await cdp.js("""(() => { const c = document.getElementById('orb'); const g = c.getContext('2d');
                              const d = g.getImageData(0, 0, c.width, c.height).data; let n = 0;
                              for (let i = 3; i < d.length; i += 4) if (d[i] > 20) n++; return n / (d.length / 4); })()""")
        if not ended:
            check(px > 0.01, f"orb draws pixels ({px:.3f} of the canvas)")
        # ask to end through the UI
        if not ended:
            await cdp.js("document.getElementById('endBtn').click()")
            check(await cdp.js("!document.getElementById('confirm').classList.contains('hidden')"), "end asks for confirmation")
            await cdp.js("document.getElementById('yesEnd').click()")
            await asyncio.sleep(3)
        await shot("4-end")
        check(await cdp.js("!document.getElementById('done').classList.contains('hidden')"), "end screen appears")
        text = await cdp.js("document.body.innerText")
        check(not any(w in text for w in ("امتیاز", "نمره")), "no score shown to the candidate")
        errs = [e for e in cdp.events if e.get("method") in ("Runtime.exceptionThrown",)
                or (e.get("method") == "Log.entryAdded" and e["params"]["entry"]["level"] == "error"
                    and "favicon" not in json.dumps(e["params"]["entry"]))]
        check(not errs, "no script errors" + (f": {json.dumps(errs[:2], ensure_ascii=False)[:400]}" if errs else ""))
        # the recruiter page and a stored record
        for _ in range(50):
            recs = hub.store.list()
            if recs:
                break
            await asyncio.sleep(0.2)
        check(bool(recs) and recs[0]["name"] == "سارا رضایی", "interview was stored under the candidate's name")
        await cdp.call("Page.navigate", url=f"http://localhost:{port}/recruiter?token={hub.store.admin_token}")
        await asyncio.sleep(2)
        rows = await cdp.js("document.querySelectorAll('#rows tr').length")
        check(rows >= 1, f"recruiter dashboard lists the interview ({rows} row)")
        check(await cdp.js("location.search") == "", "token removed from the address bar")
        await shot("5-recruiter")
        await cdp.js("document.querySelector('#rows button').click()")
        await asyncio.sleep(1.5)
        check("گزارش مصاحبه" in (await cdp.js("document.getElementById('report').textContent")), "report opens")
        await shot("6-report")
    finally:
        proc.terminate()
        srv.close()
    print("\nFAILED" if failures else "\nALL BROWSER CHECKS PASSED")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shots", default="/tmp/pvap-shots")
    ap.add_argument("--seconds", type=float, default=90)
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
