"""Run a whole interview against a live PVAP server with a *simulated candidate*.

The candidate's answers are spoken by Ava (a second, higher-pitched voice setting) and sent over the
real WebSocket; the server hears them with the real Whisper, decides with the real engine, and answers
with the real voice. The language model is a tiny local fake that writes the one-sentence reaction, so
no GPU or API key is needed. Prints what each side said, timings and the stored report.

    python tools/interview_sim.py --config pvap.toml --role general [--out /tmp/sim]
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import struct
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pvap.config import load_config  # noqa: E402
from pvap.web.ws import accept_key  # noqa: E402

RATE = 16_000
ANSWERS = {
    "intro": "من چهار سال تجربه‌ی کار روی پروژه‌های یادگیری ماشین دارم و آخرین پروژه‌ام یک سیستم تشخیص تقلب برای بانک بود که دقتش را بهتر کرد.",
    "default": ("ابتدا مسئله را دقیق تعریف می‌کنم، بعد با یک مدل ساده شروع می‌کنم و نتیجه را با معیار مناسب اندازه می‌گیرم. "
                "اگر مدل بیش‌برازش کند، داده‌ی بیشتر و رگولاریزیشن اضافه می‌کنم و اعتبارسنجی متقابل انجام می‌دهم."),
}


class FakeLLM(BaseHTTPRequestHandler):
    """OpenAI-style SSE endpoint: a short reaction for the interviewer, a JSON score for the scorer."""

    def log_message(self, *a):  # noqa: D401
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        text = " ".join(m["content"] for m in body.get("messages", []))
        out = '{"score": 4, "reason": "پاسخ منسجم بود"}' if "JSON" in text else "نکته‌هایی که گفتید واضح بود"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for w in out.split(" "):
            chunk = {"choices": [{"delta": {"content": w + " "}}]}
            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def frame(op: int, payload: bytes) -> bytes:
    mask = os.urandom(4)
    n = len(payload)
    hdr = bytes([0x80 | op]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack("!H", n))
    return hdr + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


async def read_frame(r):
    b0, b1 = await r.readexactly(2)
    n = b1 & 0x7F
    if n == 126:
        (n,) = struct.unpack("!H", await r.readexactly(2))
    elif n == 127:
        (n,) = struct.unpack("!Q", await r.readexactly(8))
    return b0 & 0x0F, await r.readexactly(n)


async def main_async(args) -> int:
    from pvap.backends.tts import AvaTTS
    from pvap.backends.llm import OpenAICompatLLM
    from pvap.backends.whisper_onnx import WhisperOnnxASR
    from pvap.interview.store import Store
    from pvap.web.interview_routes import InterviewHub
    from pvap.web.server import CallServer

    cfg = load_config(args.config)
    cfg.interview_endpoint_ms = args.endpoint_ms
    cfg.interviews_dir = args.out
    llm_srv = HTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=llm_srv.serve_forever, daemon=True).start()
    llm = OpenAICompatLLM(f"http://127.0.0.1:{llm_srv.server_port}/v1", "fake", timeout_s=10)
    asr = WhisperOnnxASR(cfg.whisper_dir)
    tts = AvaTTS(RATE, voice_dir=cfg.voice_dir or None, g2p_dir=cfg.g2p_dir or None, intensity=cfg.intensity,
                 speed=cfg.speed, pitch_semitones=cfg.pitch_semitones, stance=cfg.stance)
    # the candidate: the same engine, lower and slower, a different "person"
    cand = AvaTTS(RATE, voice_dir=cfg.voice_dir or None, g2p_dir=cfg.g2p_dir or None, intensity=1.0, speed=1.0,
                  pitch_semitones=-2.0, stance="neutral")
    hub = InterviewHub(cfg, asr, tts, llm, Store(args.out, ""))
    server = CallServer(cfg, asr, tts, llm, {}, interviews=hub)
    srv = await asyncio.start_server(server.handle, "127.0.0.1", 0)
    port = srv.sockets[0].getsockname()[1]

    r, w = await asyncio.open_connection("127.0.0.1", port)
    key = base64.b64encode(os.urandom(16)).decode()
    q = f"mode=interview&role={args.role}&name=%D8%B3%D8%A7%D8%B1%D8%A7&consent=1"
    w.write((f"GET /ws?{q} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
             f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    await w.drain()
    head = await r.readuntil(b"\r\n\r\n")
    assert b"101" in head.split(b"\r\n")[0] and accept_key(key).encode() in head
    t0 = time.time()
    state = {"agents": 0, "audio": 0, "last_audio": time.time(), "ended": None, "first_audio": None}
    log: list[str] = []

    def note(line: str) -> None:
        log.append(line)
        print(line, flush=True)

    async def reader():
        try:
            while True:
                op, data = await read_frame(r)
                if op == 2:
                    state["audio"] += len(data)
                    state["last_audio"] = time.time()
                    state["first_audio"] = state["first_audio"] or time.time() - t0
                elif op == 1:
                    m = json.loads(data)
                    if m["type"] == "agent":
                        state["agents"] += 1
                        note(f"[{time.time() - t0:5.1f}s] 🤖 ({m['stance']}) {m['text']}")
                    elif m["type"] == "turn":
                        note(f"[{time.time() - t0:5.1f}s] 🧑 {m['text']}")
                    elif m["type"] == "ended":
                        state["ended"] = m
                    elif m["type"] in ("error", "busy"):
                        note(f"ERROR {m['message']}")
                        state["ended"] = m
                elif op == 8:
                    return
        except (asyncio.IncompleteReadError, ConnectionError):
            return

    rt = asyncio.create_task(reader())

    async def say(pcm: np.ndarray):
        pcm = np.concatenate([np.zeros(RATE // 5, np.int16), pcm, np.zeros(int(RATE * 2.2), np.int16)])
        for i in range(0, len(pcm), 320):
            w.write(frame(2, pcm[i:i + 320].tobytes()))
            await w.drain()
            await asyncio.sleep(0.02)

    async def agent_done(after: int = 0):
        """Wait until the agent has said something new (``after`` = messages seen before) and then fallen quiet."""
        t_wait = time.time()
        while state["ended"] is None and state["agents"] <= after and time.time() - t_wait < 90:
            await asyncio.sleep(0.1)
        quiet = 0
        while state["ended"] is None:
            await asyncio.sleep(0.1)
            quiet = quiet + 1 if time.time() - state["last_audio"] > 0.9 and state["audio"] else 0
            if quiet >= 3:
                return

    turns = 0
    last_run: list = [None]
    seen = 0
    while state["ended"] is None and turns < args.max_turns:
        await agent_done(seen)
        if state["ended"] is not None:
            break
        run = next(iter(hub.active.values()), None)
        last_run[0] = run or last_run[0]
        phase = run.engine.phase.value if run else "greeting"
        text = {"greeting": "بله، آماده‌ام.", "candidate_questions": "نه، ممنون."}.get(
            phase, ANSWERS["intro"] if run and run.engine.index == 0 else ANSWERS["default"])
        pcm = await asyncio.to_thread(cand.synthesize, text)
        turns += 1
        seen = state["agents"]
        note(f"[{time.time() - t0:5.1f}s] -- candidate speaks ({phase}): {text[:40]}")
        try:
            await say(pcm)
        except ConnectionError:
            break
    if args.events and last_run[0]:
        for ev in last_run[0].session.report.events[-args.events:]:
            print("  event", ev)
    try:
        await asyncio.wait_for(rt, 30)
    except (asyncio.TimeoutError, TimeoutError):
        rt.cancel()
    srv.close()
    print(f"\nfirst audio after {state['first_audio']:.1f}s · {state['audio'] / 2 / RATE:.0f}s of agent audio · "
          f"{turns} candidate turns · ended: {state['ended']}")
    end = state["ended"] or {}
    for _ in range(300):
        rec = hub.store.load(end.get("id", "")) if end.get("id") else None
        if rec and rec.get("evaluation"):
            break
        await asyncio.sleep(0.2)
    if rec:
        from pvap.interview.report import render_report

        print("\n" + render_report(rec)[:2500])
    return 0 if end.get("status") == "completed" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="pvap.toml")
    ap.add_argument("--role", default="general")
    ap.add_argument("--out", default=tempfile.mkdtemp(prefix="pvap-sim-"))
    ap.add_argument("--endpoint-ms", type=int, default=1100)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--events", type=int, default=0, help="print the last N session events (debugging)")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
