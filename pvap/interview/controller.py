"""One live interview: wires the engine, the dialog session and the browser socket together.

The controller owns what a bare call session does not: the interview clock, silence prompts
("take your time", then moving on, then ending if nobody is there), the time limit, progress and
caption messages for the page, and, when the interview ends, saving the record and scoring it in
the background.

Messages sent to the page (JSON text frames next to the audio):

``hello``     once, with role, minutes, company, interview id
``agent``     the agent started saying a chunk: ``text``, ``stance``
``caller``    ``speaking`` true/false (the page can show that it is listening)
``turn``      the candidate's transcript for a finished turn: ``id``, ``text``
``progress``  ``index``, ``total``, ``topic``, ``phase``
``ended``     the interview is over: ``status``, ``id``
``clear``     (from the session) stop playing queued audio now
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time

import numpy as np

from pvap.audio.pcm import bytes_to_pcm, pcm_to_bytes
from pvap.dialog.session import CallSession, TurnTakingConfig
from pvap.interview.engine import Action, InterviewEngine
from pvap.interview.llm import InterviewLLM
from pvap.interview.plan import Plan
from pvap.interview.report import render_report
from pvap.interview.scoring import evaluate
from pvap.interview.store import Store
from pvap.vad.energy_vad import VADConfig

__all__ = ["InterviewRun", "NUDGE_AFTER_S"]

log = logging.getLogger("pvap.interview")
RATE = 16_000
FRAME = RATE * 20 // 1000
#: Silence (seconds since anyone last made a sound) before the 1st, 2nd and 3rd prompt in a row.
NUDGE_AFTER_S = (9.0, 11.0, 12.0)
GRACE_AFTER_CLOSE_S = 1.2


class InterviewRun:
    def __init__(self, ws, plan: Plan, store: Store, asr, tts, llm, *, name: str = "", company: str = "",
                 invite: str = "", endpoint_ms: int = 1100, max_minutes: int = 0, seed: int | None = None,
                 clock=time.monotonic, nudges: tuple[float, ...] = NUDGE_AFTER_S) -> None:
        self.ws, self.plan, self.store = ws, plan, store
        self.invite = invite
        self.id = store.new_id()
        self.llm_backend = llm
        self.engine = InterviewEngine(plan, name, company, seed=seed)
        self.illm = InterviewLLM(self.engine, llm)
        self.clock = clock
        self.nudges = nudges
        self.max_s = (max_minutes or plan.minutes + 5) * 60
        self.company = company
        self.started = time.time()
        self._t0 = clock()
        self.stop = asyncio.Event()
        self._frames: asyncio.Queue = asyncio.Queue()
        self._ended_sent = False
        self._finalized = threading.Event()
        self.record: dict | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._nudge_level = 0
        self._silent_skips = 0
        self._close_at: float | None = None
        self._closing_said = False
        self.session = CallSession(
            asr, self.illm, tts, greeting=self.illm.opening(), sample_rate=RATE,
            vad_config=VADConfig(frame_ms=20, end_ms=endpoint_ms, max_speech_ms=45_000),
            turn_taking=TurnTakingConfig(endpoint_ms=endpoint_ms, speculative_ms=min(400, endpoint_ms - 100),
                                         chunk_after_s=12.0, chunk_gap_ms=300, chunk_max_s=24.0),
            echo_guard=True, seed=seed, clock=clock, on_event=self._on_event, max_history=8,
        )

    # --------------------------------------------------------------- sending
    def _send(self, obj: dict) -> None:
        """Queue a JSON message for the page (safe to call from any thread)."""
        if self.ws.closed or self._loop is None:
            return
        data = json.dumps(obj, ensure_ascii=False)
        self._loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._safe_send(data)))

    async def _safe_send(self, data: str) -> None:
        try:
            if not self.ws.closed:
                await self.ws.send_text(data)
        except (ConnectionError, OSError):
            pass

    def _on_event(self, kind: str, data: dict) -> None:
        if kind == "chunk":
            self.illm.heard(data.get("text", ""))
            self._send({"type": "agent", "text": data.get("text", ""), "stance": data.get("stance", "")})
            with self.engine.lock:
                self._send({"type": "progress", **self.engine.progress})
        elif kind == "caller":
            if data.get("speaking"):
                self._nudge_level = 0
                self._silent_skips = 0
            self._send({"type": "caller", "speaking": bool(data.get("speaking"))})

    # ------------------------------------------------------------------ run
    async def run(self) -> dict:
        self._loop = asyncio.get_running_loop()
        await self.ws.send_text(json.dumps({
            "type": "hello", "rate": RATE, "id": self.id, "role": self.plan.title, "english": self.plan.english,
            "minutes": self.plan.minutes, "company": self.company, "questions": self.plan.n_questions,
        }, ensure_ascii=False))
        reader = asyncio.create_task(self._reader())
        ticker = asyncio.create_task(self._ticker())
        captions = asyncio.create_task(self._captions())

        async def inbound():
            while (frame := await self._frames.get()) is not None:
                yield frame

        async def outbound(frame: np.ndarray) -> None:
            if not self.ws.closed:
                try:
                    await self.ws.send_bytes(pcm_to_bytes(frame))
                except (ConnectionError, OSError):
                    pass

        async def control(cmd: str) -> None:
            if cmd == "clear":
                self._send({"type": "clear"})

        try:
            await self.session.run(inbound(), outbound, control)
        finally:
            for t in (reader, ticker, captions):
                t.cancel()
            await asyncio.gather(reader, ticker, captions, return_exceptions=True)
            with self.engine.lock:
                if not self.engine.done:
                    self.engine.abort("disconnected")
            self.record = self._build_record()
            await self._send_ended()
            try:
                await self.ws.close()
            except Exception:  # noqa: BLE001
                pass
            threading.Thread(target=self._finalize, daemon=True, name=f"interview-{self.id}").start()
        return self.record

    async def _reader(self) -> None:
        pending = np.zeros(0, np.int16)
        try:
            while (msg := await self.ws.recv()) is not None:
                if isinstance(msg, str):
                    if '"hangup"' in msg:
                        break
                    continue
                pending = np.concatenate([pending, bytes_to_pcm(msg)])
                while len(pending) >= FRAME:
                    await self._frames.put(pending[:FRAME])
                    pending = pending[FRAME:]
        finally:
            await self._frames.put(None)

    async def _captions(self) -> None:
        sent: dict[int, str] = {}
        while True:
            await asyncio.sleep(0.25)
            for t in list(self.session.report.turns):
                if t.user_text and sent.get(t.turn) != t.user_text:
                    sent[t.turn] = t.user_text
                    self._send({"type": "turn", "id": t.turn, "text": t.user_text})

    # ---------------------------------------------------------------- ticker
    async def _ticker(self) -> None:
        try:
            while True:
                await asyncio.sleep(0.4)
                self.tick()
        except asyncio.CancelledError:
            raise

    def elapsed(self) -> float:
        return self.clock() - self._t0

    def tick(self) -> None:
        """One pass of the interview clock (public so tests can drive it)."""
        s, eng = self.session, self.engine
        idle = not s.agent_active and not s.caller_speaking
        with eng.lock:
            done = eng.done
        if done:
            if idle:
                if self._close_at is None:
                    self._close_at = self.clock()
                elif self.clock() - self._close_at >= GRACE_AFTER_CLOSE_S and self._closing_said:
                    self._end()
                elif self.clock() - self._close_at >= 6.0:  # closing never got spoken; do not hang
                    self._end()
            else:
                self._close_at = None
                self._closing_said = True
            return
        if self.elapsed() >= self.max_s and idle:
            with eng.lock:
                text = eng.force_close("time_up")
            self._closing_said = s.say(text)
            return
        if self.elapsed() >= self.max_s + 90:  # candidate would not stop talking: end regardless
            with eng.lock:
                eng.force_close("time_up")
            self._end()
            return
        if not idle or self._nudge_level >= len(self.nudges):
            return
        if s.silence_since < self.nudges[self._nudge_level]:
            return
        level = self._nudge_level + 1
        with eng.lock:
            if level == 3 and self._silent_skips >= 1:
                text = eng.force_close("no_response")
            else:
                text = eng.nudge(level)
                if level == 3:
                    self._silent_skips += 1
        if text is None:
            self._nudge_level = level
            return
        if s.say(text):
            self._nudge_level = level if level < 3 else 0
            if eng.done:
                self._closing_said = True
        else:  # could not speak right now; the engine moved on, so keep state consistent
            self._nudge_level = level

    def _end(self) -> None:
        self._frames.put_nowait(None)  # the session sees hang-up, run() unwinds

    async def _send_ended(self) -> None:
        if self._ended_sent:
            return
        self._ended_sent = True
        await self._safe_send(json.dumps({"type": "ended", "status": self.engine.status, "id": self.id},
                                         ensure_ascii=False))

    # -------------------------------------------------------------- finishing
    def _build_record(self) -> dict:
        eng = self.engine
        turns = [{"agent": t.agent_text, "user": t.user_text} for t in self.session.report.turns
                 if t.agent_text or t.user_text]
        questions = [{"id": e.question.id, "topic": e.question.topic, "competency": e.question.competency,
                      "ask": e.question.ask, "asked": e.asked, "answers": e.answers, "skipped": e.skipped,
                      "covered": sorted(e.covered)} for e in eng.exchanges]
        return {
            "id": self.id, "role": self.plan.id, "role_title": self.plan.title, "name": eng.name,
            "company": self.company, "invite": self.invite, "started": self.started, "ended": time.time(),
            "duration_s": round(time.time() - self.started, 1), "status": eng.status,
            "candidate_turns": eng.candidate_turns, "consent": True, "turns": turns, "questions": questions,
            "candidate_questions": eng.candidate_questions, "evaluation": None,
        }

    def _finalize(self) -> None:
        """Background: save, score, save again (never raises)."""
        rec = self.record
        try:
            if rec is None:
                return
            self.store.save(rec)
            if self.invite and rec["candidate_turns"] == 0:
                self.store.release_invite(self.invite, self.id)  # nothing happened: the link may be used again
            answered = any(q["answers"] for q in rec["questions"])
            if answered:
                ev = evaluate(self.plan, self.engine.exchanges, self.llm_backend)
                rec["evaluation"] = ev.to_dict()
                self.store.save(rec)
            log.info("interview %s saved (%s, %d answered)", rec["id"], rec["status"],
                     (rec["evaluation"] or {}).get("answered", 0))
        except Exception as exc:  # noqa: BLE001
            log.warning("finalizing interview %s failed: %s: %s", self.id, type(exc).__name__, exc)
        finally:
            self._finalized.set()

    def report_md(self) -> str:
        return render_report(self.record or self._build_record())
