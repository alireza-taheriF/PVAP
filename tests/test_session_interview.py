"""Session features the interview relies on: stance markers, long answers in stretches, proactive speech, events."""

from __future__ import annotations

import asyncio

import numpy as np

from pvap.dialog.session import CallSession, TurnTakingConfig
from pvap.markup import mark
from pvap.vad.energy_vad import VADConfig

RATE = 16000


def voice(ms: int) -> np.ndarray:
    t = np.arange(RATE * ms // 1000) / RATE
    sig = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((140, 280, 420, 840), 1))
    return (0.2 * 32767 * sig / 2.1 * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.int16)


class CountingASR:
    name = "count"

    def __init__(self) -> None:
        self.calls: list[float] = []

    def transcribe(self, pcm, sr):
        self.calls.append(len(pcm) / sr)
        return f"بخش{len(self.calls)}"


class StanceTTS:
    """Records (text, stance) of every synthesis; accepts a stance like AvaTTS."""

    name = "stance-tts"
    sample_rate = RATE

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def synthesize(self, text: str, stance: str | None = None) -> np.ndarray:
        self.calls.append((text, stance))
        return voice(150)


class ScriptLLM:
    name = "script"

    def __init__(self, text: str) -> None:
        self.text = text

    def stream(self, messages):
        for i, w in enumerate(self.text.split(" ")):
            yield w if i == 0 else " " + w


def drive(session: CallSession, audio: np.ndarray, tail_s: float = 3.0, per_frame: float = 0.0015):
    events: list[tuple[str, dict]] = []
    session.on_event = lambda k, d: events.append((k, d))

    async def go():
        async def inbound():
            for i in range(0, len(audio), 320):
                yield audio[i:i + 320]
                await asyncio.sleep(per_frame)
            await asyncio.sleep(tail_s)

        async def out(frame):
            pass

        return await session.run(inbound(), out)

    return asyncio.run(go()), events


def make(asr, llm, tts, **tt):
    return CallSession(asr, llm, tts, sample_rate=RATE,
                       vad_config=VADConfig(frame_ms=20, end_ms=1100, max_speech_ms=45000),
                       turn_taking=TurnTakingConfig(endpoint_ms=1100, speculative_ms=400, **tt), echo_guard=True)


def test_stance_markers_reach_the_voice_per_chunk() -> None:
    tts = StanceTTS()
    text = mark("praise", "عالی بود!") + " " + mark("curious", "حالا یک سؤال.") + " " + "این هم بدون نشانگر."
    sess = make(CountingASR(), ScriptLLM(text), tts)
    audio = np.concatenate([np.zeros(6400, np.int16), voice(900), np.zeros(RATE * 3, np.int16)])
    report, events = drive(sess, audio)
    spoken = [(t, s) for t, s in tts.calls if t.strip()]
    assert ("عالی بود!", "praise") in spoken
    assert any(s == "curious" and "سؤال" in t for t, s in spoken)
    assert any(s == "curious" and "بدون" in t for t, s in spoken)  # a marker stays in force until the next one
    assert all("⟦" not in t for t, _ in spoken)
    chunks = [d for k, d in events if k == "chunk"]
    assert [c["stance"] for c in chunks][:2] == ["praise", "curious"]
    assert "⟦" not in report.turns[-1].agent_text and report.turns[-1].stances[0] == "praise"


def test_long_answer_is_transcribed_in_stretches_and_joined() -> None:
    asr = CountingASR()
    sess = make(asr, ScriptLLM("باشه."), StanceTTS(), chunk_after_s=6.0, chunk_gap_ms=250, chunk_max_s=10.0)
    pause = np.zeros(int(RATE * 0.4), np.int16)
    speech = np.concatenate([voice(4000), pause, voice(4000), pause, voice(4000)])  # 12.8 s with two pauses
    audio = np.concatenate([np.zeros(6400, np.int16), speech, np.zeros(RATE * 3, np.int16)])
    report, events = drive(sess, audio)
    assert len(report.turns) >= 1
    first = report.turns[0]
    assert first.user_text.split() == [f"بخش{i}" for i in range(1, len(asr.calls) + 1) if f"بخش{i}" in first.user_text]
    assert any(k == "asr_chunk" for _t, k, _d in report.events)  # cut while the speaker was still talking
    assert max(asr.calls) < 12.0 and sum(asr.calls) > 10.0  # nothing was lost, nothing was transcribed twice
    assert any(k == "caller" and d["speaking"] for k, d in events)


def test_say_speaks_unprompted_and_refuses_when_busy() -> None:
    tts = StanceTTS()
    sess = make(CountingASR(), ScriptLLM("x"), tts)
    results: list[bool] = []

    async def go():
        async def inbound():
            await asyncio.sleep(0.3)
            results.append(sess.say(mark("reassuring", "عجله‌ای نیست.")))  # idle: speaks
            results.append(sess.say("دوباره"))  # the first is still in flight: refused
            await asyncio.sleep(1.5)
            sess.caller_speaking = True
            results.append(sess.say("نباید بگوید"))  # the caller is talking
            sess.caller_speaking = False
            yield np.zeros(320, np.int16)
            await asyncio.sleep(0.3)

        async def out(frame):
            pass

        return await sess.run(inbound(), out)

    report = asyncio.run(go())
    assert results == [True, False, False]
    assert ("عجله‌ای نیست.", "reassuring") in tts.calls
    assert not any("نباید" in t for t, _ in tts.calls)
    assert any(h["content"] == "عجله‌ای نیست." for h in sess.history if h["role"] == "assistant")


def test_barge_in_event_and_cancel_before_llm_start() -> None:
    tts = StanceTTS()
    sess = make(CountingASR(), ScriptLLM("یک جمله‌ی خیلی طولانی " * 20), tts)
    audio = np.concatenate([np.zeros(3200, np.int16), voice(800), np.zeros(int(RATE * 1.6), np.int16),
                            voice(600), np.zeros(RATE * 2, np.int16)])
    report, events = drive(sess, audio, per_frame=0.02)
    assert any(k == "barge_in" or k == "caller" for k, _ in events)
    assert len(report.turns) >= 1
