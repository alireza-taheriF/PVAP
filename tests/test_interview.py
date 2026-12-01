"""The interview product: plans, engine decisions, scoring, storage, the model wrapper and the server routes."""

from __future__ import annotations

import asyncio
import json
import os
import time

import numpy as np
import pytest

from pvap.backends.tts import ToneTTS
from pvap.config import Config
from pvap.interview.controller import InterviewRun
from pvap.interview.engine import Action, InterviewEngine, Level, Phase
from pvap.interview.llm import InterviewLLM, valid_reaction
from pvap.interview.plan import BUILTIN_DIR, coverage, load_plan, load_plans, normalize
from pvap.interview.report import render_report
from pvap.interview.scoring import evaluate, heuristic_score, recommendation
from pvap.interview.store import Store, valid_id
from pvap.markup import STANCE_MARK, mark, split_marked, strip_marks
from pvap.web.interview_routes import InterviewHub, clean_name
from pvap.web.server import CallServer

RATE = 16000
LONG = ("من پنج سال سابقه‌ی کار دارم و روی پروژه‌های پایتون و پایتورچ کار کردم و یک سیستم تشخیص تقلب ساختم "
        "که دقت را بیست درصد بهتر کرد و آن را روی سرور مستقر کردم")
STRONG = ("مدل بیش‌برازش شده و حفظ کرده؛ باید با رگولاریزیشن، داده‌ی بیشتر، دراپ‌اوت و اعتبارسنجی متقابل بررسی کنیم "
          "و ببینیم شیفت توزیع بین آموزش و تست وجود دارد یا نشت داده، و بعد منحنی یادگیری را رسم می‌کنیم")


@pytest.fixture(scope="module")
def plans():
    return load_plans()


# ----------------------------------------------------------------------------- plans
def test_builtin_roles_load_and_validate(plans) -> None:
    assert {"ai_engineer", "backend_engineer", "data_scientist", "general"} <= set(plans)
    ai = plans["ai_engineer"]
    assert ai.n_questions == 10 and ai.minutes == 25
    for p in plans.values():
        ids = [q.id for q in p.questions]
        assert len(ids) == len(set(ids)), f"duplicate ids in {p.id}"
        for q in p.questions:
            assert q.ask.strip() and q.keypoints, (p.id, q.id)
            assert not STANCE_MARK.search(q.ask)  # questions never carry markers themselves
        for key in ("greeting", "notice", "ready", "not_ready"):
            assert p.intro.get(key), (p.id, key)


def test_plan_shortening_keeps_core_in_order(plans) -> None:
    short = plans["ai_engineer"].for_minutes(12)
    assert 0 < short.n_questions < 10
    order = [q.id for q in plans["ai_engineer"].questions]
    ids = [q.id for q in short.questions]
    assert ids == [i for i in order if i in ids]
    assert all(q.core for q in short.questions)


def test_bad_plan_is_rejected(tmp_path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('[role]\nid = "x"\ntitle = "t"\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_plan(bad)


def test_normalize_and_short_keyword_whole_word(plans) -> None:
    assert normalize("ك ي ۱۲") == "ک ی 12"
    q = plans["ai_engineer"].question("generalization")
    hit, miss = coverage(q, STRONG)
    assert len(hit) >= 3
    hit2, _ = coverage(q, "کیفیت خوبی داشت و کی میاد")  # "کی" inside a word must not count
    assert len(hit2) < len(hit)


# ----------------------------------------------------------------------------- markers
def test_markers_roundtrip() -> None:
    t = mark("warm", "سلام.") + " " + mark("curious", "چطوری؟")
    assert [(s, x.strip()) for s, x in split_marked(t)] == [("warm", "سلام."), ("curious", "چطوری؟")]
    assert strip_marks(t).split() == ["سلام.", "چطوری؟"]


# ----------------------------------------------------------------------------- engine
def run(engine: InterviewEngine, *answers: str):
    return [engine.on_candidate(a) for a in answers]


def test_full_interview_flow(plans) -> None:
    e = InterviewEngine(plans["general"], "علی", "کاربن", seed=1)
    assert "علی" in e.opening() and "هوش مصنوعی" in e.opening() and e.phase == Phase.GREETING
    d = e.on_candidate("بله، آماده‌ام")
    assert d.action == Action.START and e.phase == Phase.QUESTIONS and d.say == plans["general"].questions[0].ask
    seen = {plans["general"].questions[0].id}
    guard = 0
    while e.phase == Phase.QUESTIONS and guard < 40:
        guard += 1
        d = e.on_candidate(STRONG + " " + LONG)
        if e.phase == Phase.QUESTIONS:
            seen.add(e.exchanges[-1].question.id)
    assert e.phase == Phase.CANDIDATE_Q and len(seen) == plans["general"].n_questions
    d = e.on_candidate("حقوق چقدره؟")
    assert d.action == Action.FAQ and "حقوق" in d.say
    d = e.on_candidate("نه، ممنون")
    assert d.action == Action.CLOSE and e.done and e.status == "completed"
    assert all(ex.answers for ex in e.exchanges)


def test_greeting_not_ready_and_early_end(plans) -> None:
    e = InterviewEngine(plans["general"], "x", seed=2)
    assert e.on_candidate("یه لحظه صبر کنید").action == Action.WAIT and e.phase == Phase.GREETING
    d = e.on_candidate("باشه شروع کنیم")
    assert d.action == Action.START
    d = e.on_candidate("می‌خوام برم، مصاحبه رو تموم کنیم")
    assert e.done and e.status == "ended_early" and d.action == Action.CLOSE


def test_repeat_clarify_skip(plans) -> None:
    e = InterviewEngine(plans["ai_engineer"], "x", seed=3)
    e.on_candidate("آماده‌ام")
    q0 = plans["ai_engineer"].questions[0]
    d = e.on_candidate("میشه دوباره بگید؟")
    assert d.action == Action.REPEAT and d.say == q0.ask and e.index == 0 and not e.exchanges[0].answers
    e.on_candidate(LONG)  # moves to question 2
    assert e.index >= 0
    idx = e.index
    d = e.on_candidate("نمی‌دونم")
    assert d.action in (Action.SKIP,) and e.index == idx + 1
    assert e.exchanges[idx].skipped


def test_probe_then_move_on_and_followup_limit(plans) -> None:
    e = InterviewEngine(plans["ai_engineer"], "x", seed=4)
    e.on_candidate("آماده‌ام")
    e.on_candidate(LONG)  # intro question done
    q = e.exchanges[-1].question
    assert q.max_followups >= 1
    partial = "فکر کنم مدل رو باید بیشتر آموزش بدیم و چیزهای مختلف رو امتحان کنیم تا بهتر بشه و مشکل حل بشه"
    d = e.on_candidate(partial)
    assert d.action == Action.PROBE and d.gap and d.say == next(k.followup for k in q.keypoints if k.name == d.gap)
    n = len(e.exchanges)
    for _ in range(q.max_followups + 2):
        d = e.on_candidate(partial)
        if d.action != Action.PROBE:
            break
    assert d.action in (Action.NEXT, Action.CANDIDATE_Q, Action.ELABORATE) and len(e.exchanges) >= n


def test_short_answer_asks_for_detail_once(plans) -> None:
    e = InterviewEngine(plans["general"], "x", seed=5)
    e.on_candidate("آماده‌ام")
    d = e.on_candidate("بله خوبه")
    assert d.action == Action.ELABORATE and d.say
    assert e.exchanges[0].followups == 1


def test_candidate_question_unknown_is_not_invented(plans) -> None:
    e = InterviewEngine(plans["general"], "x", seed=6)
    e.phase = Phase.CANDIDATE_Q
    d = e.on_candidate("رنگ ماشین مدیرعامل چیه؟")
    assert d.action == Action.FAQ and "نمی‌خوام حدس بزنم" in d.say
    assert e.candidate_questions[0][0].startswith("رنگ")


def test_snapshot_restore(plans) -> None:
    e = InterviewEngine(plans["ai_engineer"], "x", seed=7)
    e.on_candidate("آماده‌ام")
    snap = e.snapshot()
    e.on_candidate(LONG)
    assert e.index == 1
    e.restore(snap)
    assert e.index == 0 and len(e.exchanges) == 1 and e.exchanges[0].answers == []
    d = e.on_candidate(LONG)
    assert d.action in (Action.NEXT, Action.PROBE)


def test_nudges_and_force_close(plans) -> None:
    e = InterviewEngine(plans["general"], "x", seed=8)
    assert "آماده" in strip_marks(e.nudge(1)) or "صدای" in strip_marks(e.nudge(1))
    e.on_candidate("آماده‌ام")
    assert e.nudge(1) and e.nudge(2)
    i = e.index
    assert e.nudge(3) and e.index == i + 1 and e.exchanges[i].skipped
    assert "خداحافظ" in strip_marks(e.force_close("time_up")) and e.done and e.status == "time_up"


# ----------------------------------------------------------------------------- scoring
def test_heuristic_scores_order(plans) -> None:
    q = plans["ai_engineer"].question("generalization")
    good, _, _ = heuristic_score(q, STRONG)
    weak, _, missing = heuristic_score(q, "فکر کنم باید بیشتر آموزش بدیم تا بهتر بشه و خوب بشه دیگه")
    assert good > weak >= 1.0 and missing


def test_evaluate_and_recommendation(plans) -> None:
    e = InterviewEngine(plans["general"], "x", seed=9)
    e.on_candidate("آماده‌ام")
    while e.phase == Phase.QUESTIONS:
        e.on_candidate(STRONG + " " + LONG)
    ev = evaluate(plans["general"], e.exchanges, llm=None)
    assert ev.method == "heuristic" and 1.0 <= ev.overall <= 5.0 and ev.reliable and ev.answered == ev.total
    text, reliable = recommendation(4.5, 1, 10)
    assert not reliable and "ناقص" in text


def test_evaluate_with_llm_and_garbage_fallback(plans) -> None:
    class Good:
        def stream_raw(self, m):
            yield 'نتیجه: {"score": 4, "reason": "خوب بود"}'

    class Junk:
        def stream_raw(self, m):
            yield "هر چیزی ۹۹"

    e = InterviewEngine(plans["general"], "x", seed=10)
    e.on_candidate("آماده‌ام")
    e.on_candidate(STRONG + " " + LONG)
    ev = evaluate(plans["general"], e.exchanges[:1], Good())
    assert ev.questions[0].method == "llm" and ev.questions[0].score == 4.0 and ev.questions[0].note == "خوب بود"
    ev = evaluate(plans["general"], e.exchanges[:1], Junk())
    assert ev.questions[0].method == "heuristic"


def test_unanswered_scores_one_and_report_renders(plans) -> None:
    e = InterviewEngine(plans["general"], "علی", seed=11)
    e.on_candidate("آماده‌ام")
    e.on_candidate("نمی‌دونم")
    ev = evaluate(plans["general"], e.exchanges, None)
    assert ev.questions[0].method == "skipped" and ev.questions[0].score == 1.0 and not ev.reliable
    rec = {"id": "abcdef123", "name": "علی | # `x`", "role_title": "t", "started": time.time(), "duration_s": 90,
           "status": "completed", "evaluation": ev.to_dict(),
           "questions": [{"id": q.question.id, "ask": q.question.ask, "answers": q.answers} for q in e.exchanges],
           "candidate_questions": [], "turns": [{"agent": "سلام", "user": "سلام # عنوان"}]}
    md = render_report(rec)
    assert "گزارش مصاحبه" in md and "تصمیم نهایی" in md and "\n# عنوان" not in md and "`x`" not in md


# ----------------------------------------------------------------------------- store
def test_store_invites_records_and_path_safety(tmp_path) -> None:
    s = Store(tmp_path)
    assert (tmp_path / "admin_token").stat().st_mode & 0o077 == 0
    assert s.check_token(s.admin_token) and not s.check_token("nope") and not s.check_token("") and not s.check_token(None)
    assert Store(tmp_path).admin_token == s.admin_token  # stable across restarts
    code = s.create_invite("general", "علی", 10)
    assert s.claim_invite(code, "iid-111111")["role"] == "general"
    assert s.claim_invite(code, "iid-222222") is None  # single use
    s.release_invite(code, "iid-111111")
    assert s.claim_invite(code, "iid-333333") is not None
    for bad in ("../x", "a/b", "", "short", "x" * 80, "a b c d e f g", "..%2f..%2fetc"):
        assert not valid_id(bad) and s.load(bad) is None and s.invite(bad) is None and not s.delete(bad)
    with pytest.raises(ValueError):
        s.save({"id": "../../evil"})
    s.save({"id": "rec-000001", "name": "x", "started": 1.0})
    assert s.load("rec-000001")["name"] == "x" and s.list()[0]["id"] == "rec-000001"
    assert s.delete("rec-000001") and s.load("rec-000001") is None
    assert not list(tmp_path.rglob("*.tmp"))


# ----------------------------------------------------------------------------- model wrapper
def test_reaction_validator() -> None:
    assert valid_reaction("نکته‌ی بیش‌برازش رو خوب توضیح دادید")
    for bad in ("نمره‌ی خوبی گرفتید", "Good job", "چرا اینطور شد؟", "شما ۳ نکته گفتید", "اشتباه گفتید", "خوب بود. عالی بود.",
                "", "⟦warm⟧ خوب بود", "خیلی " * 20):
        assert not valid_reaction(bad), bad


def test_interview_llm_uses_valid_reaction_and_falls_back(plans) -> None:
    class Model:
        def __init__(self, line): self.line = line
        def stream_raw(self, m): yield self.line

    for line, expect in (("به عدم توازن داده اشاره کردید و این مهم بود", True), ("نمره‌ی شما عالیه", False)):
        e = InterviewEngine(plans["ai_engineer"], "x", seed=12)
        il = InterviewLLM(e, Model(line))
        il.opening()
        list(il.stream([{"role": "user", "content": "آماده‌ام"}]))
        out = "".join(il.stream([{"role": "user", "content": LONG}])).replace("  ", " ")
        assert (line in out) is expect
        assert plans["ai_engineer"].questions[1].ask.split()[0] in out or "⟦" in out
    # a model that raises must not break the interview
    class Boom:
        def stream_raw(self, m): raise RuntimeError("down")
    e = InterviewEngine(plans["ai_engineer"], "x", seed=13)
    il = InterviewLLM(e, Boom())
    list(il.stream([{"role": "user", "content": "آماده‌ام"}]))
    assert "".join(il.stream([{"role": "user", "content": LONG}]))


def test_unheard_reply_is_undone_on_continuation(plans) -> None:
    e = InterviewEngine(plans["ai_engineer"], "x", seed=14)
    il = InterviewLLM(e, None)
    list(il.stream([{"role": "user", "content": "آماده‌ام"}]))
    il.heard(il.decisions[-1].ack)  # the first question and the sentence before it were played
    il.heard(plans["ai_engineer"].questions[0].ask)
    partial = LONG[: LONG.rfind(" ", 0, 120)]
    list(il.stream([{"role": "user", "content": partial}]))  # the reply to this never played ...
    assert e.exchanges[0].answers == [partial]
    n_decisions = len(il.decisions)
    out = "".join(il.stream([{"role": "user", "content": LONG}]))  # ... the candidate kept talking: same answer, longer
    assert e.exchanges[0].answers == [LONG] and len(il.decisions) == n_decisions and out
    # when the reply HAD been heard, the next answer is a new one
    il.heard(il.decisions[-1].ack or il.decisions[-1].say)
    il.heard(il.decisions[-1].question or "x")
    list(il.stream([{"role": "user", "content": STRONG + " " + LONG}]))
    assert len(il.decisions) == n_decisions + 1


# ----------------------------------------------------------------------------- server
class ScriptASR:
    """Hears whatever a sensible candidate would say at this point of the interview (robust to extra ASR calls)."""

    name = "script"
    hub = None

    def __init__(self, lines=()): self.n = 0

    def transcribe(self, pcm, sr):
        self.n += 1
        runs = list(self.hub.active.values()) if self.hub else []
        phase = runs[0].engine.phase if runs else Phase.GREETING
        return {Phase.GREETING: "بله، آماده‌ام", Phase.CANDIDATE_Q: "نه، ممنون"}.get(phase, STRONG + " " + LONG)


def voice(ms: int) -> np.ndarray:
    t = np.arange(RATE * ms // 1000) / RATE
    sig = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((140, 280, 420, 840), 1))
    return (0.2 * 32767 * sig / 2.1 * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.int16)


def make_hub(tmp_path, asr, llm=None, **cfg_kw):
    cfg = Config(interviews_dir=str(tmp_path), company="کاربن", interview_endpoint_ms=500, **cfg_kw)
    hub = InterviewHub(cfg, asr, ToneTTS(sample_rate=RATE, ms_per_char=4), llm or object(), Store(tmp_path, ""))
    return cfg, hub, CallServer(cfg, asr, ToneTTS(sample_rate=RATE), llm, {}, interviews=hub)


async def http_get(port, path, method="GET", token=None):
    r, w = await asyncio.open_connection("127.0.0.1", port)
    auth = f"Authorization: Bearer {token}\r\n" if token else ""
    w.write(f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n{auth}\r\n".encode())
    await w.drain()
    data = await r.read()
    w.close()
    head, _, body = data.partition(b"\r\n\r\n")
    return int(head.split()[1]), body


def test_http_routes_and_auth(tmp_path) -> None:
    cfg, hub, server = make_hub(tmp_path, ScriptASR(["x"]))

    async def main():
        srv = await asyncio.start_server(server.handle, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        tok = hub.store.admin_token
        out = {}
        out["page"] = await http_get(port, "/interview")
        out["rec"] = await http_get(port, "/recruiter")
        out["roles"] = await http_get(port, "/api/interview/roles")
        out["info"] = await http_get(port, "/api/interview/info?role=ai_engineer")
        out["noauth"] = await http_get(port, "/api/interviews")
        out["badtok"] = await http_get(port, "/api/interviews", token="x" * 30)
        out["list"] = await http_get(port, "/api/interviews", token=tok)
        out["qtoken"] = await http_get(port, f"/api/interviews?token={tok}")
        out["mk"] = await http_get(port, "/api/invites?role=general&name=%3Cb%3E%D8%B9%D9%84%DB%8C&minutes=10", "POST", tok)
        out["mkbad"] = await http_get(port, "/api/invites?role=nope", "POST", tok)
        out["trav"] = await http_get(port, "/api/interviews/..%2F..%2Fetc%2Fpasswd", token=tok)
        out["trav2"] = await http_get(port, "/api/interviews/../../x/report.md", token=tok)
        out["del_get"] = await http_get(port, "/api/interviews/abcdef123/delete", token=tok)
        srv.close()
        await srv.wait_closed()
        return out

    out = asyncio.run(main())
    assert out["page"][0] == 200 and "orb" in out["page"][1].decode() and "🎙" not in out["page"][1].decode()
    assert out["rec"][0] == 200
    assert {r["id"] for r in json.loads(out["roles"][1])} >= {"ai_engineer", "general"}
    assert json.loads(out["info"][1])["role"]["id"] == "ai_engineer"
    assert out["noauth"][0] == 401 and out["badtok"][0] == 401
    assert out["list"][0] == 200 and json.loads(out["list"][1]) == [] and out["qtoken"][0] == 200
    mk = json.loads(out["mk"][1])
    assert mk["url"].endswith("/interview?invite=" + mk["code"]) and out["mkbad"][0] == 400
    assert hub.store.invite(mk["code"])["name"] == "bعلی"  # markup characters stripped
    assert out["trav"][0] == 404 and out["trav2"][0] in (404, 401)
    assert out["del_get"][0] in (404, 405)
    assert clean_name('  a<b>"c\x00 \n d ') == "abc d"


# websocket client helpers (as in test_web_call)
import base64
import struct

from pvap.web.ws import accept_key


async def ws_connect(port, path):
    r, w = await asyncio.open_connection("127.0.0.1", port)
    key = base64.b64encode(os.urandom(16)).decode()
    w.write((f"GET {path} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
             f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    await w.drain()
    head = await r.readuntil(b"\r\n\r\n")
    assert b"101" in head.split(b"\r\n")[0] and accept_key(key).encode() in head
    return r, w


def wframe(op, payload):
    mask = os.urandom(4)
    n = len(payload)
    hdr = bytes([0x80 | op]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack("!H", n))
    return hdr + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


async def rframe(r):
    b0, b1 = await r.readexactly(2)
    n = b1 & 0x7F
    if n == 126:
        (n,) = struct.unpack("!H", await r.readexactly(2))
    elif n == 127:
        (n,) = struct.unpack("!Q", await r.readexactly(8))
    return b0 & 0x0F, await r.readexactly(n)


def test_ws_refusals(tmp_path) -> None:
    cfg, hub, server = make_hub(tmp_path, ScriptASR(["x"]))
    code = hub.store.create_invite("general")

    async def first(port, query):
        r, w = await ws_connect(port, "/ws?mode=interview&" + query)
        op, data = await rframe(r)
        w.close()
        return json.loads(data)

    async def main():
        srv = await asyncio.start_server(server.handle, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        res = {
            "noconsent": await first(port, "role=general&name=ab"),
            "badrole": await first(port, "role=zzz&name=ab&consent=1"),
            "badinv": await first(port, "invite=nonexistent1&consent=1"),
        }
        cfg.require_invite = True
        res["needinv"] = await first(port, "role=general&name=ab&consent=1")
        srv.close()
        await srv.wait_closed()
        return res

    res = asyncio.run(main())
    assert all(v["type"] == "error" for v in res.values()), res
    assert "موافقت" in res["noconsent"]["message"] and "لینک" in res["needinv"]["message"]
    assert hub.store.invite(code)["used_by"] is None


def test_interview_end_to_end_over_websocket(tmp_path) -> None:
    """A scripted candidate answers every question of a short role; the record is saved and scored."""
    plan = load_plans()["general"]
    answers = range(2 * plan.n_questions + 6)  # an upper bound on candidate turns
    asr = ScriptASR()
    cfg, hub, server = make_hub(tmp_path, asr)
    asr.hub = hub
    code = hub.store.create_invite("general", "سارا", 0)

    async def main():
        srv = await asyncio.start_server(server.handle, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        r, w = await ws_connect(port, f"/ws?mode=interview&invite={code}&consent=1&name=%D8%B3%D8%A7%D8%B1%D8%A7")
        msgs, audio = [], 0

        async def reader():
            nonlocal audio
            try:
                while True:
                    op, data = await rframe(r)
                    if op == 2:
                        audio += len(data)
                    elif op == 1:
                        msgs.append(json.loads(data))
                    elif op == 8:
                        return
            except (asyncio.IncompleteReadError, ConnectionError):
                return

        rt = asyncio.create_task(reader())
        silence = np.zeros(320, np.int16)

        # real-time pacing is needed by the session clock, so keep it simple: wait for the agent between turns
        async def wait_agent_idle(max_s=40):
            last = audio
            quiet = 0
            for _ in range(int(max_s / 0.1)):
                await asyncio.sleep(0.1)
                if audio == last and audio > 0:
                    quiet += 1
                    if quiet >= 8:
                        return
                else:
                    quiet = 0
                last = audio

        for _ in range(len(answers)):
            if any(m["type"] == "ended" for m in msgs):
                break
            await wait_agent_idle()
            if any(m["type"] == "ended" for m in msgs):
                break
            # real-time sends
            try:
                for chunk in (voice(1500), np.tile(silence, 60)):
                    for i in range(0, len(chunk), 320):
                        w.write(wframe(2, chunk[i:i + 320].tobytes()))
                        await w.drain()
                        await asyncio.sleep(0.02)
            except ConnectionError:  # the interview ended while we were still "talking"
                break
        await asyncio.wait_for(rt, 30)
        srv.close()
        await srv.wait_closed()
        return msgs, audio

    msgs, audio = asyncio.run(asyncio.wait_for(main(), 400))
    kinds = {m["type"] for m in msgs}
    assert {"hello", "agent", "progress", "ended"} <= kinds and audio > RATE * 2
    end = next(m for m in msgs if m["type"] == "ended")
    assert end["status"] == "completed", end
    for _ in range(100):
        rec = hub.store.load(end["id"])
        if rec and rec.get("evaluation"):
            break
        time.sleep(0.1)
    assert rec["name"] == "سارا" and rec["status"] == "completed"
    assert rec["evaluation"]["answered"] == plan.n_questions and rec["evaluation"]["method"] == "heuristic"
    assert hub.store.invite(code)["used_by"] == end["id"]
    # the candidate never receives scores
    assert not any("evaluation" in m or "overall" in m for m in msgs)
