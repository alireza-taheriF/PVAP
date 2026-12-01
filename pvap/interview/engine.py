"""The interview state machine: what to say next, given what the candidate just said.

The engine is plain, deterministic Python. It decides the **action** (probe a
gap, move on, repeat, clarify, answer a candidate question, close) from the
plan and the candidate's words, so the interview always follows the plan, the
questions are always the ones written in it, and nothing depends on a language
model behaving. A language model is used only on top of the engine, to word the
short reaction to what the candidate said (:mod:`pvap.interview.phrase`).

Flow::

    GREETING ──ready──▶ QUESTIONS ──last question──▶ CANDIDATE_Q ──no more──▶ DONE
        ▲ not ready           │  probe / elaborate / repeat / clarify / skip
        └─────────────────────┘

* **probe** — when an answer leaves key points out and follow-ups remain, ask the
  follow-up for the first missing key point (a deepening question, never "you forgot").
* **elaborate** — a very short answer gets one request for detail.
* **skip** — "نمی‌دونم" is met kindly and the interview moves on.
* **repeat / clarify** — "دوباره بگید" repeats the question; "منظورتون چیه؟" gives the
  plain-words version from the plan.
"""

from __future__ import annotations

import random
import re
import threading
import time
from dataclasses import dataclass, field
from enum import Enum

from pvap.interview.plan import Keypoint, Plan, Question, coverage, normalize, word_count
from pvap.markup import mark

__all__ = ["InterviewEngine", "Decision", "Action", "Phase", "Exchange", "Level"]


class Phase(str, Enum):
    GREETING = "greeting"
    QUESTIONS = "questions"
    CANDIDATE_Q = "candidate_questions"
    DONE = "done"


class Action(str, Enum):
    START = "start"  # first question after the greeting
    WAIT = "wait"  # candidate is not ready yet
    NEXT = "next"  # ask the next question
    PROBE = "probe"  # follow-up on a missing key point
    ELABORATE = "elaborate"  # "tell me more"
    REPEAT = "repeat"
    CLARIFY = "clarify"
    SKIP = "skip"  # candidate does not know: move on kindly
    CANDIDATE_Q = "candidate_q"  # invite the candidate's own questions
    FAQ = "faq"  # answered a candidate question from the plan
    CLOSE = "close"


class Level(str, Enum):
    """How complete an answer looks (from length and key-point coverage)."""

    NONE = "none"  # no answer / "I don't know"
    SHORT = "short"
    OK = "ok"
    STRONG = "strong"


@dataclass
class Exchange:
    """One planned question with everything said about it."""

    question: Question
    asked: list[str] = field(default_factory=list)  # the question, then each follow-up
    answers: list[str] = field(default_factory=list)  # candidate answers, in order
    covered: set[str] = field(default_factory=set)  # key point names mentioned so far
    followups: int = 0
    hint_used: bool = False
    skipped: bool = False
    level: Level = Level.NONE

    @property
    def answer_text(self) -> str:
        return " ".join(self.answers).strip()


@dataclass
class Decision:
    action: Action
    level: Level = Level.NONE
    ack: str = ""  # spoken first (reaction); the phraser may reword it
    ack_stance: str = "warm"
    lead: str = ""  # bridge sentence between the reaction and the follow-up ("one more thing …")
    say: str = ""  # spoken verbatim after the reaction (question, follow-up, closing)
    say_stance: str = "curious"
    reword_ack: bool = False  # True when a language model may write the reaction
    answer: str = ""  # the candidate's latest answer (context for the reaction)
    question: str = ""  # the question it answers
    gap: str = ""  # name of the key point being probed
    finished: Exchange | None = None  # an exchange that is now complete

    def text(self) -> str:
        """Everything this decision says, with stance markers (rule-based reaction)."""
        parts = []
        if self.ack or self.lead:
            parts.append(mark(self.ack_stance, " ".join(x for x in (self.ack, self.lead) if x)))
        if self.say:
            parts.append(mark(self.say_stance, self.say))
        return " ".join(parts)


# ------------------------------------------------------------------ intents
def _squash(text: str) -> str:
    return normalize(text).replace(" ", "")


_END = ("تمومشکنیم", "تمومکنیم", "مصاحبهروتموم", "میخوامبرم", "نمیخوامادامهبدم", "پایانمصاحبه",
        "همینجاتموم", "دیگهکافیه", "دیگهادامهنمیدم")
_REPEAT = ("دوبارهبگید", "دوبارهبپرسید", "دوبارهبخونید", "سوالروتکرار", "سوالرودوباره", "تکرارکنید",
           "تکرارمیکنید", "تکرارشکنید", "یهباردیگه", "یکباردیگر", "نشنیدم", "متوجهنشدم", "متوجهسوالنشدم",
           "میشهتکرار", "میشهدوباره")
_CLARIFY = ("منظورتون", "منظورشما", "یعنیچی", "یعنیچه", "مثالبزنید", "میشهتوضیحبدید", "میشهتوضیح", "توضیحبدیدخواهشا",
            "کدومنوع", "چهنوع", "منظورازسوال")
_SKIP = ("نمیدونم", "نمیدانم", "اطلاعیندارم", "تجربهایندارم", "تجربهندارم", "بلدنیستم", "ردبشیم", "ردکنیم",
         "سوالبعدی", "بریمبعدی", "بریمسراغسوالبعدی", "نمیتونمجواببدم")
_SKIP_TOKENS = frozenset({"پاس"})
_NOT_READY = ("صبرکنید", "یهلحظه", "یکلحظه", "یهدقیقه", "هنوزآمادهنیستم", "آمادهنیستم", "چندلحظه", "یکدقیقه",
              "صبرکن")
_NO_PHRASES = ("سوالینداشتم", "سوالیندارم", "نهممنون", "همینبود", "چیزینداره", "همینجاتموم")
_NO_TOKENS = frozenset({"نه", "نخیر", "خیر", "ممنون", "مرسی", "کافیه", "ندارم", "سوال", "سوالی", "دیگه", "ممنونم"})


def _has(squashed: str, phrases: tuple[str, ...]) -> bool:
    return any(p in squashed for p in phrases)


class InterviewEngine:
    def __init__(self, plan: Plan, candidate_name: str = "", company: str = "", seed: int | None = None) -> None:
        self.plan = plan
        self.name = candidate_name.strip()
        self.company = company.strip()
        self.phase = Phase.GREETING
        self.exchanges: list[Exchange] = []
        self.index = -1  # index into plan.questions of the question being discussed
        self.status = "in_progress"  # completed | ended_early | time_up | no_response | disconnected
        self.candidate_questions: list[tuple[str, str]] = []  # (question, answer given)
        self.candidate_turns = 0
        self._rng = random.Random(seed)
        self.lock = threading.RLock()  # the language-model thread and the silence timer both drive the engine
        self._last: dict[str, str] = {}  # last phrase used per pool, to avoid repeating
        self.started_at = time.time()

    # ------------------------------------------------------------ helpers
    def _pick(self, pool: str, options: list[str]) -> str:
        choices = [o for o in options if o != self._last.get(pool)] or options
        choice = self._rng.choice(choices)
        self._last[pool] = choice
        return choice

    @property
    def current(self) -> Exchange | None:
        return self.exchanges[-1] if self.exchanges and self.phase == Phase.QUESTIONS else None

    @property
    def done(self) -> bool:
        return self.phase == Phase.DONE

    @property
    def progress(self) -> dict:
        """What the page shows: question number, total and topic."""
        total = self.plan.n_questions
        if self.phase == Phase.GREETING:
            return {"index": 0, "total": total, "topic": "شروع", "phase": self.phase.value}
        if self.phase == Phase.QUESTIONS and self.exchanges:
            q = self.exchanges[-1].question
            return {"index": self.index + 1, "total": total, "topic": q.topic, "phase": self.phase.value}
        done_index = total if self.phase in (Phase.CANDIDATE_Q, Phase.DONE) else 0
        topic = "سؤال‌های شما" if self.phase == Phase.CANDIDATE_Q else "پایان"
        return {"index": done_index, "total": total, "topic": topic, "phase": self.phase.value}

    # ------------------------------------------------------------ opening
    def opening(self) -> str:
        """Greeting, the AI/recording notice and the ready prompt (with stance markers)."""
        who = self.name or ""
        greet = self.plan.text("intro", "greeting", name=who, company=self.company or "این مجموعه")
        greet = re.sub(r"\s+،", "،", greet.replace("سلام ،", "سلام،")).replace("  ", " ")
        return " ".join([
            mark("cheerful", greet),
            mark("serious", self.plan.text("intro", "notice")),
            mark("warm", self.plan.text("intro", "ready")),
        ])

    # ------------------------------------------------------------ questions
    def _ask_next(self) -> tuple[str, Exchange | None]:
        """Advance to the next planned question; returns its text, or ``""`` if none are left."""
        if self.index + 1 >= self.plan.n_questions:
            return "", None
        self.index += 1
        q = self.plan.questions[self.index]
        ex = Exchange(question=q, asked=[q.ask])
        self.exchanges.append(ex)
        self.phase = Phase.QUESTIONS
        return q.ask, ex

    def _transition(self, next_index: int) -> str:
        """The bridge sentence before question ``next_index``."""
        if next_index == 0:
            return self._pick("start", ["خیلی خب، بریم سراغ اولین سؤال.", "باشه، شروع می‌کنیم.", "عالیه، بریم سراغ سؤال اول."])
        if next_index == self.plan.n_questions - 1 and self.plan.n_questions > 2:
            return "و اما آخرین سؤال."
        return self._pick("next", ["خب، بریم سراغ سؤال بعدی.", "خیلی خب، سؤال بعدی.", "باشه، حالا یه موضوع دیگه.",
                                   "ممنونم. بریم سراغ سؤال بعدی."])

    def _ack_for(self, level: Level) -> tuple[str, str]:
        if level == Level.STRONG:
            return self._pick("strong", ["عالی بود، ممنونم!", "خیلی خوب توضیح دادید، ممنونم.",
                                         "آفرین، نکته‌های خوبی گفتید.", "جالب بود، ممنونم!"]), "praise"
        if level == Level.OK:
            return self._pick("ok", ["ممنونم، متوجه شدم.", "باشه، ممنونم.", "خیلی خب، ممنونم از توضیحتون.",
                                     "ممنونم، واضح بود."]), "warm"
        return self._pick("weak", ["ممنونم از پاسخ‌تون.", "باشه، ممنونم."]), "encouraging"

    @staticmethod
    def _level(words: int, covered: int, total: int) -> Level:
        if words < 3:
            return Level.NONE
        cov = covered / total if total else 1.0
        if words < 10 or (cov == 0 and words < 25):
            return Level.SHORT
        if words >= 30 and cov >= 0.5:
            return Level.STRONG
        return Level.OK

    # ------------------------------------------------------------ main entry
    def on_candidate(self, text: str) -> Decision:
        """Decide what to say after the candidate's turn."""
        self.candidate_turns += 1
        squashed = _squash(text)
        words = word_count(text)
        if self.phase == Phase.DONE:
            return Decision(Action.CLOSE)
        if _has(squashed, _END) and words <= 14:
            return self._close("ended_early", self.plan.text("closing", "text"))
        if self.phase == Phase.GREETING:
            return self._on_greeting(text, squashed, words)
        if self.phase == Phase.CANDIDATE_Q:
            return self._on_candidate_question(text, squashed, words)
        return self._on_answer(text, squashed, words)

    # --- greeting
    def _on_greeting(self, text: str, squashed: str, words: int) -> Decision:
        tokens = set(normalize(text).split())
        if (_has(squashed, _NOT_READY) or (tokens and tokens <= {"نه", "نخیر", "هنوز", "خیر"})) and words <= 8:
            return Decision(Action.WAIT, say=self.plan.text("intro", "not_ready"), say_stance="reassuring")
        lead = self._transition(0)
        q_text, ex = self._ask_next()
        # a candidate who starts straight in with a long answer is introducing themselves: that answers question 1
        if words >= 18 and ex is not None:
            ex.answers.append(text)
            hit, _miss = coverage(ex.question, text)
            ex.covered |= {k.name for k in hit}
            return self._after_answer(ex, text, words)
        return Decision(Action.START, ack=lead, ack_stance="cheerful", say=q_text, say_stance="curious", question=q_text)

    # --- an answer
    def _on_answer(self, text: str, squashed: str, words: int) -> Decision:
        ex = self.exchanges[-1]
        q = ex.question
        last_asked = ex.asked[-1]
        if _has(squashed, _REPEAT) and words <= 14:
            return Decision(Action.REPEAT, say=last_asked, say_stance="curious", question=last_asked,
                            ack=self._pick("repeat", ["حتماً، دوباره می‌گم.", "باشه، تکرار می‌کنم.", "البته."]), ack_stance="warm")
        if _has(squashed, _CLARIFY) and words <= 18:
            if q.hint and not ex.hint_used:
                ex.hint_used = True
                return Decision(Action.CLARIFY, ack="حتماً، ساده‌ترش می‌کنم.", ack_stance="warm", say=q.hint,
                                say_stance="curious", question=q.ask)
            return Decision(Action.REPEAT, ack="باشه.", ack_stance="warm", say=last_asked, say_stance="curious",
                            question=last_asked)
        if (_has(squashed, _SKIP) or set(normalize(text).split()) & _SKIP_TOKENS) and words <= 12:
            ex.skipped = not ex.answers
            return self._advance(ex, Decision(
                Action.SKIP, level=Level.NONE,
                ack=self._pick("skip", ["اشکالی نداره، مهم نیست.", "مشکلی نیست، بریم جلو.", "باشه، اصلاً نگران نباشید."]),
                ack_stance="empathic"))
        ex.answers.append(text)
        hit, _miss = coverage(q, ex.answer_text)
        ex.covered = {k.name for k in hit}
        return self._after_answer(ex, text, words)

    def _after_answer(self, ex: Exchange, text: str, words: int) -> Decision:
        q = ex.question
        total_words = word_count(ex.answer_text)
        level = self._level(total_words, len(ex.covered), len(q.keypoints))
        ex.level = level
        missing = [k for k in q.keypoints if k.name not in ex.covered]
        # 1. a very short answer: ask for detail once
        if level in (Level.NONE, Level.SHORT) and words < 8 and ex.followups < max(1, q.max_followups):
            ex.followups += 1
            ask = self._pick("elab", ["ممکنه کمی بیشتر توضیح بدید؟", "اگه بتونید یه مثال واقعی هم بزنید، عالی می‌شه.",
                                      "می‌شه یه کم دقیق‌تر بگید؟"])
            ex.asked.append(ask)
            return Decision(Action.ELABORATE, level=level, ack=self._pick("elab_ack", ["ممنونم.", "باشه."]),
                            ack_stance="encouraging", say=ask, say_stance="encouraging", reword_ack=False,
                            answer=text, question=q.ask)
        # 2. missing key points and follow-ups left: a deepening question about the first gap
        probe = next((k for k in missing if k.followup), None)
        if probe and ex.followups < q.max_followups and level != Level.STRONG:
            ex.followups += 1
            lead = self._pick("probe", ["بذارید یه قدم جلوتر بریم.", "یه نکته‌ی دیگه هم بپرسم.",
                                        "اگه اجازه بدید یه کم بیشتر بپرسم."])
            ack, stance = self._ack_for(level)
            ex.asked.append(probe.followup)
            return Decision(Action.PROBE, level=level, ack=ack, lead=lead, ack_stance=stance,
                            say=probe.followup, say_stance="curious", reword_ack=True, answer=text,
                            question=q.ask, gap=probe.name)
        # 3. move on
        ack, stance = self._ack_for(level)
        return self._advance(ex, Decision(Action.NEXT, level=level, ack=ack, ack_stance=stance, reword_ack=True,
                                          answer=text, question=q.ask))

    def _advance(self, ex: Exchange, d: Decision) -> Decision:
        """Finish ``ex`` and fill ``d`` with the next question, or the invitation for the candidate's own questions."""
        d.finished = ex
        lead = self._transition(self.index + 1)
        q_text, _new = self._ask_next()
        if q_text:
            d.say, d.say_stance, d.question = f"{lead} {q_text}", "curious", q_text
            d.action = d.action if d.action == Action.SKIP else Action.NEXT
            return d
        self.phase = Phase.CANDIDATE_Q
        d.action = Action.CANDIDATE_Q if d.action != Action.SKIP else Action.SKIP
        d.say = self.plan.text("closing", "candidate_questions")
        d.say_stance = "warm"
        return d

    # --- the candidate's own questions
    def _on_candidate_question(self, text: str, squashed: str, words: int) -> Decision:
        tokens = set(normalize(text).split())
        if words <= 7 and (_has(squashed, _NO_PHRASES) or (tokens and tokens <= _NO_TOKENS)):
            return self._close("completed", " ".join([self.plan.text("closing", "no_more_questions"),
                                                      self.plan.text("closing", "text")]))
        answer = next((f.answer for f in self.plan.faq if f.matches(text)), "")
        if not answer:
            answer = "این رو بهتره مستقیم از تیم استخدام بپرسید؛ من اطلاعات دقیقی ندارم و نمی‌خوام حدس بزنم."
        self.candidate_questions.append((text, answer))
        if len(self.candidate_questions) >= 3:
            return self._close("completed", " ".join([answer, self.plan.text("closing", "text")]), lead_stance="reassuring")
        return Decision(Action.FAQ, say=f"{answer} سؤال دیگه‌ای هم دارید؟", say_stance="reassuring")

    # ------------------------------------------------------------ closing
    def _close(self, status: str, text: str, lead_stance: str = "warm") -> Decision:
        finished = self.exchanges[-1] if self.phase == Phase.QUESTIONS and self.exchanges else None
        self.status = status
        self.phase = Phase.DONE
        return Decision(Action.CLOSE, say=text, say_stance="farewell", ack_stance=lead_stance, finished=finished)

    def force_close(self, status: str = "time_up") -> str:
        """Close now (time limit, no response): the text to speak, with stance marker."""
        self.status = status
        self.phase = Phase.DONE
        if status == "no_response":
            return mark("apologetic", "متأسفانه صدایی از شما دریافت نکردم. هر وقت آماده بودید، دوباره وارد بشید. خداحافظ!")
        return mark("farewell", self.plan.text("closing", "time_up" if status == "time_up" else "text"))

    def abort(self, status: str = "disconnected") -> None:
        """The candidate left: keep what was said and mark the interview."""
        if self.phase != Phase.DONE:
            self.status = status
            self.phase = Phase.DONE

    # ------------------------------------------------------------ silence
    def nudge(self, level: int) -> str | None:
        """What to say after a long silence (levels 1-3); ``None`` = nothing to say.

        Level 3 in the middle of the interview treats the question as skipped and moves on, and
        returns the text for that (the engine state has already advanced).
        """
        if self.phase == Phase.GREETING:
            return {1: mark("warm", "صدای من رو می‌شنوید؟ هر وقت آماده بودید بگید شروع کنیم."),
                    2: mark("warm", "اگه صدام قطع و وصل می‌شه، لطفاً میکروفون و بلندگوتون رو چک کنید.")}.get(level)
        if self.phase == Phase.CANDIDATE_Q:
            return {1: mark("warm", "اگه سؤالی ندارید، همین‌جا تموم می‌کنیم.")}.get(level)
        if self.phase != Phase.QUESTIONS or not self.exchanges:
            return None
        ex = self.exchanges[-1]
        if level == 1:
            return mark("reassuring", "عجله‌ای نیست؛ اگه نیاز دارید فکر کنید، من منتظرم.")
        if level == 2:
            return mark("encouraging", "اگه دوست دارید سؤال رو دوباره بگم، یا بریم سراغ سؤال بعدی، فقط بگید.")
        if level == 3:
            ex.skipped = not ex.answers
            d = self._advance(ex, Decision(Action.SKIP, ack="اشکالی نداره، بریم سراغ ادامه.", ack_stance="empathic"))
            return d.text()
        return None

    # ------------------------------------------------------------ rollback
    def snapshot(self) -> dict:
        """Everything a decision can change, so it can be undone if the candidate never heard it."""
        ex = self.exchanges[-1] if self.exchanges else None
        return {
            "phase": self.phase, "index": self.index, "n": len(self.exchanges), "status": self.status,
            "turns": self.candidate_turns, "cq": len(self.candidate_questions),
            "ex": None if ex is None else (list(ex.asked), list(ex.answers), set(ex.covered), ex.followups,
                                           ex.hint_used, ex.skipped, ex.level),
        }

    def restore(self, snap: dict) -> None:
        """Undo the decision taken after ``snap``: the previous question is current again and open."""
        del self.exchanges[snap["n"]:]
        self.phase, self.index, self.status = snap["phase"], snap["index"], snap["status"]
        self.candidate_turns = snap["turns"]
        del self.candidate_questions[snap["cq"]:]
        if snap["ex"] is not None and self.exchanges:
            ex = self.exchanges[-1]
            ex.asked, ex.answers, ex.covered, ex.followups, ex.hint_used, ex.skipped, ex.level = (
                list(snap["ex"][0]), list(snap["ex"][1]), set(snap["ex"][2]), snap["ex"][3], snap["ex"][4],
                snap["ex"][5], snap["ex"][6])
