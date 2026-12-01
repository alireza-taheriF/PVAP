"""The "language model" the dialog session talks to during an interview.

:class:`InterviewLLM` looks like any other LLM backend to :class:`~pvap.dialog.session.CallSession`
(``stream(history)`` yields text), but the decision about *what to say* is made by
:class:`~pvap.interview.engine.InterviewEngine`. The real model is used for one small thing:
writing a one-sentence reaction to what the candidate just said. Its output is validated
(short, Persian, one or two sentences, no question, no digits, no markup); anything else is
replaced with the engine's own fixed reaction, so a misbehaving model can never derail the interview.

Because the session may cancel a reply when the candidate keeps talking, :class:`InterviewLLM`
also undoes decisions the candidate never heard (see :meth:`heard`).
"""

from __future__ import annotations

import re
import threading
from typing import Iterator

from pvap.interview.engine import Action, Decision, InterviewEngine
from pvap.interview.plan import normalize, word_count
from pvap.markup import mark, split_marked

__all__ = ["InterviewLLM", "valid_reaction"]

_PERSIAN = re.compile(r"[؀-ۿ]")
_LATIN = re.compile(r"[A-Za-z]")
_BAD = re.compile(r"[\d۰-۹?؟⟦⟧*#_`<>\[\]{}]|http")
_BANNED = ("نمره", "امتیاز", "استخدام", "رد شد", "قبول", "پذیرفته", "اشتباه", "غلط", "نادرست", "درست نیست", "ضعیف")
_SYSTEM = (
    "تو مصاحبه‌گر فارسی‌زبانِ گرم و حرفه‌ای هستی. داوطلب همین الان به یک سؤال جواب داد. "
    "فقط یک جمله‌ی کوتاه (حداکثر ۱۵ کلمه) بنویس که نشان بدهد حرفش را شنیده‌ای؛ یکی از نکته‌هایی که واقعاً گفت را به‌طور مشخص "
    "نام ببر. هیچ سؤالی نپرس، قضاوت یا نمره نده، وعده‌ی استخدام نده و درباره‌ی درست یا غلط بودن حرف نظر نده. "
    "اعداد، فهرست، ایموجی و کلمات انگلیسی ننویس. فقط همان یک جمله را بنویس."
)


def valid_reaction(text: str) -> bool:
    """True if ``text`` is a safe, speakable one-sentence reaction."""
    t = text.strip()
    if not t or _BAD.search(t) or _LATIN.search(t) or not _PERSIAN.search(t):
        return False
    if word_count(t) > 18 or word_count(t) < 2:
        return False
    if len(re.findall(r"[.!؛]", t.rstrip(".!"))) >= 1:  # more than one sentence
        return False
    return not any(b in normalize(t) for b in _BANNED)


class InterviewLLM:
    name = "interview-engine"

    def __init__(self, engine: InterviewEngine, llm=None, react_timeout_s: float = 2.5) -> None:
        self.engine = engine
        self.llm = llm
        self.react_timeout_s = react_timeout_s
        self.decisions: list[Decision] = []
        self._pending: tuple[dict, str, Decision] | None = None  # (snapshot before, candidate text, decision)
        self._heard: set[str] = set()
        self._lock = threading.Lock()
        self.rewritten = 0

    # --------------------------------------------------------- heard tracking
    def heard(self, text: str) -> None:
        """Record that ``text`` started playing (called from the session's ``chunk`` event)."""
        with self._lock:
            self._heard.add(normalize(text))

    def _was_heard(self, spoken: str) -> bool:
        """True if playback of ``spoken``'s first sentence started."""
        first = normalize(re.split(r"(?<=[.!?؟])\s", spoken.strip())[0])[:24]
        if not first:
            return True
        with self._lock:
            return any(h.startswith(first) or first.startswith(h[:24]) for h in self._heard if h)

    # ---------------------------------------------------------------- stream
    def opening(self) -> str:
        return self.engine.opening()

    def stream(self, messages) -> Iterator[str]:
        text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "").strip()
        for i, word in enumerate(self._respond(text).split(" ")):  # word by word, as a model would stream
            yield word if i == 0 else " " + word

    def stream_raw(self, messages) -> Iterator[str]:
        return self.stream(messages)

    def _respond(self, text: str) -> str:
        eng = self.engine
        with eng.lock:
            prior = self._pending
            if prior is not None:
                snap, prev_text, prev = prior
                said = prev.say or prev.ack
                if said and not self._was_heard(prev.ack or prev.say):
                    # nothing of the last reply reached the candidate: they kept talking. Undo it and
                    # answer the whole thing at once.
                    eng.restore(snap)
                    n_new, n_old = normalize(text), normalize(prev_text)
                    text = text if n_old and n_old in n_new else f"{prev_text} {text}".strip()
                    self.decisions.pop() if self.decisions and self.decisions[-1] is prev else None
                elif prev.say and prev.question and not self._was_heard(prev.question) and word_count(text) < 12:
                    # the candidate heard the reaction but cut in before the question itself
                    self._pending = None
                    q = prev.question
                    return " ".join([mark("warm", "ببخشید، سؤال رو دوباره می‌پرسم."), mark("curious", q)])
            self._heard.clear()
            snap = eng.snapshot()
            decision = eng.on_candidate(text)
            self._pending = (snap, text, decision)
            self.decisions.append(decision)
        if decision.reword_ack and decision.ack and self.llm is not None:
            new = self._reaction(decision)
            if new:
                decision.ack = new
                self.rewritten += 1
        return decision.text()

    # -------------------------------------------------------------- reaction
    def _reaction(self, d: Decision) -> str | None:
        if not hasattr(self.llm, "stream_raw") or not d.answer or word_count(d.answer) < 6:
            return None
        user = f"سؤال: {d.question}\nپاسخ داوطلب: {d.answer[-700:]}\n\nیک جمله‌ی واکنش:"
        out: list[str] = []

        def work() -> None:
            try:
                out.append("".join(self.llm.stream_raw([{"role": "system", "content": _SYSTEM},
                                                         {"role": "user", "content": user}])))
            except Exception:  # noqa: BLE001 - the fixed reaction is the fallback
                pass

        t = threading.Thread(target=work, daemon=True)
        t.start()
        t.join(self.react_timeout_s)
        if not out:
            return None
        line = " ".join(out[0].strip().split()).strip("\"'«»")
        line = " ".join(seg for _st, seg in split_marked(line))
        if not valid_reaction(line):
            return None
        return line if line[-1] in ".!؟" else line + "."
