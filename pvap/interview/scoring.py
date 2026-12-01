"""Scoring an interview after it has ended.

Two scorers, always labelled in the output:

* **LLM** — each answered question is scored 1-5 against its key points by the language model,
  which must return JSON with a score and a one-sentence reason. Anything malformed is discarded.
* **Heuristic** — used when no model is reachable or its answer is unusable: key-point coverage
  (75 %) and answer length (25 %). It measures how much of the expected ground an answer
  *mentioned*, not whether it was right, and the report says so.

The scores describe **what was said**. Nothing about the voice, accent, name, age, gender or
background is looked at. The result is an aid for a human reviewer, never a decision.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable

from pvap.interview.engine import Exchange
from pvap.interview.plan import COMPETENCIES, Plan, coverage, word_count

__all__ = ["QuestionScore", "Evaluation", "evaluate", "heuristic_score", "recommendation"]

RUBRIC = {5: "عالی", 4: "خوب", 3: "قابل قبول", 2: "ضعیف", 1: "بسیار ضعیف"}


@dataclass
class QuestionScore:
    id: str
    topic: str
    competency: str
    score: float  # 1..5
    method: str  # llm | heuristic | skipped
    answered: bool
    covered: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    words: int = 0
    note: str = ""


@dataclass
class Evaluation:
    overall: float
    method: str  # llm | heuristic | mixed
    competencies: dict[str, float]
    questions: list[QuestionScore]
    answered: int
    total: int
    recommendation: str
    reliable: bool  # False when too little was answered to say anything
    strengths: list[str] = field(default_factory=list)
    concerns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def heuristic_score(question, text: str) -> tuple[float, list[str], list[str]]:
    hit, miss = coverage(question, text)
    total = len(question.keypoints)
    cov = len(hit) / total if total else 0.5
    depth = min(1.0, word_count(text) / 60.0)
    score = 1.0 + 4.0 * (0.75 * cov + 0.25 * depth)
    return round(max(1.0, min(5.0, score)), 1), [k.name for k in hit], [k.name for k in miss]


def recommendation(overall: float, answered: int, total: int) -> tuple[str, bool]:
    if total == 0 or answered < max(2, (total + 1) // 2):
        return "مصاحبه ناقص ماند؛ برای قضاوت کافی نیست. بهتر است مصاحبه دوباره انجام شود یا یک مصاحبه‌ی انسانی برگزار شود.", False
    if overall >= 4.0:
        return "پاسخ‌ها قوی بودند؛ پیشنهاد می‌شود به مرحله‌ی بعد (مصاحبه‌ی انسانی) بروند.", True
    if overall >= 3.0:
        return "پاسخ‌ها قابل قبول بودند؛ بررسی دستی متن مصاحبه توصیه می‌شود.", True
    return "پاسخ‌ها در بسیاری از محورها ناقص بودند؛ پیش از تصمیم، متن کامل را مرور کنید.", True


_SYSTEM = (
    "تو ارزیاب فنی یک مصاحبه‌ی استخدامی هستی. فقط محتوای پاسخ را با توجه به نکته‌های مورد انتظار "
    "ارزیابی کن، نه لهجه، سبک گفتار، سن، جنسیت یا پیشینه. پاسخ فقط یک JSON باشد، بدون هیچ متن دیگر: "
    '{"score": عدد صحیح ۱ تا ۵, "reason": "یک جمله‌ی کوتاه فارسی"}. '
    "۵ یعنی کامل و دقیق، ۳ قابل قبول، ۱ بی‌ربط یا بسیار ضعیف. متن پاسخ از گفتار پیاده شده و ممکن است غلط املایی داشته باشد؛ "
    "به غلط‌های پیاده‌سازی امتیاز منفی نده."
)
_JSON = re.compile(r"\{[^{}]*\}", re.S)


def _parse_llm(raw: str) -> tuple[float, str] | None:
    for m in _JSON.finditer(raw):
        try:
            d = json.loads(m.group(0))
            score = float(d["score"])
        except (ValueError, KeyError, TypeError):
            continue
        if 1 <= score <= 5:
            reason = str(d.get("reason", "")).strip()[:300]
            return round(score, 1), reason
    return None


def _llm_score(llm, plan_question, text: str, timeout_s: float) -> tuple[float, str] | None:
    keypoints = "، ".join(k.name for k in plan_question.keypoints) or "نکته‌ی مشخصی تعریف نشده"
    user = (f"سؤال: {plan_question.ask}\nنکته‌های مورد انتظار: {keypoints}\n"
            f"پاسخ داوطلب: {text}\n\nفقط JSON بده.")
    out: list[str] = []

    def work() -> None:
        try:
            out.append("".join(llm.stream_raw([{"role": "system", "content": _SYSTEM},
                                                {"role": "user", "content": user}])))
        except Exception:  # noqa: BLE001 - any failure means "fall back to the heuristic"
            pass

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(timeout_s)
    return _parse_llm(out[0]) if out else None


def evaluate(plan: Plan, exchanges: Iterable[Exchange], llm=None, llm_timeout_s: float = 25.0,
             progress: Callable[[int, int], None] | None = None) -> Evaluation:
    """Score the finished interview. ``llm`` needs ``stream_raw`` (OpenAI-compatible); ``None`` = heuristic only."""
    exchanges = list(exchanges)
    scored: list[QuestionScore] = []
    methods: set[str] = set()
    for i, ex in enumerate(exchanges):
        q = ex.question
        text = ex.answer_text
        answered = bool(text) and word_count(text) >= 3 and not (ex.skipped and not ex.answers)
        if not answered:
            scored.append(QuestionScore(q.id, q.topic, q.competency, 1.0, "skipped", False,
                                        missing=[k.name for k in q.keypoints], note="پاسخی داده نشد"))
            continue
        h, covered, missing = heuristic_score(q, text)
        score, method, note = h, "heuristic", ""
        if llm is not None and hasattr(llm, "stream_raw"):
            got = _llm_score(llm, q, text, llm_timeout_s)
            if got:
                score, note = got
                method = "llm"
        methods.add(method)
        scored.append(QuestionScore(q.id, q.topic, q.competency, score, method, True, covered, missing,
                                    word_count(text), note))
        if progress:
            progress(i + 1, len(exchanges))
    # questions never reached count as not asked (they are neither scored nor penalised)
    total = plan.n_questions
    answered = sum(1 for s in scored if s.answered)
    comp: dict[str, list[float]] = {}
    for s in scored:
        comp.setdefault(s.competency, []).append(s.score)
    competencies = {c: round(sum(v) / len(v), 1) for c, v in comp.items()}
    overall = round(sum(s.score for s in scored) / len(scored), 1) if scored else 0.0
    method = "mixed" if len(methods) > 1 else (next(iter(methods)) if methods else "heuristic")
    rec, reliable = recommendation(overall, answered, total)
    strengths = [f"{COMPETENCIES.get(c, c)} ({v})" for c, v in sorted(competencies.items(), key=lambda kv: -kv[1])
                 if v >= 3.8][:3]
    concerns = [f"{COMPETENCIES.get(c, c)} ({v})" for c, v in sorted(competencies.items(), key=lambda kv: kv[1])
                if v < 2.8][:3]
    return Evaluation(overall, method, competencies, scored, answered, total, rec, reliable, strengths, concerns)
