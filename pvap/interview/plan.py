"""Interview plans: roles, questions and the key points a good answer covers.

A **plan** is a TOML file (see ``roles/ai_engineer.toml``). Its questions are
spoken exactly as written, so the wording and the Persian pronunciation of
each one can be checked in advance. Each question lists **key points**: ideas
a good answer usually touches, with the words (Persian and English) that show
the candidate mentioned them, and a follow-up question for when they did not.
The engine uses them to decide whether to probe or move on; the scorer uses
them as the rubric.

Matching is deliberately forgiving about Persian spelling (Arabic letters,
half-spaces, digits, spaces inside compound words) and strict about short
keywords, which must match a whole word, so that "کی" does not fire inside
"کیفیت".
"""

from __future__ import annotations

import os
import re
import tomllib
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

__all__ = [
    "Keypoint", "Question", "Faq", "Plan", "load_plan", "load_plans", "normalize", "coverage", "word_count",
    "COMPETENCIES", "BUILTIN_DIR",
]

BUILTIN_DIR = Path(__file__).parent / "roles"

#: Display names of the competencies used by the built-in roles.
COMPETENCIES = {
    "communication": "ارتباط و بیان",
    "fundamentals": "مبانی فنی",
    "llm": "مدل‌های زبانی",
    "engineering": "مهندسی و استقرار",
    "problem_solving": "حل مسئله",
    "ownership": "مسئولیت‌پذیری و رشد",
}

_FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_CHAR_MAP = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "أ": "ا", "إ": "ا", "ؤ": "و", "ئ": "ی"})
_STRIP = re.compile(r"[‌‍‎‏ـً-ٰٟ]")  # ZWNJ, marks, tatweel, harakat
_NONWORD = re.compile(r"[^\w\s]|_", re.UNICODE)


def normalize(text: str) -> str:
    """Lower-case, unify Arabic/Persian letters and digits, drop half-spaces and punctuation."""
    t = unicodedata.normalize("NFKC", text).translate(_CHAR_MAP).translate(_FA_DIGITS).lower()
    t = _STRIP.sub("", t)
    t = _NONWORD.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def word_count(text: str) -> int:
    return len(normalize(text).split())


@dataclass(frozen=True)
class Keypoint:
    name: str
    keywords: tuple[str, ...]
    followup: str

    def matches(self, norm_text: str, tokens: frozenset[str], squashed: str) -> bool:
        for kw in self.keywords:
            k = normalize(kw)
            if not k:
                continue
            if len(k) <= 3 and " " not in k:
                if k in tokens:  # short keywords must be a whole word
                    return True
            elif k.replace(" ", "") in squashed:
                return True
        return False


@dataclass(frozen=True)
class Question:
    id: str
    topic: str
    competency: str
    ask: str
    hint: str = ""
    core: bool = True
    minutes: int = 3
    max_followups: int = 1
    keypoints: tuple[Keypoint, ...] = ()


@dataclass(frozen=True)
class Faq:
    keywords: tuple[str, ...]
    answer: str

    def matches(self, text: str) -> bool:
        norm = normalize(text)
        squashed = norm.replace(" ", "")
        return any(normalize(k).replace(" ", "") in squashed for k in self.keywords if normalize(k))


@dataclass(frozen=True)
class Plan:
    id: str
    title: str
    english: str
    description: str
    minutes: int
    intro: dict[str, str]
    closing: dict[str, str]
    faq: tuple[Faq, ...]
    questions: tuple[Question, ...]
    source: str = ""

    def for_minutes(self, minutes: int) -> "Plan":
        """The plan shortened to about ``minutes``: core questions first, in their original order."""
        if minutes <= 0 or sum(q.minutes for q in self.questions) <= minutes:
            return replace(self, minutes=minutes or self.minutes) if minutes else self
        chosen: set[str] = set()
        used = 0
        for pool in (True, False):  # core questions, then the optional ones
            for q in self.questions:
                if q.core == pool and (used + q.minutes <= minutes or not chosen):
                    chosen.add(q.id)
                    used += q.minutes
        return replace(self, minutes=minutes, questions=tuple(q for q in self.questions if q.id in chosen))

    def text(self, section: str, key: str, **values: str) -> str:
        """A fixed phrase from ``intro`` or ``closing`` with ``{name}``, ``{company}`` … filled in."""
        src = self.intro if section == "intro" else self.closing
        raw = src.get(key, "")
        defaults = {"title": self.title, "minutes": str(self.minutes), "name": "", "company": ""}
        defaults.update(values)
        return re.sub(r"\{(\w+)\}", lambda m: defaults.get(m.group(1), m.group(0)), raw)

    @property
    def n_questions(self) -> int:
        return len(self.questions)

    def question(self, qid: str) -> Question | None:
        return next((q for q in self.questions if q.id == qid), None)

    def summary(self) -> dict:
        return {"id": self.id, "title": self.title, "english": self.english, "description": self.description,
                "minutes": self.minutes, "questions": self.n_questions}


def coverage(question: Question, text: str) -> tuple[list[Keypoint], list[Keypoint]]:
    """Split the question's key points into ``(mentioned, not mentioned)`` for ``text``."""
    norm = normalize(text)
    tokens = frozenset(norm.split())
    squashed = norm.replace(" ", "")
    hit, miss = [], []
    for kp in question.keypoints:
        (hit if kp.matches(norm, tokens, squashed) else miss).append(kp)
    return hit, miss


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _check(cond: bool, path: str, msg: str) -> None:
    if not cond:
        raise ValueError(f"{path}: {msg}")


def load_plan(path: str | os.PathLike) -> Plan:
    p = Path(path)
    d = tomllib.loads(p.read_text(encoding="utf-8"))
    role = d.get("role", {})
    _check(bool(role.get("id")) and bool(role.get("title")), str(p), "[role] needs id and title")
    _check(re.fullmatch(r"[A-Za-z0-9_-]{1,40}", role["id"]) is not None, str(p), "role id must be letters, digits, - or _")
    questions = []
    seen: set[str] = set()
    for i, q in enumerate(d.get("question", [])):
        _check(bool(q.get("id")) and bool(q.get("ask")), str(p), f"question #{i + 1} needs id and ask")
        _check(q["id"] not in seen, str(p), f"duplicate question id {q['id']!r}")
        seen.add(q["id"])
        kps = tuple(
            Keypoint(k["name"], tuple(k.get("keywords", ())), k.get("followup", ""))
            for k in q.get("keypoint", [])
        )
        questions.append(Question(
            id=q["id"], topic=q.get("topic", q["id"]), competency=q.get("competency", "fundamentals"),
            ask=q["ask"], hint=q.get("hint", ""), core=bool(q.get("core", True)), minutes=int(q.get("minutes", 3)),
            max_followups=int(q.get("max_followups", 1)), keypoints=kps,
        ))
    _check(bool(questions), str(p), "at least one [[question]] is required")
    intro, closing = d.get("intro", {}), d.get("closing", {})
    for key in ("greeting", "notice", "ready"):
        _check(bool(intro.get(key)), str(p), f"[intro] needs {key}")
    for key in ("text", "time_up", "candidate_questions", "no_more_questions"):
        _check(bool(closing.get(key)), str(p), f"[closing] needs {key}")
    faq = tuple(Faq(tuple(f.get("keywords", ())), f["answer"]) for f in d.get("faq", []) if f.get("answer"))
    return Plan(
        id=role["id"], title=role["title"], english=role.get("english", ""), description=role.get("description", ""),
        minutes=int(role.get("minutes", sum(q.minutes for q in questions))), intro=dict(intro), closing=dict(closing),
        faq=faq, questions=tuple(questions), source=str(p),
    )


def load_plans(extra_dir: str | os.PathLike | None = None) -> dict[str, Plan]:
    """Built-in roles plus ``*.toml`` in ``extra_dir`` (which may replace a built-in one by id)."""
    plans: dict[str, Plan] = {}
    for folder in (BUILTIN_DIR, Path(extra_dir) if extra_dir else None):
        if folder and folder.is_dir():
            for f in sorted(folder.glob("*.toml")):
                plan = load_plan(f)
                plans[plan.id] = plan
    return plans
