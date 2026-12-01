"""Stance markers: telling the voice *how* to say a piece of text.

A language model, or the interview engine, can put a marker in the text it
streams: ``⟦praise⟧ عالی بود! ⟦curious⟧ حالا بگید چطور …``. The call session
strips the markers and gives each sentence the stance that is in force. The
names are Ava's speaking stances (``warm``, ``curious``, ``praise``,
``empathic`` …; see :mod:`ava_voice.tts.stance`).
"""

from __future__ import annotations

import re

__all__ = ["STANCE_MARK", "mark", "split_marked", "strip_marks", "split_sentences"]

STANCE_MARK = re.compile(r"⟦([a-z_]+)⟧")

_SENTENCE_END = re.compile(r"([.!?؟؛\n]|…)\s*")
_SOFT_BREAK = re.compile(r"(،)\s*")


def mark(stance: str | None, text: str) -> str:
    """Prefix ``text`` with a stance marker (no-op without a stance)."""
    return f"⟦{stance}⟧{text}" if stance else text


def split_marked(text: str, current: str | None = None) -> list[tuple[str | None, str]]:
    """Cut ``text`` at stance markers into ``[(stance, text)]``, markers removed.

    A stance stays in force until the next marker, and ``current`` is the one in
    force at the start. Empty segments are dropped, so marker-only input yields
    ``[]``.
    """
    parts = STANCE_MARK.split(text)
    out: list[tuple[str | None, str]] = []
    stance = current
    for i, part in enumerate(parts):
        if i % 2:
            stance = part
        elif part.strip():
            out.append((stance, part.strip()))
    return out


def strip_marks(text: str) -> str:
    """``text`` without markers (what the caller reads in a transcript)."""
    return re.sub(r"\s+", " ", STANCE_MARK.sub(" ", text)).strip()


def split_sentences(buffer: str, min_chars: int = 12) -> tuple[list[str], str]:
    """Cut complete sentences off the front of a streaming text buffer.

    Hard breaks (``. ! ? ؟ ؛ …``) always cut; a Persian comma cuts only once
    the pending chunk is long enough to be worth synthesizing on its own.
    Returns ``(ready_chunks, remainder)``.
    """
    out: list[str] = []
    while True:
        m = _SENTENCE_END.search(buffer)
        soft = _SOFT_BREAK.search(buffer)
        if soft and (not m or soft.start() < m.start()) and soft.start() >= min_chars:
            m = soft
        if not m:
            return out, buffer
        chunk = buffer[: m.end()].strip()
        buffer = buffer[m.end() :]
        if chunk:
            out.append(chunk)
