"""Where interviews and invitations live: plain JSON files, one per interview.

Layout (``~/.pvap/interviews`` by default)::

    admin_token          recruiter dashboard token (created once, mode 0600)
    invites/<code>.json  who may interview, for which role, and whether the link was used
    records/<id>.json    transcript, answers, evaluation

Identifiers that reach the file system are validated, so a crafted id such as ``../../x`` can
never leave these folders. Writes are atomic (temp file + rename). Nothing is shared between
candidates: a new interview starts with no knowledge of any earlier one.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path

__all__ = ["Store", "valid_id"]

_ID = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def valid_id(value: str) -> bool:
    return bool(value) and bool(_ID.match(value))


class Store:
    def __init__(self, root: str | os.PathLike | None = None, admin_token: str = "") -> None:
        self.root = Path(root or Path.home() / ".pvap" / "interviews").expanduser()
        self.invites_dir = self.root / "invites"
        self.records_dir = self.root / "records"
        for d in (self.invites_dir, self.records_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.admin_token = admin_token or self._load_or_make_token()

    # ----------------------------------------------------------------- token
    def _load_or_make_token(self) -> str:
        path = self.root / "admin_token"
        if path.is_file():
            tok = path.read_text(encoding="utf-8").strip()
            if len(tok) >= 16:
                return tok
        tok = secrets.token_urlsafe(24)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(tok + "\n")
        return tok

    def check_token(self, given: str | None) -> bool:
        return bool(given) and hmac.compare_digest(str(given).encode(), self.admin_token.encode())

    # ----------------------------------------------------------------- files
    def _write(self, path: Path, data: dict) -> None:
        with self._lock:
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=1)
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

    def _read(self, path: Path) -> dict | None:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    # --------------------------------------------------------------- invites
    def create_invite(self, role: str, name: str = "", minutes: int = 0, note: str = "") -> str:
        code = secrets.token_urlsafe(9)
        self._write(self.invites_dir / f"{code}.json", {
            "code": code, "role": role, "name": name.strip()[:80], "minutes": int(minutes), "note": note[:200],
            "created": time.time(), "used_by": None,
        })
        return code

    def invite(self, code: str) -> dict | None:
        return self._read(self.invites_dir / f"{code}.json") if valid_id(code) else None

    def claim_invite(self, code: str, interview_id: str) -> dict | None:
        """Mark the invite used; ``None`` if it does not exist or was already used."""
        if not valid_id(code):
            return None
        with self._lock:
            inv = self.invite(code)
            if inv is None or inv.get("used_by"):
                return None
            inv["used_by"] = interview_id
            self._write(self.invites_dir / f"{code}.json", inv)
            return inv

    def release_invite(self, code: str, interview_id: str) -> None:
        """Give an invite back when the interview never really started (no answer was heard)."""
        with self._lock:
            inv = self.invite(code)
            if inv and inv.get("used_by") == interview_id:
                inv["used_by"] = None
                self._write(self.invites_dir / f"{code}.json", inv)

    def invites(self) -> list[dict]:
        out = [self._read(p) for p in self.invites_dir.glob("*.json")]
        return sorted((i for i in out if i), key=lambda i: -i.get("created", 0))

    # --------------------------------------------------------------- records
    @staticmethod
    def new_id() -> str:
        return secrets.token_urlsafe(9)

    def save(self, rec: dict) -> None:
        if not valid_id(rec.get("id", "")):
            raise ValueError("bad interview id")
        self._write(self.records_dir / f"{rec['id']}.json", rec)

    def load(self, interview_id: str) -> dict | None:
        return self._read(self.records_dir / f"{interview_id}.json") if valid_id(interview_id) else None

    def delete(self, interview_id: str) -> bool:
        """Remove a stored interview (a candidate's right to have their data erased)."""
        if not valid_id(interview_id):
            return False
        path = self.records_dir / f"{interview_id}.json"
        with self._lock:
            if not path.is_file():
                return False
            path.unlink()
            return True

    def list(self) -> list[dict]:
        """Summaries (no transcripts), newest first."""
        out = []
        for p in self.records_dir.glob("*.json"):
            r = self._read(p)
            if not r:
                continue
            ev = r.get("evaluation") or {}
            out.append({"id": r["id"], "name": r.get("name", ""), "role": r.get("role", ""),
                        "role_title": r.get("role_title", ""), "started": r.get("started"),
                        "status": r.get("status", ""), "duration_s": r.get("duration_s", 0),
                        "overall": ev.get("overall"), "method": ev.get("method"),
                        "answered": ev.get("answered"), "total": ev.get("total"),
                        "scored": bool(ev)})
        return sorted(out, key=lambda r: -(r.get("started") or 0))
