"""HTTP and WebSocket routes of the interview product (used by :class:`pvap.web.server.CallServer`).

======================================  ===========================================================
``GET  /interview``                     the candidate's page (the orb)
``GET  /recruiter``                     the recruiter's dashboard page
``GET  /api/interview/roles``           roles a candidate can pick
``GET  /api/interview/info``            ``?role=&invite=``: role details, invite check
``WS   /ws?mode=interview``             ``role, name, consent=1[, invite]``: the interview itself
``GET  /api/interviews``                (token) all interviews, newest first
``GET  /api/interviews/<id>``           (token) one record
``GET  /api/interviews/<id>/report.md`` (token) the Persian report
``POST /api/interviews/<id>/delete``    (token) erase a candidate's record
``GET  /api/invites``                   (token) invitations
``POST /api/invites``                   (token) ``?role=&name=&minutes=``: new single-use link
======================================  ===========================================================

The token is the recruiter's secret (``Authorization: Bearer …`` or ``?token=``). Candidates
cannot read anything back: the end screen shows no scores.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from urllib.parse import urlsplit

from pvap.config import Config
from pvap.interview.controller import InterviewRun
from pvap.interview.plan import Plan, load_plans
from pvap.interview.report import render_report
from pvap.interview.store import Store, valid_id
from pvap.web.ws import HttpRequest, WebSocket, http_response

__all__ = ["InterviewHub", "clean_name"]

log = logging.getLogger("pvap.interview")
STATIC = Path(__file__).parent / "static"
JSON = "application/json; charset=utf-8"
HTML = "text/html; charset=utf-8"
_CTRL = re.compile(r"[\x00-\x1f\x7f<>\"'`\\]")


def clean_name(name: str) -> str:
    return re.sub(r"\s+", " ", _CTRL.sub("", name or "")).strip()[:60]


class InterviewHub:
    max_concurrent = 3

    def __init__(self, cfg: Config, asr, tts, llm, store: Store | None = None,
                 plans: dict[str, Plan] | None = None) -> None:
        self.cfg, self.asr, self.tts, self.llm = cfg, asr, tts, llm
        self.store = store or Store(cfg.interviews_dir or None, cfg.admin_token)
        self.plans = plans if plans is not None else load_plans(cfg.roles_dir or None)
        self.active: dict[str, InterviewRun] = {}

    # ------------------------------------------------------------------ http
    def _json(self, obj, status: str = "200 OK") -> bytes:
        return http_response(status, json.dumps(obj, ensure_ascii=False).encode(), JSON)

    def _authorized(self, req: HttpRequest) -> bool:
        auth = req.headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else req.query.get("token", "")
        return self.store.check_token(token)

    def base_url(self, req: HttpRequest) -> str:
        if self.cfg.public_url:
            return self.cfg.public_url
        host = req.headers.get("host", "localhost")
        host = host if re.fullmatch(r"[A-Za-z0-9.\-:\[\]]+", host) else "localhost"
        return f"http://{host}"

    async def http(self, req: HttpRequest) -> bytes | None:
        """The response bytes for an interview route, or ``None`` if this is not one."""
        path = req.path
        if path == "/interview":
            return http_response("200 OK", (STATIC / "interview.html").read_bytes(), HTML)
        if path == "/recruiter":
            return http_response("200 OK", (STATIC / "recruiter.html").read_bytes(), HTML)
        if path == "/api/interview/roles":
            return self._json([p.summary() for p in self.plans.values()])
        if path == "/api/interview/info":
            return self._info(req)
        if not path.startswith(("/api/interviews", "/api/invites")):
            return None
        if not self._authorized(req):
            return self._json({"error": "unauthorized"}, "401 Unauthorized")
        if path == "/api/interviews":
            return self._json(self.store.list())
        if path == "/api/invites":
            if req.method == "POST":
                return self._new_invite(req)
            return self._json([self._invite_view(i, req) for i in self.store.invites()])
        m = re.fullmatch(r"/api/interviews/([^/]+)(/report\.md|/delete)?", path)
        if not m or not valid_id(m.group(1)):
            return self._json({"error": "not found"}, "404 Not Found")
        iid, tail = m.group(1), m.group(2)
        if tail == "/delete":
            if req.method != "POST":
                return self._json({"error": "use POST"}, "405 Method Not Allowed")
            if iid in self.active:
                return self._json({"error": "interview in progress"}, "409 Conflict")
            return self._json({"deleted": self.store.delete(iid)})
        rec = self.store.load(iid)
        if rec is None:
            return self._json({"error": "not found"}, "404 Not Found")
        if tail == "/report.md":
            return http_response("200 OK", render_report(rec).encode(), "text/markdown; charset=utf-8",
                                 {"Content-Disposition": f'attachment; filename="interview-{iid}.md"'})
        return self._json(rec)

    def _info(self, req: HttpRequest) -> bytes:
        q = req.query
        plan = self.plans.get(q.get("role", ""))
        out = {"company": self.cfg.company, "require_invite": self.cfg.require_invite,
               "roles": [p.summary() for p in self.plans.values()]}
        code = q.get("invite", "")
        if code:
            inv = self.store.invite(code)
            ok = bool(inv) and not inv.get("used_by")
            out["invite"] = {"valid": ok, "name": inv.get("name", "") if ok else "",
                             "role": inv.get("role", "") if ok else "",
                             "minutes": inv.get("minutes", 0) if ok else 0}
            if ok:
                plan = self.plans.get(inv["role"], plan)
        if plan:
            out["role"] = plan.summary()
        return self._json(out)

    def _new_invite(self, req: HttpRequest) -> bytes:
        q = req.query
        if q.get("role") not in self.plans:
            return self._json({"error": "unknown role"}, "400 Bad Request")
        try:
            minutes = max(0, min(120, int(q.get("minutes", "0") or 0)))
        except ValueError:
            return self._json({"error": "bad minutes"}, "400 Bad Request")
        code = self.store.create_invite(q["role"], clean_name(q.get("name", "")), minutes)
        return self._json({"code": code, "url": f"{self.base_url(req)}/interview?invite={code}"})

    def _invite_view(self, inv: dict, req: HttpRequest) -> dict:
        return {**inv, "url": f"{self.base_url(req)}/interview?invite={inv['code']}"}

    # -------------------------------------------------------------- websocket
    async def ws(self, ws: WebSocket, query: dict[str, str]) -> None:
        async def fail(msg: str, kind: str = "error") -> None:
            await ws.send_text(json.dumps({"type": kind, "message": msg}, ensure_ascii=False))
            await ws.close()

        if query.get("consent") != "1":
            return await fail("برای شروع باید با ضبط و ذخیره‌ی مصاحبه موافقت کنید.")
        code = query.get("invite", "")
        inv = None
        role_id, name, minutes = query.get("role", ""), clean_name(query.get("name", "")), 0
        if code:
            inv = self.store.invite(code)
            if inv is None or inv.get("used_by"):
                return await fail("این لینک دعوت معتبر نیست یا قبلاً استفاده شده است.")
            role_id, minutes = inv["role"], int(inv.get("minutes") or 0)
            name = name or inv.get("name", "")
        elif self.cfg.require_invite:
            return await fail("برای این مصاحبه به لینک دعوت نیاز دارید.")
        plan = self.plans.get(role_id)
        if plan is None:
            return await fail("نقش انتخاب‌شده وجود ندارد.")
        if len(self.active) >= self.max_concurrent:
            return await fail("ظرفیت مصاحبه‌ها الان پر است. چند دقیقه‌ی دیگر دوباره تلاش کنید.", "busy")
        if minutes:
            plan = plan.for_minutes(minutes)
        run = InterviewRun(ws, plan, self.store, self.asr, self.tts, self.llm, name=name,
                           company=self.cfg.company, invite=code, endpoint_ms=self.cfg.interview_endpoint_ms,
                           max_minutes=self.cfg.max_minutes)
        if code and self.store.claim_invite(code, run.id) is None:
            return await fail("این لینک دعوت قبلاً استفاده شده است.")
        self.active[run.id] = run
        log.info("interview %s started: role=%s", run.id, plan.id)
        try:
            await run.run()
        finally:
            self.active.pop(run.id, None)
            log.info("interview %s ended: %s", run.id, run.engine.status)
