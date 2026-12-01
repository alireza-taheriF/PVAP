"""Command line for the interviewer: roles, invitations, reports.

    python -m pvap.interview roles
    python -m pvap.interview check path/to/role.toml          # validate a role file
    python -m pvap.interview invite ai_engineer --name "علی" --minutes 20 [--data-dir DIR] [--base-url URL]
    python -m pvap.interview list
    python -m pvap.interview report <id>                      # Persian Markdown on stdout
    python -m pvap.interview token                            # the recruiter dashboard token
"""

from __future__ import annotations

import argparse
import sys

from pvap.interview.plan import load_plan, load_plans
from pvap.interview.report import STATUS_FA, render_report
from pvap.interview.store import Store


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pvap.interview", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="", help="interview data folder (default ~/.pvap/interviews)")
    ap.add_argument("--roles-dir", default="", help="extra role files")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("roles")
    c = sub.add_parser("check")
    c.add_argument("file")
    i = sub.add_parser("invite")
    i.add_argument("role")
    i.add_argument("--name", default="")
    i.add_argument("--minutes", type=int, default=0)
    i.add_argument("--base-url", default="http://localhost:8443")
    sub.add_parser("list")
    r = sub.add_parser("report")
    r.add_argument("id")
    sub.add_parser("token")
    a = ap.parse_args(argv)

    if a.cmd == "check":
        try:
            p = load_plan(a.file)
        except (ValueError, OSError) as exc:
            print(f"invalid: {exc}", file=sys.stderr)
            return 1
        print(f"ok: {p.id} — {p.title}: {p.n_questions} questions, {p.minutes} min")
        return 0
    plans = load_plans(a.roles_dir or None)
    if a.cmd == "roles":
        for p in plans.values():
            print(f"{p.id:18} {p.title}  ({p.n_questions} questions, {p.minutes} min)")
        return 0
    store = Store(a.data_dir or None)
    if a.cmd == "token":
        print(store.admin_token)
    elif a.cmd == "invite":
        if a.role not in plans:
            print(f"unknown role {a.role!r}; choose from {', '.join(plans)}", file=sys.stderr)
            return 1
        code = store.create_invite(a.role, a.name, a.minutes)
        print(f"{a.base_url.rstrip('/')}/interview?invite={code}")
    elif a.cmd == "list":
        for rec in store.list():
            score = f"{rec['overall']}/5" if rec.get("overall") is not None else "-"
            print(f"{rec['id']:14} {rec['name'] or '-':20} {rec['role_title']:24} "
                  f"{STATUS_FA.get(rec['status'], rec['status']):22} {score}")
    elif a.cmd == "report":
        rec = store.load(a.id)
        if rec is None:
            print("not found", file=sys.stderr)
            return 1
        print(render_report(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
