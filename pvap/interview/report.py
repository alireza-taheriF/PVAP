"""The recruiter's report: a Persian Markdown document built from a stored interview record."""

from __future__ import annotations

import time

from pvap.interview.plan import COMPETENCIES

__all__ = ["render_report", "STATUS_FA", "METHOD_FA"]

STATUS_FA = {
    "in_progress": "در حال انجام",
    "completed": "کامل شد",
    "ended_early": "داوطلب زودتر پایان داد",
    "time_up": "زمان تمام شد",
    "no_response": "پاسخی دریافت نشد",
    "disconnected": "ارتباط قطع شد",
}
METHOD_FA = {"llm": "مدل زبانی", "heuristic": "قاعده‌ای (پوشش نکته‌های کلیدی)", "mixed": "ترکیبی", "skipped": "بی‌پاسخ"}


def _fa(n: float | int | str) -> str:
    return str(n).translate(str.maketrans("0123456789.", "۰۱۲۳۴۵۶۷۸۹٫"))


def _time(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "—"


def _md(text: str) -> str:
    """Keep candidate text from being read as Markdown structure."""
    return " ".join(str(text).split()).replace("|", "\\|").replace("#", "＃").replace("`", "'")


def render_report(rec: dict) -> str:
    ev = rec.get("evaluation") or {}
    lines = [f"# گزارش مصاحبه — {_md(rec.get('name') or 'داوطلب')}", ""]
    lines += [
        f"- نقش: {_md(rec.get('role_title', ''))}",
        f"- تاریخ: {_time(rec.get('started'))}",
        f"- مدت: {_fa(round(rec.get('duration_s', 0) / 60, 1))} دقیقه",
        f"- وضعیت: {STATUS_FA.get(rec.get('status', ''), rec.get('status', ''))}",
        f"- شناسه: {rec.get('id', '')}",
        "",
        "> این گزارش را هوش مصنوعی از روی متن گفت‌وگو ساخته است. فقط محتوای پاسخ‌ها بررسی شده، نه صدا، لهجه یا مشخصات فردی. "
        "تصمیم نهایی باید توسط انسان گرفته شود.",
        "",
    ]
    if not ev:
        lines += ["## ارزیابی", "", "ارزیابی هنوز آماده نیست یا مصاحبه پاسخی نداشت.", ""]
    else:
        lines += ["## خلاصه", "",
                  f"- امتیاز کلی: **{_fa(ev['overall'])} از ۵**",
                  f"- روش امتیازدهی: {METHOD_FA.get(ev['method'], ev['method'])}",
                  f"- سؤال‌های پاسخ‌داده‌شده: {_fa(ev['answered'])} از {_fa(ev['total'])}",
                  f"- جمع‌بندی: {ev['recommendation']}", ""]
        if ev.get("method") != "llm":
            lines += ["> توجه: امتیازها بخشی یا کاملاً به‌صورت قاعده‌ای محاسبه شده‌اند؛ این روش می‌سنجد داوطلب "
                      "به چه اندازه از نکته‌های مورد انتظار را *نام برده*، نه اینکه درست گفته یا نه.", ""]
        if ev.get("strengths"):
            lines += ["**نقاط قوت:** " + _fa("، ".join(ev["strengths"])), ""]
        if ev.get("concerns"):
            lines += ["**نیازمند بررسی:** " + _fa("، ".join(ev["concerns"])), ""]
        lines += ["## شایستگی‌ها", "", "| شایستگی | امتیاز |", "|---|---|"]
        for c, v in ev["competencies"].items():
            lines.append(f"| {COMPETENCIES.get(c, c)} | {_fa(v)} |")
        lines += ["", "## سؤال به سؤال", ""]
        qs = {q["id"]: q for q in rec.get("questions", [])}
        for s in ev["questions"]:
            q = qs.get(s["id"], {})
            lines += [f"### {_md(s['topic'])} — {_fa(s['score'])} از ۵", "",
                      f"**سؤال:** {_md(q.get('ask', ''))}", ""]
            if s["answered"]:
                lines += [f"**پاسخ:** {_md(' '.join(q.get('answers', [])))}", ""]
                if s["covered"]:
                    lines.append("- نکته‌های پوشش‌داده‌شده: " + "، ".join(s["covered"]))
                if s["missing"]:
                    lines.append("- نکته‌های ذکرنشده: " + "، ".join(s["missing"]))
                if s["note"]:
                    lines.append(f"- توضیح ارزیاب: {_md(s['note'])}")
            else:
                lines.append("پاسخی ثبت نشد (رد شد یا زمان تمام شد).")
            lines.append("")
    cq = rec.get("candidate_questions") or []
    if cq:
        lines += ["## سؤال‌های داوطلب", ""]
        for q, a in cq:
            lines += [f"- **{_md(q)}** ← {_md(a)}"]
        lines.append("")
    lines += ["## متن کامل گفت‌وگو", ""]
    for t in rec.get("turns", []):
        if t.get("agent"):
            lines.append(f"- **مصاحبه‌گر:** {_md(t['agent'])}")
        if t.get("user"):
            lines.append(f"- **داوطلب:** {_md(t['user'])}")
    return "\n".join(lines) + "\n"
