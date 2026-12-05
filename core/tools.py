"""The agent's tools = real backend functions that read/write the database.
The AI agent can only claim something happened after one of these returns a result."""
import inspect
import json
from datetime import date, timedelta

from . import db, ml_service, scheduler


# ───────────────────────── helpers ─────────────────────────
def _err(msg):
    return {"status": "error", "message": msg}


def _done_minutes(subject_id):
    r = db.query("SELECT COALESCE(SUM(minutes),0) AS m FROM sessions "
                 "WHERE subject_id=? AND status='done' AND kind='study'", (subject_id,))
    return r[0]["m"]


def _mark_overdue(today):
    """Pending sessions from past days count as missed."""
    db.execute("UPDATE sessions SET status='missed' WHERE status='pending' AND date<?", (today.isoformat(),))


def compute_priorities(today=None):
    """Runs the ML model for every subject using up-to-date progress."""
    today = today or date.today()
    out = []
    for s in db.query("SELECT * FROM subjects ORDER BY exam_date"):
        exam = date.fromisoformat(s["exam_date"])
        days = (exam - today).days
        done = _done_minutes(s["id"])
        completion = min(100.0, 100.0 * done / s["total_minutes"]) if s["total_minutes"] else 0.0
        pred = ml_service.predict_priority(s["difficulty"], max(days, 1), s["quiz_score"], completion, s["importance"])
        out.append({
            "subject_id": s["id"], "name": s["name"], "priority": pred["label"], "score": pred["score"],
            "exam_date": s["exam_date"], "days_left": days, "completion_pct": round(completion, 1),
            "remaining_minutes": max(s["total_minutes"] - done, 0),
        })
    return out


def _build_plan(start, today, daily_hours, used):
    subs, warnings = [], []
    for p in compute_priorities(today):
        exam = date.fromisoformat(p["exam_date"])
        if exam <= today:
            warnings.append(f"{p['name']}: exam date has passed or is today, so it was not scheduled.")
            continue
        subs.append({"id": p["subject_id"], "name": p["name"], "exam_date": exam,
                     "remaining_minutes": p["remaining_minutes"], "weight": 0.5 + p["score"]})
    sessions, w = scheduler.generate_plan(subs, daily_hours, start, used)
    return sessions, warnings + w


def _names():
    return {s["id"]: s["name"] for s in db.query("SELECT id,name FROM subjects")}


def _insert(sessions):
    db.execute_many("INSERT INTO sessions(subject_id,date,minutes,kind,status) VALUES(?,?,?,?,'pending')",
                    [(s["subject_id"], s["date"].isoformat() if hasattr(s["date"], "isoformat") else s["date"],
                      s["minutes"], s["kind"]) for s in sessions])


def _preview(sessions, names, days=5):
    by_day = {}
    for s in sessions:
        by_day.setdefault(str(s["date"]), []).append(f"{names[s['subject_id']]} {s['minutes']}min ({s['kind']})")
    return [f"{d}: " + ", ".join(v) for d, v in sorted(by_day.items())[:days]]


# ───────────────────────── Tool 1: add_subject ─────────────────────────
def add_subject(name, difficulty=3, exam_date=None, days_until_exam=None, importance=3, quiz_score=50, _today=None):
    today = _today or date.today()
    name = (name or "").strip()
    if not name:
        return _err("Subject name is required.")
    if difficulty is None:
        difficulty = 3
    if importance is None:
        importance = 3
    if quiz_score is None:
        quiz_score = 50
    try:
        if exam_date:
            d = date.fromisoformat(str(exam_date)[:10])
        elif days_until_exam is not None:
            d = today + timedelta(days=int(days_until_exam))
        else:
            return _err("Please give an exam_date (YYYY-MM-DD) or days_until_exam.")
        difficulty, importance, quiz_score = int(difficulty), int(importance), float(quiz_score)
    except (ValueError, TypeError):
        return _err("Invalid date or number.")
    if d <= today:
        return _err("The exam date must be in the future.")
    if not (1 <= difficulty <= 5 and 1 <= importance <= 5 and 0 <= quiz_score <= 100):
        return _err("difficulty and importance must be 1-5; quiz_score 0-100.")
    total = scheduler.total_minutes_for(difficulty)
    existing = db.query("SELECT id FROM subjects WHERE lower(name)=lower(?)", (name,))
    if existing:
        db.execute("UPDATE subjects SET difficulty=?,importance=?,exam_date=?,quiz_score=?,total_minutes=? WHERE id=?",
                   (difficulty, importance, d.isoformat(), quiz_score, total, existing[0]["id"]))
        action = "updated"
    else:
        db.execute("INSERT INTO subjects(name,difficulty,importance,exam_date,quiz_score,total_minutes) VALUES(?,?,?,?,?,?)",
                   (name, difficulty, importance, d.isoformat(), quiz_score, total))
        action = "added"
    return {"status": "ok", "action": action, "subject": name, "difficulty": difficulty,
            "exam_date": d.isoformat(), "study_minutes_needed": total}


# ───────────────────────── Tool 2: get_priorities (ML) ─────────────────────────
def get_priorities(_today=None):
    if not db.query("SELECT id FROM subjects LIMIT 1"):
        return _err("No subjects yet.")
    return {"status": "ok", "priorities": sorted(compute_priorities(_today), key=lambda p: -p["score"])}


# ───────────────────────── Tool 3: create_study_plan ─────────────────────────
def create_study_plan(daily_hours=None, _today=None):
    today = _today or date.today()
    if not db.query("SELECT id FROM subjects LIMIT 1"):
        return _err("No subjects yet. Add subjects (with exam dates) first.")
    if daily_hours is not None:
        try:
            daily_hours = float(daily_hours)
        except (ValueError, TypeError):
            return _err("daily_hours must be a number.")
        if not 0.5 <= daily_hours <= 12:
            return _err("daily_hours must be between 0.5 and 12.")
        db.set_setting("daily_hours", daily_hours)
    dh = float(db.get_setting("daily_hours", 4))
    _mark_overdue(today)
    db.execute("DELETE FROM sessions WHERE status='pending' AND date>=?", (today.isoformat(),))
    used_today = db.query("SELECT COALESCE(SUM(minutes),0) AS m FROM sessions WHERE date=? AND status='done'",
                          (today.isoformat(),))[0]["m"]
    sessions, warnings = _build_plan(today, today, dh, {today: used_today})
    _insert(sessions)
    names = _names()
    per_subject = {}
    for s in sessions:
        per_subject[names[s["subject_id"]]] = per_subject.get(names[s["subject_id"]], 0) + s["minutes"]
    return {"status": "ok", "daily_hours": dh, "sessions_created": len(sessions),
            "total_minutes": sum(s["minutes"] for s in sessions), "minutes_per_subject": per_subject,
            "priorities": [{"subject": p["name"], "priority": p["priority"]} for p in compute_priorities(today)],
            "warnings": warnings, "preview": _preview(sessions, names)}


# ───────────────────────── Tool 4: track_progress ─────────────────────────
def track_progress(action="summary", session_id=None, subject=None, _today=None):
    today = _today or date.today()
    _mark_overdue(today)
    updated = None
    if action in ("complete", "missed"):
        if session_id is None and subject:
            subj_clean = subject.strip()
            r = db.query("SELECT s.id FROM sessions s JOIN subjects u ON u.id=s.subject_id "
                         "WHERE lower(u.name)=lower(?) AND s.date=? AND s.status='pending' ORDER BY s.id LIMIT 1",
                         (subj_clean, today.isoformat()))
            if not r:
                r = db.query("SELECT s.id FROM sessions s JOIN subjects u ON u.id=s.subject_id "
                             "WHERE lower(u.name) LIKE lower(?) AND s.date=? AND s.status='pending' ORDER BY s.id LIMIT 1",
                             (f"%{subj_clean}%", today.isoformat()))
            if not r and action == "missed":
                # Fallback to next upcoming pending session for that subject if today has none
                r = db.query("SELECT s.id FROM sessions s JOIN subjects u ON u.id=s.subject_id "
                             "WHERE lower(u.name) LIKE lower(?) AND s.date>=? AND s.status='pending' ORDER BY s.date, s.id LIMIT 1",
                             (f"%{subj_clean}%", today.isoformat()))
            session_id = r[0]["id"] if r else None
        if session_id is None:
            today_pending = db.query("SELECT s.id, u.name AS subject, s.minutes, s.kind FROM sessions s "
                                     "JOIN subjects u ON u.id=s.subject_id WHERE s.date=? AND s.status='pending' ORDER BY s.id",
                                     (today.isoformat(),))
            hint = f" Today's pending sessions: {today_pending}" if today_pending else " There are no pending sessions today."
            return _err("No matching pending session found." + hint)
        row = db.query("SELECT * FROM sessions WHERE id=?", (int(session_id),))
        if not row:
            return _err(f"Session {session_id} does not exist.")
        new = "done" if action == "complete" else "missed"
        db.execute("UPDATE sessions SET status=? WHERE id=?", (new, int(session_id)))
        updated = {"session_id": int(session_id), "new_status": new, "minutes": row[0]["minutes"]}
    elif action != "summary":
        return _err("action must be summary, complete or missed.")

    names = _names()
    today_rows = db.query("SELECT * FROM sessions WHERE date=? AND status!='rescheduled' ORDER BY kind='revision', id", (today.isoformat(),))
    counts = {r["status"]: r["n"] for r in db.query("SELECT status, COUNT(*) AS n FROM sessions GROUP BY status")}
    total_today = sum(r["minutes"] for r in today_rows)
    done_today = sum(r["minutes"] for r in today_rows if r["status"] == "done")
    result = {
        "status": "ok", "updated": updated, "today": today.isoformat(),
        "today_sessions": [{"session_id": r["id"], "subject": names.get(r["subject_id"], "Unknown"), "minutes": r["minutes"],
                            "kind": r["kind"], "status": r["status"]} for r in today_rows],
        "today_completion_pct": round(100 * done_today / total_today, 1) if total_today else 0,
        "session_counts": counts,
        "subject_completion_pct": {p["name"]: p["completion_pct"] for p in compute_priorities(today)} if names else {},
    }
    return result


# ───────────────────────── Tool 5: reschedule_tasks (propose -> approve -> save) ─────────────────────────
def reschedule_tasks(approve=False, _today=None):
    today = _today or date.today()
    tomorrow = today + timedelta(days=1)
    _mark_overdue(today)
    names = _names()

    if approve:
        raw = db.get_setting("pending_proposal", "")
        if not raw:
            return _err("There is no proposed schedule to approve. Ask for a reschedule first.")
        prop = json.loads(raw)
        db.execute("DELETE FROM sessions WHERE status='pending' AND date>=?", (tomorrow.isoformat(),))
        _insert(prop["sessions"])
        if prop["missed_ids"]:
            db.execute_many("UPDATE sessions SET status='rescheduled' WHERE id=?", [(i,) for i in prop["missed_ids"]])
        db.set_setting("pending_proposal", "")
        return {"status": "applied", "sessions_saved": len(prop["sessions"]),
                "missed_sessions_recovered": len(prop["missed_ids"]), "warnings": prop["warnings"]}

    missed = db.query("SELECT * FROM sessions WHERE status='missed' ORDER BY date, id")
    if not missed:
        return {"status": "nothing_to_reschedule", "message": "There are no missed sessions."}

    old_pending = {}
    for r in db.query("SELECT subject_id, SUM(minutes) AS m FROM sessions WHERE status='pending' AND date>=? "
                      "GROUP BY subject_id", (tomorrow.isoformat(),)):
        old_pending[r["subject_id"]] = r["m"]
    sessions, warnings = _build_plan(tomorrow, today, float(db.get_setting("daily_hours", 4)), {})
    new_pending = {}
    for s in sessions:
        new_pending[s["subject_id"]] = new_pending.get(s["subject_id"], 0) + s["minutes"]

    missed_info = [{"session_id": m["id"], "subject": names[m["subject_id"]], "date": m["date"],
                    "minutes": m["minutes"]} for m in missed]
    changes = []
    for sid, name in names.items():
        o, n = old_pending.get(sid, 0), new_pending.get(sid, 0)
        if o != n:
            changes.append(f"{name}: upcoming study changes from {o} to {n} minutes")
    prios = sorted(compute_priorities(today), key=lambda p: -p["score"])
    serial = [{**s, "date": s["date"].isoformat()} for s in sessions]
    prop = {"sessions": serial, "missed_ids": [m["id"] for m in missed], "warnings": warnings}
    db.set_setting("pending_proposal", json.dumps(prop))
    return {"status": "proposal", "needs_user_approval": True, "missed_sessions": missed_info,
            "recalculated_priorities": [{"subject": p["name"], "priority": p["priority"]} for p in prios],
            "changes": changes, "new_plan_preview": _preview(sessions, names, 4), "warnings": warnings,
            "next_step": "Explain the changes and ask the student to approve. Only if they say yes, call reschedule_tasks with approve=true."}


def cancel_proposal():
    db.set_setting("pending_proposal", "")


# ───────────────────────── JSON schemas for the LLM ─────────────────────────
def _schema(name, description, properties=None, required=None):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties or {}, "required": required or []}}}


TOOL_SCHEMAS = [
    _schema("add_subject", "Add (or update) a subject the student is studying for. Needs name, difficulty 1-5, and either exam_date (YYYY-MM-DD) or days_until_exam.",
            {"name": {"type": "string"}, "difficulty": {"type": "integer", "description": "1 easy .. 5 hard"},
             "exam_date": {"type": "string", "description": "YYYY-MM-DD"},
             "days_until_exam": {"type": "integer"}, "importance": {"type": "integer", "description": "1-5, default 3"},
             "quiz_score": {"type": "number", "description": "previous quiz score 0-100, default 50"}}, ["name"]),
    _schema("get_priorities", "Use the ML model to get High/Medium/Low priority of every subject."),
    _schema("create_study_plan", "Generate the full study schedule (daily + revision sessions) for all subjects using ML priorities. Replaces upcoming pending sessions.",
            {"daily_hours": {"type": "number", "description": "study hours available per day, 0.5-12"}}),
    _schema("track_progress", "Show progress, or mark a study session as completed or missed. Use action=summary to list today's sessions with ids.",
            {"action": {"type": "string", "enum": ["summary", "complete", "missed"]},
             "session_id": {"type": "integer"}, "subject": {"type": "string", "description": "subject name (marks today's pending session)"}}),
    _schema("reschedule_tasks", "After missed sessions: recalculate priorities and build a revised schedule. approve=false only PROPOSES the new plan; approve=true saves it and must only be used after the student agrees.",
            {"approve": {"type": "boolean"}}),
]

TOOL_FUNCTIONS = {"add_subject": add_subject, "get_priorities": get_priorities, "create_study_plan": create_study_plan,
                  "track_progress": track_progress, "reschedule_tasks": reschedule_tasks}


def run_tool(name, arguments):
    """Run a tool by name with JSON-string arguments. Never raises; returns a JSON string."""
    func = TOOL_FUNCTIONS.get(name)
    if not func:
        return json.dumps(_err(f"Unknown tool: {name}"))
    try:
        args = json.loads(arguments) if arguments and arguments.strip() else {}
        if not isinstance(args, dict):
            return json.dumps(_err("Tool arguments must be a JSON object."))
        allowed = {p for p in inspect.signature(func).parameters if not p.startswith("_")}
        args = {k: v for k, v in args.items() if k in allowed}
        result = func(**args)
    except FileNotFoundError as e:
        result = _err(str(e))
    except Exception as e:
        result = _err(f"Tool failed: {e}")
    return json.dumps(result, default=str)[:6000]
