from datetime import date, timedelta
from core.scheduler import generate_plan

START = date(2026, 1, 1)


def subs(*rows):
    return [{"id": i + 1, "name": n, "exam_date": START + timedelta(days=d), "remaining_minutes": m, "weight": w}
            for i, (n, d, m, w) in enumerate(rows)]


def test_respects_daily_hours_and_exam_dates():
    s = subs(("Python", 10, 360, 2.0), ("DB", 10, 480, 1.5), ("Net", 8, 360, 1.0))
    plan, warn = generate_plan(s, 4, START)
    per_day = {}
    for x in plan:
        per_day[x["date"]] = per_day.get(x["date"], 0) + x["minutes"]
    assert max(per_day.values()) <= 240
    exams = {x["id"]: x["exam_date"] for x in s}
    assert all(x["date"] < exams[x["subject_id"]] for x in plan)
    assert warn == []


def test_all_study_minutes_scheduled_when_feasible():
    s = subs(("A", 10, 360, 1.0), ("B", 10, 480, 1.0))
    plan, _ = generate_plan(s, 4, START)
    study = {}
    for x in plan:
        if x["kind"] == "study":
            study[x["subject_id"]] = study.get(x["subject_id"], 0) + x["minutes"]
    assert study == {1: 360, 2: 480}


def test_revision_day_before_exam():
    s = subs(("A", 5, 120, 1.0))
    plan, _ = generate_plan(s, 3, START)
    rev = [x for x in plan if x["kind"] == "revision"]
    assert rev and rev[0]["date"] == START + timedelta(days=4)


def test_warns_when_not_enough_time():
    s = subs(("A", 2, 600, 1.0))
    _, warn = generate_plan(s, 2, START)
    assert warn and "could not be fitted" in warn[0]


def test_session_cards_at_most_60_minutes():
    plan, _ = generate_plan(subs(("A", 10, 600, 1.0)), 5, START)
    assert all(x["minutes"] <= 60 for x in plan)


def test_no_subjects():
    plan, warn = generate_plan([], 4, START)
    assert plan == [] and warn
