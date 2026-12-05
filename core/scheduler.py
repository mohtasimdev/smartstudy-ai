"""Study-plan generator: plain Python logic (no AI). It respects daily hours, exam dates,
a per-subject daily cap, and adds a revision session the day before each exam."""
import math
from datetime import date, timedelta

BLOCK = 30                       # minutes; the planner works in 30-minute blocks
MAX_SESSION = 60                 # a single session card is at most 60 minutes
MAX_PER_SUBJECT_PER_DAY = 120    # avoid studying one subject all day (when others need time)
REVISION_MINUTES = 60
MINUTES_PER_DIFFICULTY = 120     # assumption: 2 hours of study per difficulty point


def total_minutes_for(difficulty):
    return int(difficulty) * MINUTES_PER_DIFFICULTY


def _blocks(minutes):
    return math.ceil(max(minutes, 0) / BLOCK)


def generate_plan(subjects, daily_hours, start, used_minutes=None):
    """subjects: list of dicts {id, name, exam_date(date), remaining_minutes, weight}
    start: first day to schedule (date). used_minutes: {date: minutes already taken that day}.
    Returns (sessions, warnings). sessions = [{subject_id, date, minutes, kind}]."""
    used_minutes = used_minutes or {}
    if not subjects:
        return [], ["There are no subjects to schedule."]
    cap_blocks = int(daily_hours * 60) // BLOCK
    remaining = {s["id"]: _blocks(s["remaining_minutes"]) for s in subjects}
    alloc = {}
    last_day = max(s["exam_date"] for s in subjects) - timedelta(days=1)

    day = start
    while day <= last_day:
        free = max(cap_blocks - used_minutes.get(day, 0) // BLOCK, 0)

        # 1) revision session the day before an exam
        for s in sorted(subjects, key=lambda x: -x["weight"]):
            if (s["exam_date"] - day).days == 1 and free > 0:
                n = min(REVISION_MINUTES // BLOCK, free)
                alloc[(day, s["id"], "revision")] = n
                free -= n

        # 2) study blocks: pick the most "urgent" subject for each block
        per_day = {}
        while free > 0:
            cands = [s for s in subjects if remaining[s["id"]] > 0 and s["exam_date"] > day]
            if not cands:
                break
            if len(cands) > 1:
                cands = [s for s in cands if per_day.get(s["id"], 0) * BLOCK < MAX_PER_SUBJECT_PER_DAY] or cands
            best = max(cands, key=lambda s: s["weight"] * remaining[s["id"]] / (s["exam_date"] - day).days)
            key = (day, best["id"], "study")
            alloc[key] = alloc.get(key, 0) + 1
            remaining[best["id"]] -= 1
            per_day[best["id"]] = per_day.get(best["id"], 0) + 1
            free -= 1
        day += timedelta(days=1)

    warnings = []
    for s in subjects:
        if remaining[s["id"]] > 0:
            warnings.append(f"{s['name']}: {remaining[s['id']] * BLOCK} min could not be fitted before the exam. "
                            "Increase your daily study hours or move the exam date.")

    sessions = []
    for (d, sid, kind), n in alloc.items():
        minutes = n * BLOCK
        while minutes > 0:
            m = min(MAX_SESSION, minutes)
            sessions.append({"subject_id": sid, "date": d, "minutes": m, "kind": kind})
            minutes -= m
    sessions.sort(key=lambda x: (x["date"], x["kind"] == "revision", x["subject_id"]))
    return sessions, warnings


def assign_times(count_minutes, start_hour=18, break_minutes=10):
    """Given a list of session lengths for one day, return start times like '18:00'."""
    times, t = [], start_hour * 60
    for m in count_minutes:
        times.append(f"{t // 60:02d}:{t % 60:02d}")
        t += m + break_minutes
    return times
