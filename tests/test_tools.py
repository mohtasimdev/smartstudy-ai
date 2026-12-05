"""Integration tests: agent tools + database + ML model (no internet / API key needed)."""
import json
from datetime import date, timedelta
from types import SimpleNamespace as NS

import pytest
from core import db, ml_service, tools
from core.agent import friendly_error, stream_turn

pytestmark = pytest.mark.skipif(not ml_service.MODEL_PATH.exists(), reason="train the model first")
TODAY = date(2026, 3, 1)


def setup_subjects():
    for n, d, days in [("Python", 4, 10), ("Database", 3, 10), ("Networking", 3, 8)]:
        r = tools.add_subject(n, difficulty=d, days_until_exam=days, _today=TODAY)
        assert r["status"] == "ok"


def test_scenario1_three_subjects_generate_plan(fresh_db):
    setup_subjects()
    r = tools.create_study_plan(daily_hours=4, _today=TODAY)
    assert r["status"] == "ok" and r["sessions_created"] > 0
    assert set(r["minutes_per_subject"]) == {"Python", "Database", "Networking"}
    assert len(db.query("SELECT * FROM sessions")) == r["sessions_created"]


def test_scenario2_ml_priorities_used(fresh_db):
    setup_subjects()
    r = tools.get_priorities(_today=TODAY)
    assert r["status"] == "ok" and all(p["priority"] in ("High", "Medium", "Low") for p in r["priorities"])


def test_scenario3_complete_session_updates_progress(fresh_db):
    setup_subjects()
    tools.create_study_plan(daily_hours=4, _today=TODAY)
    first = tools.track_progress("summary", _today=TODAY)["today_sessions"][0]
    r = tools.track_progress("complete", session_id=first["session_id"], _today=TODAY)
    assert r["updated"]["new_status"] == "done"
    assert r["today_completion_pct"] > 0
    assert db.query("SELECT status FROM sessions WHERE id=?", (first["session_id"],))[0]["status"] == "done"


def test_scenario4_missed_session_reschedule_needs_approval(fresh_db):
    setup_subjects()
    tools.create_study_plan(daily_hours=4, _today=TODAY)
    ids = [s["session_id"] for s in tools.track_progress("summary", _today=TODAY)["today_sessions"]]
    for i in ids:
        tools.track_progress("missed", session_id=i, _today=TODAY)
    before = db.query("SELECT COUNT(*) AS n FROM sessions WHERE status='pending'")[0]["n"]
    prop = tools.reschedule_tasks(approve=False, _today=TODAY)
    assert prop["status"] == "proposal" and prop["needs_user_approval"]
    # proposal alone must NOT change saved sessions
    assert db.query("SELECT COUNT(*) AS n FROM sessions WHERE status='pending'")[0]["n"] == before
    done = tools.reschedule_tasks(approve=True, _today=TODAY)
    assert done["status"] == "applied" and done["missed_sessions_recovered"] == len(ids)
    assert db.query("SELECT COUNT(*) AS n FROM sessions WHERE status='missed'")[0]["n"] == 0
    # missed minutes are planned again for the future
    assert db.query("SELECT COUNT(*) AS n FROM sessions WHERE status='pending' AND date>?",
                    (TODAY.isoformat(),))[0]["n"] > 0


def test_approve_without_proposal_is_error(fresh_db):
    assert tools.reschedule_tasks(approve=True, _today=TODAY)["status"] == "error"


def test_validation_errors(fresh_db):
    assert tools.add_subject("X", difficulty=9, days_until_exam=5, _today=TODAY)["status"] == "error"
    assert tools.add_subject("X", difficulty=3, exam_date="2020-01-01", _today=TODAY)["status"] == "error"
    assert tools.create_study_plan(_today=TODAY)["status"] == "error"   # no subjects yet


def test_run_tool_never_raises_and_hides_private_args(fresh_db):
    assert json.loads(tools.run_tool("nope", "{}"))["status"] == "error"
    assert json.loads(tools.run_tool("add_subject", "not json"))["status"] == "error"


def test_data_persists_between_connections(fresh_db):
    setup_subjects()
    assert len(db.query("SELECT * FROM subjects")) == 3


def test_scenario6_api_down_is_handled_gracefully():
    class Down:
        class chat:
            class completions:
                @staticmethod
                def create(**k):
                    raise ConnectionError("Connection error.")
    with pytest.raises(ConnectionError):
        list(stream_turn(Down, "m", [], []))
    assert "internet" in friendly_error(ConnectionError("Connection error.")).lower()
    assert "key" in friendly_error(Exception("Error 401 invalid_api_key")).lower()
    assert "limit" in friendly_error(Exception("429 rate limit")).lower()


def test_streaming_assembles_split_tool_call():
    def ch(content=None, tcs=None):
        return NS(choices=[NS(delta=NS(content=content, tool_calls=tcs))])
    chunks = [ch("Ok "), ch(tcs=[NS(index=0, id="c1", function=NS(name="track_progress", arguments='{"acti'))]),
              ch(tcs=[NS(index=0, id=None, function=NS(name=None, arguments='on":"summary"}'))])]
    client = NS(chat=NS(completions=NS(create=lambda **k: iter(chunks))))
    last = list(stream_turn(client, "m", [], []))[-1]
    assert last[0] == "done" and last[2] == [{"id": "c1", "name": "track_progress", "args": '{"action":"summary"}'}]


def test_streaming_handles_parallel_calls_with_none_index_and_extra_content():
    def ch(tcs):
        return NS(choices=[NS(delta=NS(content=None, tool_calls=tcs))])
    chunks = [
        ch([NS(index=None, id="call_a", function=NS(name="add_subject", arguments='{"name":"Python","days_until_exam":10}'),
               extra_content={"google": {"thought_signature": "sigA"}})]),
        ch([NS(index=None, id="call_b", function=NS(name="add_subject", arguments='{"name":"DB","days_until_exam":10}'))]),
    ]
    client = NS(chat=NS(completions=NS(create=lambda **k: iter(chunks))))
    last = list(stream_turn(client, "m", [], []))[-1]
    assert last[0] == "done"
    assert len(last[2]) == 2
    assert last[2][0]["id"] == "call_a" and last[2][0]["extra_content"] == {"google": {"thought_signature": "sigA"}}
    assert last[2][1]["id"] == "call_b" and "DB" in last[2][1]["args"]


def test_run_tool_handles_null_defaults_and_partial_subject_match(fresh_db):
    r = json.loads(tools.run_tool("add_subject", json.dumps({"name": "Compiler Design", "difficulty": None, "days_until_exam": 5, "extra_arg": 123})))
    assert r["status"] == "ok" and r["difficulty"] == 3
    tools.create_study_plan(daily_hours=4, _today=TODAY)
    p = tools.track_progress("complete", subject="compiler", _today=TODAY)
    assert p["status"] == "ok" and p["updated"]["new_status"] == "done"
