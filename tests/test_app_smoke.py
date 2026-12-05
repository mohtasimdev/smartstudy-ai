"""Runs the real Streamlit app headlessly. The AI is replaced by a scripted fake,
so no internet or API key is needed."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from streamlit.testing.v1 import AppTest

from core import db, ml_service

pytestmark = pytest.mark.skipif(not ml_service.MODEL_PATH.exists(), reason="train the model first")
APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["🏠 Dashboard", "💬 AI Chatbot", "🗓️ Study Planner", "📚 My Subjects", "📈 Progress", "⚙️ Settings"]


def make_app(monkeypatch, tmp_path):
    monkeypatch.setenv("SMARTSTUDY_DB", str(tmp_path / "ui.db"))
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    return AppTest.from_file(APP, default_timeout=30)


def test_all_pages_render_with_empty_database(monkeypatch, tmp_path):
    at = make_app(monkeypatch, tmp_path).run()
    for p in PAGES:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, f"{p}: {at.exception}"


def test_full_chat_agent_flow_with_fake_llm(monkeypatch, tmp_path):
    def chunk(content=None, tcs=None):
        return NS(choices=[NS(delta=NS(content=content, tool_calls=tcs))])

    def call(i, name, args):
        return chunk(tcs=[NS(index=0, id=f"c{i}", function=NS(name=name, arguments=json.dumps(args)))])

    script = [
        [call(1, "add_subject", {"name": "Python", "difficulty": 4, "days_until_exam": 10})],
        [call(2, "add_subject", {"name": "Database", "difficulty": 3, "days_until_exam": 10})],
        [call(3, "create_study_plan", {"daily_hours": 4})],
        [chunk("Your plan is ready! "), chunk("Start with Python.")],
    ]
    it = iter(script)
    fake = NS(chat=NS(completions=NS(create=lambda **k: iter(next(it)))))
    monkeypatch.setattr("openai.OpenAI", lambda **k: fake)

    at = make_app(monkeypatch, tmp_path).run()
    at.sidebar.radio[0].set_value("💬 AI Chatbot").run()
    at.chat_input[0].set_value("I have Python and Database exams in 10 days, 4 hours daily").run()
    assert not at.exception, at.exception
    assert len(db.query("SELECT * FROM subjects")) == 2          # tools really wrote to the database
    assert len(db.query("SELECT * FROM sessions")) > 0
    assert any("plan is ready" in m.value for m in at.chat_message[-1].markdown)

    for p in PAGES:                                              # all pages still render with real data
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, f"{p}: {at.exception}"


def test_chat_survives_api_failure(monkeypatch, tmp_path):
    def boom(**k):
        raise ConnectionError("Connection error.")
    monkeypatch.setattr("openai.OpenAI", lambda **k: NS(chat=NS(completions=NS(create=boom))))
    at = make_app(monkeypatch, tmp_path).run()
    at.sidebar.radio[0].set_value("💬 AI Chatbot").run()
    at.chat_input[0].set_value("hello").run()
    assert not at.exception
    assert any("internet" in e.value.lower() for e in at.error)
    at.sidebar.radio[0].set_value("🏠 Dashboard").run()          # rest of the app keeps working
    assert not at.exception
