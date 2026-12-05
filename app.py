"""SmartStudy AI - run with:  streamlit run app.py"""
import html
import json
import os
from datetime import date, timedelta

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from core import db, scheduler, tools
from core.agent import SYSTEM_PROMPT, friendly_error, stream_turn
from core.config import PROVIDERS

load_dotenv()
st.set_page_config(page_title="SmartStudy AI", page_icon="🎓", layout="wide")

st.markdown("""
<style>
.card{background:#fff;border-radius:20px;padding:14px 18px;border:1px solid #EADCFB;box-shadow:0 2px 12px rgba(168,85,247,.10)}
.big{font-size:2.2rem;font-weight:700;line-height:1.1}
.muted{color:#8a82a3;font-size:.85rem}
.pending-card{background:#FDE8DC;border-radius:22px;padding:16px 20px}
.total-card{background:#E9D8FD;border-radius:22px;padding:16px 20px}
.badge{padding:3px 10px;border-radius:999px;font-size:.8rem;font-weight:600}
.High{background:#FEE2E2;color:#B91C1C}.Medium{background:#FEF3C7;color:#92400E}.Low{background:#DCFCE7;color:#166534}
footer{visibility:hidden}
</style>""", unsafe_allow_html=True)

MAX_STEPS = 6
SUGGESTIONS = [
    "I have Python, Database and Networking exams in 10 days. I can study 4 hours daily.",
    "Which subject should I focus on first?",
    "Show my progress for today.",
    "I missed today's session, please reschedule.",
    "Explain overfitting in simple words.",
]


# ───────────────────────── small helpers ─────────────────────────
def today():
    return date.today()


def get_llm():
    provider = db.get_setting("provider", list(PROVIDERS)[0])
    if provider not in PROVIDERS:
        provider = list(PROVIDERS)[0]
    cfg = PROVIDERS[provider]
    model = db.get_setting("model_" + provider, cfg["model"])
    key = st.session_state.get("api_key_" + provider) or (os.getenv(cfg["env"], "") if cfg["env"] else "ollama")
    return provider, cfg["base_url"], model, key


def flash(kind, text):
    st.session_state.flash = (kind, text)


def show_flash():
    if st.session_state.get("flash"):
        kind, text = st.session_state.pop("flash")
        {"ok": st.success, "warn": st.warning, "err": st.error}[kind](text)


def sessions_on(day):
    return db.query("SELECT s.*, u.name AS subject FROM sessions s JOIN subjects u ON u.id=s.subject_id "
                    "WHERE s.date=? AND s.status!='rescheduled' ORDER BY s.kind='revision', s.id", (day.isoformat(),))


def priorities_or_none():
    try:
        return tools.compute_priorities(today())
    except FileNotFoundError:
        st.warning("ML model not trained yet. Run `python ml/make_dataset.py` and then `python ml/train.py`.")
        return None


def session_card(s, start):
    icon = {"done": "✅", "missed": "❌", "pending": "⭕"}.get(s["status"], "↻")
    style = "text-decoration:line-through;opacity:.55" if s["status"] == "done" else ""
    kind = "Revision" if s["kind"] == "revision" else "Study"
    return (f"<div class='card' style='margin-bottom:8px'><div style='{style}'><b>{icon} {html.escape(s['subject'])}"
            f" · {kind}</b><br><span class='muted'>🕒 {start} · {s['minutes']} min</span></div></div>")


def render_sessions(rows, actions=False):
    if not rows:
        st.info("No sessions on this day.")
        return
    starts = scheduler.assign_times([r["minutes"] for r in rows], int(db.get_setting("start_hour", 18)))
    for r, t in zip(rows, starts):
        if actions:
            c1, c2, c3 = st.columns([6, 1.3, 1.3])
            c1.markdown(session_card(r, t), unsafe_allow_html=True)
            if r["status"] == "pending":
                if c2.button("✅ Done", key=f"d{r['id']}", use_container_width=True):
                    tools.track_progress("complete", session_id=r["id"])
                    st.rerun()
                if c3.button("❌ Missed", key=f"m{r['id']}", use_container_width=True):
                    tools.track_progress("missed", session_id=r["id"])
                    st.rerun()
        else:
            st.markdown(session_card(r, t), unsafe_allow_html=True)


def minutes_by_day(days_back):
    start = today() - timedelta(days=days_back - 1)
    rows = db.query("SELECT date, status, SUM(minutes) AS m FROM sessions WHERE date BETWEEN ? AND ? "
                    "AND status!='rescheduled' GROUP BY date, status", (start.isoformat(), today().isoformat()))
    idx = [(start + timedelta(days=i)) for i in range(days_back)]
    df = pd.DataFrame({"Planned": 0, "Done": 0}, index=[d.strftime("%a %d") for d in idx])
    for r in rows:
        k = date.fromisoformat(r["date"]).strftime("%a %d")
        df.loc[k, "Planned"] += r["m"]
        if r["status"] == "done":
            df.loc[k, "Done"] += r["m"]
    return df


# ───────────────────────── pages ─────────────────────────
def page_dashboard():
    st.markdown(f"## Welcome back 👋\n<span class='muted'>{today():%A, %d %B %Y}</span>", unsafe_allow_html=True)
    rows = sessions_on(today())
    pending = [r for r in rows if r["status"] == "pending"]
    total = sum(r["minutes"] for r in rows)
    done = sum(r["minutes"] for r in rows if r["status"] == "done")
    pct = round(100 * done / total) if total else 0

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"<div class='pending-card'>📋 Pending<div class='big'>{len(pending)}</div><span class='muted'>Tasks today</span></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='total-card'>⏱️ Total<div class='big'>{total}<span style='font-size:1rem'> min</span></div><span class='muted'>Planned today</span></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='card'>🎯 Daily completion<div class='big'>{pct}%</div><span class='muted'>{done} of {total} min done</span></div>", unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Today's schedule")
        render_sessions(rows)
        st.subheader("Weekly progress")
        st.bar_chart(minutes_by_day(7), color=["#E9D8FD", "#A855F7"])
    with right:
        subjects = db.query("SELECT * FROM subjects ORDER BY exam_date")
        st.subheader("Upcoming exams")
        if not subjects:
            st.info("Add subjects in **My Subjects** or tell the chatbot.")
        for s in subjects:
            left_days = (date.fromisoformat(s["exam_date"]) - today()).days
            days_lbl = "Exam is today!" if left_days == 0 else ("Exam passed" if left_days < 0 else f"{left_days} days left")
            st.markdown(f"<div class='card' style='margin-bottom:8px'><b>{html.escape(s['name'])}</b><br>"
                        f"<span class='muted'>{s['exam_date']} · {days_lbl}</span></div>", unsafe_allow_html=True)
        st.subheader("Subject priority (ML)")
        pr = priorities_or_none() if subjects else None
        if pr:
            for p in sorted(pr, key=lambda x: -x["score"]):
                st.markdown(f"<span class='badge {p['priority']}'>{p['priority']}</span> &nbsp;**{html.escape(p['name'])}** "
                            f"<span class='muted'>· {p['completion_pct']}% done</span>", unsafe_allow_html=True)
            top = max(pr, key=lambda x: x["score"])
            st.info(f"💡 **Recommendation:** start with **{top['name']}**. The ML model rates it "
                    f"**{top['priority']}** priority ({top['days_left']} days left, {top['completion_pct']}% done).")


def page_planner():
    st.title("🗓️ Study Planner")
    show_flash()
    c1, c2 = st.columns(2)
    if c1.button("✨ Generate / refresh plan", use_container_width=True):
        try:
            r = tools.create_study_plan()
            if r["status"] == "ok":
                flash("warn" if r["warnings"] else "ok",
                      f"Plan created: {r['sessions_created']} sessions, {r['total_minutes']} min. " + " ".join(r["warnings"]))
            else:
                flash("err", r["message"])
        except FileNotFoundError as e:
            flash("err", str(e))
        st.rerun()
    if c2.button("🔄 Reschedule missed sessions", use_container_width=True):
        r = tools.reschedule_tasks(approve=False)
        if r["status"] == "nothing_to_reschedule":
            flash("ok", "No missed sessions. You are on track! 🎉")
        elif r["status"] == "error":
            flash("err", r["message"])
        st.rerun()

    raw = db.get_setting("pending_proposal", "")
    if raw:
        prop = json.loads(raw)
        with st.container(border=True):
            st.subheader("📝 Proposed new schedule")
            st.write(f"{len(prop['missed_ids'])} missed session(s) will be re-planned. Priorities were recalculated by the ML model.")
            names = tools._names()
            by_sub = {}
            for s in prop["sessions"]:
                sname = names.get(s["subject_id"], f"Subject #{s['subject_id']}")
                by_sub[sname] = by_sub.get(sname, 0) + s["minutes"]
            for n, m in by_sub.items():
                st.write(f"• **{n}**: {m} min of upcoming sessions")
            for w in prop["warnings"]:
                st.warning(w)
            a, b = st.columns(2)
            if a.button("✅ Approve & save", type="primary", use_container_width=True):
                r = tools.reschedule_tasks(approve=True)
                flash("ok", f"Saved {r.get('sessions_saved', 0)} sessions." if r["status"] == "applied" else r["message"])
                st.rerun()
            if b.button("✖ Cancel", use_container_width=True):
                tools.cancel_proposal()
                st.rerun()

    day = st.date_input("Day", today())
    st.subheader(f"{day:%A, %d %B}")
    render_sessions(sessions_on(day), actions=True)
    st.subheader("Weekly view")
    for i in range(7):
        d = day + timedelta(days=i)
        rows = sessions_on(d)
        mins = sum(r["minutes"] for r in rows)
        with st.expander(f"{d:%a %d %b} · {mins} min", expanded=False):
            if not rows:
                st.caption("Nothing planned")
            for r in rows:
                st.write(f"{'✅' if r['status']=='done' else '❌' if r['status']=='missed' else '⭕'} "
                         f"{r['subject']} · {r['kind']} · {r['minutes']} min")


def page_subjects():
    st.title("📚 My Subjects")
    show_flash()
    with st.form("add"):
        name = st.text_input("Subject name")
        a, b = st.columns(2)
        difficulty = a.slider("Difficulty (1 easy - 5 hard)", 1, 5, 3)
        importance = b.slider("Topic importance (1-5)", 1, 5, 3)
        exam = a.date_input("Exam date", today() + timedelta(days=14), min_value=today() + timedelta(days=1))
        quiz = b.slider("Previous quiz score (%)", 0, 100, 50)
        if st.form_submit_button("Save subject", type="primary"):
            r = tools.add_subject(name, difficulty, exam.isoformat(), None, importance, quiz)
            flash("ok" if r["status"] == "ok" else "err", f"Subject {r['action']}." if r["status"] == "ok" else r["message"])
            st.rerun()
    st.info("After adding or changing subjects, go to **Study Planner → Generate plan**.")
    pr = {p["subject_id"]: p for p in (tools.compute_priorities(today()) if os.path.exists(tools.ml_service.MODEL_PATH) else [])}
    for s in db.query("SELECT * FROM subjects ORDER BY exam_date"):
        p = pr.get(s["id"])
        c1, c2 = st.columns([8, 1])
        badge = f"<span class='badge {p['priority']}'>{p['priority']}</span> " if p else ""
        c1.markdown(f"<div class='card'>{badge}<b>{html.escape(s['name'])}</b> · exam {s['exam_date']} · difficulty {s['difficulty']}/5 · "
                    f"quiz {s['quiz_score']:.0f}% · {p['completion_pct'] if p else 0}% done</div>", unsafe_allow_html=True)
        if c2.button("🗑️", key=f"del{s['id']}"):
            db.execute("DELETE FROM subjects WHERE id=?", (s["id"],))
            tools.cancel_proposal()
            st.rerun()


def page_progress():
    st.title("📈 Progress")
    counts = {r["status"]: r["n"] for r in db.query("SELECT status, COUNT(*) AS n FROM sessions GROUP BY status")}
    a, b, c = st.columns(3)
    a.metric("Completed sessions", counts.get("done", 0))
    b.metric("Pending sessions", counts.get("pending", 0))
    c.metric("Missed sessions", counts.get("missed", 0) + counts.get("rescheduled", 0))
    st.subheader("Last 14 days (minutes)")
    st.bar_chart(minutes_by_day(14), color=["#E9D8FD", "#A855F7"])
    st.subheader("Completion per subject")
    pr = priorities_or_none() if db.query("SELECT id FROM subjects LIMIT 1") else None
    for p in pr or []:
        st.write(f"**{p['name']}** · {p['completion_pct']}%")
        st.progress(min(int(p["completion_pct"]), 100) / 100)


def page_settings():
    st.title("⚙️ Settings")
    dh = st.slider("Study hours per day", 1.0, 12.0, float(db.get_setting("daily_hours", 4)), 0.5)
    sh = st.slider("Preferred study start time (hour)", 6, 22, int(db.get_setting("start_hour", 18)))
    if st.button("Save study preferences"):
        db.set_setting("daily_hours", dh)
        db.set_setting("start_hour", sh)
        st.success("Saved. Regenerate the plan to apply the new hours.")
    st.divider()
    st.subheader("AI model (free API)")
    provider = st.selectbox("Provider", list(PROVIDERS), index=list(PROVIDERS).index(get_llm()[0]))
    cfg = PROVIDERS[provider]
    model = st.text_input("Model", db.get_setting("model_" + provider, cfg["model"]), key=f"model_input_{provider}")
    if cfg["env"]:
        env_key = os.getenv(cfg["env"], "")
        override = st.session_state.get("api_key_" + provider, "")
        if override:
            st.success(f"Using custom API key in memory ({override[:4]}...{override[-4:] if len(override) > 8 else ''}).")
        elif env_key:
            st.success(f"Using `{cfg['env']}` from `.env` ({env_key[:6]}...{env_key[-4:] if len(env_key) > 10 else ''}).")
        else:
            st.warning(f"No `{cfg['env']}` found in `.env`. Paste one below and click **Apply key**.")
        new_key = st.text_input("Optional: paste a different API key (kept in memory only)",
                                type="password", value="", key=f"api_key_input_{provider}")
        k1, k2 = st.columns(2)
        if k1.button("Apply key", key=f"apply_key_{provider}"):
            if new_key.strip():
                st.session_state["api_key_" + provider] = new_key.strip()
                st.rerun()
            else:
                st.warning("Paste an API key first.")
        if override and k2.button("Use .env key", key=f"clear_key_{provider}"):
            st.session_state.pop("api_key_" + provider, None)
            st.rerun()
    db.set_setting("provider", provider)
    if model.strip():
        db.set_setting("model_" + provider, model.strip())
    st.divider()
    st.subheader("ML model report")
    mp = tools.ml_service.ROOT / "models" / "metrics.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        st.dataframe(pd.DataFrame(m["comparison"]), hide_index=True)
        st.caption(f"Trained on synthetic data: {m['train_rows']} train / {m['test_rows']} test rows. "
                   f"Random Forest train accuracy {m['rf_train_accuracy']}, CV accuracy {m['rf_cv_accuracy_mean']}.")
    else:
        st.info("Model not trained yet.")
    st.divider()
    if st.checkbox("I understand this deletes ALL my data") and st.button("Reset everything", type="primary"):
        for t in ("sessions", "subjects", "settings"):
            db.execute(f"DELETE FROM {t}")
        st.session_state.chat = []
        st.rerun()


# ───────────────────────── chatbot ─────────────────────────
def repair(msgs):
    """Drop incomplete tool-call blocks or orphaned tool messages."""
    out, i = [], 0
    while i < len(msgs):
        m = msgs[i]
        if m["role"] == "assistant" and m.get("tool_calls"):
            ids, j, got = {c["id"] for c in m["tool_calls"]}, i + 1, set()
            while j < len(msgs) and msgs[j]["role"] == "tool":
                got.add(msgs[j]["tool_call_id"])
                j += 1
            if ids <= got:
                out.extend(msgs[i:j])
            i = j
            continue
        if m["role"] == "tool":
            i += 1
            continue
        out.append(m)
        i += 1
    return out


def api_messages(msgs):
    """Build clean API message history: keep only complete past turns + the active turn."""
    repaired = repair(msgs)
    turns, cur = [], []
    for m in repaired:
        if m["role"] == "user":
            if cur:
                turns.append(cur)
            cur = [m]
        elif cur:
            cur.append(m)
    if cur:
        turns.append(cur)

    valid = []
    for idx, turn in enumerate(turns):
        is_last = idx == len(turns) - 1
        last_msg = turn[-1]
        if is_last and not last_msg.get("_skip_api"):
            valid.extend(turn)
        elif (
            last_msg["role"] == "assistant"
            and not last_msg.get("tool_calls")
            and not last_msg.get("_skip_api")
            and last_msg.get("content")
        ):
            valid.extend(turn)

    window = valid[-30:]
    while window and window[0]["role"] != "user":
        window = window[1:]

    clean = []
    for m in window:
        item = {k: v for k, v in m.items() if not k.startswith("_")}
        if m["role"] == "tool" and m.get("_name") and "name" not in item:
            item["name"] = m["_name"]
        clean.append(item)

    system = SYSTEM_PROMPT + f"\n\nToday is {today():%A, %Y-%m-%d}. Default daily study hours: {db.get_setting('daily_hours', 4)}."
    return [{"role": "system", "content": system}] + clean


def show_tool(name, args, result):
    with st.expander(f"🔧 Tool used: {name}"):
        st.code(args, language="json")
        st.code(result[:1500], language="json")


def render_history(msgs):
    groups = []
    for m in msgs:
        if m["role"] == "user":
            groups.append(("user", [m]))
        elif groups and groups[-1][0] == "assistant":
            groups[-1][1].append(m)
        else:
            groups.append(("assistant", [m]))
    for role, items in groups:
        with st.chat_message(role):
            for m in items:
                if m["role"] == "tool":
                    show_tool(m.get("_name", "tool"), m.get("_args", ""), m["content"])
                elif m.get("content"):
                    st.markdown(m["content"])


def run_chat_turn(prompt):
    msgs = st.session_state.chat
    msgs[:] = repair(msgs)
    turn_start = len(msgs)
    msgs.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    provider, base_url, model, key = get_llm()
    if not key:
        err = "No API key yet. Open **Settings** and paste your free Groq or Gemini key."
        st.error(err)
        msgs.append({"role": "assistant", "content": err, "_skip_api": True})
        db.set_setting("chat_history", json.dumps(msgs))
        return
    client = OpenAI(api_key=key, base_url=base_url, timeout=60, max_retries=1)
    try:
        with st.chat_message("assistant"):
            for _ in range(MAX_STEPS):
                box, text, calls = st.empty(), "", []
                box.markdown("⏳ Thinking...")
                for ev in stream_turn(client, model, api_messages(msgs), tools.TOOL_SCHEMAS):
                    if ev[0] == "text":
                        text += ev[1]
                        box.markdown(text + "▌")
                    else:
                        _, text, calls = ev
                if text:
                    box.markdown(text)
                else:
                    box.empty()
                if not calls:
                    final_text = text or "I couldn't generate a response. Please try again."
                    if not text:
                        box.markdown(final_text)
                    msgs.append({"role": "assistant", "content": final_text})
                    break
                tc_payload = []
                for c in calls:
                    tc_obj = {"id": c["id"], "type": "function",
                              "function": {"name": c["name"], "arguments": c["args"]}}
                    if c.get("extra_content"):
                        tc_obj["extra_content"] = c["extra_content"]
                    tc_payload.append(tc_obj)
                msgs.append({"role": "assistant", "content": text or None, "tool_calls": tc_payload})
                for c in calls:
                    with st.spinner(f"Running {c['name']}..."):
                        result = tools.run_tool(c["name"], c["args"])
                    msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result,
                                 "_name": c["name"], "_args": c["args"]})
                    show_tool(c["name"], c["args"], result)
            else:
                msgs.append({"role": "assistant", "content": "I reached my step limit. Please rephrase."})
    except Exception as e:
        msg = friendly_error(e)
        st.error(msg)
        del msgs[turn_start + 1:]
        msgs.append({"role": "assistant", "content": msg, "_skip_api": True})
    db.set_setting("chat_history", json.dumps(msgs))


def page_chat():
    h1, h2 = st.columns([5, 1])
    h1.title("💬 AI Study Assistant")
    if h2.button("🧹 Clear chat", use_container_width=True):
        st.session_state.chat = []
        db.set_setting("chat_history", "[]")
        st.rerun()
    provider, _, model, key = get_llm()
    st.caption(f"Model: {model} ({provider}) · tools: add subject, ML priorities, study plan, progress, reschedule")
    queued = st.session_state.pop("queued", None)
    msgs = st.session_state.chat
    render_history(msgs)
    if not msgs and not queued:
        st.markdown("**Try one of these:**")
        for i, s in enumerate(SUGGESTIONS):
            if st.button(s, key=f"sg{i}"):
                st.session_state.queued = s
                st.rerun()
    prompt = st.chat_input("Ask SmartStudy AI...") or queued
    if prompt:
        run_chat_turn(prompt)


# ───────────────────────── navigation ─────────────────────────
if "chat" not in st.session_state:
    st.session_state.chat = json.loads(db.get_setting("chat_history", "[]"))

PAGES = {"🏠 Dashboard": page_dashboard, "💬 AI Chatbot": page_chat, "🗓️ Study Planner": page_planner,
         "📚 My Subjects": page_subjects, "📈 Progress": page_progress, "⚙️ Settings": page_settings}
st.sidebar.title("🎓 SmartStudy AI")
choice = st.sidebar.radio("Navigation", list(PAGES), label_visibility="collapsed")
st.sidebar.caption("ML-based study planner with an agentic AI chatbot")
PAGES[choice]()
