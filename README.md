# 🎓 SmartStudy AI
**An ML-Based Intelligent Study Planner with an Agentic AI Chatbot**

- **Machine Learning:** Random Forest predicts the study priority (High / Medium / Low) of each subject.
- **Planner:** Python scheduling logic builds daily/weekly plans + revision sessions.
- **Progress & rescheduling:** mark sessions done/missed; the system recalculates priorities and proposes a new plan (you approve).
- **Agentic AI chatbot:** an LLM (free Groq/Gemini API) that decides which tool to call, runs it, reads the real result, then answers.
- **App:** Streamlit web app (runs in your browser at localhost), SQLite database.

## Setup (Windows 11, PowerShell)
1. Install **Python 3.12** from python.org (tick **Add python.exe to PATH**) and **VS Code**. Check: `python --version`
2. Open this folder in VS Code, then open the terminal (Ctrl + `) and run:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   (If PowerShell blocks the activate script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then retry.)
3. **Train the ML model** (about 1 minute):
   ```powershell
   python ml/make_dataset.py
   python ml/train.py
   ```
   This creates `dataset/`, `models/priority_model.joblib`, `models/metrics.json` and charts in `documentation/figures/`.
4. Get a **free API key**: https://console.groq.com/keys (or https://aistudio.google.com/apikey for Gemini).
   Copy `.env.example` to `.env` and paste the key after `GROQ_API_KEY=` (or paste it in the app: Settings).
5. Run the tests (optional but good for your report): `python -m pytest -q`
6. Start the app: `streamlit run app.py`  → opens http://localhost:8501

The planner pages work even without an API key; only the chatbot needs it.

## Try this
1. Chatbot: *"I have Python, Database and Networking exams in 10 days. I can study 4 hours daily."*
2. Study Planner → mark a session ✅ Done or ❌ Missed.
3. Chatbot: *"I missed today's session, please reschedule."* → review the proposal → say yes.

## Structure
```
app.py            Streamlit UI (6 pages) + chatbot loop
core/db.py        SQLite database (subjects, sessions, settings)
core/ml_service.py loads the Random Forest, predicts priority
core/scheduler.py study-plan generator (pure Python logic)
core/tools.py     the agent's tools (add_subject, get_priorities, create_study_plan, track_progress, reschedule_tasks)
core/agent.py     system prompt + streaming one LLM step + friendly errors
ml/               make_dataset.py (synthetic data), train.py (EDA, training, evaluation)
tests/            23 automated tests (ML, scheduler, tools, API failure, UI)
documentation/    VIVA_NOTES.md and generated figures
```

## Honest limitations
- The training data is **synthetic** (labels come from a documented formula + noise). Results show the ML pipeline works, not real-world accuracy.
- Study time per subject is an assumption (2 hours x difficulty).
- Free API tiers have rate limits.
