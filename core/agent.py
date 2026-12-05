"""The agent: one LLM + tools. stream_turn() streams ONE model step (text + tool calls);
the loop that runs the tools and calls the model again lives in app.py."""

SYSTEM_PROMPT = """You are SmartStudy AI, a friendly study-planning assistant for university students.

You can use tools:
- add_subject: save a subject (name, difficulty 1-5, exam date or days until exam).
- get_priorities: ML model predicts High/Medium/Low priority per subject.
- create_study_plan: build the schedule (ask/know the daily study hours).
- track_progress: view progress, or mark a session complete/missed (use action=summary to find session ids).
- reschedule_tasks: after missed sessions. First call with approve=false to PROPOSE a new plan, explain the changes
  in simple words, and ASK the student to approve. Call with approve=true ONLY after they clearly agree.

Rules:
1. NEVER say a plan was created, a session was updated, or a schedule was saved unless a tool result confirmed it.
   If a tool returns an error, tell the student honestly and fix the problem.
2. If the student gives subjects but no difficulty, ask for it or assume 3 and say so. Convert "in 10 days" to days_until_exam.
3. To plan: add each subject, then call create_study_plan, then summarise the result briefly (priorities, hours per subject, warnings).
4. If the student says they missed a session: mark it missed with track_progress, then call reschedule_tasks (approve=false).
5. For normal academic questions (explain a concept, study tips) just answer; do not use tools.
6. Be concise, encouraging and use simple Markdown."""


def stream_turn(client, model, messages, tools):
    """Generator: yields ("text", chunk) while typing, then ("done", full_text, tool_calls)."""
    kwargs = {"model": model, "messages": messages, "stream": True, "temperature": 0.4}
    if tools:
        kwargs["tools"] = tools
    stream = client.chat.completions.create(**kwargs)
    text, calls, order = "", {}, []
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if not delta:
            continue
        if delta.content:
            text += delta.content
            yield ("text", delta.content)
        for tc in (delta.tool_calls or []):
            # OpenAI/Groq stream fragments with a numeric tc.index; Gemini often sends tc.index=None with distinct tc.id per call.
            if getattr(tc, "index", None) is not None:
                slot = ("idx", tc.index)
            elif getattr(tc, "id", None):
                slot = ("id", tc.id)
            else:
                slot = order[-1] if order else ("idx", 0)
            if slot not in calls:
                calls[slot] = {"id": "", "name": "", "args": "", "extra_content": None}
                order.append(slot)
            c = calls[slot]
            if getattr(tc, "id", None):
                c["id"] = tc.id
            if getattr(tc, "function", None):
                if getattr(tc.function, "name", None):
                    c["name"] = tc.function.name
                if getattr(tc.function, "arguments", None):
                    c["args"] += tc.function.arguments
            extra = getattr(tc, "extra_content", None)
            if not extra and getattr(tc, "model_extra", None):
                extra = tc.model_extra.get("extra_content")
            if extra:
                c["extra_content"] = extra
    final = []
    for i, slot in enumerate(order):
        c = calls[slot]
        if c["name"]:
            item = {"id": c["id"] or f"call_{i}", "name": c["name"], "args": c["args"] or "{}"}
            if c["extra_content"]:
                item["extra_content"] = c["extra_content"]
            final.append(item)
    yield ("done", text, final)


def friendly_error(e):
    """Turn API errors into a short human message (the rest of the app keeps working)."""
    msg = str(e).lower()
    if "401" in msg or "api key" in msg or "authentication" in msg or "invalid_api_key" in msg or "403" in msg:
        return "⚠️ The API key looks wrong or missing. Check it in Settings. The planner pages still work without the chatbot."
    if "404" in msg or "not_found" in msg or "not found" in msg:
        return "⚠️ The selected AI model was not found for this provider. Open **Settings** and check the Model name (e.g. `gemini-3.5-flash-lite` or `llama-3.3-70b-versatile`)."
    if "429" in msg or "rate" in msg or "quota" in msg:
        return "⚠️ The free API limit was reached. Wait a minute and try again, or switch provider in Settings."
    if "connection" in msg or "timeout" in msg or "timed out" in msg:
        return "⚠️ Could not reach the AI service (internet problem?). The planner pages still work; try the chat again later."
    return f"⚠️ The AI service had a problem: {e}. You can still use the planner pages, or try again."
