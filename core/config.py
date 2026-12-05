PROVIDERS = {
    "Groq (free)": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile", "env": "GROQ_API_KEY"},
    "Google Gemini (free)": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                              "model": "gemini-3.5-flash-lite", "env": "GEMINI_API_KEY"},

    "Ollama (local)": {"base_url": "http://localhost:11434/v1", "model": "llama3.2", "env": ""},
}
