# Internship Finder

AI-powered deep internship search with DuckDuckGo, page extraction, LLM filtering (NVIDIA NIM), CSV persistence, live SSE progress, and an in-app chat assistant.

## Developer

Built by **Gopal Sahani (Developer)**  
GitHub: https://github.com/Kgsflink

## Files

- `queryfinder.py` — Flask app: job registry, SSE live stream, query fan-out, heuristic + LLM filtering, CSV persistence, chat classification.
- `app.py` — Original single-request Flask variant.
- `internships.csv` — Collected internship postings (appended on each run).

## Run

```bash
pip install flask ddgs requests beautifulsoup4 lxml openai
python queryfinder.py
```

Open `http://127.0.0.1:5000`.

Set `NVIDIA_API_KEY` env var to override the default NIM key.
