# app.py
# pip install flask duckduckgo-search requests beautifulsoup4 lxml openai

import os
import re
import csv
import time
import json
import io
from datetime import datetime
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from bs4 import BeautifulSoup
from flask import Flask, request, jsonify, render_template_string
from duckduckgo_search import DDGS
from openai import OpenAI

app = Flask(__name__)

# ---------- NVIDIA NIM client ----------
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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",
)

MODEL_NAME = "nvidia/nemotron-3.5-lightning-30b-a3b"

# ---------- Configuration ----------
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
REQUEST_TIMEOUT = 10
MAX_WORKERS = 8
PER_QUERY_RESULTS = 30
SLEEP_BETWEEN_QUERIES = 1.5
CSV_PATH = os.environ.get("CSV_PATH", "internships.csv")

JOB_KEYWORDS = [
    "intern", "internship", "devops", "sre", "site reliability",
    "cloud engineer", "platform engineer", "apply", "opening",
    "position", "role", "hiring", "vacancy", "job", "career",
]


# ---------- LLM helpers ----------
def llm_call(prompt: str, max_tokens: int = 8192, thinking: bool = False) -> str:
    """Call NVIDIA NIM chat completion (streaming), return full text."""
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system",
                 "content": "You are a precise job-posting extraction assistant. "
                            "Always respond with valid JSON when asked."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            top_p=0.95,
            max_tokens=max_tokens,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": thinking},
                "reasoning_budget": max_tokens,
            },
            stream=True,
        )
        content_parts = []
        for chunk in completion:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if getattr(delta, "content", None):
                content_parts.append(delta.content)
        return "".join(content_parts).strip()
    except Exception as e:
        print(f"[llm] error: {e}")
        return ""


def parse_json_loose(text: str):
    """Extract JSON from LLM output even if wrapped in markdown fences."""
    if not text:
        return None
    text = text.strip()
    # Strip code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Find first { or [
    start = min([i for i in (text.find("{"), text.find("[")) if i != -1], default=-1)
    if start == -1:
        return None
    # Try progressively shorter slices from the end
    for end in range(len(text), start, -1):
        try:
            return json.loads(text[start:end])
        except Exception:
            continue
    return None


def is_internship_relevant(item: dict) -> bool:
    """LLM check: is this result a current/future internship opening?"""
    prompt = f"""You are filtering web search results for a user looking for CURRENT or UPCOMING internship openings (2024-2025 and future).

Evaluate this search result and decide if it is a real internship job posting (or a page listing such postings). Reject:
- blog posts, tutorials, "how to get a devops internship" guides
- general career advice, salary reports, news articles
- expired/filled postings (if the page says closed/expired)
- unrelated content

Return ONLY valid JSON:
{{
  "is_opening": true|false,
  "confidence": 0.0-1.0,
  "company": "string or empty",
  "role": "string or empty",
  "location": "string or empty",
  "posted_date": "string or empty",
  "deadline": "string or empty",
  "apply_url": "string or empty",
  "status": "active|expired|unknown",
  "reason": "short explanation"
}}

Search result:
TITLE: {item.get('title','')}
URL: {item.get('href','')}
SNIPPET: {item.get('body','')}
PAGE TEXT (truncated): {item.get('page_text','')[:3000]}
"""
    out = llm_call(prompt, max_tokens=2048, thinking=False)
    data = parse_json_loose(out)
    if not isinstance(data, dict):
        return {"is_opening": False, "confidence": 0.0, "reason": "llm parse failed",
                "company": "", "role": "", "location": "", "posted_date": "",
                "deadline": "", "apply_url": "", "status": "unknown"}
    return data


# ---------- Query fan-out ----------
def build_queries(base_query: str) -> list[str]:
    base = base_query.strip()
    suffixes = [
        "", " 2025", " 2024", " remote", " india", " usa", " europe",
        " entry level", " fresher", " apply", " summer 2025", " fall 2025",
        " site:linkedin.com/jobs", " site:indeed.com", " site:glassdoor.com",
        " site:naukri.com", " site:internshala.com", " site:wellfound.com",
        " site:workatastartup.com", " site:greenhouse.io", " site:lever.co",
        " site:workday.com", " site:smartrecruiters.com",
        " jobs", " careers", " hiring", " paid", " graduate",
        " internship program", " student", " university",
    ]
    return [base + s for s in suffixes]


# ---------- DuckDuckGo search ----------
def ddg_search(query: str, max_results: int = PER_QUERY_RESULTS) -> list[dict]:
    out = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                out.append({
                    "query": query,
                    "title": r.get("title", ""),
                    "href": r.get("href", ""),
                    "body": r.get("body", ""),
                })
    except Exception as e:
        print(f"[ddg] error for '{query}': {e}")
    return out


# ---------- Page extraction ----------
def extract_text(url: str) -> str:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        ctype = resp.headers.get("Content-Type", "")
        if "text/html" not in ctype and "text/plain" not in ctype:
            return ""
        soup = BeautifulSoup(resp.text, "lxml")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return soup.get_text(" ", strip=True)[:5000]
    except Exception as e:
        print(f"[fetch] {url}: {e}")
        return ""


def score_result(item: dict) -> float:
    text = (item.get("title", "") + " " + item.get("body", "")).lower()
    score = 0.0
    for kw in JOB_KEYWORDS:
        if kw in text:
            score += 1.0
    if "intern" in text:
        score += 2.0
    if "devops" in text:
        score += 2.0
    return score


def deep_extract(results: list[dict]) -> list[dict]:
    enriched = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        fut_map = {ex.submit(extract_text, r["href"]): r
                   for r in results if r.get("href")}
        for fut in as_completed(fut_map):
            r = fut_map[fut]
            try:
                text = fut.result()
            except Exception:
                text = ""
            r2 = dict(r)
            r2["page_text"] = text
            r2["score"] = score_result(r)
            enriched.append(r2)
    enriched.sort(key=lambda x: x["score"], reverse=True)
    return enriched


# ---------- LLM filtering (parallel) ----------
def llm_filter(results: list[dict]) -> list[dict]:
    """Run LLM relevance check on each result in parallel."""
    kept = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {ex.submit(is_internship_relevant, r): r for r in results}
        for fut in as_completed(fut_map):
            r = fut_map[fut]
            try:
                verdict = fut.result()
            except Exception as e:
                print(f"[llm-filter] error: {e}")
                continue
            if verdict.get("is_opening") and float(verdict.get("confidence", 0)) >= 0.5:
                merged = dict(r)
                merged.update({
                    "llm_company": verdict.get("company", ""),
                    "llm_role": verdict.get("role", ""),
                    "llm_location": verdict.get("location", ""),
                    "llm_posted_date": verdict.get("posted_date", ""),
                    "llm_deadline": verdict.get("deadline", ""),
                    "llm_apply_url": verdict.get("apply_url", "") or r.get("href", ""),
                    "llm_status": verdict.get("status", "unknown"),
                    "llm_confidence": verdict.get("confidence", 0),
                    "llm_reason": verdict.get("reason", ""),
                })
                kept.append(merged)
    kept.sort(key=lambda x: float(x.get("llm_confidence", 0)), reverse=True)
    return kept


# ---------- CSV persistence ----------
CSV_FIELDS = [
    "timestamp", "company", "role", "location", "posted_date",
    "deadline", "status", "apply_url", "source_url", "title",
    "confidence", "reason", "query",
]


def load_existing_urls() -> set:
    if not os.path.exists(CSV_PATH):
        return set()
    urls = set()
    try:
        with open(CSV_PATH, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("apply_url"):
                    urls.add(row["apply_url"])
                if row.get("source_url"):
                    urls.add(row["source_url"])
    except Exception:
        pass
    return urls


def save_to_csv(items: list[dict]) -> tuple[int, int]:
    """Append new (non-duplicate) postings to CSV. Returns (new, skipped)."""
    existing = load_existing_urls()
    new_rows = []
    skipped = 0
    now = datetime.utcnow().isoformat(timespec="seconds") + "Z"

    for it in items:
        apply_url = it.get("llm_apply_url") or it.get("href", "")
        source_url = it.get("href", "")
        if apply_url in existing or source_url in existing:
            skipped += 1
            continue
        existing.add(apply_url)
        existing.add(source_url)
        new_rows.append({
            "timestamp": now,
            "company": it.get("llm_company", ""),
            "role": it.get("llm_role", ""),
            "location": it.get("llm_location", ""),
            "posted_date": it.get("llm_posted_date", ""),
            "deadline": it.get("llm_deadline", ""),
            "status": it.get("llm_status", ""),
            "apply_url": apply_url,
            "source_url": source_url,
            "title": it.get("title", ""),
            "confidence": it.get("llm_confidence", ""),
            "reason": it.get("llm_reason", ""),
            "query": it.get("query", ""),
        })

    if new_rows:
        file_exists = os.path.exists(CSV_PATH)
        with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if not file_exists:
                writer.writeheader()
            writer.writerows(new_rows)

    return len(new_rows), skipped


# ---------- Pipeline ----------
def run_pipeline(base_query: str, deep: bool = True, use_llm: bool = True) -> dict:
    queries = build_queries(base_query)
    all_results = []
    seen = set()
    per_query_log = []

    for q in queries:
        rs = ddg_search(q)
        per_query_log.append({"query": q, "count": len(rs)})
        for r in rs:
            href = r.get("href", "")
            if href and href not in seen:
                seen.add(href)
                all_results.append(r)
        time.sleep(SLEEP_BETWEEN_QUERIES)

    filtered = [r for r in all_results if score_result(r) > 0]

    if deep:
        filtered = deep_extract(filtered)

    if use_llm and filtered:
        filtered = llm_filter(filtered)

    new_count, skipped = save_to_csv(filtered)

    return {
        "base_query": base_query,
        "queries_run": len(queries),
        "raw_results": len(all_results),
        "filtered_results": len(filtered),
        "csv_new_rows": new_count,
        "csv_skipped_dupes": skipped,
        "csv_path": CSV_PATH,
        "per_query": per_query_log,
        "results": filtered,
    }


# ---------- HTML template ----------
TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Deep Internship Search + LLM Filter</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 2rem; background:#0f172a; color:#e2e8f0; }
  h1 { color:#38bdf8; }
  form { display:flex; gap:.5rem; margin-bottom:1.5rem; }
  input[type=text] { flex:1; padding:.6rem; border-radius:6px; border:none; font-size:1rem; }
  button { padding:.6rem 1.2rem; border:none; border-radius:6px; background:#38bdf8; color:#0f172a; font-weight:bold; cursor:pointer; }
  button:disabled { opacity:.5; cursor:wait; }
  .meta { color:#94a3b8; margin-bottom:1rem; }
  .card { background:#1e293b; border-radius:8px; padding:1rem; margin-bottom:.8rem; }
  .card h3 { margin:0 0 .3rem; font-size:1rem; }
  .card h3 a { color:#7dd3fc; text-decoration:none; }
  .card h3 a:hover { text-decoration:underline; }
  .card .url { color:#64748b; font-size:.85rem; word-break:break-all; }
  .card .body { color:#cbd5e1; font-size:.9rem; margin-top:.4rem; }
  .score { background:#38bdf8; color:#0f172a; padding:.1rem .4rem; border-radius:4px; font-size:.75rem; font-weight:bold; }
  .badge { display:inline-block; padding:.1rem .5rem; border-radius:4px; font-size:.75rem; margin-right:.3rem; }
  .badge-active { background:#22c55e; color:#0f172a; }
  .badge-expired { background:#ef4444; color:#fff; }
  .badge-unknown { background:#64748b; color:#fff; }
  .loading { color:#fbbf24; }
  details { margin-top:.5rem; }
  pre { white-space:pre-wrap; background:#0f172a; padding:.6rem; border-radius:6px; font-size:.8rem; max-height:250px; overflow:auto; }
  .kv { color:#94a3b8; font-size:.85rem; margin:.2rem 0; }
</style>
</head>
<body>
<h1>🔍 Deep Internship Search + LLM Filter</h1>
<form id="searchForm">
  <input type="text" id="q" placeholder="e.g. devops internship openings" value="devops internship openings" required>
  <button type="submit" id="btn">Search &amp; Filter</button>
</form>
<div class="meta" id="meta"></div>
<div id="results"></div>

<script>
const form = document.getElementById('searchForm');
const btn = document.getElementById('btn');
const meta = document.getElementById('meta');
const resultsDiv = document.getElementById('results');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = document.getElementById('q').value.trim();
  if (!q) return;
  btn.disabled = true;
  btn.textContent = 'Working…';
  meta.innerHTML = '<span class="loading">Running deep search + LLM filter… this can take a few minutes.</span>';
  resultsDiv.innerHTML = '';

  try {
    const res = await fetch('/search?q=' + encodeURIComponent(q));
    const data = await res.json();
    if (data.error) { meta.textContent = 'Error: ' + data.error; return; }

    meta.textContent = `Queries: ${data.queries_run} | Raw: ${data.raw_results} | Kept: ${data.filtered_results} | CSV new: ${data.csv_new_rows} (skipped dupes: ${data.csv_skipped_dupes}) | File: ${data.csv_path}`;

    data.results.forEach((r, i) => {
      const div = document.createElement('div');
      div.className = 'card';
      const status = r.llm_status || 'unknown';
      const badge = `<span class="badge badge-${status}">${status}</span>`;
      const score = r.llm_confidence !== undefined ? `<span class="score">conf ${Number(r.llm_confidence).toFixed(2)}</span>` : '';
      const applyUrl = r.llm_apply_url || r.href;
      div.innerHTML = `
        <h3><a href="${applyUrl}" target="_blank" rel="noopener">${i+1}. ${r.llm_company ? escapeHtml(r.llm_company) + ' — ' : ''}${escapeHtml(r.llm_role || r.title || r.href)}</a> ${score} ${badge}</h3>
        <div class="kv"><b>Location:</b> ${escapeHtml(r.llm_location || '—')} &nbsp;|&nbsp; <b>Posted:</b> ${escapeHtml(r.llm_posted_date || '—')} &nbsp;|&nbsp; <b>Deadline:</b> ${escapeHtml(r.llm_deadline || '—')}</div>
        <div class="url"><a href="${applyUrl}" target="_blank" rel="noopener">${applyUrl}</a></div>
        <div class="body">${escapeHtml(r.body || '')}</div>
        ${r.llm_reason ? `<div class="kv"><b>LLM reason:</b> ${escapeHtml(r.llm_reason)}</div>` : ''}
        ${r.page_text ? `<details><summary>Extracted page text (first 5000 chars)</summary><pre>${escapeHtml(r.page_text)}</pre></details>` : ''}
      `;
      resultsDiv.appendChild(div);
    });
  } catch (err) {
    meta.textContent = 'Request failed: ' + err.message;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Search & Filter';
  }
});

function escapeHtml(s) {
  if (!s) return '';
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
</script>
</body>
</html>
"""


# ---------- Routes ----------
@app.route("/")
def index():
    return render_template_string(TEMPLATE)


@app.route("/search")
def search():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify({"error": "missing query parameter 'q'"}), 400
    deep = request.args.get("deep", "1") != "0"
    use_llm = request.args.get("llm", "1") != "0"
    try:
        data = run_pipeline(q, deep=deep, use_llm=use_llm)
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/csv")
def download_csv():
    """Download the accumulated CSV file."""
    if not os.path.exists(CSV_PATH):
        return jsonify({"error": "no CSV yet — run a search first"}), 404
    with open(CSV_PATH, "rb") as f:
        data = f.read()
    from flask import Response
    return Response(
        data,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={os.path.basename(CSV_PATH)}"}
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
