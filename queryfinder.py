# queryfinder.py  (pro)
# pip install flask ddgs requests beautifulsoup4 lxml openai waitress

import os
import re
import csv
import time
import json
import uuid
import signal
import logging
import threading
from queue import Queue, Empty
from datetime import datetime, timezone
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from bs4 import BeautifulSoup
from flask import (
    Flask, request, jsonify, render_template_string,
    Response, stream_with_context,
)
from openai import OpenAI

# ddgs (new name) with fallback to duckduckgo_search (old name)
try:
    from ddgs import DDGS
    DDG_LIB = "ddgs"
except ImportError:
    from duckduckgo_search import DDGS
    DDG_LIB = "duckduckgo_search"

app = Flask(__name__)

# ---------- Logging ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("queryfinder")

# ---------- NVIDIA NIM client ----------
NVIDIA_API_KEY = os.environ.get(
    "NVIDIA_API_KEY",
    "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",
)
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY,
)
MODEL_NAME = os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")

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
SLEEP_BETWEEN_QUERIES = 1.5
CSV_PATH = os.environ.get("CSV_PATH", "internships.csv")
JOB_TTL_SECONDS = 3600

JOB_KEYWORDS = [
    "intern", "internship", "devops", "sre", "site reliability",
    "cloud engineer", "platform engineer", "apply", "opening",
    "position", "role", "hiring", "vacancy", "job", "career",
]

DEPTH_PRESETS = {
    "quick":    {"queries":  8, "per_query": 15, "llm_batch": 10},
    "standard": {"queries": 15, "per_query": 20, "llm_batch":  8},
    "deep":     {"queries": 25, "per_query": 30, "llm_batch":  5},
    "extreme":  {"queries": 40, "per_query": 40, "llm_batch":  3},
}

# ---------- Helpers ----------
def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

# ---------- Job registry ----------
jobs = {}
jobs_lock = threading.Lock()

def _prune_jobs():
    cutoff = time.time() - JOB_TTL_SECONDS
    with jobs_lock:
        stale = [jid for jid, j in jobs.items() if j["created_at"] < cutoff]
        for jid in stale:
            jobs.pop(jid, None)

def new_job(query: str, options: dict) -> str:
    _prune_jobs()
    job_id = uuid.uuid4().hex[:8]
    job = {
        "id": job_id,
        "query": query,
        "options": options,
        "events": [],
        "lock": threading.Lock(),
        "done": threading.Event(),
        "result": None,
        "error": None,
        "created_at": time.time(),
    }
    with jobs_lock:
        jobs[job_id] = job
    threading.Thread(target=_run_job, args=(job,), daemon=True, name=f"job-{job_id}").start()
    return job_id

def emit(job, event: dict):
    event["ts"] = utcnow_iso()
    with job["lock"]:
        job["events"].append(event)

def _run_job(job):
    try:
        job["result"] = run_pipeline(job["query"], job["options"], lambda e: emit(job, e))
    except Exception as e:
        job["error"] = str(e)
        log.exception("job %s failed", job["id"])
        emit(job, {"type": "log", "level": "error", "msg": f"Fatal: {e}"})
    finally:
        job["done"].set()

# ---------- LLM helpers ----------
def llm_call(prompt: str, max_tokens: int = 4096, thinking: bool = False) -> str:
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
        parts = []
        for chunk in completion:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if getattr(delta, "content", None):
                parts.append(delta.content)
        return "".join(parts).strip()
    except Exception as e:
        log.warning("llm error: %s", e)
        return ""

def parse_json_loose(text: str):
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        return None
    start = min(starts)
    for end in range(len(text), start, -1):
        try:
            return json.loads(text[start:end])
        except Exception:
            continue
    return None

BATCH_PROMPT = """Analyze these search results and identify which are CURRENT or UPCOMING internship/job openings (2024-2025 and future).

Reject: blog posts, tutorials, "how to get a job" guides, salary reports, news articles, expired/filled postings, unrelated content.

For EACH input result, return an object:
{{"id": N, "is_opening": true|false, "confidence": 0.0-1.0,
  "company": "", "role": "", "location": "", "posted_date": "",
  "deadline": "", "apply_url": "", "status": "active|expired|unknown",
  "reason": "short"}}

Input results (JSON array):
{payload}

Return ONLY a JSON array of objects, one per input, preserving "id". No markdown, no commentary."""

def llm_filter_batch(batch: list[dict]) -> list[dict]:
    if not batch:
        return []
    payload = []
    for i, r in enumerate(batch):
        payload.append({
            "id": i,
            "title": (r.get("title") or "")[:200],
            "url": r.get("href", ""),
            "snippet": (r.get("body") or "")[:400],
            "excerpt": (r.get("page_text") or "")[:800],
        })
    prompt = BATCH_PROMPT.format(payload=json.dumps(payload, ensure_ascii=False))
    out = llm_call(prompt, max_tokens=4096, thinking=False)
    parsed = parse_json_loose(out)
    if not isinstance(parsed, list):
        return []
    results = []
    for v in parsed:
        if not isinstance(v, dict):
            continue
        idx = v.get("id")
        if not isinstance(idx, int) or idx < 0 or idx >= len(batch):
            continue
        r = batch[idx]
        merged = dict(r)
        merged.update({
            "llm_is_opening": bool(v.get("is_opening", False)),
            "llm_confidence": float(v.get("confidence", 0) or 0),
            "llm_company": (v.get("company") or "").strip(),
            "llm_role": (v.get("role") or "").strip(),
            "llm_location": (v.get("location") or "").strip(),
            "llm_posted_date": (v.get("posted_date") or "").strip(),
            "llm_deadline": (v.get("deadline") or "").strip(),
            "llm_apply_url": (v.get("apply_url") or "").strip() or r.get("href", ""),
            "llm_status": (v.get("status") or "unknown").strip(),
            "llm_reason": (v.get("reason") or "").strip(),
        })
        results.append(merged)
    return results

CHAT_CLASSIFY_PROMPT = """You are an internship-finding assistant. The user has been searching for "{last_query}".

User message: "{message}"

Decide:
- If the user wants to find / add / collect MORE internships or jobs (possibly refining the topic), return:
  {{"action": "search", "query": "<clean search query>"}}
- If the user is asking a question or making conversation, return:
  {{"action": "chat", "response": "<short helpful answer>"}}

Return ONLY valid JSON."""

def classify_chat(message: str, last_query: str) -> dict:
    prompt = CHAT_CLASSIFY_PROMPT.format(last_query=last_query, message=message)
    out = llm_call(prompt, max_tokens=512, thinking=False)
    data = parse_json_loose(out)
    if isinstance(data, dict) and data.get("action") in ("search", "chat"):
        return data
    return {"action": "search", "query": message}

# ---------- Query fan-out ----------
def build_queries(base_query: str, limit: int = 25) -> list[str]:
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
    return [base + s for s in suffixes[:limit]]

# ---------- DuckDuckGo with retry ----------
def ddg_search(query: str, max_results: int = 30, retries: int = 3) -> list[dict]:
    out = []
    for attempt in range(1, retries + 1):
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results):
                    out.append({
                        "query": query,
                        "title": r.get("title", ""),
                        "href": r.get("href", ""),
                        "body": r.get("body", ""),
                    })
            return out
        except Exception as e:
            log.warning("ddg attempt %d/%d failed for %r: %s", attempt, retries, query, e)
            if attempt < retries:
                time.sleep(2 * attempt)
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
    except Exception:
        return ""

def score_result(item: dict) -> float:
    text = (item.get("title", "") + " " + item.get("body", "")).lower()
    s = 0.0
    for kw in JOB_KEYWORDS:
        if kw in text:
            s += 1.0
    if "intern" in text:
        s += 2.0
    if "devops" in text:
        s += 2.0
    return s

def deep_extract(results: list[dict], emit_fn) -> list[dict]:
    enriched = []
    total = len(results)
    done = 0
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
            done += 1
            emit_fn({"type": "progress", "step": "fetch",
                     "current": done, "total": total})
    enriched.sort(key=lambda x: x["score"], reverse=True)
    return enriched

# ---------- CSV ----------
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
    except Exception as e:
        log.warning("csv read error: %s", e)
    return urls

def save_to_csv(items: list[dict]) -> tuple[int, int]:
    existing = load_existing_urls()
    new_rows = []
    skipped = 0
    now = utcnow_iso()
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
        exists = os.path.exists(CSV_PATH)
        with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if not exists:
                w.writeheader()
            w.writerows(new_rows)
    return len(new_rows), skipped

# ---------- Pipeline ----------
def run_pipeline(base_query: str, options: dict, emit_fn) -> dict:
    depth = options.get("depth", "standard")
    preset = DEPTH_PRESETS.get(depth, DEPTH_PRESETS["standard"])
    q_limit = int(options.get("queries") or preset["queries"])
    per_query = int(options.get("per_query") or preset["per_query"])
    batch_size = int(options.get("llm_batch") or preset["llm_batch"])
    target = int(options.get("target_results") or 100)
    deep = bool(options.get("deep", True))
    use_llm = bool(options.get("use_llm", True))

    queries = build_queries(base_query, limit=q_limit)
    emit_fn({"type": "log", "level": "step",
             "msg": f"Pipeline start | query={base_query!r} | depth={depth} | "
                    f"queries={len(queries)} | per_query={per_query} | "
                    f"target={target} | llm={use_llm} | deep={deep} | ddg={DDG_LIB}"})

    # Stage 1: DDG search
    all_results = []
    seen = set()
    for i, q in enumerate(queries, 1):
        emit_fn({"type": "log", "level": "info",
                 "msg": f"[DDG {i}/{len(queries)}] {q}"})
        rs = ddg_search(q, max_results=per_query)
        emit_fn({"type": "log", "level": "info", "msg": f"  -> {len(rs)} hits"})
        for r in rs:
            href = r.get("href", "")
            if href and href not in seen:
                seen.add(href)
                all_results.append(r)
        emit_fn({"type": "progress", "step": "ddg",
                 "current": i, "total": len(queries)})
        time.sleep(SLEEP_BETWEEN_QUERIES)

    emit_fn({"type": "log", "level": "success",
             "msg": f"Stage 1 done: {len(all_results)} unique URLs"})

    # Stage 2: heuristic filter
    filtered = [r for r in all_results if score_result(r) > 0]
    emit_fn({"type": "log", "level": "success",
             "msg": f"Stage 2 done: {len(filtered)} heuristic matches"})

    # Stage 3: deep fetch
    if deep and filtered:
        emit_fn({"type": "log", "level": "step",
                 "msg": f"Stage 3: fetching {len(filtered)} pages..."})
        filtered = deep_extract(filtered, emit_fn)
        emit_fn({"type": "log", "level": "success",
                 "msg": f"Stage 3 done: extracted {len(filtered)} pages"})

    # Stage 4: LLM batch filter
    kept = []
    if use_llm and filtered:
        emit_fn({"type": "log", "level": "step",
                 "msg": f"Stage 4: LLM filtering in batches of {batch_size}"})
        total_batches = (len(filtered) + batch_size - 1) // batch_size
        for bi in range(total_batches):
            if len(kept) >= target:
                emit_fn({"type": "log", "level": "success",
                         "msg": f"Target reached ({len(kept)}/{target})"})
                break
            batch = filtered[bi * batch_size:(bi + 1) * batch_size]
            emit_fn({"type": "log", "level": "info",
                     "msg": f"[LLM {bi+1}/{total_batches}] analyzing {len(batch)} results"})
            verdicts = llm_filter_batch(batch)
            for v in verdicts:
                if v.get("llm_is_opening") and v.get("llm_confidence", 0) >= 0.5:
                    kept.append(v)
                    emit_fn({"type": "result", "data": v})
            emit_fn({"type": "progress", "step": "llm",
                     "current": bi + 1, "total": total_batches,
                     "extra": f"kept {len(kept)}"})
    else:
        kept = filtered

    # Stage 5: CSV
    new_count, skipped = save_to_csv(kept)
    emit_fn({"type": "log", "level": "success",
             "msg": f"CSV: +{new_count} new rows, {skipped} dupes skipped -> {CSV_PATH}"})

    return {
        "base_query": base_query,
        "depth": depth,
        "queries_run": len(queries),
        "raw_results": len(all_results),
        "filtered_results": len(filtered),
        "kept": len(kept),
        "target": target,
        "csv_new_rows": new_count,
        "csv_skipped_dupes": skipped,
        "csv_path": CSV_PATH,
    }

# ---------- HTML template ----------
TEMPLATE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Deep Internship Search · Pro</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, sans-serif;
         background:#0b1220; color:#e2e8f0; height:100vh; display:flex; flex-direction:column; }
  header { padding:.7rem 1rem; background:#111a2e; border-bottom:1px solid #1e293b;
           display:flex; gap:.6rem; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:1rem; margin:0; color:#38bdf8; }
  input[type=text], select, input[type=number] {
    padding:.5rem .6rem; border-radius:6px; border:1px solid #334155;
    background:#0f172a; color:#e2e8f0; font-size:.9rem;
  }
  #q { flex:1; min-width:240px; }
  button { padding:.5rem 1rem; border:none; border-radius:6px;
           background:#38bdf8; color:#0b1220; font-weight:bold; cursor:pointer; font-size:.9rem; }
  button:disabled { opacity:.5; cursor:wait; }
  button.ghost { background:#334155; color:#e2e8f0; }
  label { font-size:.8rem; color:#94a3b8; display:flex; flex-direction:column; gap:.15rem; }
  .main { flex:1; display:grid; grid-template-columns: 440px 1fr; gap:.6rem;
          padding:.6rem; overflow:hidden; }
  .pane { background:#0f172a; border:1px solid #1e293b; border-radius:8px;
          overflow:hidden; display:flex; flex-direction:column; }
  .pane-header { padding:.4rem .7rem; background:#111a2e; border-bottom:1px solid #1e293b;
                 font-size:.8rem; color:#94a3b8; display:flex; justify-content:space-between; }
  .terminal { flex:1; overflow-y:auto; padding:.6rem; font-family: 'Menlo','Monaco',monospace;
              font-size:.78rem; line-height:1.45; white-space:pre-wrap; word-break:break-word; }
  .log-info { color:#94a3b8; }
  .log-success { color:#22c55e; }
  .log-warn { color:#fbbf24; }
  .log-error { color:#ef4444; }
  .log-step { color:#38bdf8; font-weight:bold; }
  .ts { color:#475569; margin-right:.4rem; }
  .progress { height:6px; background:#1e293b; border-radius:3px; overflow:hidden; margin:.4rem .7rem; }
  .progress-bar { height:100%; background:#38bdf8; width:0%; transition: width .2s; }
  .results { flex:1; overflow-y:auto; padding:.6rem; }
  .card { background:#1e293b; border-radius:8px; padding:.8rem; margin-bottom:.6rem;
          border-left:3px solid #22c55e; }
  .card h3 { margin:0 0 .3rem; font-size:.95rem; }
  .card h3 a { color:#7dd3fc; text-decoration:none; }
  .card h3 a:hover { text-decoration:underline; }
  .card .kv { color:#94a3b8; font-size:.8rem; margin:.15rem 0; }
  .card .url { color:#64748b; font-size:.78rem; word-break:break-all; }
  .card .body { color:#cbd5e1; font-size:.85rem; margin-top:.3rem; }
  .badge { display:inline-block; padding:.05rem .4rem; border-radius:4px;
           font-size:.7rem; margin-right:.3rem; font-weight:bold; }
  .badge-active { background:#22c55e; color:#0b1220; }
  .badge-expired { background:#ef4444; color:#fff; }
  .badge-unknown { background:#64748b; color:#fff; }
  .score { background:#38bdf8; color:#0b1220; padding:.05rem .35rem;
           border-radius:4px; font-size:.7rem; font-weight:bold; }
  .chat { display:flex; gap:.5rem; padding:.6rem; background:#111a2e;
          border-top:1px solid #1e293b; align-items:center; }
  .chat input { flex:1; }
  .chat .msg { color:#94a3b8; font-size:.8rem; max-width:320px;
               overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
</style>
</head>
<body>
<header>
  <h1>🔍 Internship Finder Pro</h1>
  <input type="text" id="q" value="devops internship openings" placeholder="search query…">
  <label>Depth
    <select id="depth">
      <option value="quick">Quick</option>
      <option value="standard" selected>Standard</option>
      <option value="deep">Deep</option>
      <option value="extreme">Extreme</option>
    </select>
  </label>
  <label>Target
    <input type="number" id="target" value="100" min="10" max="1000" step="10" style="width:80px">
  </label>
  <label>Per query
    <input type="number" id="per_query" value="20" min="5" max="50" step="5" style="width:70px">
  </label>
  <label>LLM
    <select id="use_llm"><option value="1" selected>On</option><option value="0">Off</option></select>
  </label>
  <button id="btn">Search</button>
  <button id="csvBtn" class="ghost" title="Download CSV">CSV</button>
</header>

<div class="main">
  <div class="pane">
    <div class="pane-header">
      <span>Terminal — live</span>
      <span id="progressLabel">idle</span>
    </div>
    <div class="progress"><div class="progress-bar" id="progressBar"></div></div>
    <div class="terminal" id="terminal"></div>
  </div>

  <div class="pane">
    <div class="pane-header">
      <span>Results (deduped)</span>
      <span id="countLabel">0 openings</span>
    </div>
    <div class="results" id="results"></div>
  </div>
</div>

<div class="chat">
  <input type="text" id="chatInput" placeholder="Chat: e.g. 'add more data science internships in bangalore' or 'what did we find?'">
  <button id="chatBtn">Send</button>
  <div class="msg" id="chatMsg"></div>
</div>

<script>
const $ = id => document.getElementById(id);
const terminal = $('terminal'), results = $('results'), bar = $('progressBar');
const progressLabel = $('progressLabel'), countLabel = $('countLabel');
const seenUrls = new Set();
let currentES = null;
let lastQuery = '';

function log(msg, level='info') {
  const div = document.createElement('div');
  div.className = 'log-' + level;
  const now = new Date().toISOString().substring(11, 19);
  div.innerHTML = `<span class="ts">${now}</span>${escapeHtml(msg)}`;
  terminal.appendChild(div);
  terminal.scrollTop = terminal.scrollHeight;
  while (terminal.childElementCount > 2000) terminal.removeChild(terminal.firstChild);
}

function escapeHtml(s) {
  if (s == null) return '';
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function setProgress(step, cur, total, extra) {
  const pct = total ? Math.round((cur / total) * 100) : 0;
  bar.style.width = pct + '%';
  progressLabel.textContent = `${step} ${cur}/${total}${extra ? ' · ' + extra : ''}`;
}

function addResult(r) {
  const url = r.llm_apply_url || r.href || '';
  if (!url || seenUrls.has(url)) return;
  seenUrls.add(url);
  const status = r.llm_status || 'unknown';
  const badge = `<span class="badge badge-${status}">${status}</span>`;
  const conf = r.llm_confidence != null
      ? `<span class="score">conf ${Number(r.llm_confidence).toFixed(2)}</span>` : '';
  const card = document.createElement('div');
  card.className = 'card';
  card.innerHTML = `
    <h3><a href="${escapeHtml(url)}" target="_blank" rel="noopener">
      ${escapeHtml(r.llm_company ? r.llm_company + ' — ' : '')}${escapeHtml(r.llm_role || r.title || url)}
    </a> ${conf} ${badge}</h3>
    <div class="kv"><b>Location:</b> ${escapeHtml(r.llm_location || '—')} ·
      <b>Posted:</b> ${escapeHtml(r.llm_posted_date || '—')} ·
      <b>Deadline:</b> ${escapeHtml(r.llm_deadline || '—')}</div>
    <div class="url"><a href="${escapeHtml(url)}" target="_blank" rel="noopener">${escapeHtml(url)}</a></div>
    <div class="body">${escapeHtml(r.body || '')}</div>
    ${r.llm_reason ? `<div class="kv"><b>LLM:</b> ${escapeHtml(r.llm_reason)}</div>` : ''}
  `;
  results.insertBefore(card, results.firstChild);
  countLabel.textContent = `${seenUrls.size} openings`;
}

function attachStream(jobId) {
  if (currentES) currentES.close();
  const es = new EventSource('/stream/' + jobId);
  currentES = es;
  es.onmessage = (e) => {
    let ev;
    try { ev = JSON.parse(e.data); } catch { return; }
    if (ev.type === 'log') {
      log(ev.msg, ev.level || 'info');
    } else if (ev.type === 'progress') {
      setProgress(ev.step, ev.current, ev.total, ev.extra || '');
    } else if (ev.type === 'result') {
      addResult(ev.data);
    } else if (ev.type === 'done') {
      log('=== Job complete ===', 'success');
      es.close();
      currentES = null;
    }
  };
  es.onerror = () => {
    // Browser will auto-reconnect; log once only if stream is gone
    if (currentES) {
      log('SSE connection interrupted — reconnecting…', 'warn');
    }
  };
}

async function startSearch() {
  const q = $('q').value.trim();
  if (!q) return;
  lastQuery = q;
  seenUrls.clear(); results.innerHTML = ''; terminal.innerHTML = '';
  countLabel.textContent = '0 openings';
  $('btn').disabled = true;
  log(`Starting search: ${q}`, 'step');
  try {
    const res = await fetch('/start', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        query: q,
        depth: $('depth').value,
        target_results: parseInt($('target').value, 10) || 100,
        per_query: parseInt($('per_query').value, 10) || 20,
        use_llm: $('use_llm').value === '1',
      }),
    });
    const data = await res.json();
    if (data.error) { log('Error: ' + data.error, 'error'); return; }
    log(`Job ${data.job_id} started`, 'info');
    attachStream(data.job_id);
  } catch (e) {
    log('Request failed: ' + e.message, 'error');
  } finally {
    $('btn').disabled = false;
  }
}

async function sendChat() {
  const msg = $('chatInput').value.trim();
  if (!msg) return;
  $('chatInput').value = '';
  $('chatMsg').textContent = 'thinking…';
  log(`[chat] ${msg}`, 'step');
  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: msg, last_query: lastQuery}),
    });
    const data = await res.json();
    if (data.action === 'search') {
      lastQuery = data.query;
      $('chatMsg').textContent = `searching: ${data.query}`;
      log(`[chat→search] ${data.query}`, 'step');
      attachStream(data.job_id);
    } else {
      $('chatMsg').textContent = data.response;
      log(`[chat] ${data.response}`, 'info');
    }
  } catch (e) {
    log('Chat failed: ' + e.message, 'error');
    $('chatMsg').textContent = 'error';
  }
}

$('btn').addEventListener('click', startSearch);
$('q').addEventListener('keydown', e => { if (e.key === 'Enter') startSearch(); });
$('chatBtn').addEventListener('click', sendChat);
$('chatInput').addEventListener('keydown', e => { if (e.key === 'Enter') sendChat(); });
$('csvBtn').addEventListener('click', () => window.open('/csv', '_blank'));

log('Ready. Enter a query and click Search.', 'info');
</script>
<footer style="padding:.6rem; border-top:1px solid #1e293b; text-align:center; font-size:.75rem; color:#64748b;">
  Built by <strong>Gopal Sahani (Developer)</strong> —
  <a href="https://github.com/Kgsflink" target="_blank" rel="noopener" style="color:#38bdf8;">github.com/Kgsflink</a>
</footer>
</body>
</html>
"""

# ---------- Routes ----------
@app.route("/")
def index():
    return render_template_string(TEMPLATE)

@app.route("/health")
def health():
    return jsonify({
        "ok": True,
        "ddg_lib": DDG_LIB,
        "model": MODEL_NAME,
        "csv": CSV_PATH,
        "jobs": len(jobs),
    })

@app.route("/start", methods=["POST"])
def start():
    data = request.get_json(force=True) or {}
    q = (data.get("query") or "").strip()
    if not q:
        return jsonify({"error": "missing query"}), 400
    options = {
        "depth": data.get("depth", "standard"),
        "target_results": int(data.get("target_results", 100) or 100),
        "per_query": int(data.get("per_query", 20) or 20),
        "use_llm": bool(data.get("use_llm", True)),
        "deep": bool(data.get("deep", True)),
    }
    job_id = new_job(q, options)
    return jsonify({"job_id": job_id, "query": q})

@app.route("/stream/<job_id>")
def stream(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        return Response("job not found", status=404, mimetype="text/plain")

    last_id = request.headers.get("Last-Event-ID")
    start_idx = int(last_id) + 1 if (last_id and last_id.isdigit()) else 0

    def gen():
        idx = start_idx
        keepalive_at = time.time()
        while True:
            with job["lock"]:
                events = job["events"][idx:]
                current_len = len(job["events"])
            for e in events:
                yield f"id: {idx}\ndata: {json.dumps(e)}\n\n"
                idx += 1
                keepalive_at = time.time()
            if job["done"].is_set() and idx >= current_len:
                yield f"data: {json.dumps({'type':'done'})}\n\n"
                break
            if time.time() - keepalive_at > 15:
                yield ": keepalive\n\n"
                keepalive_at = time.time()
            time.sleep(0.2)

    # NOTE: do NOT set Connection: keep-alive — waitress rejects hop-by-hop headers.
    return Response(
        stream_with_context(gen()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

@app.route("/result/<job_id>")
def result(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "not found"}), 404
    if not job["done"].is_set():
        return jsonify({"error": "still running"}), 202
    return jsonify({"result": job["result"], "error": job["error"]})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True) or {}
    message = (data.get("message") or "").strip()
    last_query = (data.get("last_query") or "").strip()
    if not message:
        return jsonify({"error": "empty message"}), 400

    verdict = classify_chat(message, last_query)
    if verdict.get("action") == "search":
        q = (verdict.get("query") or message).strip()
        options = {
            "depth": "standard",
            "target_results": 50,
            "per_query": 20,
            "use_llm": True,
            "deep": True,
        }
        job_id = new_job(q, options)
        return jsonify({"action": "search", "job_id": job_id, "query": q})
    return jsonify({"action": "chat",
                    "response": verdict.get("response", "ok")})

@app.route("/csv")
def download_csv():
    if not os.path.exists(CSV_PATH):
        return jsonify({"error": "no CSV yet"}), 404
    with open(CSV_PATH, "rb") as f:
        data = f.read()
    return Response(
        data,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={os.path.basename(CSV_PATH)}"},
    )

@app.route("/jobs")
def list_jobs():
    with jobs_lock:
        items = [{"id": j["id"], "query": j["query"],
                  "done": j["done"].is_set(),
                  "age": round(time.time() - j["created_at"], 1)}
                 for j in jobs.values()]
    return jsonify({"jobs": items})

# ---------- Entrypoint ----------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    def _graceful_shutdown(signum, frame):
        log.info("Shutting down…")
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _graceful_shutdown)
    signal.signal(signal.SIGINT, _graceful_shutdown)

    try:
        from waitress import serve
        log.info("Starting production server (waitress) on 0.0.0.0:%d", port)
        log.info("DDG library: %s | model: %s | csv: %s", DDG_LIB, MODEL_NAME, CSV_PATH)
        serve(app, host="0.0.0.0", port=port, threads=20, channel_timeout=600)
    except ImportError:
        log.warning("waitress not installed — falling back to Flask dev server.")
        app.run(host="0.0.0.0", port=port, threaded=True, debug=False, use_reloader=False)