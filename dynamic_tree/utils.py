"""this code contains some small widely used function"""

import os
import pickle
import json
import copy
import threading
try:
    from ddgs import DDGS
    ddgs = DDGS()
    HAS_DDGS = True
except ImportError:
    ddgs = None
    HAS_DDGS = False

try:
    import requests
    from bs4 import BeautifulSoup
    HAS_SCRAPING = True
except ImportError:
    HAS_SCRAPING = False

from qwen import QwenManager

# Uses DEFAULT_LLM_BASE_URLS (honors the LLM_BASE_URLS env var) rather than a
# hardcoded list, so this fallback formatter targets the same backends as the
# rest of a given run instead of silently falling back to dead default ports.
Manager = QwenManager()

def save_pickle(obj, filename):
    if not os.path.dirname(filename):
        filename = os.path.join("pickle_files", filename)
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "wb") as f:
        pickle.dump(obj, f)
    print(f"[OK] Saved {filename}")

def load_pickle(filepath):
    with open(filepath, "rb") as f:
        return pickle.load(f)

def get_results_from_web(search_text):
    """ search from duckduckgo and return list of dicts """
    return ddgs.text(search_text)

def _convert_date(date_str: str) -> str:
    """Convert date from M/D/YYYY or various formats to YYYY-MM-DD."""
    if not date_str:
        return None
    from datetime import datetime as dt
    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return dt.strptime(date_str.strip(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    print(f"[!] Could not parse date: {date_str}")
    return None


def _load_dotenv_best_effort() -> None:
    """Populate os.environ from the nearest .env / keystore.env (setdefault — never
    overrides a real env var or a shell `export`).

    utils is imported before any LLMClient is constructed, and only LLMClient used to
    load the .env, so a WEBSEARCH_ENDPOINT set in .env was previously ignored (the
    service silently fell back to localhost:8002). Loading it here fixes that for both
    the Qwen and GPT code paths.
    """
    from pathlib import Path
    here = Path(__file__).resolve()
    candidates = [Path.cwd() / ".env", Path.cwd() / "keystore.env"]
    for parent in (here.parent, *here.parents):
        candidates.append(parent / ".env")
        candidates.append(parent / "keystore.env")
    seen = set()
    for candidate in candidates:
        try:
            if candidate in seen or not candidate.is_file():
                continue
        except OSError:
            continue
        seen.add(candidate)
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv_best_effort()


def _resolve_websearch_endpoints() -> list:
    """Endpoints to load-balance across. Prefer WEBSEARCH_ENDPOINTS (a comma/space/
    newline-separated list) then WEBSEARCH_ENDPOINT (single), else localhost."""
    raw = (os.getenv("WEBSEARCH_ENDPOINTS")
           or os.getenv("WEBSEARCH_ENDPOINT")
           or "http://localhost:8002/search")
    endpoints = [p.strip() for p in raw.replace(",", " ").split() if p.strip()]
    return endpoints or ["http://localhost:8002/search"]


# Load-balanced pool of websearch hosts. Add capacity by pointing WEBSEARCH_ENDPOINTS at
# several identical services, e.g.
#   export WEBSEARCH_ENDPOINTS="http://host1:8002/search,http://host2:8002/search"
WEBSEARCH_ENDPOINTS = _resolve_websearch_endpoints()
# Backward-compatible alias (run_gpt banner / external imports) — the first host.
WEBSEARCH_ENDPOINT = WEBSEARCH_ENDPOINTS[0]
WEBSEARCH_QUERY_TIMEOUT = float(os.getenv("WEBSEARCH_QUERY_TIMEOUT", "20"))
WEBSEARCH_CONTENT_TIMEOUT = float(os.getenv("WEBSEARCH_CONTENT_TIMEOUT", "20"))
# In-flight caps are PER ENDPOINT — aggregate concurrency = value × number of endpoints.
# (With a single endpoint this matches the previous global behaviour.)
WEBSEARCH_MAX_INFLIGHT_QUERIES = max(1, int(os.getenv("WEBSEARCH_MAX_INFLIGHT_QUERIES", "8")))
WEBSEARCH_MAX_INFLIGHT_CONTENT = max(1, int(os.getenv("WEBSEARCH_MAX_INFLIGHT_CONTENT", "4")))
# Having SEARCH_WEB fetch full page content per result is redundant — the agent scrapes
# the URLs it picks in a separate SCRAPE_RESULTS step — and costs ~5s/query on the
# service (headless-browser crawl). Default off; set true to restore the old behaviour.
WEBSEARCH_SEARCH_FETCH_CONTENT = os.getenv("WEBSEARCH_SEARCH_FETCH_CONTENT", "false").lower() == "true"

# One semaphore per endpoint, so a slow/stuck host only throttles its own share and a
# timeout there doesn't starve requests routed to healthy hosts.
_WEBSEARCH_QUERY_SEMAPHORES = [threading.BoundedSemaphore(WEBSEARCH_MAX_INFLIGHT_QUERIES)
                               for _ in WEBSEARCH_ENDPOINTS]
_WEBSEARCH_CONTENT_SEMAPHORES = [threading.BoundedSemaphore(WEBSEARCH_MAX_INFLIGHT_CONTENT)
                                 for _ in WEBSEARCH_ENDPOINTS]
_ENDPOINT_RR_LOCK = threading.Lock()
_endpoint_rr_counter = 0


def _next_endpoint_index() -> int:
    """Round-robin index across WEBSEARCH_ENDPOINTS (thread-safe)."""
    global _endpoint_rr_counter
    with _ENDPOINT_RR_LOCK:
        idx = _endpoint_rr_counter % len(WEBSEARCH_ENDPOINTS)
        _endpoint_rr_counter += 1
    return idx


_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_QUERY_RESULTS = {}
_INFLIGHT_CONTENT_RESULTS = {}


def _stable_request_key(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _run_deduped_request(inflight_map: dict, key: str, fn):
    with _INFLIGHT_LOCK:
        entry = inflight_map.get(key)
        if entry is None:
            entry = {
                "event": threading.Event(),
                "result": None,
                "error": None,
            }
            inflight_map[key] = entry
            owner = True
        else:
            owner = False

    if owner:
        try:
            result = fn()
            entry["result"] = copy.deepcopy(result)
        except Exception as exc:
            entry["error"] = exc
            raise
        finally:
            entry["event"].set()
            with _INFLIGHT_LOCK:
                inflight_map.pop(key, None)
        if entry["error"] is not None:
            raise entry["error"]
        return copy.deepcopy(entry["result"])

    entry["event"].wait()
    if entry.get("error") is not None:
        raise entry["error"]
    return copy.deepcopy(entry["result"])


def _post_to_websearch(payload: dict, timeout: float, semaphores: list,
                       inflight_map: dict, dedupe_key: str):
    def _send():
        idx = _next_endpoint_index()
        endpoint = WEBSEARCH_ENDPOINTS[idx]
        with semaphores[idx]:
            resp = requests.post(endpoint, json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json()

    return _run_deduped_request(inflight_map, dedupe_key, _send)


def get_results_from_web_timed(search_text: str, end_date: str = None,
                                start_date: str = None, max_results: int = 5) -> list:
    """Search via the websearch service (localhost:8002) with optional date filtering.

    Args:
        search_text: The search query.
        end_date: Results before this date. Accepts M/D/YYYY or YYYY-MM-DD.
        start_date: Results after this date. Accepts M/D/YYYY or YYYY-MM-DD.
        max_results: Max results to return (default 5).

    Returns:
        List of dicts with keys: title, url, snippet, content, raw_content,
        plus backward-compatible aliases: href (=url), body (=snippet).
    """
    if not HAS_SCRAPING:
        print("[!] requests is required for websearch")
        return []

    payload = {
        "queries": [search_text],
        "max_results": max_results,
        "use_cache": True,
        # Snippets only by default — the agent scrapes selected URLs separately, so
        # per-result content fetching here is redundant and much slower.
        "fetch_content": WEBSEARCH_SEARCH_FETCH_CONTENT,
    }

    if end_date:
        converted = _convert_date(end_date)
        if converted:
            payload["end_date"] = converted
    if start_date:
        converted = _convert_date(start_date)
        if converted:
            payload["start_date"] = converted

    dedupe_key = _stable_request_key(payload)
    try:
        data = _post_to_websearch(
            payload=payload,
            timeout=WEBSEARCH_QUERY_TIMEOUT,
            semaphores=_WEBSEARCH_QUERY_SEMAPHORES,
            inflight_map=_INFLIGHT_QUERY_RESULTS,
            dedupe_key=dedupe_key,
        )
    except requests.ConnectionError:
        print(f"[!] Cannot connect to websearch service at {WEBSEARCH_ENDPOINTS}")
        return []
    except Exception as e:
        print(f"[!] Websearch error: {e}")
        return []

    # Extract results from response
    searches = data.get("searches", [])
    if not searches:
        return []

    results = searches[0].get("results", [])

    # Add backward-compatible aliases so agent_pick_links etc. still work
    for r in results:
        r["href"] = r.get("url", "")
        r["body"] = r.get("snippet", r.get("content", ""))

    return results

def _scrape_via_websearch(url: str, return_metadata: bool = False) -> str:
    """Fetch page content via the websearch service (Crawl4AI + proxy fallback)."""
    meta = {
        "source": "websearch_service",
        "status": "empty_content",
        "error_detail": None,
        "http_status": None,
        "content_chars": 0,
    }
    try:
        payload = {
            "queries": [f"site:{url}"],
            "max_results": 1,
            "use_cache": True,
            # This IS the content-fetch path, so we do want the full page here.
            "fetch_content": True,
        }
        data = _post_to_websearch(
            payload=payload,
            timeout=WEBSEARCH_CONTENT_TIMEOUT,
            semaphores=_WEBSEARCH_CONTENT_SEMAPHORES,
            inflight_map=_INFLIGHT_CONTENT_RESULTS,
            dedupe_key=f"content::{_stable_request_key(payload)}",
        )

        searches = data.get("searches", [])
        if not searches:
            meta["status"] = "no_results"
            return ("", meta) if return_metadata else ""

        results = searches[0].get("results", [])
        for r in results:
            # Prefer raw_content (full page text), fall back to content/snippet
            text = r.get("raw_content") or r.get("content") or r.get("snippet") or ""
            if text and len(text) > 100:
                meta["status"] = "success"
                meta["content_chars"] = len(text)
                return (text, meta) if return_metadata else text

        meta["status"] = "empty_content"
        return ("", meta) if return_metadata else ""
    except requests.ConnectionError:
        print("[!] Websearch service unavailable for content fetching, falling back to direct scrape")
        meta["status"] = "connection_error"
        meta["error_detail"] = "websearch_service_unavailable"
        return ("", meta) if return_metadata else ""
    except requests.Timeout:
        meta["status"] = "timeout"
        meta["error_detail"] = "websearch_service_timeout"
        print("[!] Websearch content fetch timed out")
        return ("", meta) if return_metadata else ""
    except requests.HTTPError as e:
        meta["status"] = "http_error"
        meta["error_detail"] = str(e)
        meta["http_status"] = getattr(getattr(e, "response", None), "status_code", None)
        print(f"[!] Websearch content fetch error: {e}")
        return ("", meta) if return_metadata else ""
    except Exception as e:
        print(f"[!] Websearch content fetch error: {e}")
        meta["status"] = "service_error"
        meta["error_detail"] = str(e)
        return ("", meta) if return_metadata else ""


def _scrape_direct(url: str, timeout: int = 15, return_metadata: bool = False) -> str:
    """Fallback: scrape page directly via requests.get + BeautifulSoup."""
    meta = {
        "source": "direct_http",
        "status": "empty_content",
        "error_detail": None,
        "http_status": None,
        "content_chars": 0,
    }
    if not HAS_SCRAPING:
        print("[!] requests and beautifulsoup4 required for scraping")
        meta["status"] = "scraping_unavailable"
        meta["error_detail"] = "requests_and_bs4_required"
        return ("", meta) if return_metadata else ""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
    }

    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')

        for elem in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'iframe', 'noscript']):
            elem.decompose()

        article = soup.find('article') or soup.find('main') or soup.find('body')
        if article:
            text = article.get_text(separator='\n', strip=True)
        else:
            text = soup.get_text(separator='\n', strip=True)

        lines = [line.strip() for line in text.splitlines() if line.strip() and len(line.strip()) > 15]
        final_text = '\n'.join(lines)
        meta["status"] = "success" if final_text else "empty_content"
        meta["content_chars"] = len(final_text)
        return (final_text, meta) if return_metadata else final_text

    except requests.Timeout as e:
        meta["status"] = "timeout"
        meta["error_detail"] = str(e)
        print(f"[!] Direct scrape error for {url[:60]}: {e}")
        return ("", meta) if return_metadata else ""
    except requests.HTTPError as e:
        meta["status"] = "http_error"
        meta["error_detail"] = str(e)
        meta["http_status"] = getattr(getattr(e, "response", None), "status_code", None)
        print(f"[!] Direct scrape error for {url[:60]}: {e}")
        return ("", meta) if return_metadata else ""
    except Exception as e:
        meta["status"] = "scrape_error"
        meta["error_detail"] = str(e)
        print(f"[!] Direct scrape error for {url[:60]}: {e}")
        return ("", meta) if return_metadata else ""


def scrape_webpage(url: str, max_chars: int = 5000, timeout: int = 15, extract_full=True, return_metadata: bool = False) -> str:
    """Scrape page text — tries websearch service first (Crawl4AI), falls back to direct requests.get."""

    # Try websearch service first (better at bypassing blocks)
    text, websearch_meta = _scrape_via_websearch(url, return_metadata=True)
    attempts = [websearch_meta]
    final_source = websearch_meta.get("source")

    # Fallback to direct scrape
    if not text:
        text, direct_meta = get_formatted_scraped_webpage(
            url=url,
            timeout=timeout,
            extract_full=extract_full,
            return_metadata=True,
        )
        attempts.extend(direct_meta.get("attempts", []))
        final_source = direct_meta.get("source") or final_source

    if not text:
        result = {
            "source": final_source,
            "status": "empty_content",
            "content_chars": 0,
            "attempts": attempts,
        }
        return ("", result) if return_metadata else ""

    # Truncate unless extract_full
    if not extract_full and len(text) > max_chars:
        text = text[:max_chars]

    result = {
        "source": final_source,
        "status": "success",
        "content_chars": len(text),
        "attempts": attempts,
    }
    return (text, result) if return_metadata else text
    
def get_formatted_scraped_webpage(url: str, max_chars: int = 5000, timeout: int = 15, extract_full = True, return_metadata: bool = False) -> str:
    """Scrape success story text from a URL."""
    webpage_text, raw_meta = _scrape_direct(url, timeout, return_metadata=True)
    attempts = [raw_meta]
    if not webpage_text:
        result = {
            "source": "direct_formatted",
            "status": raw_meta.get("status", "empty_content"),
            "content_chars": 0,
            "attempts": attempts,
        }
        return ("", result) if return_metadata else ""
        
    # Clamp to avoid exceeding the LLM's context window
    llm_max_chars = 60000
    if len(webpage_text) > llm_max_chars:
        webpage_text = webpage_text[:llm_max_chars] + "\n\n...[CONTENT TRUNCATED FOR LENGTH]..."

    formatting_system_prompt = """
    You are an expert in writing the text which is not in good format to a good format.
    Your task is to format the given scraped web page text and return it in a good readable format without losing the content in it.
    """
    formatting_user_prompt = f"""
    This is the text scraped from a web page:
    {webpage_text}
    Just format it and return the good readable, formatted text.
    """
    formatted_text = Manager.call(
        messages=[{"role": "user", "content": formatting_user_prompt}],
        system_prompt=formatting_system_prompt,
        max_tokens=10000,
        temperature=0.3
    )
    final_text = formatted_text or webpage_text
    attempts.append({
        "source": "formatter",
        "status": "success" if formatted_text else "formatting_failed",
        "error_detail": None if formatted_text else "formatter_returned_empty_response",
        "http_status": None,
        "content_chars": len(final_text),
    })
    result = {
        "source": "direct_formatted",
        "status": "success" if final_text else "empty_content",
        "content_chars": len(final_text),
        "attempts": attempts,
    }
    return (final_text, result) if return_metadata else final_text

def parse_json_string(input_string: str) -> dict:
    """Parse a markdown-fenced JSON string into a Python dictionary."""
    text = input_string.strip()
    # Remove markdown code fence markers (e.g., ```json ... ``` or just json\n...\n)
    if text.startswith("```"):
        text = text.split("\n", 1)[1]  # remove first line (```json)
        text = text.rsplit("```", 1)[0]  # remove closing ```
    elif text.startswith("json"):
        text = text[4:]  # remove leading "json" keyword
    return json.loads(text.strip())    
