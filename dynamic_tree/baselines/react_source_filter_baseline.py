"""
react_source_filter_baseline.py — ReAct + Source-Quality Filtering Baseline against AET.

This script extends the plain ReAct baseline (react_baseline.py) with an explicit
source-quality filtering step that fires **after** every SEARCH_WEB execution — the
third reviewer-named technique (alongside query rewriting and reranking), added to
complete the "stronger web-agent baselines" comparison requested for the NeurIPS
submission.

HOW SOURCE-QUALITY FILTERING WORKS HERE
=========================================
The agent issues exactly ONE query (same as the plain baseline — no expansion, same as
react_rerank_baseline.py). A larger-than-usual pool of raw results is fetched, then each
result's URL is scored by a **deterministic domain-authority heuristic** (no extra LLM
call — this is the key contrast with react_qr_baseline.py's +1 LLM call and
react_rerank_baseline.py's +1 LLM call per search): known high-authority domains
(major business/tech press, wire services, analyst firms, .gov/.edu, etc.) score high;
known low-authority/UGC domains and spam-like TLDs/patterns score low. Results below a
minimum quality threshold are dropped entirely; survivors are sorted by quality score
and truncated to top_k before being shown to the agent.

This isolates a third variable, independent of both QR (breadth of queries) and
reranking (LLM relevance judgment of a single query's pool): does simply trusting/
distrusting sources by domain authority — with zero added inference cost — improve
retrieval quality on its own?

Key differences vs. plain react_baseline.py
============================================
+----------------------------+-----------------------------+--------------------------------------+
| Dimension                  | ReAct baseline              | ReAct + Source-Quality Filtering      |
+----------------------------+-----------------------------+--------------------------------------+
| Queries issued per search  | 1 (agent's raw query)       | 1 (unchanged — no query expansion)   |
| Raw results fetched        | max_results (default 5)     | max_results (default 10, larger pool)|
| Extra LLM calls            | 0                           | 0 (pure domain heuristic, no model)  |
| Results shown to agent     | all fetched (up to 5)       | those passing min_quality_score,     |
|                             |                             | sorted by score, top_k kept          |
| Output schema               | identical                   | identical                            |
| Extra logged metadata      | -                           | filter_log: per-result domain score  |
|                             |                             | + reason + dropped count             |
+----------------------------+-----------------------------+--------------------------------------+

Actions (same 3 as baseline):
1. SEARCH_WEB      - Agent issues a single query; results are fetched, then filtered.
2. SCRAPE_RESULTS  - Scrape selected card indices from the filtered, truncated list.
3. GENERATE_ANSWER - Synthesize final pitch-points JSON.

Usage:
    python react_source_filter_baseline.py --data data/salesforce_test.json \\
        --output_dir outputs/react_source_filter_baseline

    python react_source_filter_baseline.py --data dataset.json \\
        --output_dir outputs/react_source_filter --min_quality_score 0.35 \\
        --filter_top_k 5 --max_results 10 --max_steps 10 --max_workers 5 \\
        --llm_url http://localhost:8000/v1 --search_url http://localhost:8002/search \\
        --model Qwen/Qwen3.5-35B-A3B
"""

import json
import os
import re
import sys
import time
import argparse
import traceback
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Any, Tuple
from urllib.parse import urlparse

try:
    import requests
    from bs4 import BeautifulSoup
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

from tqdm import tqdm

# dynamic_tree/ (parent of this baselines/ dir) holds qwen.py and utils.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# QwenManager for local vLLM
try:
    from qwen import QwenManager
    HAS_QWEN_MANAGER = True
except ImportError:
    HAS_QWEN_MANAGER = False

# Project-level search/scrape utilities
try:
    from utils import get_results_from_web_timed, scrape_webpage
    HAS_UTILS = True
except ImportError:
    HAS_UTILS = False


# ==============================================================================
# SHARED PROMPT TEMPLATES
# ==============================================================================

REACT_SYSTEM_PROMPT_TEMPLATE = """\
You are an expert sales analyst. Analyze the following success story content for \
{company_name} (the seller) and their product {product_name}.
Story Content:
{story_html}

Your goal is to extract specific, causal pitch points that explain WHY the product \
was successful, and provide EXACT QUOTES from the text as evidence.

STRICT FORMAT REQUIREMENT:
Return a JSON object with a single key "pitch_points" containing a list of objects. \
Each object must have the following structure:
{{
  "pitch_points": [
    {{
      "summary": "<Product/Service> solved <Specific Pain Point> of <Customer> because \
of <Specific Value Proposition/Mechanism>[, resulting in <Quantitative Result>]",
      "evidence": [
        "Exact quote from the text supporting the pain point...",
        "Another exact quote..."
      ]
    }}
  ]
}}

GUIDELINES:
1. Product/Service: Use the specific product name if available.
2. Specific Pain Point: What exact problem was the customer facing? Dig deeper than \
"inefficiency". Differentiate between "slow speed/manual work" and "inaccuracy/errors". \
These are DISTINCT pain points.
3. Specific Value Proposition/Mechanism: What specific feature or capability solved it?
4. Quantitative Result: IF the text mentions a number (e.g., "70% faster", \
"saved 10 hours"), YOU MUST INCLUDE IT in the summary.
5. Evidence: You MUST quote the original text. Do not paraphrase in this field.

Example Output:
{{
  "pitch_points": [
    {{
      "summary": "The Aldec G3 solved the high energy costs of T.Z. Osborne because of \
its PowerTubes technology that recovers kinetic energy, reducing consumption by 20%.",
      "evidence": ["Facing rising energy costs...", \
"The PowerTubes technology recovers kinetic energy, reducing consumption by 20%"]
    }},
    {{
      "summary": "Oracle Integration solved the issue of manual entry errors at Careem \
because of its automated GRN matching feature.",
      "evidence": ["Manual entry led to mismatches and compliance gaps.", \
"Automating GRN matching has significantly reduced errors."]
    }}
  ]
}}

--- REACT AGENT INSTRUCTIONS ---
You have access to 3 actions:

Action 1: SEARCH_WEB
Syntax:
  ACTION: SEARCH_WEB
  ACTION_INPUT: <search query>
Note: Results are automatically filtered by source quality before being shown to you,
so write the single best query that captures your current information need.

Action 2: SCRAPE_RESULTS
Syntax:
  ACTION: SCRAPE_RESULTS
  ACTION_INPUT: <comma-separated result card indices, e.g. 1, 2, 3>
Use this to scrape and read the full text of promising URLs from the filtered list.

Action 3: GENERATE_ANSWER
Syntax:
  ACTION: GENERATE_ANSWER
  ACTION_INPUT:
  ```json
  {{
    "pitch_points": [...]
  }}
  ```
Use this when you have sufficient evidence to write the final JSON.

FORMAT YOUR RESPONSE EXACTLY AS:
THOUGHT: <reasoning>
ACTION: <SEARCH_WEB | SCRAPE_RESULTS | GENERATE_ANSWER>
ACTION_INPUT: <query string, indices, or JSON>
"""


# ==============================================================================
# WEB SEARCH & SCRAPE HELPERS (shared with baseline)
# ==============================================================================

def fallback_web_search(
    query: str,
    search_endpoint: str = "http://localhost:8002/search",
    end_date: Optional[str] = None,
    max_results: int = 10,
) -> List[Dict[str, Any]]:
    """Execute a single query against the search service."""
    if HAS_UTILS:
        try:
            return get_results_from_web_timed(query, end_date=end_date, max_results=max_results)
        except Exception as e:
            print(f"[!] get_results_from_web_timed error: {e}")

    if not HAS_REQUESTS:
        return []

    payload = {"queries": [query], "max_results": max_results, "use_cache": True}
    if end_date:
        payload["end_date"] = end_date

    try:
        resp = requests.post(search_endpoint, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        searches = data.get("searches", [])
        if searches:
            return searches[0].get("results", [])
    except Exception as exc:
        print(f"[!] Search endpoint failed for '{query}': {exc}")
    return []


def fallback_scrape_url(url: str, max_chars: int = 25000) -> str:
    """Scrape text from a URL using project utils or direct HTTP fallback."""
    if HAS_UTILS:
        try:
            content = scrape_webpage(url, extract_full=True)
            if content:
                return content[:max_chars]
        except Exception as e:
            print(f"[!] scrape_webpage error for {url}: {e}")

    if not HAS_REQUESTS:
        return ""

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for elem in soup(["script", "style", "nav", "footer", "header", "aside", "iframe"]):
            elem.decompose()
        text = soup.get_text(separator="\n", strip=True)
        lines = [l.strip() for l in text.splitlines() if l.strip() and len(l.strip()) > 15]
        return "\n".join(lines)[:max_chars]
    except Exception as e:
        print(f"[!] Direct scrape failed for {url}: {e}")
        return ""


# ==============================================================================
# SOURCE-QUALITY FILTER (deterministic domain-authority heuristic, no LLM call)
# ==============================================================================

# Domains known to carry high editorial/factual authority for business & tech news.
HIGH_AUTHORITY_DOMAINS = {
    "reuters.com", "bloomberg.com", "wsj.com", "nytimes.com", "forbes.com",
    "techcrunch.com", "businesswire.com", "prnewswire.com", "globenewswire.com",
    "cnbc.com", "marketwatch.com", "venturebeat.com", "zdnet.com", "cio.com",
    "informationweek.com", "computerworld.com", "infoworld.com", "theverge.com",
    "arstechnica.com", "ft.com", "economist.com", "hbr.org",
    # analyst / research firms
    "gartner.com", "forrester.com", "idc.com", "mckinsey.com", "deloitte.com",
    "pwc.com", "accenture.com", "kpmg.com",
    # reference / official / professional network
    "wikipedia.org", "sec.gov", "crunchbase.com", "linkedin.com",
}

# Domains that are user-generated-content / low editorial control, or otherwise
# unreliable as sourcing for factual sales-pitch claims.
LOW_AUTHORITY_DOMAINS = {
    "pinterest.com", "quora.com", "answers.com", "scribd.com", "slideshare.net",
    "issuu.com", "coursehero.com", "chegg.com", "reddit.com", "yelp.com",
}

# TLDs generally associated with spam/content-farm sites in SEO research.
SPAM_TLDS = (".xyz", ".info", ".click", ".top", ".review", ".loan", ".win")


def _base_domain(url: str) -> str:
    netloc = (urlparse(url).netloc or "").lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    return netloc


def score_source(url: str) -> Tuple[float, str]:
    """Score a single URL's domain authority in [0, 1] with a human-readable reason.
    Pure heuristic — no LLM call, by design (contrast with Reranker's relevance call)."""
    if not url:
        return 0.0, "no URL"

    domain = _base_domain(url)
    if not domain:
        return 0.0, "unparseable URL"

    if any(domain == d or domain.endswith("." + d) for d in HIGH_AUTHORITY_DOMAINS):
        return 0.95, f"known high-authority domain ({domain})"

    if any(domain == d or domain.endswith("." + d) for d in LOW_AUTHORITY_DOMAINS):
        return 0.1, f"known low-authority/UGC domain ({domain})"

    if domain.endswith(".gov") or domain.endswith(".edu"):
        return 0.9, "authoritative TLD (.gov/.edu)"

    if any(domain.endswith(tld) for tld in SPAM_TLDS):
        return 0.05, f"low-trust TLD ({domain.rsplit('.', 1)[-1]})"

    if domain.endswith(".org"):
        return 0.65, "nonprofit/org TLD"

    # Heuristic: domains with heavy digit/hyphen usage in the core label are
    # commonly auto-generated content-farm/spam sites.
    core = domain.split(".")[0]
    if sum(c.isdigit() for c in core) >= 3 or core.count("-") >= 3:
        return 0.2, "spam-like domain pattern (numeric/hyphen heavy)"

    return 0.5, "unclassified/neutral domain"


class SourceQualityFilter:
    """
    Filters and re-sorts a single query's raw search results by domain-authority
    score. Unlike Reranker (react_rerank_baseline.py), this makes zero additional
    LLM calls — it's a pure, deterministic trust heuristic based on the URL alone,
    isolating whether source-quality signals help independent of any extra inference.
    """

    def __init__(self, min_quality_score: float = 0.35, top_k: int = 5):
        self.min_quality_score = min_quality_score
        self.top_k = top_k

    def filter(self, results: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Returns (filtered_and_sorted_results, log_dict)."""
        scored = []
        for res in results:
            url = res.get("url", res.get("href", ""))
            score, reason = score_source(url)
            scored.append((score, reason, res))

        # Sort by quality score descending (stable — preserves original relative
        # order among equal scores, which mostly reflects the search engine's own
        # relevance ranking for that single query).
        scored.sort(key=lambda t: t[0], reverse=True)

        kept = [(s, r, res) for s, r, res in scored if s >= self.min_quality_score]
        dropped = [(s, r, res) for s, r, res in scored if s < self.min_quality_score]

        # Fallback: if the threshold filtered out everything, keep the single
        # highest-scoring result anyway so the agent isn't left with zero results.
        if not kept and scored:
            kept = [scored[0]]
            dropped = scored[1:]

        per_result_log = [
            {
                "url": res.get("url", res.get("href", "")),
                "domain": _base_domain(res.get("url", res.get("href", ""))),
                "score": s,
                "reason": r,
                "kept": True,
            }
            for s, r, res in kept
        ] + [
            {
                "url": res.get("url", res.get("href", "")),
                "domain": _base_domain(res.get("url", res.get("href", ""))),
                "score": s,
                "reason": r,
                "kept": False,
            }
            for s, r, res in dropped
        ]

        filtered_results = [res for _, _, res in kept][: self.top_k]

        log = {
            "original_count": len(results),
            "kept_count": len(kept),
            "dropped_count": len(dropped),
            "shown_count": len(filtered_results),
            "min_quality_score": self.min_quality_score,
            "per_result": per_result_log,
        }
        return filtered_results, log


# ==============================================================================
# REACT + SOURCE-QUALITY FILTERING AGENT
# ==============================================================================

class ReActSourceFilterAgent:
    """
    ReAct agent with a source-quality filtering pass on every SEARCH_WEB action's
    results. The agent sees exactly the same interface as the plain baseline; it
    issues one query per SEARCH_WEB, but the result cards it's shown are drawn from
    a larger pool, filtered by domain-authority heuristic, and sorted by quality.
    """

    def __init__(
        self,
        llm_client: Any,
        search_endpoint: str = "http://localhost:8002/search",
        max_steps: int = 10,
        model_name: str = "Qwen/Qwen3.5-35B-A3B",
        min_quality_score: float = 0.35,
        filter_top_k: int = 5,
        max_results: int = 10,
    ):
        self.llm_client = llm_client
        self.search_endpoint = search_endpoint
        self.max_steps = max_steps
        self.model_name = model_name
        self.max_results = max_results

        self.source_filter = SourceQualityFilter(
            min_quality_score=min_quality_score,
            top_k=filter_top_k,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        """Call the main agent LLM."""
        if hasattr(self.llm_client, "call"):
            # messages[0] is already our own system prompt (see solve()) — suppress
            # QwenManager's default system_prompt, or it prepends a second one and
            # SGLang rejects it ("System message must be at the beginning").
            res = self.llm_client.call(messages=messages, model=self.model_name, thinking=False, system_prompt="")
            if isinstance(res, dict):
                return res.get("message") or res.get("full_text") or ""
            return res or ""
        elif hasattr(self.llm_client, "chat"):
            resp = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.2,
            )
            return resp.choices[0].message.content or ""
        raise ValueError("Unsupported LLM client interface.")

    def _parse_action(self, response_text: str) -> Tuple[str, str, str]:
        """Parse THOUGHT, ACTION, ACTION_INPUT from agent response."""
        thought = action = action_input = ""
        action = "GENERATE_ANSWER"  # default fallback

        m = re.search(r"THOUGHT:\s*(.*?)(?=ACTION:|$)", response_text, re.DOTALL | re.IGNORECASE)
        if m:
            thought = m.group(1).strip()

        m = re.search(
            r"ACTION:\s*(SEARCH_WEB|SCRAPE_RESULTS|GENERATE_ANSWER)",
            response_text,
            re.IGNORECASE,
        )
        if m:
            action = m.group(1).upper()

        m = re.search(r"ACTION_INPUT:\s*(.*)", response_text, re.DOTALL | re.IGNORECASE)
        if m:
            action_input = m.group(1).strip()

        return thought, action, action_input

    def _clean_json_output(self, text: str) -> Dict[str, Any]:
        """Extract and parse JSON from agent's GENERATE_ANSWER output."""
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s != -1 and e > s:
            cleaned = cleaned[s : e + 1]
        try:
            return json.loads(cleaned)
        except Exception:
            return {"pitch_points": [], "raw_output": text}

    # ------------------------------------------------------------------
    # Main solver
    # ------------------------------------------------------------------

    def solve(self, sample: Dict[str, Any], sample_idx: int = 0) -> Dict[str, Any]:
        """Run the ReAct + source-quality filtering loop for one sample."""
        company_name = (
            sample.get("seller_company")
            or sample.get("company_name")
            or sample.get("seller")
            or "Unknown Company"
        )
        product_name = (
            sample.get("products")
            or sample.get("product_name")
            or sample.get("product")
            or "Unknown Product"
        )
        if isinstance(product_name, list):
            product_name = ", ".join(product_name)

        customer_name = sample.get("customer_company") or "Unknown Customer"
        story_html = (
            sample.get("story_html")
            or sample.get("story_text")
            or sample.get("story_content")
            or ""
        )
        story_url = sample.get("story_url") or sample.get("url") or ""
        published_date = sample.get("published_date")

        if not story_html and story_url:
            story_html = fallback_scrape_url(story_url)

        if not story_html:
            story_html = (
                f"(No initial text provided. Customer: {customer_name}. "
                "Use SEARCH_WEB and SCRAPE_RESULTS to locate success story evidence.)"
            )

        system_prompt = REACT_SYSTEM_PROMPT_TEMPLATE.format(
            company_name=company_name,
            product_name=product_name,
            story_html=story_html[:30000],
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Begin your ReAct analysis for seller '{company_name}' "
                    f"and product '{product_name}'."
                ),
            },
        ]

        agent_trace: List[Dict[str, Any]] = []
        filter_log_all: List[Dict[str, Any]] = []
        last_search_results: List[Dict[str, Any]] = []
        urls_scraped: List[str] = []
        total_searches = 0
        total_filter_calls = 0
        total_scrapes = 0
        total_dropped = 0
        final_result = None
        start_time = time.time()

        for step in range(1, self.max_steps + 1):
            response_text = self._call_llm(messages)
            thought, action, action_input = self._parse_action(response_text)
            messages.append({"role": "assistant", "content": response_text})

            step_info: Dict[str, Any] = {
                "step": step,
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "observation": "",
                "filter_log": None,
            }

            # ----------------------------------------------------------------
            # SEARCH_WEB  →  fetch larger pool → filter by domain quality → present
            # ----------------------------------------------------------------
            if action == "SEARCH_WEB":
                total_searches += 1
                query = (
                    action_input.splitlines()[0].strip()
                    if action_input
                    else f"{company_name} {product_name} success story"
                )

                raw_results = fallback_web_search(
                    query,
                    search_endpoint=self.search_endpoint,
                    end_date=published_date,
                    max_results=self.max_results,
                )

                total_filter_calls += 1
                filtered_results, filter_log = self.source_filter.filter(raw_results)
                total_dropped += filter_log.get("dropped_count", 0)
                filter_log_all.append(filter_log)
                step_info["filter_log"] = filter_log

                last_search_results = filtered_results

                if not filtered_results:
                    obs = f"Search for '{query}' returned 0 results. Try a different query."
                else:
                    cards = []
                    for idx, res in enumerate(filtered_results, 1):
                        title = res.get("title", "No Title")
                        snippet = res.get("snippet", res.get("body", ""))[:200]
                        url = res.get("url", res.get("href", ""))
                        cards.append(
                            f"[{idx}] {title}\n    URL: {url}\n    Snippet: {snippet}"
                        )
                    obs = (
                        f"Search results for '{query}' ({len(raw_results)} fetched, "
                        f"{filter_log.get('dropped_count', 0)} dropped by source-quality "
                        f"filter, showing top {len(filtered_results)} by domain authority):\n"
                        + "\n\n".join(cards)
                        + "\n\nUse SCRAPE_RESULTS with card indices (e.g. 1, 2, 3)."
                    )

                step_info["observation"] = obs
                messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})

            # ----------------------------------------------------------------
            # SCRAPE_RESULTS
            # ----------------------------------------------------------------
            elif action == "SCRAPE_RESULTS":
                total_scrapes += 1
                raw_indices = re.findall(r"\d+", action_input)
                selected = [
                    int(i)
                    for i in raw_indices
                    if 1 <= int(i) <= len(last_search_results)
                ]
                if not selected and last_search_results:
                    selected = [1]

                scraped_texts = []
                for idx in selected[:3]:  # max 3 URLs per scrape action
                    res = last_search_results[idx - 1]
                    url = res.get("url", res.get("href", ""))
                    if url:
                        urls_scraped.append(url)
                        text = fallback_scrape_url(url)
                        scraped_texts.append(
                            f"--- Content from [{idx}] {url} ---\n{text[:4000]}"
                        )

                if not scraped_texts:
                    obs = (
                        "No valid indices selected or result list is empty. "
                        "Run SEARCH_WEB first."
                    )
                else:
                    obs = "\n\n".join(scraped_texts)

                step_info["observation"] = obs
                messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})

            # ----------------------------------------------------------------
            # GENERATE_ANSWER
            # ----------------------------------------------------------------
            elif action == "GENERATE_ANSWER":
                final_result = self._clean_json_output(action_input or response_text)
                agent_trace.append(step_info)
                break

            agent_trace.append(step_info)

        elapsed = time.time() - start_time

        if not final_result:
            messages.append({
                "role": "user",
                "content": (
                    "Max steps reached. Synthesize all gathered evidence now. "
                    "Output ONLY the final JSON object with key 'pitch_points'."
                ),
            })
            fallback_raw = self._call_llm(messages)
            final_result = self._clean_json_output(fallback_raw)

        return {
            "sample_idx": sample_idx,
            "company_name": company_name,
            "product_name": product_name,
            "customer_company": customer_name,
            "status": "success" if final_result and "pitch_points" in final_result else "error",
            "prediction": final_result,
            "ground_truth_pitch": sample.get("ground_truth_pitch"),
            "stats": {
                "searches": total_searches,
                "filter_calls": total_filter_calls,
                "scrapes": total_scrapes,
                "urls_scraped": urls_scraped,
                "steps_taken": len(agent_trace),
                "duration_seconds": round(elapsed, 2),
                "total_dropped_by_filter": total_dropped,
                "filter_top_k": self.source_filter.top_k,
                "max_results_fetched": self.max_results,
            },
            "filter_log": filter_log_all,
            "agent_trace": agent_trace,
        }


# ==============================================================================
# BATCH RUNNER
# ==============================================================================

def run_react_source_filter_baseline(
    data_path: str,
    output_dir: str,
    max_workers: int = 5,
    max_steps: int = 10,
    min_quality_score: float = 0.35,
    filter_top_k: int = 5,
    max_results: int = 10,
    llm_url: str = "http://localhost:8000/v1",
    search_url: str = "http://localhost:8002/search",
    model_name: str = "Qwen/Qwen3.5-35B-A3B",
    start_idx: int = 0,
    limit: Optional[int] = None,
):
    """Run ReAct + Source-Quality Filtering baseline over a full dataset."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "all_results.json")

    print(f"\n{'='*70}")
    print("  ReAct + Source-Quality Filtering Baseline Execution")
    print(f"{'='*70}")
    print(f"  Dataset          : {data_path}")
    print(f"  Output           : {out_file}")
    print(f"  Workers          : {max_workers} | Max Steps: {max_steps}")
    print(f"  Min quality score: {min_quality_score} | Filter top-k: {filter_top_k}")
    print(f"  Max results/query: {max_results}")
    print(f"  LLM              : {llm_url} | Model: {model_name}")
    print(f"  Search           : {search_url}")
    print(f"{'='*70}\n")

    if HAS_QWEN_MANAGER:
        llm_client = QwenManager(base_urls=[llm_url], default_model=model_name)
    else:
        from openai import OpenAI
        llm_client = OpenAI(base_url=llm_url, api_key="EMPTY")

    with open(data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    samples_to_run = samples[start_idx : start_idx + limit] if limit else samples[start_idx:]
    print(f"Loaded {len(samples)} total samples. Running {len(samples_to_run)} (start_idx={start_idx}).")

    agent = ReActSourceFilterAgent(
        llm_client=llm_client,
        search_endpoint=search_url,
        max_steps=max_steps,
        model_name=model_name,
        min_quality_score=min_quality_score,
        filter_top_k=filter_top_k,
        max_results=max_results,
    )

    results: List[Dict[str, Any]] = []
    completed = failed = 0
    total_searches = total_filter_calls = total_scrapes = total_dropped = 0
    run_start = time.time()

    def process_one(sample: Dict[str, Any], global_idx: int) -> Tuple[int, Dict[str, Any]]:
        try:
            res = agent.solve(sample, sample_idx=global_idx)
            return global_idx, res
        except Exception as exc:
            traceback.print_exc()
            return global_idx, {
                "sample_idx": global_idx,
                "status": "error",
                "error": str(exc),
                "prediction": {"pitch_points": []},
                "stats": {"searches": 0, "filter_calls": 0, "scrapes": 0, "duration_seconds": 0},
            }

    write_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_one, sample, start_idx + i): start_idx + i
            for i, sample in enumerate(samples_to_run)
        }

        for fut in tqdm(as_completed(futures), total=len(futures), desc="ReAct+SourceFilter Baseline"):
            idx, res = fut.result()
            stats = res.get("stats", {})

            with write_lock:
                results.append(res)
                total_searches += stats.get("searches", 0)
                total_filter_calls += stats.get("filter_calls", 0)
                total_scrapes += stats.get("scrapes", 0)
                total_dropped += stats.get("total_dropped_by_filter", 0)
                completed += res.get("status") == "success"
                failed += res.get("status") != "success"

                with open(out_file, "w", encoding="utf-8") as f:
                    json.dump(
                        sorted(results, key=lambda r: r.get("sample_idx", 0)),
                        f,
                        indent=2,
                    )

    total_time = time.time() - run_start
    n = max(1, len(results))

    print(f"\n{'='*70}")
    print("  REACT + SOURCE-QUALITY FILTERING BASELINE COMPLETE")
    print(f"{'='*70}")
    print(f"  Total Processed   : {len(results)}")
    print(f"  Succeeded         : {completed} ({100 * completed / n:.1f}%)")
    print(f"  Failed            : {failed}")
    print(f"  SEARCH_WEB calls  : {total_searches} (avg {total_searches/n:.1f}/sample)")
    print(f"  Filter passes     : {total_filter_calls} (avg {total_filter_calls/n:.1f}/sample)")
    print(f"  Results dropped   : {total_dropped} (avg {total_dropped/n:.1f}/sample)")
    print(f"  SCRAPE calls      : {total_scrapes} (avg {total_scrapes/n:.1f}/sample)")
    print(f"  Total Duration    : {total_time:.1f}s (avg {total_time/n:.1f}s/sample)")
    print(f"  Results saved to  : {out_file}\n")


# ==============================================================================
# CLI
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="ReAct + Source-Quality Filtering Baseline Agent against AET",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--data", "-d", required=True,
                        help="Path to input JSON dataset file")
    parser.add_argument("--output_dir", "-o", default="outputs/react_source_filter_baseline",
                        help="Directory to save results (default: outputs/react_source_filter_baseline)")
    parser.add_argument("--max_workers", "-w", type=int, default=5,
                        help="Parallel workers (default: 5)")
    parser.add_argument("--max_steps", "-s", type=int, default=10,
                        help="Max ReAct steps per sample (default: 10)")
    parser.add_argument("--min_quality_score", type=float, default=0.35,
                        help="Minimum domain-authority score [0,1] to keep a result (default: 0.35)")
    parser.add_argument("--filter_top_k", type=int, default=5,
                        help="Results shown to the agent after filtering (default: 5)")
    parser.add_argument("--max_results", type=int, default=10,
                        help="Raw results fetched per search before filtering (default: 10)")
    parser.add_argument("--llm_url", type=str, default="http://localhost:8000/v1",
                        help="LLM vLLM/OpenAI-compatible endpoint")
    parser.add_argument("--search_url", type=str, default="http://localhost:8002/search",
                        help="Web search service endpoint")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-35B-A3B",
                        help="LLM model name")
    parser.add_argument("--start_idx", type=int, default=0,
                        help="Start sample index (for resumption)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max samples to process (default: all)")

    args = parser.parse_args()

    run_react_source_filter_baseline(
        data_path=args.data,
        output_dir=args.output_dir,
        max_workers=args.max_workers,
        max_steps=args.max_steps,
        min_quality_score=args.min_quality_score,
        filter_top_k=args.filter_top_k,
        max_results=args.max_results,
        llm_url=args.llm_url,
        search_url=args.search_url,
        model_name=args.model,
        start_idx=args.start_idx,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
