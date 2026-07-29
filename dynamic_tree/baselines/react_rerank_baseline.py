"""
react_rerank_baseline.py — ReAct + Reranking Baseline against AET.

This script extends the plain ReAct baseline (react_baseline.py) with a reranking step
that fires **after** every SEARCH_WEB execution, instead of react_qr_baseline.py's
query-expansion step **before** execution.

HOW RERANKING WORKS HERE
=========================
The agent issues exactly ONE query (same as the plain baseline — no expansion). A
larger-than-usual pool of raw results is fetched for that single query, then a separate
lightweight LLM call reranks the full pool by relevance to the query + research goal,
and only the top --rerank_top_k results (by the new order) are shown to the agent.

This isolates a different variable from query rewriting: QR tests "does casting a wider
net (more query variants) help retrieval"; reranking tests "does smarter *selection/
ordering* of whatever a single query already returned help" — a standard RAG technique,
independent of cross-session memory or query strategy. Added specifically to respond to
a reviewer request for comparison against "ReAct with reranking, query rewriting, or
explicit source-quality filtering" stronger web-agent baselines.

Key differences vs. plain react_baseline.py
============================================
+----------------------------+-----------------------------+--------------------------------------+
| Dimension                  | ReAct baseline              | ReAct + Reranking                    |
+----------------------------+-----------------------------+--------------------------------------+
| Queries issued per search  | 1 (agent's raw query)       | 1 (unchanged — no query expansion)   |
| Raw results fetched        | max_results (default 5)     | max_results (default 10, larger pool)|
| Rerank LLM calls           | 0                           | +1 per SEARCH_WEB action             |
| Results shown to agent     | all fetched (up to 5)       | top rerank_top_k of the reranked pool|
| Output schema              | identical                   | identical                            |
| Extra logged metadata      | -                           | rerank_log: original order + new rank|
+----------------------------+-----------------------------+--------------------------------------+

Actions (same 3 as baseline):
1. SEARCH_WEB      - Agent issues a single query; results are fetched, then reranked.
2. SCRAPE_RESULTS  - Scrape selected card indices from the reranked, truncated list.
3. GENERATE_ANSWER - Synthesize final pitch-points JSON.

Usage:
    python react_rerank_baseline.py --data data/salesforce_test.json \\
        --output_dir outputs/react_rerank_baseline

    python react_rerank_baseline.py --data dataset.json \\
        --output_dir outputs/react_rerank --rerank_top_k 5 --max_results 10 \\
        --max_steps 50 --max_workers 5 --llm_url http://localhost:8000/v1 \\
        --search_url http://localhost:8002/search --model Qwen/Qwen3.5-35B-A3B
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
Note: Results are automatically reranked by relevance before being shown to you, so
write the single best query that captures your current information need.

Action 2: SCRAPE_RESULTS
Syntax:
  ACTION: SCRAPE_RESULTS
  ACTION_INPUT: <comma-separated result card indices, e.g. 1, 2, 3>
Use this to scrape and read the full text of promising URLs from the reranked list.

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

# ---------------------------------------------------------------------------
# Reranking prompt (separate LLM call, not shown to the agent)
# ---------------------------------------------------------------------------
RERANK_SYSTEM_PROMPT = """\
You are a search-result relevance ranker for a sales research agent.

Given:
- A search query the agent issued
- The research goal (seller, product, customer)
- A numbered list of candidate search results (title + snippet)

Your task: Output the result numbers reordered from MOST to LEAST likely to contain
information useful for answering the query and advancing the research goal.

Rules:
1. Output ONLY a valid JSON list of integers — nothing else.
2. Include every result number exactly once (a permutation of the input numbers).
3. Prioritize results that are specific, authoritative, and directly on-topic
   (e.g., the seller's own materials, named case studies, analyst reports) over
   generic, tangential, or low-quality results (e.g., unrelated directory listings).
4. Do NOT wrap output in markdown. Return raw JSON array only.

Example output (5 results): [3, 1, 5, 2, 4]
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
# RERANKER
# ==============================================================================

class Reranker:
    """
    Reorders a single query's raw search results by relevance using one lightweight
    LLM call, then truncates to top_k. Does NOT touch the query itself — contrast
    with QueryRewriter, which expands the query into multiple variants instead.
    """

    def __init__(self, llm_client: Any, model_name: str, top_k: int = 5):
        self.llm_client = llm_client
        self.model_name = model_name
        self.top_k = top_k

    def _call_llm(self, messages: List[Dict[str, str]], system_prompt: str) -> str:
        if hasattr(self.llm_client, "call"):
            res = self.llm_client.call(
                messages=messages,
                model=self.model_name,
                thinking=False,
                system_prompt=system_prompt,
            )
            if isinstance(res, dict):
                return res.get("message") or res.get("full_text") or ""
            return res or ""
        elif hasattr(self.llm_client, "chat"):
            full_msgs = [{"role": "system", "content": system_prompt}] + messages
            resp = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=full_msgs,
                temperature=0.2,
                max_tokens=256,
            )
            return resp.choices[0].message.content or ""
        raise ValueError("Unsupported LLM client interface in Reranker.")

    def _parse_rank_order(self, text: str, n: int) -> List[int]:
        """Parse a JSON list of 1-indexed integers; falls back to original order
        (extended/truncated to n) on any parse failure or invalid permutation."""
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                order = [int(x) for x in parsed]
                # Validate: must be a permutation of 1..n
                if sorted(order) == list(range(1, n + 1)):
                    return order
        except (json.JSONDecodeError, ValueError):
            pass
        # Fallback: try to extract any integers found, then pad with missing ones
        found = [int(x) for x in re.findall(r"\d+", cleaned) if 1 <= int(x) <= n]
        seen = []
        for x in found:
            if x not in seen:
                seen.append(x)
        for x in range(1, n + 1):
            if x not in seen:
                seen.append(x)
        return seen[:n]

    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        seller: str,
        product: str,
        customer: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Returns (reranked_and_truncated_results, log_dict)."""
        if len(results) <= 1:
            return results[: self.top_k], {
                "query": query,
                "original_count": len(results),
                "rank_order": list(range(1, len(results) + 1)),
                "raw_llm_output": "",
                "rerank_elapsed_seconds": 0.0,
            }

        cards = []
        for idx, res in enumerate(results, 1):
            title = res.get("title", "No Title")
            snippet = (res.get("snippet", res.get("body", "")) or "")[:200]
            cards.append(f"[{idx}] {title}\n    {snippet}")

        user_content = (
            f"Query: {query}\n\n"
            f"Research goal:\n"
            f"  Seller: {seller}\n"
            f"  Product: {product}\n"
            f"  Customer: {customer}\n\n"
            f"Candidate results:\n" + "\n".join(cards) + "\n\n"
            f"Return the {len(results)} result numbers reordered from most to least relevant."
        )

        t0 = time.time()
        raw = ""
        try:
            raw = self._call_llm(
                messages=[{"role": "user", "content": user_content}],
                system_prompt=RERANK_SYSTEM_PROMPT,
            )
            order = self._parse_rank_order(raw, len(results))
        except Exception as exc:
            print(f"[!] Reranker LLM call failed: {exc}")
            order = list(range(1, len(results) + 1))
        elapsed = round(time.time() - t0, 2)

        reranked = [results[i - 1] for i in order]
        log = {
            "query": query,
            "original_count": len(results),
            "rank_order": order,
            "raw_llm_output": raw,
            "rerank_elapsed_seconds": elapsed,
        }
        return reranked[: self.top_k], log


# ==============================================================================
# REACT + RERANKING AGENT
# ==============================================================================

class ReActRerankAgent:
    """
    ReAct agent with a reranking pass on every SEARCH_WEB action's results. The
    agent sees exactly the same interface as the plain baseline; it issues one query
    per SEARCH_WEB, but the result cards it's shown are drawn from a larger pool and
    reordered by relevance before display.
    """

    def __init__(
        self,
        llm_client: Any,
        search_endpoint: str = "http://localhost:8002/search",
        max_steps: int = 10,
        model_name: str = "Qwen/Qwen3.5-35B-A3B",
        rerank_top_k: int = 5,
        max_results: int = 10,
    ):
        self.llm_client = llm_client
        self.search_endpoint = search_endpoint
        self.max_steps = max_steps
        self.model_name = model_name
        self.rerank_top_k = rerank_top_k
        self.max_results = max_results

        self.reranker = Reranker(
            llm_client=llm_client,
            model_name=model_name,
            top_k=rerank_top_k,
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
        """Run the ReAct + reranking loop for one sample."""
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
        rerank_log_all: List[Dict[str, Any]] = []
        last_search_results: List[Dict[str, Any]] = []
        urls_scraped: List[str] = []
        total_searches = 0
        total_rerank_calls = 0
        total_scrapes = 0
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
                "rerank_log": None,
            }

            # ----------------------------------------------------------------
            # SEARCH_WEB  →  fetch larger pool → rerank → truncate → present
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

                total_rerank_calls += 1
                reranked_results, rerank_log = self.reranker.rerank(
                    query=query,
                    results=raw_results,
                    seller=company_name,
                    product=product_name,
                    customer=customer_name,
                )
                rerank_log_all.append(rerank_log)
                step_info["rerank_log"] = rerank_log

                last_search_results = reranked_results

                if not reranked_results:
                    obs = f"Search for '{query}' returned 0 results. Try a different query."
                else:
                    cards = []
                    for idx, res in enumerate(reranked_results, 1):
                        title = res.get("title", "No Title")
                        snippet = res.get("snippet", res.get("body", ""))[:200]
                        url = res.get("url", res.get("href", ""))
                        cards.append(
                            f"[{idx}] {title}\n    URL: {url}\n    Snippet: {snippet}"
                        )
                    obs = (
                        f"Search results for '{query}' ({len(raw_results)} fetched, "
                        f"reranked and showing top {len(reranked_results)}):\n"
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
                "rerank_calls": total_rerank_calls,
                "scrapes": total_scrapes,
                "urls_scraped": urls_scraped,
                "steps_taken": len(agent_trace),
                "duration_seconds": round(elapsed, 2),
                "rerank_top_k": self.rerank_top_k,
                "max_results_fetched": self.max_results,
            },
            "rerank_log": rerank_log_all,
            "agent_trace": agent_trace,
        }


# ==============================================================================
# BATCH RUNNER
# ==============================================================================

def run_react_rerank_baseline(
    data_path: str,
    output_dir: str,
    max_workers: int = 5,
    max_steps: int = 10,
    rerank_top_k: int = 5,
    max_results: int = 10,
    llm_url: str = "http://localhost:8000/v1",
    search_url: str = "http://localhost:8002/search",
    model_name: str = "Qwen/Qwen3.5-35B-A3B",
    start_idx: int = 0,
    limit: Optional[int] = None,
):
    """Run ReAct + Reranking baseline over a full dataset."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "all_results.json")

    print(f"\n{'='*70}")
    print("  ReAct + Reranking Baseline Execution")
    print(f"{'='*70}")
    print(f"  Dataset       : {data_path}")
    print(f"  Output        : {out_file}")
    print(f"  Workers       : {max_workers} | Max Steps: {max_steps}")
    print(f"  Rerank top-k  : {rerank_top_k} (from {max_results} fetched per search)")
    print(f"  LLM           : {llm_url} | Model: {model_name}")
    print(f"  Search        : {search_url}")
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

    agent = ReActRerankAgent(
        llm_client=llm_client,
        search_endpoint=search_url,
        max_steps=max_steps,
        model_name=model_name,
        rerank_top_k=rerank_top_k,
        max_results=max_results,
    )

    results: List[Dict[str, Any]] = []
    completed = failed = 0
    total_searches = total_rerank_calls = total_scrapes = 0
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
                "stats": {"searches": 0, "rerank_calls": 0, "scrapes": 0, "duration_seconds": 0},
            }

    write_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_one, sample, start_idx + i): start_idx + i
            for i, sample in enumerate(samples_to_run)
        }

        for fut in tqdm(as_completed(futures), total=len(futures), desc="ReAct+Rerank Baseline"):
            idx, res = fut.result()
            stats = res.get("stats", {})

            with write_lock:
                results.append(res)
                total_searches += stats.get("searches", 0)
                total_rerank_calls += stats.get("rerank_calls", 0)
                total_scrapes += stats.get("scrapes", 0)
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
    print("  REACT + RERANKING BASELINE COMPLETE")
    print(f"{'='*70}")
    print(f"  Total Processed  : {len(results)}")
    print(f"  Succeeded        : {completed} ({100 * completed / n:.1f}%)")
    print(f"  Failed           : {failed}")
    print(f"  SEARCH_WEB calls : {total_searches} (avg {total_searches/n:.1f}/sample)")
    print(f"  Rerank calls     : {total_rerank_calls} (avg {total_rerank_calls/n:.1f}/sample)")
    print(f"  SCRAPE calls     : {total_scrapes} (avg {total_scrapes/n:.1f}/sample)")
    print(f"  Total Duration   : {total_time:.1f}s (avg {total_time/n:.1f}s/sample)")
    print(f"  Results saved to : {out_file}\n")


# ==============================================================================
# CLI
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="ReAct + Reranking Baseline Agent against AET",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--data", "-d", required=True,
                        help="Path to input JSON dataset file")
    parser.add_argument("--output_dir", "-o", default="outputs/react_rerank_baseline",
                        help="Directory to save results (default: outputs/react_rerank_baseline)")
    parser.add_argument("--max_workers", "-w", type=int, default=5,
                        help="Parallel workers (default: 5)")
    parser.add_argument("--max_steps", "-s", type=int, default=10,
                        help="Max ReAct steps per sample (default: 10)")
    parser.add_argument("--rerank_top_k", type=int, default=5,
                        help="Results shown to the agent after reranking (default: 5)")
    parser.add_argument("--max_results", type=int, default=10,
                        help="Raw results fetched per search before reranking (default: 10)")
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

    run_react_rerank_baseline(
        data_path=args.data,
        output_dir=args.output_dir,
        max_workers=args.max_workers,
        max_steps=args.max_steps,
        rerank_top_k=args.rerank_top_k,
        max_results=args.max_results,
        llm_url=args.llm_url,
        search_url=args.search_url,
        model_name=args.model,
        start_idx=args.start_idx,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
