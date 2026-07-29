"""
react_qr_rerank_baseline.py — ReAct + Query Rewriting + Reranking Baseline against AET.

This combines the two reviewer-requested "stronger web-agent" techniques that were
each already built and run individually for the sales task:
  * react_qr_baseline.py     — expands one agent query into N diverse variants (breadth)
  * react_rerank_baseline.py — reorders a single query's result pool by LLM relevance

Here both fire on every SEARCH_WEB action, in sequence, invisible to the agent (which
still only ever sees THOUGHT/ACTION/ACTION_INPUT and a final numbered result list, same
interface as every other baseline in this directory):

  1. QUERY REWRITING (breadth)  — one LLM call expands the agent's query Q into N diverse
     variants (identical QueryRewriter as react_qr_baseline.py).
  2. PARALLEL SEARCH + MERGE    — each variant is executed independently; results are
     merged and de-duplicated by URL into one larger candidate pool.
  3. RERANKING (relevance)      — one LLM call reorders the merged pool by relevance to
     the *original* agent query Q and the research goal (identical Reranker as
     react_rerank_baseline.py); only the top --rerank_top_k results are shown to the agent.

Net effect per SEARCH_WEB: 1 agent query -> N executed queries -> merged/deduped pool ->
LLM relevance rerank -> top-k shown. Two extra LLM calls per search (QR + rerank).

This isolates the *combination* of the two techniques (breadth of retrieval + smarter
ordering) without the third technique (source-quality filtering) — contrast with
react_combined_baseline.py, which additionally layers a domain-authority filter between
stages 2 and 3.

Actions (same 3 as every baseline):
1. SEARCH_WEB      - Agent issues a single query; QR + rerank happen transparently.
2. SCRAPE_RESULTS  - Scrape selected card indices from the final result list.
3. GENERATE_ANSWER - Synthesize final pitch-points JSON.

Usage:
    python react_qr_rerank_baseline.py --data data/salesforce_test.json \\
        --output_dir outputs/react_qr_rerank_baseline

    python react_qr_rerank_baseline.py --data dataset.json \\
        --output_dir outputs/react_qr_rerank --num_rewrites 3 \\
        --max_results_per_query 10 --rerank_top_k 5 --max_steps 25 \\
        --max_workers 5 --llm_url http://localhost:8000/v1 \\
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
Note: Your query is automatically expanded into multiple diverse variants and the merged
results are reranked by relevance before being shown to you, so write the single best
query that captures your current information need.

Action 2: SCRAPE_RESULTS
Syntax:
  ACTION: SCRAPE_RESULTS
  ACTION_INPUT: <comma-separated result card indices, e.g. 1, 2, 3>
Use this to scrape and read the full text of promising URLs from the final result list.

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
# Query Rewriting prompt (separate LLM call, not shown to the agent) — identical
# to react_qr_baseline.py's QR_SYSTEM_PROMPT.
# ---------------------------------------------------------------------------
QR_SYSTEM_PROMPT = """\
You are a query rewriting assistant for a sales research agent.

Given:
- An original search query the agent wants to issue
- The research goal (seller, product, customer)
- A list of queries already tried (to AVOID repetition)
- Recent evidence gathered so far (brief)

Your task: Generate {n} diverse, high-quality rewritten query variants that together
maximize the chance of finding the specific evidence the agent needs.

Rules:
1. Output ONLY a valid JSON list of strings — nothing else.
2. Do NOT repeat any query from the "already tried" list.
3. Vary the query along different dimensions:
   - Different phrasing / synonyms
   - Different specificity (narrow ↔ broad)
   - Different angle (pain-point-centric, solution-centric, outcome-centric, quote-hunting)
   - Include the customer/company name in at least one variant
   - Include product name in at least one variant
   - At least one variant should be a targeted phrase-search style (specific key phrase)
4. Keep each query short (≤12 words) and concrete — no filler.
5. Do NOT wrap output in markdown. Return raw JSON array only.

Example output (n=3):
["Salesforce Sales Cloud ROI reduction manual reporting", \
"Acme Corp Salesforce CRM success story quote", \
"how Salesforce automated data entry at Acme reducing errors 30 percent"]
"""

# ---------------------------------------------------------------------------
# Reranking prompt (separate LLM call, not shown to the agent) — identical to
# react_rerank_baseline.py's RERANK_SYSTEM_PROMPT.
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
# WEB SEARCH & SCRAPE HELPERS (shared with all baselines)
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


def dedup_results_by_url(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate a result list preserving order, keyed by URL."""
    seen_urls: set = set()
    deduped: List[Dict[str, Any]] = []
    for r in results:
        url = (r.get("url") or r.get("href") or "").strip()
        if url and url not in seen_urls:
            seen_urls.add(url)
            deduped.append(r)
    return deduped


# ==============================================================================
# STAGE 1 — QUERY REWRITER (identical to react_qr_baseline.py)
# ==============================================================================

class QueryRewriter:
    """Generates N diverse rewritten variants of an agent's search query."""

    def __init__(self, llm_client: Any, model_name: str, num_rewrites: int = 3):
        self.llm_client = llm_client
        self.model_name = model_name
        self.num_rewrites = num_rewrites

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
                temperature=0.7,
                max_tokens=512,
            )
            return resp.choices[0].message.content or ""
        raise ValueError("Unsupported LLM client interface in QueryRewriter.")

    def _parse_query_list(self, text: str) -> List[str]:
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                return [str(q).strip() for q in parsed if str(q).strip()]
        except json.JSONDecodeError:
            pass
        quoted = re.findall(r'"([^"]+)"', cleaned)
        return [q.strip() for q in quoted if q.strip()]

    def rewrite(
        self,
        original_query: str,
        seller: str,
        product: str,
        customer: str,
        already_tried: List[str],
        recent_evidence: str = "",
    ) -> Tuple[List[str], Dict[str, Any]]:
        system_prompt = QR_SYSTEM_PROMPT.format(n=self.num_rewrites)

        tried_block = (
            "\n".join(f"  - {q}" for q in already_tried) if already_tried else "  (none yet)"
        )
        evidence_block = recent_evidence[:500].strip() if recent_evidence else "(no prior evidence)"

        user_content = (
            f"Original query: {original_query}\n\n"
            f"Research goal:\n"
            f"  Seller: {seller}\n"
            f"  Product: {product}\n"
            f"  Customer: {customer}\n\n"
            f"Already tried (DO NOT repeat):\n{tried_block}\n\n"
            f"Recent evidence gathered (brief):\n{evidence_block}\n\n"
            f"Generate {self.num_rewrites} diverse rewritten query variants."
        )

        t0 = time.time()
        raw = ""
        try:
            raw = self._call_llm(
                messages=[{"role": "user", "content": user_content}],
                system_prompt=system_prompt,
            )
            rewrites = self._parse_query_list(raw)
        except Exception as exc:
            print(f"[!] QueryRewriter LLM call failed: {exc}")
            rewrites = []

        elapsed = round(time.time() - t0, 2)

        tried_lower = {q.lower() for q in already_tried}
        filtered = [q for q in rewrites if q.lower() not in tried_lower]

        if original_query not in filtered and original_query.lower() not in tried_lower:
            filtered = [original_query] + filtered

        final_queries = filtered[: self.num_rewrites] if filtered else [original_query]

        log = {
            "original_query": original_query,
            "rewritten_queries": final_queries,
            "raw_llm_output": raw,
            "qr_elapsed_seconds": elapsed,
        }
        return final_queries, log


# ==============================================================================
# STAGE 2 — RERANKER (identical to react_rerank_baseline.py)
# ==============================================================================

class Reranker:
    """Reorders a candidate pool by relevance using one lightweight LLM call, then
    truncates to top_k."""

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
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                order = [int(x) for x in parsed]
                if sorted(order) == list(range(1, n + 1)):
                    return order
        except (json.JSONDecodeError, ValueError):
            pass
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
# REACT + QR + RERANK AGENT
# ==============================================================================

class ReActQRRerankAgent:
    """
    ReAct agent that runs query rewriting then reranking on every SEARCH_WEB action:
    QR expand (breadth) -> parallel search -> merge/dedup -> LLM rerank (relevance) ->
    top-k shown to the agent.
    """

    def __init__(
        self,
        llm_client: Any,
        search_endpoint: str = "http://localhost:8002/search",
        max_steps: int = 10,
        model_name: str = "Qwen/Qwen3.5-35B-A3B",
        num_rewrites: int = 3,
        max_results_per_query: int = 10,
        rerank_top_k: int = 5,
    ):
        self.llm_client = llm_client
        self.search_endpoint = search_endpoint
        self.max_steps = max_steps
        self.model_name = model_name
        self.num_rewrites = num_rewrites
        self.max_results_per_query = max_results_per_query

        self.query_rewriter = QueryRewriter(
            llm_client=llm_client, model_name=model_name, num_rewrites=num_rewrites
        )
        self.reranker = Reranker(
            llm_client=llm_client, model_name=model_name, top_k=rerank_top_k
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

    def _pipeline_search(
        self,
        original_query: str,
        seller: str,
        product: str,
        customer: str,
        already_tried: List[str],
        recent_evidence: str,
        end_date: Optional[str],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """QR -> parallel search -> merge/dedup -> rerank."""
        # Stage 1: Query Rewriting
        rewritten_queries, qr_log = self.query_rewriter.rewrite(
            original_query=original_query,
            seller=seller,
            product=product,
            customer=customer,
            already_tried=already_tried,
            recent_evidence=recent_evidence,
        )

        # Stage 2: execute all variants in parallel, merge & dedup by URL
        per_query_results: Dict[str, List[Dict[str, Any]]] = {}

        def _search_one(q: str):
            results = fallback_web_search(
                q,
                search_endpoint=self.search_endpoint,
                end_date=end_date,
                max_results=self.max_results_per_query,
            )
            return q, results

        with ThreadPoolExecutor(max_workers=min(self.num_rewrites, 4)) as pool:
            futures = {pool.submit(_search_one, q): q for q in rewritten_queries}
            for fut in as_completed(futures):
                q, res = fut.result()
                per_query_results[q] = res

        merged: List[Dict[str, Any]] = []
        for q in rewritten_queries:
            merged.extend(per_query_results.get(q, []))
        merged = dedup_results_by_url(merged)

        qr_log["per_query_result_counts"] = {q: len(v) for q, v in per_query_results.items()}
        qr_log["merged_result_count"] = len(merged)

        # Stage 3: LLM reranking of the merged pool, by relevance to the *original*
        # agent query (not the rewritten variants)
        reranked_results, rerank_log = self.reranker.rerank(
            query=original_query,
            results=merged,
            seller=seller,
            product=product,
            customer=customer,
        )

        combined_log = {
            "qr_log": qr_log,
            "rerank_log": rerank_log,
        }
        return reranked_results, combined_log

    # ------------------------------------------------------------------
    # Main solver
    # ------------------------------------------------------------------

    def solve(self, sample: Dict[str, Any], sample_idx: int = 0) -> Dict[str, Any]:
        """Run the ReAct + QR + rerank loop for one sample."""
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
        pipeline_log_all: List[Dict[str, Any]] = []
        last_search_results: List[Dict[str, Any]] = []
        urls_scraped: List[str] = []
        tried_queries: List[str] = []
        last_observation: str = ""
        total_searches = 0
        total_qr_calls = 0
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
                "pipeline_log": None,
            }

            # ----------------------------------------------------------------
            # SEARCH_WEB  ->  QR -> merge -> rerank -> present
            # ----------------------------------------------------------------
            if action == "SEARCH_WEB":
                total_searches += 1
                original_query = (
                    action_input.splitlines()[0].strip()
                    if action_input
                    else f"{company_name} {product_name} success story"
                )

                total_qr_calls += 1
                total_rerank_calls += 1
                final_results, pipeline_log = self._pipeline_search(
                    original_query=original_query,
                    seller=company_name,
                    product=product_name,
                    customer=customer_name,
                    already_tried=tried_queries,
                    recent_evidence=last_observation,
                    end_date=published_date,
                )
                pipeline_log_all.append(pipeline_log)
                step_info["pipeline_log"] = pipeline_log

                tried_queries.extend(pipeline_log["qr_log"].get("rewritten_queries", [original_query]))
                tried_queries = list(dict.fromkeys(tried_queries))  # dedup, preserve order

                last_search_results = final_results

                if not final_results:
                    obs = (
                        f"Query '{original_query}' was expanded and reranked, but all "
                        "stages returned 0 results. Try a completely different angle."
                    )
                else:
                    rewrites_shown = ", ".join(
                        f'"{q}"' for q in pipeline_log["qr_log"].get("rewritten_queries", [original_query])
                    )
                    cards = []
                    for idx, res in enumerate(final_results, 1):
                        title = res.get("title", "No Title")
                        snippet = res.get("snippet", res.get("body", ""))[:200]
                        url = res.get("url", res.get("href", ""))
                        cards.append(f"[{idx}] {title}\n    URL: {url}\n    Snippet: {snippet}")
                    obs = (
                        f"[QR] '{original_query}' expanded into: {rewrites_shown}\n"
                        f"[Merge] {pipeline_log['qr_log'].get('merged_result_count', 0)} unique results merged.\n"
                        f"[Rerank] top {len(final_results)} shown, reordered by relevance:\n"
                        + "\n\n".join(cards)
                        + "\n\nUse SCRAPE_RESULTS with card indices (e.g. 1, 2, 3)."
                    )

                step_info["observation"] = obs
                last_observation = obs[:600]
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
                last_observation = obs[:600]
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
                "qr_calls": total_qr_calls,
                "rerank_calls": total_rerank_calls,
                "scrapes": total_scrapes,
                "urls_scraped": urls_scraped,
                "steps_taken": len(agent_trace),
                "duration_seconds": round(elapsed, 2),
                "num_rewrites_per_search": self.num_rewrites,
            },
            "pipeline_log": pipeline_log_all,
            "agent_trace": agent_trace,
        }


# ==============================================================================
# BATCH RUNNER
# ==============================================================================

def run_react_qr_rerank_baseline(
    data_path: str,
    output_dir: str,
    max_workers: int = 5,
    max_steps: int = 10,
    num_rewrites: int = 3,
    max_results_per_query: int = 10,
    rerank_top_k: int = 5,
    llm_url: str = "http://localhost:8000/v1",
    search_url: str = "http://localhost:8002/search",
    model_name: str = "Qwen/Qwen3.5-35B-A3B",
    start_idx: int = 0,
    limit: Optional[int] = None,
):
    """Run the ReAct + QR + rerank baseline over a dataset."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "all_results.json")

    print(f"\n{'='*70}")
    print("  ReAct + Query Rewriting + Reranking Baseline Execution")
    print(f"{'='*70}")
    print(f"  Dataset          : {data_path}")
    print(f"  Output           : {out_file}")
    print(f"  Workers          : {max_workers} | Max Steps: {max_steps}")
    print(f"  Num Rewrites     : {num_rewrites} queries per SEARCH_WEB")
    print(f"  Results/query    : {max_results_per_query}")
    print(f"  Rerank top-k     : {rerank_top_k}")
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

    agent = ReActQRRerankAgent(
        llm_client=llm_client,
        search_endpoint=search_url,
        max_steps=max_steps,
        model_name=model_name,
        num_rewrites=num_rewrites,
        max_results_per_query=max_results_per_query,
        rerank_top_k=rerank_top_k,
    )

    results: List[Dict[str, Any]] = []
    completed = failed = 0
    total_searches = total_qr_calls = total_rerank_calls = total_scrapes = 0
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
                "stats": {
                    "searches": 0, "qr_calls": 0, "rerank_calls": 0,
                    "scrapes": 0, "duration_seconds": 0,
                },
            }

    write_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_one, sample, start_idx + i): start_idx + i
            for i, sample in enumerate(samples_to_run)
        }

        for fut in tqdm(as_completed(futures), total=len(futures), desc="ReAct+QR+Rerank Baseline"):
            idx, res = fut.result()
            stats = res.get("stats", {})

            with write_lock:
                results.append(res)
                total_searches += stats.get("searches", 0)
                total_qr_calls += stats.get("qr_calls", 0)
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
    print("  REACT + QR + RERANK BASELINE COMPLETE")
    print(f"{'='*70}")
    print(f"  Total Processed  : {len(results)}")
    print(f"  Succeeded        : {completed} ({100 * completed / n:.1f}%)")
    print(f"  Failed           : {failed}")
    print(f"  SEARCH_WEB calls : {total_searches} (avg {total_searches/n:.1f}/sample)")
    print(f"  QR calls         : {total_qr_calls} (avg {total_qr_calls/n:.1f}/sample)")
    print(f"  Rerank calls     : {total_rerank_calls} (avg {total_rerank_calls/n:.1f}/sample)")
    print(f"  SCRAPE calls     : {total_scrapes} (avg {total_scrapes/n:.1f}/sample)")
    print(f"  Total Duration   : {total_time:.1f}s (avg {total_time/n:.1f}s/sample)")
    print(f"  Results saved to : {out_file}\n")


# ==============================================================================
# CLI
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="ReAct + Query Rewriting + Reranking Baseline Agent against AET",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--data", "-d", required=True,
                        help="Path to input JSON dataset file")
    parser.add_argument("--output_dir", "-o", default="outputs/react_qr_rerank_baseline",
                        help="Directory to save results (default: outputs/react_qr_rerank_baseline)")
    parser.add_argument("--max_workers", "-w", type=int, default=5,
                        help="Parallel workers (default: 5)")
    parser.add_argument("--max_steps", "-s", type=int, default=10,
                        help="Max ReAct steps per sample (default: 10)")
    parser.add_argument("--num_rewrites", "-n", type=int, default=3,
                        help="Number of QR query variants per SEARCH_WEB (default: 3)")
    parser.add_argument("--max_results_per_query", type=int, default=10,
                        help="Max search results fetched per rewritten query (default: 10)")
    parser.add_argument("--rerank_top_k", type=int, default=5,
                        help="Results shown to the agent after reranking (default: 5)")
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

    run_react_qr_rerank_baseline(
        data_path=args.data,
        output_dir=args.output_dir,
        max_workers=args.max_workers,
        max_steps=args.max_steps,
        num_rewrites=args.num_rewrites,
        max_results_per_query=args.max_results_per_query,
        rerank_top_k=args.rerank_top_k,
        llm_url=args.llm_url,
        search_url=args.search_url,
        model_name=args.model,
        start_idx=args.start_idx,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
