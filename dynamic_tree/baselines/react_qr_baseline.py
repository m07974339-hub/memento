"""
react_qr_baseline.py — ReAct + Query Rewriting Baseline against AET.

This script extends the plain ReAct baseline (react_baseline.py) with an additional
Query Rewriting (QR) step that fires **before** every SEARCH_WEB execution.

HOW QUERY REWRITING WORKS HERE
===============================
When the agent decides to SEARCH_WEB with a query Q, the QR module intercepts
and runs a separate lightweight LLM call that:
  1. Receives the original query Q, the research goal (company/product/customer),
     the list of queries already tried (to avoid redundancy), and any recent
     scratchpad observations.
  2. Produces N rewritten / diversified query variants (default N=3).
  3. Each variant is executed independently against the search service.
  4. The union of their results is de-duplicated by URL and returned to the agent
     as a merged ranked candidate set — richer evidence than a single query.

This mirrors a common RAG-era technique (Multi-Query Retrieval / HyDE / step-back
prompting fused into one QR step) adapted to the agentic ReAct context.

Key differences vs. plain react_baseline.py
============================================
+----------------------------+-----------------------------+--------------------------------------+
| Dimension                  | ReAct baseline              | ReAct + Query Rewriting              |
+----------------------------+-----------------------------+--------------------------------------+
| Query issued per search    | 1 (agent's raw query)       | N (QR-expanded, default 3)           |
| QR LLM calls               | 0                           | +1 per SEARCH_WEB action             |
| Result pool per search     | max_results                 | N × max_results (deduped)            |
| Instruction in sys prompt  | same                        | same + QR is transparent to agent    |
| Output schema              | identical                   | identical                            |
| Extra logged metadata      | -                           | qr_log: original + rewrites + hits   |
+----------------------------+-----------------------------+--------------------------------------+

Actions (same 3 as baseline):
1. SEARCH_WEB      - Agent issues a query; QR expands it before execution.
2. SCRAPE_RESULTS  - Scrape selected card indices from the merged result list.
3. GENERATE_ANSWER - Synthesize final pitch-points JSON.

Usage:
    python react_qr_baseline.py --data data/salesforce_test.json \\
        --output_dir outputs/react_qr_baseline

    python react_qr_baseline.py --data dataset.json \\
        --output_dir outputs/react_qr --num_rewrites 3 --max_steps 10 \\
        --max_workers 5 --llm_url http://localhost:8000/v1 \\
        --search_url http://localhost:8002/search \\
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
Note: Your query will be automatically expanded into multiple diverse variants before
execution so you will see a richer merged result set. Write the single best query
that captures your current information need; the system handles diversification.

Action 2: SCRAPE_RESULTS
Syntax:
  ACTION: SCRAPE_RESULTS
  ACTION_INPUT: <comma-separated result card indices, e.g. 1, 2, 3>
Use this to scrape and read the full text of promising URLs from the merged result list.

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
# Query Rewriting prompt (separate LLM call, not shown to the agent)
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


# ==============================================================================
# WEB SEARCH & SCRAPE HELPERS (shared with baseline)
# ==============================================================================

def fallback_web_search(
    query: str,
    search_endpoint: str = "http://localhost:8002/search",
    end_date: Optional[str] = None,
    max_results: int = 5,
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
# QUERY REWRITER
# ==============================================================================

class QueryRewriter:
    """
    Generates N diverse rewritten variants of an agent's search query.

    The rewriter is a lightweight LLM call — it should be fast and cheap.
    It does NOT see the agent's full conversation history; it only receives:
      - original_query
      - context (seller / product / customer)
      - already_tried_queries
      - recent_evidence (brief excerpt from last observation)
    """

    def __init__(
        self,
        llm_client: Any,
        model_name: str,
        num_rewrites: int = 3,
    ):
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
        """Parse JSON list of strings from LLM output, with fallback."""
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
        # Fallback: extract quoted strings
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
        """
        Returns (rewritten_queries, log_dict).
        Always includes the original query as a fallback if rewriting fails.
        """
        system_prompt = QR_SYSTEM_PROMPT.format(n=self.num_rewrites)

        tried_block = (
            "\n".join(f"  - {q}" for q in already_tried)
            if already_tried
            else "  (none yet)"
        )
        evidence_block = (
            recent_evidence[:500].strip()
            if recent_evidence
            else "(no prior evidence)"
        )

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

        # Filter out exact duplicates with already_tried; always keep original as safety
        tried_lower = {q.lower() for q in already_tried}
        filtered = [q for q in rewrites if q.lower() not in tried_lower]

        # Ensure we have at least the original query
        if original_query not in filtered and original_query.lower() not in tried_lower:
            filtered = [original_query] + filtered

        # Cap to num_rewrites variants
        final_queries = filtered[: self.num_rewrites] if filtered else [original_query]

        log = {
            "original_query": original_query,
            "rewritten_queries": final_queries,
            "raw_llm_output": raw if "raw" in dir() else "",
            "qr_elapsed_seconds": elapsed,
        }
        return final_queries, log


# ==============================================================================
# REACT + QUERY REWRITING AGENT
# ==============================================================================

class ReActQRAgent:
    """
    ReAct agent with transparent Query Rewriting on every SEARCH_WEB action.

    The agent sees exactly the same interface as in the plain baseline:
    THOUGHT / ACTION / ACTION_INPUT. It is not aware that its queries are
    being expanded — the merged results are presented as a single result set.
    """

    def __init__(
        self,
        llm_client: Any,
        search_endpoint: str = "http://localhost:8002/search",
        max_steps: int = 10,
        model_name: str = "Qwen/Qwen3.5-35B-A3B",
        num_rewrites: int = 3,
        max_results_per_query: int = 10,
    ):
        self.llm_client = llm_client
        self.search_endpoint = search_endpoint
        self.max_steps = max_steps
        self.model_name = model_name
        self.num_rewrites = num_rewrites
        self.max_results_per_query = max_results_per_query

        self.query_rewriter = QueryRewriter(
            llm_client=llm_client,
            model_name=model_name,
            num_rewrites=num_rewrites,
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

    def _merged_search(
        self,
        original_query: str,
        seller: str,
        product: str,
        customer: str,
        already_tried: List[str],
        recent_evidence: str,
        end_date: Optional[str],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Run QueryRewriter → execute N queries in parallel → merge & dedup results.
        Returns (merged_results, qr_metadata).
        """
        rewritten_queries, qr_log = self.query_rewriter.rewrite(
            original_query=original_query,
            seller=seller,
            product=product,
            customer=customer,
            already_tried=already_tried,
            recent_evidence=recent_evidence,
        )

        # Execute all rewritten queries (threaded)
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

        # Merge in order: original query first, then rewrites, dedup by URL
        merged: List[Dict[str, Any]] = []
        for q in rewritten_queries:
            merged.extend(per_query_results.get(q, []))
        merged = dedup_results_by_url(merged)

        qr_log["per_query_result_counts"] = {q: len(v) for q, v in per_query_results.items()}
        qr_log["merged_result_count"] = len(merged)

        return merged, qr_log

    # ------------------------------------------------------------------
    # Main solver
    # ------------------------------------------------------------------

    def solve(self, sample: Dict[str, Any], sample_idx: int = 0) -> Dict[str, Any]:
        """Run the ReAct + QR loop for one sample."""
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

        # Fetch story if only URL is available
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
        qr_log_all: List[Dict[str, Any]] = []
        last_search_results: List[Dict[str, Any]] = []
        urls_scraped: List[str] = []
        tried_queries: List[str] = []
        last_observation: str = ""
        total_searches = 0
        total_qr_calls = 0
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
                "qr_log": None,
            }

            # ----------------------------------------------------------------
            # SEARCH_WEB  →  QR expansion → merged execute → present to agent
            # ----------------------------------------------------------------
            if action == "SEARCH_WEB":
                total_searches += 1
                original_query = (
                    action_input.splitlines()[0].strip()
                    if action_input
                    else f"{company_name} {product_name} success story"
                )

                # Query Rewriting step
                total_qr_calls += 1
                merged_results, qr_log = self._merged_search(
                    original_query=original_query,
                    seller=company_name,
                    product=product_name,
                    customer=customer_name,
                    already_tried=tried_queries,
                    recent_evidence=last_observation,
                    end_date=published_date,
                )
                qr_log_all.append(qr_log)
                step_info["qr_log"] = qr_log

                # Record all issued queries as tried
                tried_queries.extend(qr_log.get("rewritten_queries", [original_query]))
                tried_queries = list(dict.fromkeys(tried_queries))  # dedup, preserve order

                last_search_results = merged_results

                if not merged_results:
                    obs = (
                        f"Query Rewriting expanded '{original_query}' into "
                        f"{len(qr_log.get('rewritten_queries', []))} variants but all returned 0 results. "
                        "Try a completely different angle."
                    )
                else:
                    rewrites_shown = ", ".join(
                        f'"{q}"' for q in qr_log.get("rewritten_queries", [original_query])
                    )
                    cards = []
                    for idx, res in enumerate(merged_results, 1):
                        title = res.get("title", "No Title")
                        snippet = res.get("snippet", res.get("body", ""))[:200]
                        url = res.get("url", res.get("href", ""))
                        cards.append(
                            f"[{idx}] {title}\n    URL: {url}\n    Snippet: {snippet}"
                        )
                    obs = (
                        f"[QR] Original query '{original_query}' was rewritten into: {rewrites_shown}\n"
                        f"Merged result pool ({len(merged_results)} unique URLs):\n"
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

        # Fallback if agent never issued GENERATE_ANSWER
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
                "scrapes": total_scrapes,
                "urls_scraped": urls_scraped,
                "steps_taken": len(agent_trace),
                "duration_seconds": round(elapsed, 2),
                "num_rewrites_per_search": self.num_rewrites,
            },
            "qr_log": qr_log_all,
            "agent_trace": agent_trace,
        }


# ==============================================================================
# BATCH RUNNER
# ==============================================================================

def run_react_qr_baseline(
    data_path: str,
    output_dir: str,
    max_workers: int = 5,
    max_steps: int = 10,
    num_rewrites: int = 3,
    max_results_per_query: int = 10,
    llm_url: str = "http://localhost:8000/v1",
    search_url: str = "http://localhost:8002/search",
    model_name: str = "Qwen/Qwen3.5-35B-A3B",
    start_idx: int = 0,
    limit: Optional[int] = None,
):
    """Run ReAct + Query Rewriting baseline over a full dataset."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "all_results.json")

    print(f"\n{'='*70}")
    print("  ReAct + Query Rewriting Baseline Execution")
    print(f"{'='*70}")
    print(f"  Dataset      : {data_path}")
    print(f"  Output       : {out_file}")
    print(f"  Workers      : {max_workers} | Max Steps: {max_steps}")
    print(f"  Num Rewrites : {num_rewrites} queries per SEARCH_WEB")
    print(f"  Results/query: {max_results_per_query}")
    print(f"  LLM          : {llm_url} | Model: {model_name}")
    print(f"  Search       : {search_url}")
    print(f"{'='*70}\n")

    # Build LLM client
    if HAS_QWEN_MANAGER:
        llm_client = QwenManager(base_urls=[llm_url], default_model=model_name)
    else:
        from openai import OpenAI
        llm_client = OpenAI(base_url=llm_url, api_key="EMPTY")

    # Load dataset
    with open(data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    samples_to_run = samples[start_idx : start_idx + limit] if limit else samples[start_idx:]
    print(f"Loaded {len(samples)} total samples. Running {len(samples_to_run)} (start_idx={start_idx}).")

    agent = ReActQRAgent(
        llm_client=llm_client,
        search_endpoint=search_url,
        max_steps=max_steps,
        model_name=model_name,
        num_rewrites=num_rewrites,
        max_results_per_query=max_results_per_query,
    )

    results: List[Dict[str, Any]] = []
    completed = failed = 0
    total_searches = total_qr_calls = total_scrapes = 0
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
                "stats": {"searches": 0, "qr_calls": 0, "scrapes": 0, "duration_seconds": 0},
            }

    write_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_one, sample, start_idx + i): start_idx + i
            for i, sample in enumerate(samples_to_run)
        }

        for fut in tqdm(as_completed(futures), total=len(futures), desc="ReAct+QR Baseline"):
            idx, res = fut.result()
            stats = res.get("stats", {})

            with write_lock:
                results.append(res)
                total_searches += stats.get("searches", 0)
                total_qr_calls += stats.get("qr_calls", 0)
                total_scrapes += stats.get("scrapes", 0)
                completed += res.get("status") == "success"
                failed += res.get("status") != "success"

                # Incremental save (sorted by sample_idx)
                with open(out_file, "w", encoding="utf-8") as f:
                    json.dump(
                        sorted(results, key=lambda r: r.get("sample_idx", 0)),
                        f,
                        indent=2,
                    )

    total_time = time.time() - run_start
    n = max(1, len(results))

    print(f"\n{'='*70}")
    print("  REACT + QUERY REWRITING BASELINE COMPLETE")
    print(f"{'='*70}")
    print(f"  Total Processed  : {len(results)}")
    print(f"  Succeeded        : {completed} ({100 * completed / n:.1f}%)")
    print(f"  Failed           : {failed}")
    print(f"  SEARCH_WEB calls : {total_searches} (avg {total_searches/n:.1f}/sample)")
    print(f"  QR calls         : {total_qr_calls} (avg {total_qr_calls/n:.1f}/sample)")
    print(f"  SCRAPE calls     : {total_scrapes} (avg {total_scrapes/n:.1f}/sample)")
    print(f"  Total Duration   : {total_time:.1f}s (avg {total_time/n:.1f}s/sample)")
    print(f"  Results saved to : {out_file}\n")


# ==============================================================================
# CLI
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="ReAct + Query Rewriting Baseline Agent against AET",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--data", "-d", required=True,
                        help="Path to input JSON dataset file")
    parser.add_argument("--output_dir", "-o", default="outputs/react_qr_baseline",
                        help="Directory to save results (default: outputs/react_qr_baseline)")
    parser.add_argument("--max_workers", "-w", type=int, default=5,
                        help="Parallel workers (default: 5)")
    parser.add_argument("--max_steps", "-s", type=int, default=10,
                        help="Max ReAct steps per sample (default: 10)")
    parser.add_argument("--num_rewrites", "-n", type=int, default=3,
                        help="Number of QR query variants per SEARCH_WEB (default: 3)")
    parser.add_argument("--max_results_per_query", type=int, default=5,
                        help="Max search results fetched per rewritten query (default: 10)")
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

    run_react_qr_baseline(
        data_path=args.data,
        output_dir=args.output_dir,
        max_workers=args.max_workers,
        max_steps=args.max_steps,
        num_rewrites=args.num_rewrites,
        max_results_per_query=args.max_results_per_query,
        llm_url=args.llm_url,
        search_url=args.search_url,
        model_name=args.model,
        start_idx=args.start_idx,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
