"""
react_baseline.py — ReAct Agent Baseline Script against AET (Adaptive Extraction Tree).

This script implements a ReAct (Reason + Act) baseline agent to benchmark against AET.
Instead of breaking questions into a hierarchical tree or running reflection waves, this agent
solves each sample directly using an autonomous ReAct loop with the exact same 3 actions
used in AET's node solver:

Actions:
1. SEARCH_WEB      - Search web for information/evidence with optional date cutoff.
2. SCRAPE_RESULTS  - Scrape top search result URLs to extract factual content.
3. GENERATE_ANSWER - Synthesize the final pitch points JSON.

System Prompt & Output Schema:
Extracts causal pitch points with exact quotes in the strict format:
{
  "pitch_points": [
    {
      "summary": "<Product/Service> solved <Specific Pain Point> of <Customer> because of <Specific Value Proposition/Mechanism>[, resulting in <Quantitative Result>]",
      "evidence": [
        "Exact quote from the text supporting the pain point...",
        "Another exact quote..."
      ]
    }
  ]
}

Usage Examples:
    # Run on dataset file
    python react_baseline.py --data data/salesforce_test.json --output outputs/react_baseline_results.json

    # Run with custom concurrency and max steps
    python react_baseline.py --data dataset.json --output results.json --max_workers 10 --max_steps 10

    # Custom LLM and Search Endpoints
    python react_baseline.py --data dataset.json --output results.json --llm_url http://localhost:8000/v1 --search_url http://localhost:8002/search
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

# Import QwenManager if available locally
try:
    from qwen import QwenManager
    HAS_QWEN_MANAGER = True
except ImportError:
    HAS_QWEN_MANAGER = False

# Import scrape_webpage & search helpers if available locally
try:
    from utils import get_results_from_web_timed, scrape_webpage
    HAS_UTILS = True
except ImportError:
    HAS_UTILS = False


# ==============================================================================
# PROMPT TEMPLATE & SYSTEM INSTRUCTIONS
# ==============================================================================

REACT_SYSTEM_PROMPT_TEMPLATE = """You are an expert sales analyst. Analyze the following success story content for {company_name} (the seller) and their product {product_name}.
Story Content:
{story_html}

Your goal is to extract specific, causal pitch points that explain WHY the product was successful, and provide EXACT QUOTES from the text as evidence.

STRICT FORMAT REQUIREMENT:
Return a JSON object with a single key "pitch_points" containing a list of objects. Each object must have the following structure:
{{
  "pitch_points": [
    {{
      "summary": "<Product/Service> solved <Specific Pain Point> of <Customer> because of <Specific Value Proposition/Mechanism>[, resulting in <Quantitative Result>]",
      "evidence": [
        "Exact quote from the text supporting the pain point...",
        "Another exact quote..."
      ]
    }}
  ]
}}

GUIDELINES:
1. Product/Service: Use the specific product name if available.
2. Specific Pain Point: What exact problem was the customer facing? Dig deeper than "inefficiency". Differentiate between "slow speed/manual work" and "inaccuracy/errors". These are DISTINCT pain points.
3. Specific Value Proposition/Mechanism: What specific feature or capability solved it?
4. Quantitative Result: IF the text mentions a number (e.g., "70% faster", "saved 10 hours"), YOU MUST INCLUDE IT in the summary.
5. Evidence: You MUST quote the original text. Do not paraphrase in this field.

Example Output:
{{
  "pitch_points": [
    {{
      "summary": "The Aldec G3 solved the high energy costs of T.Z. Osborne because of its PowerTubes technology that recovers kinetic energy, reducing consumption by 20%.",
      "evidence": ["Facing rising energy costs...", "The PowerTubes technology recovers kinetic energy, reducing consumption by 20%"]
    }},
    {{
      "summary": "Oracle Integration solved the issue of manual entry errors at Careem because of its automated GRN matching feature.",
      "evidence": ["Manual entry led to mismatches and compliance gaps.", "Automating GRN matching has significantly reduced errors."]
    }}
  ]
}}

--- REACT AGENT INSTRUCTIONS ---
You have access to 3 actions to gather missing information or extract evidence before generating the final JSON:

Action 1: SEARCH_WEB
Syntax: ACTION: SEARCH_WEB
ACTION_INPUT: <search query>
Use this to search the web for missing details about the seller, product, customer, or success story.

Action 2: SCRAPE_RESULTS
Syntax: ACTION: SCRAPE_RESULTS
ACTION_INPUT: <comma-separated indices of search result cards, e.g. 1, 2>
Use this to scrape and read the full text of candidate URLs returned by SEARCH_WEB.

Action 3: GENERATE_ANSWER
Syntax: ACTION: GENERATE_ANSWER
ACTION_INPUT:
```json
{{
  "pitch_points": [...]
}}
```
Use this when you have sufficient information to extract the final pitch points JSON.

FORMAT YOUR RESPONSE EXACTLY AS FOLLOWS IN EACH STEP:
THOUGHT: <your reasoning step>
ACTION: <SEARCH_WEB | SCRAPE_RESULTS | GENERATE_ANSWER>
ACTION_INPUT: <input string or final JSON payload>
"""


# ==============================================================================
# WEB SEARCH & SCRAPE FALLBACK IMPLEMENTATIONS
# ==============================================================================

def fallback_web_search(query: str, search_endpoint: str = "http://localhost:8002/search", end_date: Optional[str] = None, max_results: int = 5) -> List[Dict[str, Any]]:
    """Execute web search using the search endpoint or direct fallback."""
    if HAS_UTILS:
        try:
            return get_results_from_web_timed(query, end_date=end_date, max_results=max_results)
        except Exception as e:
            print(f"[!] get_results_from_web_timed error: {e}")

    if not HAS_REQUESTS:
        return []

    payload = {
        "queries": [query],
        "max_results": max_results,
        "use_cache": True,
    }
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
        print(f"[!] Web search endpoint call failed for '{query}': {exc}")

    return []


def fallback_scrape_url(url: str, max_chars: int = 25000) -> str:
    """Scrape text from a URL."""
    if HAS_UTILS:
        try:
            content = scrape_webpage(url, extract_full=True)
            if content:
                return content[:max_chars]
        except Exception as e:
            print(f"[!] scrape_webpage error for {url}: {e}")

    if not HAS_REQUESTS:
        return ""

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    }
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, 'html.parser')
        for elem in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'iframe']):
            elem.decompose()
        text = soup.get_text(separator='\n', strip=True)
        lines = [line.strip() for line in text.splitlines() if line.strip() and len(line.strip()) > 15]
        cleaned = '\n'.join(lines)
        return cleaned[:max_chars]
    except Exception as e:
        print(f"[!] Direct scrape failed for {url}: {e}")
        return ""


# ==============================================================================
# REACT AGENT SOLVER
# ==============================================================================

class ReActAgent:
    """Standalone ReAct agent that solves a single sample without tree breakdown."""

    def __init__(
        self,
        llm_client: Any,
        search_endpoint: str = "http://localhost:8002/search",
        max_steps: int = 10,
        model_name: str = "Qwen/Qwen3.5-35B-A3B",
    ):
        self.llm_client = llm_client
        self.search_endpoint = search_endpoint
        self.max_steps = max_steps
        self.model_name = model_name

    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        """Call LLM client and return content string."""
        if hasattr(self.llm_client, "call"):
            # messages[0] is already our own system prompt (see solve()) — suppress
            # QwenManager's default system_prompt, or it prepends a second one and
            # SGLang rejects it ("System message must be at the beginning").
            res = self.llm_client.call(messages=messages, model=self.model_name, thinking=False, system_prompt="")
            if isinstance(res, dict):
                return res.get("message") or res.get("full_text") or ""
            return res or ""
        elif hasattr(self.llm_client, "chat"):
            # AsyncOpenAI or OpenAI client
            resp = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.2,
            )
            return resp.choices[0].message.content or ""
        else:
            raise ValueError("Unsupported LLM client interface.")

    def _parse_action(self, response_text: str) -> Tuple[str, str, str]:
        """Parse THOUGHT, ACTION, and ACTION_INPUT from LLM response."""
        thought = ""
        action = "GENERATE_ANSWER"
        action_input = ""

        thought_match = re.search(r"THOUGHT:\s*(.*?)(?=ACTION:|$)", response_text, re.DOTALL | re.IGNORECASE)
        if thought_match:
            thought = thought_match.group(1).strip()

        action_match = re.search(r"ACTION:\s*(SEARCH_WEB|SCRAPE_RESULTS|GENERATE_ANSWER)", response_text, re.IGNORECASE)
        if action_match:
            action = action_match.group(1).upper()

        input_match = re.search(r"ACTION_INPUT:\s*(.*)", response_text, re.DOTALL | re.IGNORECASE)
        if input_match:
            action_input = input_match.group(1).strip()

        return thought, action, action_input

    def _clean_json_output(self, text: str) -> Dict[str, Any]:
        """Extract and parse JSON object from text."""
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start:end + 1]

        try:
            return json.loads(cleaned)
        except Exception:
            return {"pitch_points": [], "raw_output": text}

    def solve(self, sample: Dict[str, Any], sample_idx: int = 0) -> Dict[str, Any]:
        """Run ReAct loop for a single sample."""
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

        story_html = (
            sample.get("story_html")
            or sample.get("story_text")
            or sample.get("story_content")
            or ""
        )
        story_url = sample.get("story_url") or sample.get("url") or ""
        published_date = sample.get("published_date")

        # If story_html is missing but story_url is available, fetch it initially
        if not story_html and story_url:
            story_html = fallback_scrape_url(story_url)

        if not story_html:
            story_html = f"(No initial text provided. Customer: {sample.get('customer_company', 'N/A')}. Use SEARCH_WEB and SCRAPE_RESULTS to locate success story evidence.)"

        system_prompt = REACT_SYSTEM_PROMPT_TEMPLATE.format(
            company_name=company_name,
            product_name=product_name,
            story_html=story_html[:30000],  # Clamp length
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Begin your ReAct analysis for seller '{company_name}' and product '{product_name}'."}
        ]

        agent_trace = []
        last_search_results = []
        urls_scraped = []
        total_searches = 0
        total_scrapes = 0
        final_result = None

        start_time = time.time()

        for step in range(1, self.max_steps + 1):
            response_text = self._call_llm(messages)
            thought, action, action_input = self._parse_action(response_text)

            messages.append({"role": "assistant", "content": response_text})

            step_info = {
                "step": step,
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "observation": "",
            }

            if action == "SEARCH_WEB":
                total_searches += 1
                query = action_input.splitlines()[0].strip() if action_input else f"{company_name} {product_name} success story"
                results = fallback_web_search(query, search_endpoint=self.search_endpoint, end_date=published_date)
                last_search_results = results

                if not results:
                    obs = f"Search for '{query}' returned 0 results. Try a different query."
                else:
                    cards = []
                    for idx, res in enumerate(results[:5], 1):
                        title = res.get("title", "No Title")
                        snippet = res.get("snippet", res.get("body", ""))[:200]
                        url = res.get("url", res.get("href", ""))
                        cards.append(f"[{idx}] {title}\n    URL: {url}\n    Snippet: {snippet}")
                    obs = f"Search results for '{query}':\n" + "\n\n".join(cards) + "\n\nUse SCRAPE_RESULTS with card indices (e.g. 1, 2) to read details."

                step_info["observation"] = obs
                messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})

            elif action == "SCRAPE_RESULTS":
                total_scrapes += 1
                indices = re.findall(r"\d+", action_input)
                selected_indices = [int(i) for i in indices if 1 <= int(i) <= len(last_search_results)]

                if not selected_indices and last_search_results:
                    selected_indices = [1]

                scraped_texts = []
                for idx in selected_indices:
                    res = last_search_results[idx - 1]
                    url = res.get("url", res.get("href", ""))
                    if url:
                        urls_scraped.append(url)
                        text = fallback_scrape_url(url)
                        scraped_texts.append(f"--- Content from [{idx}] {url} ---\n{text[:4000]}")

                if not scraped_texts:
                    obs = "No valid search result card indices selected or results were empty. Perform a SEARCH_WEB action first."
                else:
                    obs = "\n\n".join(scraped_texts)

                step_info["observation"] = obs
                messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})

            elif action == "GENERATE_ANSWER":
                json_payload = self._clean_json_output(action_input or response_text)
                final_result = json_payload
                agent_trace.append(step_info)
                break

            agent_trace.append(step_info)

        elapsed = time.time() - start_time

        if not final_result:
            # Fallback answer generation if max steps reached without GENERATE_ANSWER
            messages.append({
                "role": "user",
                "content": "Max steps reached. Please synthesize all gathered evidence now and output ONLY the final JSON object with key 'pitch_points'."
            })
            fallback_res = self._call_llm(messages)
            final_result = self._clean_json_output(fallback_res)

        return {
            "sample_idx": sample_idx,
            "company_name": company_name,
            "product_name": product_name,
            "customer_company": sample.get("customer_company"),
            "status": "success" if final_result and "pitch_points" in final_result else "error",
            "prediction": final_result,
            "ground_truth_pitch": sample.get("ground_truth_pitch"),
            "stats": {
                "searches": total_searches,
                "scrapes": total_scrapes,
                "urls_scraped": urls_scraped,
                "steps_taken": len(agent_trace),
                "duration_seconds": round(elapsed, 2),
            },
            "agent_trace": agent_trace,
        }


# ==============================================================================
# MAIN BATCH EXECUTION RUNNER
# ==============================================================================

def run_react_baseline(
    data_path: str,
    output_dir: str,
    max_workers: int = 5,
    max_steps: int = 10,
    llm_url: str = "http://localhost:8000/v1",
    search_url: str = "http://localhost:8002/search",
    model_name: str = "Qwen/Qwen3.5-35B-A3B",
    start_idx: int = 0,
    limit: Optional[int] = None,
):
    """Run ReAct baseline over a dataset of samples."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "all_results.json")

    print(f"\n{'='*70}")
    print(f"  ReAct Baseline Execution")
    print(f"  Dataset: {data_path}")
    print(f"  Output: {out_file}")
    print(f"  Workers: {max_workers} | Max Steps: {max_steps}")
    print(f"  LLM Server: {llm_url} | Model: {model_name}")
    print(f"  Search Server: {search_url}")
    print(f"{'='*70}\n")

    # Initialize LLM client
    if HAS_QWEN_MANAGER:
        llm_client = QwenManager(base_urls=[llm_url], default_model=model_name)
    else:
        from openai import OpenAI
        llm_client = OpenAI(base_url=llm_url, api_key="EMPTY")

    # Load dataset
    with open(data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    if limit:
        samples_to_run = samples[start_idx:start_idx + limit]
    else:
        samples_to_run = samples[start_idx:]

    print(f"Loaded {len(samples)} total samples. Running {len(samples_to_run)} (start_idx={start_idx}).")

    agent = ReActAgent(
        llm_client=llm_client,
        search_endpoint=search_url,
        max_steps=max_steps,
        model_name=model_name,
    )

    results = []
    completed = 0
    failed = 0
    total_searches = 0
    total_scrapes = 0
    start_time = time.time()

    def process_one(sample: Dict[str, Any], global_idx: int) -> Tuple[int, Dict[str, Any]]:
        try:
            res = agent.solve(sample, sample_idx=global_idx)
            return global_idx, res
        except Exception as e:
            traceback.print_exc()
            return global_idx, {
                "sample_idx": global_idx,
                "status": "error",
                "error": str(e),
                "prediction": {"pitch_points": []},
                "stats": {"searches": 0, "scrapes": 0, "duration_seconds": 0},
            }

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_one, sample, start_idx + i): start_idx + i
            for i, sample in enumerate(samples_to_run)
        }

        for fut in tqdm(as_completed(futures), total=len(futures), desc="Processing ReAct Baseline"):
            idx, res = fut.result()
            results.append(res)
            stats = res.get("stats", {})
            total_searches += stats.get("searches", 0)
            total_scrapes += stats.get("scrapes", 0)

            if res.get("status") == "success":
                completed += 1
            else:
                failed += 1

            # Save incremental results to prevent data loss
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(sorted(results, key=lambda r: r.get("sample_idx", 0)), f, indent=2)

    total_time = time.time() - start_time
    avg_searches = total_searches / max(1, len(results))
    avg_scrapes = total_scrapes / max(1, len(results))

    print(f"\n{'='*70}")
    print("  REACT BASELINE COMPLETE")
    print(f"{'='*70}")
    print(f"  Total Processed: {len(results)}")
    print(f"  Succeeded: {completed} ({100 * completed / max(1, len(results)):.1f}%)")
    print(f"  Failed: {failed}")
    print(f"  Total Searches: {total_searches} (avg {avg_searches:.1f}/sample)")
    print(f"  Total Scrapes: {total_scrapes} (avg {avg_scrapes:.1f}/sample)")
    print(f"  Total Duration: {total_time:.1f}s (avg {total_time / max(1, len(results)):.1f}s/sample)")
    print(f"  Results saved to: {out_file}\n")


# ==============================================================================
# CLI ENTRY POINT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="ReAct Baseline Agent against AET")
    parser.add_argument("--data", "-d", required=True, help="Path to input JSON dataset file")
    parser.add_argument("--output_dir", "-o", default="outputs/react_baseline", help="Directory to save results")
    parser.add_argument("--max_workers", "-w", type=int, default=5, help="Number of parallel workers (default: 5)")
    parser.add_argument("--max_steps", "-s", type=int, default=10, help="Max ReAct steps per sample (default: 10)")
    parser.add_argument("--llm_url", type=str, default="http://localhost:8000/v1", help="LLM vLLM/OpenAI endpoint")
    parser.add_argument("--search_url", type=str, default="http://localhost:8002/search", help="Search service endpoint")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-35B-A3B", help="LLM model name")
    parser.add_argument("--start_idx", type=int, default=0, help="Start sample index for resumption")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples to process")

    args = parser.parse_args()

    run_react_baseline(
        data_path=args.data,
        output_dir=args.output_dir,
        max_workers=args.max_workers,
        max_steps=args.max_steps,
        llm_url=args.llm_url,
        search_url=args.search_url,
        model_name=args.model,
        start_idx=args.start_idx,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()

