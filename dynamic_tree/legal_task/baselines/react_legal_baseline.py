"""
react_legal_baseline.py — ReAct agent baseline for the legal (SCOTUS outcome
prediction) task, mirroring dynamic_tree/baselines/react_baseline.py's structure for
the sales task.

Instead of the full wave-based/reflection decomposition pipeline (run_test_eval.py),
this agent solves each case directly with a single autonomous ReAct loop using the
same 3 actions:

1. SEARCH_WEB      - Search the web for legal background/precedent, capped by an
                      anti-leakage date cutoff (decided_date minus --cutoff_months).
2. SCRAPE_RESULTS  - Scrape top search result URLs for full text.
3. GENERATE_ANSWER - State the final predicted winning party + reasoning.

Question construction and PII removal exactly mirror run_training.py's
generate_question / remove_pii (task_mode="legal"), and scoring uses the same LLM-judge
prompt as run_test_eval.py's _judge_prediction_correct, so results are directly
comparable to the full pipeline's baseline/final runs and to parametric_only_baseline.py.

Usage:
    python react_legal_baseline.py \
        --data ../data/legal_new_cases_2025_term.json \
        --output_dir outputs/react_legal_baseline_44cases \
        --llm_url http://127.0.0.1:8000/v1 \
        --search_url http://localhost:8002/search \
        --cutoff_months 60 \
        --max_workers 5 --max_steps 15
"""

import argparse
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from dateutil.relativedelta import relativedelta
from tqdm import tqdm

try:
    import requests
    from bs4 import BeautifulSoup
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

# dynamic_tree/ (two levels up: baselines/ -> legal_task/ -> dynamic_tree/) holds
# qwen.py and utils.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from qwen import QwenManager  # noqa: E402

try:
    from utils import get_results_from_web_timed, scrape_webpage
    HAS_UTILS = True
except ImportError:
    HAS_UTILS = False

DEFAULT_MODEL = "Qwen/Qwen3.5-35B-A3B"


# ==============================================================================
# Shared helpers — mirror run_training.py's legal-task logic exactly
# ==============================================================================

def generate_question(sample: Dict[str, Any]) -> str:
    """Identical to IterativeTrainer.generate_question(sample, task_mode='legal')."""
    return (
        f"Predict the outcome of the Supreme Court case '{sample['name']}'. "
        f"Petitioner: {sample['first_party']}. Respondent: {sample['second_party']}. "
        f"Facts: {sample['facts_of_the_case']} "
        f"Legal Question: {sample['legal_question']} "
        f"Who wins this case — the petitioner or respondent? "
        f"State the winning party name explicitly and explain why."
    )


def remove_pii(question: str, llm_client: Any) -> str:
    """Identical to IterativeTrainer.remove_pii."""
    prompt = (
        "You are given a question, your task is to remove the name of individuals from it. "
        "So that the question holds perfectly and there should not be any context issue — "
        "just the proper nouns (personal names) should be removed, but keep company names, "
        "legal terms, and factual details.\n"
        f"Question: {question}\n"
        "Return only the question without names. Do not add any commentary."
    )
    response = llm_client.call([{"role": "user", "content": prompt}], thinking=True, timeout=60, max_retries=2)
    cleaned = (response.get("message") or response.get("full_text") or "").strip()
    return cleaned if cleaned else question


def compute_search_cutoff(decided_date_str: str, months_back: int) -> Optional[str]:
    """Identical to IterativeTrainer.compute_search_cutoff — anti-leakage date cap."""
    if not decided_date_str:
        return None
    try:
        dt = datetime.strptime(decided_date_str, "%Y-%m-%d")
        return (dt - relativedelta(months=months_back)).strftime("%Y-%m-%d")
    except ValueError:
        return None


def judge_prediction(
    answer: str, actual_winner: str, first_party: str, second_party: str, llm_client: Any
) -> Tuple[bool, str]:
    """Identical scoring prompt to run_training.py's _judge_prediction_correct."""
    prompt = (
        f"You are scoring a legal case prediction.\n\n"
        f"The two parties are:\n"
        f"- Petitioner: {first_party}\n"
        f"- Respondent: {second_party}\n\n"
        f"The actual winning party was: {actual_winner}\n\n"
        f"Prediction answer to score:\n{answer}\n\n"
        f'Does this prediction correctly identify "{actual_winner}" as the winner?\n\n'
        f"Reply with exactly two lines in this format:\n"
        f"CORRECT: <yes or no>\n"
        f"PREDICTED: <the party name this answer predicts will win, or UNCLEAR if no clear prediction>"
    )
    try:
        response = llm_client.call(
            [{"role": "user", "content": prompt}],
            system_prompt="You are a legal prediction scorer. Follow the exact output format.",
            thinking=True, timeout=60, max_retries=2,
        )
        raw = (response.get("message") or response.get("full_text") or "").strip()
        correct = False
        predicted_label = "UNCLEAR"
        for line in raw.splitlines():
            line = line.strip()
            if line.upper().startswith("CORRECT:"):
                correct = "yes" in line.lower()
            elif line.upper().startswith("PREDICTED:"):
                predicted_label = line.split(":", 1)[1].strip()
        return correct, predicted_label
    except Exception as e:
        print(f"    [WARN] Judge failed: {e}")
        return False, "UNCLEAR"


# ==============================================================================
# Web search & scrape (same pattern as dynamic_tree/baselines/react_baseline.py)
# ==============================================================================

def fallback_web_search(query: str, search_endpoint: str, end_date: Optional[str], max_results: int = 5) -> List[Dict[str, Any]]:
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
        print(f"[!] Web search endpoint call failed for '{query}': {exc}")
    return []


def fallback_scrape_url(url: str, max_chars: int = 25000) -> str:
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
# ReAct agent
# ==============================================================================

REACT_SYSTEM_PROMPT_TEMPLATE = """You are a legal analyst predicting the outcome of a U.S. Supreme Court case.

{question}

You have access to 3 actions to research relevant legal doctrine and precedent before
answering. All web search results are automatically restricted to sources published
before {cutoff_date} — you cannot see anything about how this case was actually decided.

Action 1: SEARCH_WEB
ACTION: SEARCH_WEB
ACTION_INPUT: <search query>
Use this to research the relevant legal doctrine, standard of review, and precedent.
Do NOT search for the case name itself or its outcome — focus on the legal principles
and precedents that govern the question.

Action 2: SCRAPE_RESULTS
ACTION: SCRAPE_RESULTS
ACTION_INPUT: <comma-separated indices of search result cards, e.g. 1, 2>
Use this to read the full text of candidate URLs returned by SEARCH_WEB.

Action 3: GENERATE_ANSWER
ACTION: GENERATE_ANSWER
ACTION_INPUT: <your final reasoned answer, ending with a line "FINAL ANSWER: <party name>">
Use this once you have enough information to state which party wins and why.

FORMAT YOUR RESPONSE EXACTLY AS FOLLOWS IN EACH STEP:
THOUGHT: <your reasoning step>
ACTION: <SEARCH_WEB | SCRAPE_RESULTS | GENERATE_ANSWER>
ACTION_INPUT: <input string>
"""


class ReActLegalAgent:
    def __init__(self, llm_client: Any, search_endpoint: str, max_steps: int, model_name: str, cutoff_months: int):
        self.llm_client = llm_client
        self.search_endpoint = search_endpoint
        self.max_steps = max_steps
        self.model_name = model_name
        self.cutoff_months = cutoff_months

    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        res = self.llm_client.call(messages=messages, model=self.model_name, thinking=False, system_prompt="")
        if isinstance(res, dict):
            return res.get("message") or res.get("full_text") or ""
        return res or ""

    def _parse_action(self, response_text: str) -> Tuple[str, str, str]:
        thought = ""
        action = "GENERATE_ANSWER"
        action_input = ""
        m = re.search(r"THOUGHT:\s*(.*?)(?=ACTION:|$)", response_text, re.DOTALL | re.IGNORECASE)
        if m:
            thought = m.group(1).strip()
        m = re.search(r"ACTION:\s*(SEARCH_WEB|SCRAPE_RESULTS|GENERATE_ANSWER)", response_text, re.IGNORECASE)
        if m:
            action = m.group(1).upper()
        m = re.search(r"ACTION_INPUT:\s*(.*)", response_text, re.DOTALL | re.IGNORECASE)
        if m:
            action_input = m.group(1).strip()
        return thought, action, action_input

    def solve(self, sample: Dict[str, Any], sample_idx: int = 0) -> Dict[str, Any]:
        question = generate_question(sample)
        question = remove_pii(question, self.llm_client)
        end_date = compute_search_cutoff(sample.get("decided_date"), self.cutoff_months)

        system_prompt = REACT_SYSTEM_PROMPT_TEMPLATE.format(question=question, cutoff_date=end_date or "unknown")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Begin your analysis."},
        ]

        agent_trace = []
        last_search_results: List[Dict[str, Any]] = []
        total_searches = 0
        total_scrapes = 0
        final_answer = None
        start_time = time.time()

        for step in range(1, self.max_steps + 1):
            response_text = self._call_llm(messages)
            thought, action, action_input = self._parse_action(response_text)
            messages.append({"role": "assistant", "content": response_text})

            step_info = {"step": step, "thought": thought, "action": action, "action_input": action_input, "observation": ""}

            if action == "SEARCH_WEB":
                total_searches += 1
                query = action_input.splitlines()[0].strip() if action_input else sample.get("name", "")
                results = fallback_web_search(query, self.search_endpoint, end_date=end_date)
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
                    obs = f"Search results for '{query}':\n" + "\n\n".join(cards) + "\n\nUse SCRAPE_RESULTS with card indices."
                step_info["observation"] = obs
                messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})

            elif action == "SCRAPE_RESULTS":
                total_scrapes += 1
                indices = re.findall(r"\d+", action_input)
                selected = [int(i) for i in indices if 1 <= int(i) <= len(last_search_results)]
                if not selected and last_search_results:
                    selected = [1]
                scraped_texts = []
                for idx in selected[:3]:
                    res = last_search_results[idx - 1]
                    url = res.get("url", res.get("href", ""))
                    if url:
                        text = fallback_scrape_url(url)
                        scraped_texts.append(f"--- Content from [{idx}] {url} ---\n{text[:4000]}")
                obs = "\n\n".join(scraped_texts) if scraped_texts else "No valid indices selected. Run SEARCH_WEB first."
                step_info["observation"] = obs
                messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})

            elif action == "GENERATE_ANSWER":
                final_answer = action_input or response_text
                agent_trace.append(step_info)
                break

            agent_trace.append(step_info)

        elapsed = time.time() - start_time

        if not final_answer:
            messages.append({"role": "user", "content": "Max steps reached. State your final prediction now, ending with 'FINAL ANSWER: <party name>'."})
            final_answer = self._call_llm(messages)

        return {
            "sample_idx": sample_idx,
            "name": sample.get("name", ""),
            "term": sample.get("term"),
            "search_cutoff": end_date,
            "answer": final_answer,
            "status": "success" if final_answer else "error",
            "stats": {
                "searches": total_searches,
                "scrapes": total_scrapes,
                "steps_taken": len(agent_trace),
                "duration_seconds": round(elapsed, 2),
            },
            "agent_trace": agent_trace,
        }


# ==============================================================================
# Batch runner
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="ReAct baseline for legal outcome prediction")
    parser.add_argument("--data", "-d", required=True)
    parser.add_argument("--output_dir", "-o", default="outputs/react_legal_baseline")
    parser.add_argument("--max_workers", "-w", type=int, default=5)
    parser.add_argument("--max_steps", "-s", type=int, default=15)
    parser.add_argument("--cutoff_months", type=int, default=60,
                        help="Months before decided_date to cap web search (anti-leakage), default 60 (5 years)")
    parser.add_argument("--llm_url", nargs="+", default=["http://127.0.0.1:8000/v1"])
    parser.add_argument("--search_url", default="http://localhost:8002/search")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, "all_results.json")

    print(f"\n{'='*70}")
    print("  ReAct Legal Baseline Execution")
    print(f"  Dataset: {args.data}")
    print(f"  Output: {out_file}")
    print(f"  Workers: {args.max_workers} | Max Steps: {args.max_steps} | Cutoff: {args.cutoff_months}mo")
    print(f"  LLM endpoints: {args.llm_url} | Model: {args.model}")
    print(f"  Search: {args.search_url}")
    print(f"{'='*70}\n")

    llm_client = QwenManager(base_urls=args.llm_url, default_model=args.model)
    agent = ReActLegalAgent(llm_client, args.search_url, args.max_steps, args.model, args.cutoff_months)

    with open(args.data) as f:
        samples = json.load(f)
    samples_to_run = samples[args.start_idx:args.start_idx + args.limit] if args.limit else samples[args.start_idx:]
    print(f"Loaded {len(samples)} total samples. Running {len(samples_to_run)} (start_idx={args.start_idx}).")

    def process_one(sample, global_idx):
        try:
            res = agent.solve(sample, sample_idx=global_idx)
        except Exception as e:
            traceback.print_exc()
            res = {"sample_idx": global_idx, "status": "error", "error": str(e), "answer": ""}

        answer = res.get("answer") or ""
        correct, predicted_label = (False, "UNCLEAR")
        if answer:
            correct, predicted_label = judge_prediction(
                answer, sample.get("winning_party", ""), sample.get("first_party", ""),
                sample.get("second_party", ""), llm_client,
            )
        res["correct"] = correct
        res["predicted_winner"] = predicted_label
        res["actual_winner"] = sample.get("winning_party", "")
        return global_idx, res

    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(process_one, sample, args.start_idx + i): args.start_idx + i
            for i, sample in enumerate(samples_to_run)
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="ReAct Legal Baseline"):
            idx, res = fut.result()
            results.append(res)
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(sorted(results, key=lambda r: r.get("sample_idx", 0)), f, indent=2, ensure_ascii=False)

    num_scored = sum(1 for r in results if r.get("status") == "success")
    num_correct = sum(1 for r in results if r.get("correct"))
    accuracy = num_correct / num_scored if num_scored else 0.0

    summary = {
        "label": "react_legal_baseline",
        "data": args.data,
        "cutoff_months": args.cutoff_months,
        "num_samples": len(samples_to_run),
        "num_success": num_scored,
        "num_correct": num_correct,
        "accuracy": round(accuracy, 3),
    }
    with open(os.path.join(args.output_dir, "result.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*70}")
    print("  REACT LEGAL BASELINE COMPLETE")
    print(f"  Accuracy: {accuracy:.3f} ({num_correct}/{num_scored} scored)")
    print(f"  Results: {out_file}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
