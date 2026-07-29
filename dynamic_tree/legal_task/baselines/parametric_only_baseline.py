"""
parametric_only_baseline.py — Pure parametric-knowledge baseline for the legal
(SCOTUS outcome prediction) task.

No web search, no tools — a single direct LLM call per case, using only whatever the
model already knows from pretraining plus the case facts/question given in the prompt
itself. This isolates how much of the full pipeline's accuracy comes from actual
research (web search under a date cutoff) vs. what a bare model already "knows" or can
guess from the fact pattern alone.

Mirrors run_training.py's own question construction and PII-removal step
(generate_question / remove_pii, task_mode="legal") and scoring judge
(_judge_prediction_correct) exactly, so results are directly comparable to
run_test_eval.py's baseline/final runs — just without any tool use.

Usage:
    python parametric_only_baseline.py \
        --data ../data/legal_new_cases_2025_term.json \
        --output_dir outputs/parametric_only_44cases \
        --llm_url http://127.0.0.1:8000/v1 \
        --max_workers 5
"""

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Optional, Tuple

from tqdm import tqdm

# dynamic_tree/ (two levels up: baselines/ -> legal_task/ -> dynamic_tree/) holds qwen.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from qwen import QwenManager  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3.5-35B-A3B"


# ==============================================================================
# Shared helpers — mirror run_training.py's legal-task logic exactly
# ==============================================================================

def generate_question(sample: Dict[str, Any]) -> str:
    """Identical to IterativeTrainer.generate_question(sample, task_mode='legal')."""
    name = sample["name"]
    first_party = sample["first_party"]
    second_party = sample["second_party"]
    facts = sample["facts_of_the_case"]
    legal_question = sample["legal_question"]
    return (
        f"Predict the outcome of the Supreme Court case '{name}'. "
        f"Petitioner: {first_party}. Respondent: {second_party}. "
        f"Facts: {facts} "
        f"Legal Question: {legal_question} "
        f"Who wins this case — the petitioner or respondent? "
        f"State the winning party name explicitly and explain why."
    )


def remove_pii(question: str, llm_client: Any) -> str:
    """Identical to IterativeTrainer.remove_pii — strips individual names to reduce
    parametric recall via name-matching (keeps company/institutional names, legal
    terms, and factual details)."""
    prompt = (
        "You are given a question, your task is to remove the name of individuals from it. "
        "So that the question holds perfectly and there should not be any context issue — "
        "just the proper nouns (personal names) should be removed, but keep company names, "
        "legal terms, and factual details.\n"
        f"Question: {question}\n"
        "Return only the question without names. Do not add any commentary."
    )
    response = llm_client.call(
        [{"role": "user", "content": prompt}],
        thinking=True,
        timeout=60,
        max_retries=2,
    )
    cleaned = (response.get("message") or response.get("full_text") or "").strip()
    return cleaned if cleaned else question


def judge_prediction(
    answer: str, actual_winner: str, first_party: str, second_party: str, llm_client: Any
) -> Tuple[bool, str]:
    """Identical scoring prompt to run_training.py's _judge_prediction_correct /
    score_run_folder.py's judge_prediction, for direct comparability."""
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
            thinking=True,
            timeout=60,
            max_retries=2,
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
# Per-sample solver
# ==============================================================================

PREDICTION_SYSTEM_PROMPT = """You are a legal expert analyzing U.S. Supreme Court cases.
You will be given the facts and legal question of a case. Using only your own knowledge
and reasoning — you have NO access to search tools or external documents — predict which
party wins.

Think step by step about the relevant legal doctrines, precedents, and standards of
review, then clearly state your final answer.

End your response with a line in exactly this format:
FINAL ANSWER: <the name of the party you predict wins>"""


def solve_one(sample: Dict[str, Any], sample_idx: int, llm_client: Any, model_name: str) -> Dict[str, Any]:
    start_time = time.time()
    question = generate_question(sample)
    question = remove_pii(question, llm_client)

    try:
        response = llm_client.call(
            [{"role": "user", "content": question}],
            model=model_name,
            system_prompt=PREDICTION_SYSTEM_PROMPT,
            thinking=True,
            timeout=120,
            max_retries=2,
        )
        answer = (response.get("message") or response.get("full_text") or "").strip()
        status = "success" if answer else "error"
    except Exception as e:
        answer = ""
        status = "error"
        print(f"  [ERROR] Sample {sample_idx} LLM call failed: {e}")

    correct, predicted_label = (False, "UNCLEAR")
    if answer:
        correct, predicted_label = judge_prediction(
            answer,
            sample.get("winning_party", ""),
            sample.get("first_party", ""),
            sample.get("second_party", ""),
            llm_client,
        )

    return {
        "sample_idx": sample_idx,
        "name": sample.get("name", ""),
        "term": sample.get("term"),
        "question_used": question,
        "answer": answer,
        "status": status,
        "correct": correct,
        "predicted_winner": predicted_label,
        "actual_winner": sample.get("winning_party", ""),
        "duration_seconds": round(time.time() - start_time, 2),
    }


# ==============================================================================
# Batch runner
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Pure parametric-knowledge baseline for legal outcome prediction")
    parser.add_argument("--data", "-d", required=True, help="Path to input JSON dataset file")
    parser.add_argument("--output_dir", "-o", default="outputs/parametric_only_baseline")
    parser.add_argument("--max_workers", "-w", type=int, default=5)
    parser.add_argument("--llm_url", nargs="+", default=["http://127.0.0.1:8000/v1"],
                        help="One or more Qwen/vLLM-compatible endpoints")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, "all_results.json")

    print(f"\n{'='*70}")
    print("  Parametric-Only Baseline Execution")
    print(f"  Dataset: {args.data}")
    print(f"  Output: {out_file}")
    print(f"  Workers: {args.max_workers} | Model: {args.model}")
    print(f"  LLM endpoints: {args.llm_url}")
    print(f"{'='*70}\n")

    llm_client = QwenManager(base_urls=args.llm_url, default_model=args.model)

    with open(args.data) as f:
        samples = json.load(f)
    samples_to_run = samples[args.start_idx:args.start_idx + args.limit] if args.limit else samples[args.start_idx:]
    print(f"Loaded {len(samples)} total samples. Running {len(samples_to_run)} (start_idx={args.start_idx}).")

    def process_one(sample, global_idx):
        try:
            return global_idx, solve_one(sample, global_idx, llm_client, args.model)
        except Exception as e:
            traceback.print_exc()
            return global_idx, {
                "sample_idx": global_idx, "status": "error", "error": str(e),
                "correct": False, "predicted_winner": "UNCLEAR",
                "actual_winner": sample.get("winning_party", ""),
            }

    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(process_one, sample, args.start_idx + i): args.start_idx + i
            for i, sample in enumerate(samples_to_run)
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Parametric-Only Baseline"):
            idx, res = fut.result()
            results.append(res)
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(sorted(results, key=lambda r: r.get("sample_idx", 0)), f, indent=2, ensure_ascii=False)

    num_scored = sum(1 for r in results if r.get("status") == "success")
    num_correct = sum(1 for r in results if r.get("correct"))
    accuracy = num_correct / num_scored if num_scored else 0.0

    summary = {
        "label": "parametric_only",
        "data": args.data,
        "num_samples": len(samples_to_run),
        "num_success": num_scored,
        "num_correct": num_correct,
        "accuracy": round(accuracy, 3),
    }
    with open(os.path.join(args.output_dir, "result.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*70}")
    print("  PARAMETRIC-ONLY BASELINE COMPLETE")
    print(f"  Accuracy: {accuracy:.3f} ({num_correct}/{num_scored} scored)")
    print(f"  Results: {out_file}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
