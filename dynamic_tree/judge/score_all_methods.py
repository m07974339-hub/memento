#!/usr/bin/env python3
"""
Unified scoring script for all methods and all LLM judges.

Methods:  memento, react, react_qr
Judges:   qwen (local), gpt5mini (Azure), gpt4omini (Azure)

Usage:
    # Score a single combination
    python score_all_methods.py --method memento --judge qwen

    # Score all 9 combinations
    python score_all_methods.py --run_all

    # Dry run on first 3 samples
    python score_all_methods.py --method react --judge gpt5mini --max_samples 3

    # Skip already-scored combinations
    python score_all_methods.py --run_all --skip_existing
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from statistics import mean

# ---------------------------------------------------------------------------
# Paths & sys.path setup
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from evaluate_generated_value_props import (
    format_points,
    extract_json_object,
    validate_evaluations,
    repair_json_output,
    summarize_scores,
)

MEMENTO_DIR = os.path.join(PROJECT_DIR, "outputs", "sales_task_119_test_cases_memento")
REACT_RESULTS = os.path.join(
    PROJECT_DIR, "baselines", "outputs",
    "react_only_baseline_sales_task_119_samples", "all_results.json",
)
REACT_QR_RESULTS = os.path.join(
    PROJECT_DIR, "baselines", "outputs",
    "react_qr_baseline_sales_task_119_samples", "all_results.json",
)
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "eval_results")

METHODS = ["memento", "react", "react_qr"]
JUDGES = ["qwen", "gpt5mini", "gpt4omini"]

# ---------------------------------------------------------------------------
# Evaluation prompt (same as score_iterative_experiment.py for consistency)
# ---------------------------------------------------------------------------
ROOT_ANSWER_SYSTEM_PROMPT = """Role: You are a Senior Sales Enablement Evaluator.
Your goal is to determine whether an AI agent's final root-node answer contains the "Winning Pitch Points" from a customer success story.

INPUT DATA:
1. GROUND TRUTH (GT) WINNING POINTS:
(These are the proven, specific facts that won the deal)

2. CANDIDATE ROOT ANSWER:
(This is the AI agent's final synthesized answer for the root node.
Give credit if the answer clearly contains the GT idea, mechanism, evidence, or outcome.)

TASK:
For EACH Ground Truth Point, determine how well the root answer covers it.
You are grading on Sales Effectiveness and Factual Precision.

SCORING RUBRIC (0-5 Scale):
- 0 (Miss / Irrelevant): The answer completely misses this concept.
- 1 (Marketing Fluff): Vaguely mentions the topic but lacks specific substance.
- 2 (Topic Match): Identifies the correct product or pain point, but misses the specific solution or outcome.
- 3 (Implied / Soft Match): Captures the core value proposition correctly, but misses hero evidence.
- 4 (Strong Sales Argument): Captures the core value and the key mechanism/outcome.
- 5 (Strategic Bullseye): Captures the product + pain + value + specific metric/evidence essentially perfectly.

OUTPUT FORMAT (JSON Only):
{
  "evaluations": [
    {
      "gt_point_id": <int>,
      "gt_summary": "<short_summary_of_gt_point>",
      "best_match_candidate_text": "<short_quote_or_excerpt_from_root_answer_or_null>",
      "score": <0-5>,
      "reasoning": "<concise_sales_analysis>"
    }
  ]
}

Return ONLY valid JSON."""

ROOT_ANSWER_USER_PROMPT_TEMPLATE = """GROUND TRUTH (GT) WINNING POINTS:
{gt_pitch_points}

CANDIDATE ROOT ANSWER:
<<<root_answer>>>
{root_answer_text}
<<<end_root_answer>>>
"""


# ===================================================================
# DATA LOADING
# ===================================================================

def load_memento_samples(max_samples=None):
    """Load Memento samples from per-sample directories."""
    samples = []
    sample_dirs = sorted(
        [d for d in os.listdir(MEMENTO_DIR) if d.startswith("sample_")]
    )
    if max_samples:
        sample_dirs = sample_dirs[:max_samples]

    for dirname in sample_dirs:
        sample_dir = os.path.join(MEMENTO_DIR, dirname)
        si_path = os.path.join(sample_dir, "sample_input.json")
        res_path = os.path.join(sample_dir, "result.json")

        if not os.path.exists(si_path) or not os.path.exists(res_path):
            continue

        with open(si_path, encoding="utf-8") as f:
            sample_input = json.load(f)
        with open(res_path, encoding="utf-8") as f:
            result = json.load(f)

        gt = sample_input.get("ground_truth_pitch", {})
        gt_points = gt.get("Value_Proposition", []) if isinstance(gt, dict) else []
        gt_points = [str(p).strip() for p in gt_points if str(p).strip()]

        answer = result.get("answer", "")

        # Memento answer may be a JSON-serialised list of pitch point strings
        if isinstance(answer, str) and answer.strip().startswith("["):
            try:
                parts = json.loads(answer)
                if isinstance(parts, list):
                    answer = "\n\n".join(str(p) for p in parts)
            except json.JSONDecodeError:
                pass
        elif isinstance(answer, list):
            answer = "\n\n".join(str(p) for p in answer)

        idx = int(dirname.replace("sample_", ""))
        samples.append({
            "sample_idx": idx,
            "sample_name": dirname,
            "gt_points": gt_points,
            "candidate_text": str(answer).strip(),
            "company_name": (
                sample_input.get("seller_company", "")
                or result.get("seller", "")
            ),
            "customer_company": (
                sample_input.get("customer_company", "")
                or result.get("customer", "")
            ),
            "empty_prediction": not str(answer).strip(),
        })

    return samples


def _format_pitch_points_as_text(pitch_points):
    """Convert a list of {summary, evidence} dicts into readable text."""
    if not pitch_points:
        return ""
    parts = []
    for i, pp in enumerate(pitch_points, 1):
        summary = pp.get("summary", "")
        evidence = pp.get("evidence", [])
        parts.append(f"{i}. {summary}")
        if evidence:
            for e in evidence:
                parts.append(f"   - {e}")
        parts.append("")
    return "\n".join(parts).strip()


def load_baseline_samples(results_path, max_samples=None):
    """Load baseline samples from all_results.json."""
    with open(results_path, encoding="utf-8") as f:
        all_results = json.load(f)

    if max_samples:
        all_results = all_results[:max_samples]

    samples = []
    for item in all_results:
        gt = item.get("ground_truth_pitch", {})
        gt_points = gt.get("Value_Proposition", []) if isinstance(gt, dict) else []
        gt_points = [str(p).strip() for p in gt_points if str(p).strip()]

        pitch_points = item.get("prediction", {}).get("pitch_points", [])
        candidate_text = _format_pitch_points_as_text(pitch_points)

        samples.append({
            "sample_idx": item.get("sample_idx", 0),
            "sample_name": f"sample_{item.get('sample_idx', 0):03d}",
            "gt_points": gt_points,
            "candidate_text": candidate_text,
            "company_name": item.get("company_name", ""),
            "customer_company": item.get("customer_company", ""),
            "empty_prediction": len(pitch_points) == 0,
        })

    return samples


def load_samples(method, max_samples=None):
    """Load samples for the given method."""
    if method == "memento":
        return load_memento_samples(max_samples)
    elif method == "react":
        return load_baseline_samples(REACT_RESULTS, max_samples)
    elif method == "react_qr":
        return load_baseline_samples(REACT_QR_RESULTS, max_samples)
    else:
        raise ValueError(f"Unknown method: {method}")


# ===================================================================
# JUDGE CREATION
# ===================================================================

def create_judge(judge_name):
    """Create the appropriate LLM judge model object."""
    if judge_name == "qwen":
        from qwen import QwenManager
        return QwenManager(base_urls=["http://localhost:8000/v1"])
    elif judge_name == "gpt5mini":
        from gpt_manager import GPTManager
        return GPTManager()
    elif judge_name == "gpt4omini":
        from gpt_4o_mini_manager import GPT4oMiniManager
        return GPT4oMiniManager()
    else:
        raise ValueError(f"Unknown judge: {judge_name}")


# ===================================================================
# SCORING
# ===================================================================

def evaluate_single_sample(judge, sample):
    """Score a single sample. Returns the sample dict enriched with scores."""
    gt_points = sample["gt_points"]
    candidate_text = sample["candidate_text"]

    if not gt_points:
        return {
            **sample,
            "error": "No ground-truth points found",
        }

    # Empty prediction → automatic score 0 (no LLM call needed)
    if not candidate_text.strip():
        evaluations = [
            {
                "gt_point_id": i + 1,
                "gt_summary": p[:100],
                "best_match_candidate_text": None,
                "score": 0,
                "reasoning": "Empty prediction — no candidate text provided.",
            }
            for i, p in enumerate(gt_points)
        ]
        parsed = {"evaluations": evaluations}
        return {
            **sample,
            "evaluation": parsed,
            "summary": summarize_scores(evaluations),
            "raw_response": "[auto-scored: empty prediction]",
            "error": None,
        }

    # Build prompt
    user_prompt = ROOT_ANSWER_USER_PROMPT_TEMPLATE.format(
        gt_pitch_points=format_points(gt_points),
        root_answer_text=candidate_text,
    )

    response = judge.call(
        [{"role": "user", "content": user_prompt}],
        system_prompt=ROOT_ANSWER_SYSTEM_PROMPT,
        thinking=True,
    )

    if isinstance(response, str):
        raw_response = response
    else:
        raw_response = (
            response.get("message") or response.get("full_text") or ""
        )

    parsed = extract_json_object(raw_response)
    if not validate_evaluations(parsed):
        parsed = repair_json_output(judge, raw_response)
    if not validate_evaluations(parsed):
        raise ValueError("Could not parse evaluator output after repair attempt")

    return {
        **sample,
        "evaluation": parsed,
        "summary": summarize_scores(parsed["evaluations"]),
        "raw_response": raw_response,
        "error": None,
    }


def score_method_with_judge(method, judge_name, output_dir, max_samples=None, max_workers=30):
    """Score all samples for one (method, judge) combination."""
    output_path = os.path.join(output_dir, f"{method}_{judge_name}_scores.json")

    print(f"\n{'='*70}")
    print(f"  SCORING: method={method}  judge={judge_name}")
    print(f"{'='*70}")

    # Load data
    samples = load_samples(method, max_samples)
    print(f"Loaded {len(samples)} samples for {method}")

    empty_count = sum(1 for s in samples if s.get("empty_prediction", False))
    if empty_count:
        print(f"  ({empty_count} samples have empty predictions → auto-scored as 0)")

    # Create judge
    judge = create_judge(judge_name)

    # Score in parallel
    results = []
    worker_count = min(max_workers, len(samples))
    scored = 0
    errors = 0

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_map = {
            executor.submit(evaluate_single_sample, judge, sample): sample
            for sample in samples
        }

        for future in as_completed(future_map):
            sample = future_map[future]
            try:
                result = future.result()
                results.append(result)
                if result.get("error"):
                    errors += 1
                    print(f"  {result['sample_name']}: ERROR — {result['error']}")
                else:
                    scored += 1
                    avg = result["summary"]["average_score"]
                    print(f"  {result['sample_name']}: avg_score={avg:.2f}")
            except Exception as exc:
                errors += 1
                results.append({
                    **sample,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                })
                print(f"  {sample['sample_name']}: EXCEPTION — {exc}")

    # Sort by sample_idx
    results.sort(key=lambda x: x["sample_idx"])

    # Compute aggregates
    valid = [r for r in results if r.get("error") is None]
    if valid:
        avg_score = mean(r["summary"]["average_score"] for r in valid)
        avg_coverage = mean(
            r["summary"].get("coverage_rate", r["summary"].get("normalized_score", 0))
            for r in valid
        )
    else:
        avg_score = 0.0
        avg_coverage = 0.0

    output = {
        "metadata": {
            "method": method,
            "judge": judge_name,
            "timestamp": datetime.now().isoformat(),
            "total_samples": len(results),
            "scored_samples": scored,
            "error_count": errors,
            "empty_prediction_count": empty_count,
        },
        "aggregate": {
            "avg_score": round(avg_score, 4),
            "avg_coverage": round(avg_coverage, 4),
        },
        "samples": results,
    }

    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print(f"  DONE: {method} × {judge_name}")
    print(f"  Scored: {scored}/{len(results)} | Errors: {errors} | Empty: {empty_count}")
    print(f"  Avg score: {avg_score:.4f} | Avg coverage: {avg_coverage:.4f}")
    print(f"  Saved to: {output_path}")
    print(f"{'='*70}\n")

    return output


# ===================================================================
# CLI
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Score methods with LLM judges",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python score_all_methods.py --method memento --judge qwen
  python score_all_methods.py --run_all --skip_existing
  python score_all_methods.py --method react --judge gpt5mini --max_samples 5
""",
    )
    parser.add_argument("--method", choices=METHODS, help="Method to score")
    parser.add_argument("--judge", choices=JUDGES, help="Judge to use")
    parser.add_argument("--run_all", action="store_true", help="Run all 9 combinations")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit samples (for testing)")
    parser.add_argument("--max_workers", type=int, default=30, help="Max parallel workers")
    parser.add_argument(
        "--skip_existing", action="store_true",
        help="Skip combinations that already have output files",
    )
    args = parser.parse_args()

    if args.run_all:
        combos = [(m, j) for m in METHODS for j in JUDGES]
    elif args.judge and not args.method:
        combos = [(m, args.judge) for m in METHODS]
    elif args.method and not args.judge:
        combos = [(args.method, j) for j in JUDGES]
    elif args.method and args.judge:
        combos = [(args.method, args.judge)]
    else:
        parser.error("Provide --method and --judge, or --run_all, or just --method/--judge")
        return

    for method, judge in combos:
        output_path = os.path.join(args.output_dir, f"{method}_{judge}_scores.json")
        if args.skip_existing and os.path.exists(output_path):
            print(f"[SKIP] {method} × {judge} — output already exists at {output_path}")
            continue

        score_method_with_judge(
            method=method,
            judge_name=judge,
            output_dir=args.output_dir,
            max_samples=args.max_samples,
            max_workers=args.max_workers,
        )


if __name__ == "__main__":
    main()
