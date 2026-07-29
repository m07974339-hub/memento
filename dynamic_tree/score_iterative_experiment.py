"""
Score iterative decompose experiment results.

Usage:
    python score_iterative_experiment.py \
        --experiment_dir outputs/iterative_decompose_20260407_072757 \
        --output scores.json
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob

from qwen import QwenManager
from evaluate_generated_value_props import (
    format_points,
    extract_json_object,
    validate_evaluations,
    repair_json_output,
    summarize_scores,
)

model = QwenManager(
    base_urls=[
        "http://127.0.0.1:31001/v1",
        "http://127.0.0.1:31002/v1",
        "http://127.0.0.1:31003/v1",
        # "http://127.0.0.1:31004/v1",
    ]
)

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


def list_sample_dirs(experiment_dir, use_result_json=False):
    """List all sample_XXX directories that have both sample_input.json and a ReverseTree subfolder.
    If use_result_json=True, also includes samples that have no RT subfolder but have a
    result.json with a non-empty answer (uses result.json as fallback).
    """
    sample_dirs = []
    for name in sorted(os.listdir(experiment_dir)):
        if not name.startswith("sample_"):
            continue
        sample_dir = os.path.join(experiment_dir, name)
        if not os.path.isdir(sample_dir):
            continue

        sample_input = os.path.join(sample_dir, "sample_input.json")
        if not os.path.exists(sample_input):
            continue

        # Find the ReverseTree subfolder (the one with answers.json + question_tree.json)
        rt_dir = _find_rt_dir(sample_dir)
        if rt_dir is not None:
            sample_dirs.append((name, sample_dir, rt_dir))
        elif use_result_json:
            # Fallback: check result.json for a non-empty answer
            result_path = os.path.join(sample_dir, "result.json")
            if os.path.exists(result_path):
                try:
                    with open(result_path) as f:
                        result = json.load(f)
                    if result.get("answer", "").strip():
                        sample_dirs.append((name, sample_dir, None))  # rt_dir=None signals result.json mode
                except Exception:
                    pass

    return sample_dirs


def _find_rt_dir(sample_dir):
    """Find the ReverseTree output subfolder inside a sample directory."""
    for name in os.listdir(sample_dir):
        subdir = os.path.join(sample_dir, name)
        if not os.path.isdir(subdir):
            continue
        answers_path = os.path.join(subdir, "answers.json")
        tree_path = os.path.join(subdir, "question_tree.json")
        if os.path.exists(answers_path) and os.path.exists(tree_path):
            return subdir
    return None


def load_gt_points(sample_dir):
    """Load ground truth Value_Proposition points from sample_input.json."""
    with open(os.path.join(sample_dir, "sample_input.json"), "r", encoding="utf-8") as f:
        sample = json.load(f)

    gt = sample.get("ground_truth_pitch", {})
    if isinstance(gt, dict):
        points = gt.get("Value_Proposition", [])
    elif isinstance(gt, list):
        points = gt
    else:
        points = []

    points = [str(x).strip() for x in points if str(x).strip()]
    if not points:
        raise ValueError(f"No GT value propositions found in {sample_dir}")

    return points


def get_root_question(question_tree):
    if not isinstance(question_tree, dict) or not question_tree:
        raise ValueError("question_tree.json is empty or invalid")

    parent_questions = set(question_tree.keys())
    child_questions = set()
    for children in question_tree.values():
        if isinstance(children, list):
            child_questions.update(str(x) for x in children)

    root_candidates = [q for q in parent_questions if q not in child_questions]

    if root_candidates:
        return root_candidates[0]
    return next(iter(question_tree.keys()))


def _load_scratchpad(sample_dir):
    """Load scratchpad.txt from the sample directory."""
    path = os.path.join(sample_dir, "scratchpad.txt")
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_root_answer(rt_dir, use_scratchpad=False, sample_dir=None):
    """Load root answer from the ReverseTree output subfolder.

    If use_scratchpad is True and the root answer is missing/empty,
    fall back to scratchpad.txt from the sample directory.
    """
    answers_path = os.path.join(rt_dir, "answers.json")
    tree_path = os.path.join(rt_dir, "question_tree.json")

    with open(answers_path, "r", encoding="utf-8") as f:
        answers = json.load(f)
    with open(tree_path, "r", encoding="utf-8") as f:
        question_tree = json.load(f)

    root_question = get_root_question(question_tree)

    root_payload = answers.get(root_question)
    if root_payload is None:
        stripped_map = {str(k).strip(): v for k, v in answers.items()}
        root_payload = stripped_map.get(root_question.strip())

    root_answer_text = ""
    if isinstance(root_payload, dict):
        root_answer_text = (root_payload.get("answer") or "").strip()

    if not root_answer_text:
        if use_scratchpad:
            root_answer_text = _load_scratchpad(sample_dir or os.path.dirname(rt_dir))
            if not root_answer_text:
                raise ValueError(f"Root answer is empty and scratchpad.txt not found in {sample_dir or os.path.dirname(rt_dir)}")
            print(f"  [scratchpad fallback] {rt_dir}")
        else:
            raise ValueError(f"Root answer is empty in {rt_dir}")

    return root_question, root_answer_text


def evaluate_root_answer(gt_points, root_answer_text):
    user_prompt = ROOT_ANSWER_USER_PROMPT_TEMPLATE.format(
        gt_pitch_points=format_points(gt_points),
        root_answer_text=root_answer_text,
    )

    response = model.call(
        [{"role": "user", "content": user_prompt}],
        system_prompt=ROOT_ANSWER_SYSTEM_PROMPT,
        thinking=True,
    )

    if isinstance(response, str):
        raw_response = response
    else:
        raw_response = response.get("message") or response.get("full_text") or ""

    parsed = extract_json_object(raw_response)

    if not validate_evaluations(parsed):
        parsed = repair_json_output(model, raw_response)

    if not validate_evaluations(parsed):
        raise ValueError("Could not parse evaluator output")

    return {
        "evaluation": parsed,
        "summary": summarize_scores(parsed["evaluations"]),
        "raw_response": raw_response,
    }


def score_single_sample(sample_name, sample_dir, rt_dir, use_scratchpad=False):
    gt_points = load_gt_points(sample_dir)

    if rt_dir is None:
        # Fallback: load answer directly from result.json
        result_path = os.path.join(sample_dir, "result.json")
        with open(result_path) as f:
            res = json.load(f)
        root_question = res.get("question") or sample_name
        root_answer_text = (res.get("answer") or "").strip()
        if not root_answer_text:
            raise ValueError(f"result.json has no answer for {sample_name}")
        print(f"  [result.json fallback] {sample_name}")
    else:
        try:
            root_question, root_answer_text = load_root_answer(rt_dir, use_scratchpad=use_scratchpad, sample_dir=sample_dir)
        except ValueError:
            # RT subfolder exists but root answer is empty — fall back to result.json if available
            result_path = os.path.join(sample_dir, "result.json")
            if os.path.exists(result_path):
                with open(result_path) as f:
                    res = json.load(f)
                root_answer_text = (res.get("answer") or "").strip()
                root_question = res.get("question") or sample_name
                if root_answer_text:
                    print(f"  [result.json fallback for empty RT] {sample_name}")
                else:
                    raise
            else:
                raise

    result = evaluate_root_answer(gt_points, root_answer_text)
    return sample_name, {
        "root_question": root_question,
        "root_answer_chars": len(root_answer_text),
        "ground_truth_points": gt_points,
        **result,
    }


def score_experiment(experiment_dir, max_workers=2000, use_scratchpad=False, use_result_json=True):
    """Score all samples in an iterative decompose experiment output folder.
    use_result_json=True: fall back to result.json answer when RT subfolder is missing.
    """
    sample_entries = list_sample_dirs(experiment_dir, use_result_json=use_result_json)
    if not sample_entries:
        raise ValueError(f"No valid sample folders found in {experiment_dir}")

    print(f"Found {len(sample_entries)} scoreable samples in {experiment_dir}")
    if use_scratchpad:
        print("Scratchpad mode ON: will use combined scratchpad as fallback when root answer is missing")

    scores_by_sample = {}
    worker_count = min(max_workers, len(sample_entries))

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_map = {
            executor.submit(score_single_sample, name, sample_dir, rt_dir, use_scratchpad=use_scratchpad): name
            for name, sample_dir, rt_dir in sample_entries
        }

        for future in as_completed(future_map):
            sample_name = future_map[future]
            try:
                _, result = future.result()
                scores_by_sample[sample_name] = result
                print(sample_name, result["summary"])
            except Exception as exc:
                scores_by_sample[sample_name] = {"error": str(exc)}
                print(sample_name, f"ERROR: {exc}")

    return scores_by_sample


def main():
    parser = argparse.ArgumentParser(description="Score iterative decompose experiment")
    parser.add_argument(
        "--experiment_dir",
        required=True,
        help="Path to experiment output directory (e.g. outputs/iterative_decompose_20260407_072757)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: <experiment_dir>/scores.json)",
    )
    parser.add_argument("--max_workers", type=int, default=2000)
    parser.add_argument(
        "--scratchpad",
        action="store_true",
        default=False,
        help="When a sample has no root answer, use combined scratchpad from answers.json as fallback",
    )
    parser.add_argument(
        "--use_result_json",
        action="store_true",
        default=False,
        help="Fall back to result.json answer when RT subfolder is missing",
    )
    args = parser.parse_args()

    output_path = args.output or os.path.join(args.experiment_dir, "scores.json")

    scores = score_experiment(args.experiment_dir, max_workers=args.max_workers,
                              use_scratchpad=args.scratchpad, use_result_json=args.use_result_json)

    # Compute aggregate stats
    valid_scores = {k: v for k, v in scores.items() if "error" not in v}
    errors = {k: v for k, v in scores.items() if "error" in v}

    if valid_scores:
        all_summaries = [v["summary"] for v in valid_scores.values()]
        avg_score = sum(s["average_score"] for s in all_summaries) / len(all_summaries)
        # Some summary versions emit "normalized_score" instead of "coverage_rate"; treat as same.
        avg_coverage = sum(
            s.get("coverage_rate", s.get("normalized_score", 0)) for s in all_summaries
        ) / len(all_summaries)
    else:
        avg_score = 0
        avg_coverage = 0

    output = {
        "experiment_dir": args.experiment_dir,
        "total_samples": len(scores),
        "scored": len(valid_scores),
        "errors": len(errors),
        "avg_score": round(avg_score, 3),
        "avg_coverage": round(avg_coverage, 3),
        "scores_by_sample": scores,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"  SCORING COMPLETE")
    print(f"  Scored: {len(valid_scores)}/{len(scores)} | Errors: {len(errors)}")
    print(f"  Avg score: {avg_score:.3f} | Avg coverage: {avg_coverage:.3f}")
    print(f"  Saved to: {output_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
