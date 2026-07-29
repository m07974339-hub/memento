#!/usr/bin/env python3
"""
score_rerank_baseline.py — Score the extra ReAct baselines (ReAct+Reranking and
ReAct+QueryRewriting+Reranking) with the same LLM judges used for memento / react /
react_qr, producing eval_results/<method>_<judge>_scores.json.

Handled methods (registry below):
  * react_rerank      -> baselines/outputs/react_rerank_baseline_sales_task_119_samples
  * react_qr_rerank   -> baselines/outputs/react_qr_rerank_baseline_sales_task_119_samples

This is a thin, NON-DESTRUCTIVE add-on to score_all_methods.py:
  * It imports and reuses score_all_methods.py's scoring loop, judge creation, baseline
    loader, and output format verbatim (via a runtime shim on `load_samples`), so the new
    <method>_<judge>_scores.json files are byte-format-identical to the existing ones.
  * It writes ONLY new files. It never touches the existing memento_*, react_*,
    react_qr_* scored files.

Both baselines' all_results.json share the schema of react / react_qr
(prediction.pitch_points + ground_truth_pitch.Value_Proposition), so the existing
load_baseline_samples() handles them unchanged.

Usage:
    # Score BOTH extra methods across ALL judges
    python score_rerank_baseline.py --run_all

    # One method, all judges
    python score_rerank_baseline.py --method react_qr_rerank --run_all

    # One method, one judge
    python score_rerank_baseline.py --method react_rerank --judge qwen

    # Dry run on first 3 samples
    python score_rerank_baseline.py --method react_qr_rerank --judge qwen --max_samples 3

    # Skip (method, judge) combos already scored
    python score_rerank_baseline.py --run_all --skip_existing
"""
from __future__ import annotations

import argparse
import os

import score_all_methods as sam

# ---------------------------------------------------------------------------
# Registry of extra baselines: method name -> all_results.json path.
# Same 119-sample sales test set, same schema as react / react_qr.
# ---------------------------------------------------------------------------
EXTRA_METHODS = {
    "react_rerank": os.path.join(
        sam.PROJECT_DIR, "baselines", "outputs",
        "react_rerank_baseline_sales_task_119_samples", "all_results.json",
    ),
    "react_qr_rerank": os.path.join(
        sam.PROJECT_DIR, "baselines", "outputs",
        "react_qr_rerank_baseline_sales_task_119_samples", "all_results.json",
    ),
}

JUDGES = sam.JUDGES  # ["qwen", "gpt5mini", "gpt4omini"] — identical judge set

# ---------------------------------------------------------------------------
# Runtime shim: teach score_all_methods.load_samples about the extra methods
# without editing that file. score_method_with_judge() calls load_samples(method)
# internally, so this single hook lets us reuse the entire original pipeline.
# ---------------------------------------------------------------------------
_orig_load_samples = sam.load_samples


def _load_baseline_samples_robust(results_path, max_samples=None):
    """Same as score_all_methods.load_baseline_samples, but tolerant of malformed
    records where `prediction` is not a dict (e.g. an errored sample whose prediction
    was left as a raw string). Such records are treated as empty predictions
    (pitch_points=[]) — the same auto-score-0 handling errors/empties already get.
    Keeps the source all_results.json and score_all_methods.py untouched.
    """
    import json
    with open(results_path, encoding="utf-8") as f:
        all_results = json.load(f)
    if max_samples:
        all_results = all_results[:max_samples]

    samples = []
    for item in all_results:
        gt = item.get("ground_truth_pitch", {})
        gt_points = gt.get("Value_Proposition", []) if isinstance(gt, dict) else []
        gt_points = [str(p).strip() for p in gt_points if str(p).strip()]

        prediction = item.get("prediction", {})
        pitch_points = prediction.get("pitch_points", []) if isinstance(prediction, dict) else []
        candidate_text = sam._format_pitch_points_as_text(pitch_points)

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


def _load_samples_with_extras(method, max_samples=None):
    if method in EXTRA_METHODS:
        return _load_baseline_samples_robust(EXTRA_METHODS[method], max_samples)
    return _orig_load_samples(method, max_samples)


sam.load_samples = _load_samples_with_extras

# ---------------------------------------------------------------------------
# Runtime shim: score_all_methods.create_judge() hardcodes the qwen judge to
# http://localhost:8000/v1. Make it configurable (e.g. to point at a remote,
# less-loaded endpoint) without editing that file. Installed in main() once the
# --qwen_url arg is parsed; the GPT judges are unchanged.
# ---------------------------------------------------------------------------
_orig_create_judge = sam.create_judge


def _install_qwen_url_override(qwen_urls):
    def _create_judge(judge_name):
        if judge_name == "qwen":
            from qwen import QwenManager
            return QwenManager(base_urls=list(qwen_urls))
        return _orig_create_judge(judge_name)
    sam.create_judge = _create_judge


def main():
    parser = argparse.ArgumentParser(
        description="Score the extra ReAct baselines (rerank, qr+rerank) with LLM judges"
    )
    parser.add_argument("--method", choices=list(EXTRA_METHODS),
                        help="Which extra baseline to score (omit to score all extra methods)")
    parser.add_argument("--judge", choices=JUDGES, help="Judge to use (omit with --run_all)")
    parser.add_argument("--run_all", action="store_true", help="Run all judges")
    parser.add_argument("--output_dir", default=sam.DEFAULT_OUTPUT_DIR,
                        help="Output directory (default: eval_results/)")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit samples (for testing)")
    parser.add_argument("--max_workers", type=int, default=30, help="Max parallel workers")
    parser.add_argument("--qwen_url", nargs="+", default=["http://localhost:8000/v1"],
                        help="Endpoint(s) for the qwen judge (default: http://localhost:8000/v1)")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip (method, judge) combos already scored")
    args = parser.parse_args()

    # Point the qwen judge at the requested endpoint(s) (no-op for GPT judges).
    _install_qwen_url_override(args.qwen_url)

    methods = [args.method] if args.method else list(EXTRA_METHODS)

    if args.run_all:
        judges = list(JUDGES)
    elif args.judge:
        judges = [args.judge]
    else:
        parser.error("Provide --judge, or --run_all")
        return

    # Fail fast if any requested method's results file is missing
    for m in methods:
        if not os.path.exists(EXTRA_METHODS[m]):
            raise FileNotFoundError(f"Results for '{m}' not found: {EXTRA_METHODS[m]}")

    combos = [(m, j) for m in methods for j in judges]
    print(f"Scoring {len(combos)} combination(s): methods={methods} judges={judges}\n")

    for method in methods:
        for judge in judges:
            output_path = os.path.join(args.output_dir, f"{method}_{judge}_scores.json")
            if args.skip_existing and os.path.exists(output_path):
                print(f"[SKIP] {method} × {judge} — output already exists at {output_path}")
                continue

            sam.score_method_with_judge(
                method=method,
                judge_name=judge,
                output_dir=args.output_dir,
                max_samples=args.max_samples,
                max_workers=args.max_workers,
            )


if __name__ == "__main__":
    main()
