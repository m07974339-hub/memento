#!/usr/bin/env python3
"""
score_gpt4o_gpt54_judges.py — Score all 5 sales methods with two NEW Azure judges:
GPT-4o (gpt4o) and GPT-5.4 (gpt54), producing eval_results/<method>_<judge>_scores.json.

Methods scored (all 5): memento, react, react_qr, react_rerank, react_qr_rerank
New judges:              gpt4o  (AZURE_OPENAI_4o_DEPLOYMENT, non-reasoning)
                         gpt54  (AZURE_OPENAI_5_DEPLOYMENT,  reasoning)

Thin, NON-DESTRUCTIVE add-on to score_all_methods.py — reuses its scoring loop, output
format, and (for memento/react/react_qr) its data loader verbatim via runtime shims:
  * load_samples shim: adds react_rerank / react_qr_rerank (robust to the one malformed
    record), reusing the loader from score_rerank_baseline.py.
  * create_judge shim: adds "gpt4o" -> GPT4oManager and "gpt54" -> GPT54Manager.
Writes ONLY new files (<method>_gpt4o_scores.json, <method>_gpt54_scores.json); never
touches the existing memento/react/react_qr/rerank scored files or the qwen/gpt5mini/
gpt4omini scores.

Run from the judge/ directory so the .env (Azure creds + new deployment vars)
is picked up.

Usage:
    # All 5 methods x both new judges
    python score_gpt4o_gpt54_judges.py --run_all

    # One judge, all methods
    python score_gpt4o_gpt54_judges.py --judge gpt54 --run_all_methods

    # One method, one judge, dry run
    python score_gpt4o_gpt54_judges.py --method memento --judge gpt4o --max_samples 3

    # Resume (skip combos already scored)
    python score_gpt4o_gpt54_judges.py --run_all --skip_existing
"""
from __future__ import annotations

import argparse
import os

import score_all_methods as sam
from score_rerank_baseline import EXTRA_METHODS, _load_baseline_samples_robust
from gpt_extra_managers import GPT4oManager, GPT54Manager

ALL_METHODS = ["memento", "react", "react_qr", "react_rerank", "react_qr_rerank"]
NEW_JUDGES = {"gpt4o": GPT4oManager, "gpt54": GPT54Manager}

# ---------------------------------------------------------------------------
# Shim 1: teach load_samples about the two rerank baselines (memento/react/react_qr
# are handled by the original loader). Robust to the malformed record in qr_rerank.
# ---------------------------------------------------------------------------
_orig_load_samples = sam.load_samples


def _load_samples_all5(method, max_samples=None):
    if method in EXTRA_METHODS:
        return _load_baseline_samples_robust(EXTRA_METHODS[method], max_samples)
    return _orig_load_samples(method, max_samples)


sam.load_samples = _load_samples_all5

# ---------------------------------------------------------------------------
# Shim 2: teach create_judge about the two new judges (falls back to the original
# for qwen/gpt5mini/gpt4omini).
# ---------------------------------------------------------------------------
_orig_create_judge = sam.create_judge


def _create_judge_with_new(judge_name):
    if judge_name in NEW_JUDGES:
        return NEW_JUDGES[judge_name]()
    return _orig_create_judge(judge_name)


sam.create_judge = _create_judge_with_new


def main():
    parser = argparse.ArgumentParser(description="Score all 5 methods with GPT-4o and GPT-5.4 judges")
    parser.add_argument("--method", choices=ALL_METHODS, help="One method (omit for all 5)")
    parser.add_argument("--judge", choices=list(NEW_JUDGES), help="One judge (omit for both)")
    parser.add_argument("--run_all", action="store_true", help="All 5 methods x both new judges")
    parser.add_argument("--run_all_methods", action="store_true", help="All 5 methods (with the given --judge)")
    parser.add_argument("--output_dir", default=sam.DEFAULT_OUTPUT_DIR, help="Output dir (default: eval_results/)")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit samples (for testing)")
    parser.add_argument("--max_workers", type=int, default=8, help="Max parallel workers (Azure TPM-bound)")
    parser.add_argument("--skip_existing", action="store_true", help="Skip combos already scored")
    args = parser.parse_args()

    if args.run_all:
        methods, judges = ALL_METHODS, list(NEW_JUDGES)
    else:
        judges = [args.judge] if args.judge else list(NEW_JUDGES)
        methods = ALL_METHODS if (args.run_all_methods or not args.method) else [args.method]

    combos = [(m, j) for m in methods for j in judges]
    print(f"Scoring {len(combos)} combination(s): methods={methods} judges={judges}\n")

    for method in methods:
        for judge in judges:
            output_path = os.path.join(args.output_dir, f"{method}_{judge}_scores.json")
            if args.skip_existing and os.path.exists(output_path):
                print(f"[SKIP] {method} x {judge} — exists at {output_path}")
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
