#!/usr/bin/env python3
"""
Compute 95% confidence intervals and paired significance tests from scored evaluation results.

5-METHOD VARIANT: includes the two extra baselines react_rerank and react_qr_rerank
in addition to memento/react/react_qr. Non-destructive — writes to
statistics_report_5methods[_common].json, never the original statistics_report*.json.

Usage:
    python compute_statistics.py --input_dir eval_results/
    python compute_statistics.py --input_dir eval_results/ --output stats_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from statistics import mean, stdev

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT_DIR = os.path.join(BASE_DIR, "eval_results")

METHODS = ["memento", "react", "react_qr", "react_rerank", "react_qr_rerank"]
JUDGES = ["qwen", "gpt5mini", "gpt4omini", "gpt4o", "gpt54"]
METHOD_LABELS = {
    "memento": "MEMENTO",
    "react": "React",
    "react_qr": "React + QR",
    "react_rerank": "React + Rerank",
    "react_qr_rerank": "React + QR + Rerank",
}
JUDGE_LABELS = {
    "qwen": "Qwen (Local)",
    "gpt5mini": "GPT-5-mini",
    "gpt4omini": "GPT-4o-mini",
    "gpt4o": "GPT-4o",
    "gpt54": "GPT-5.4",
}
N_BOOTSTRAP = 10_000
CI_LEVEL = 0.95
RNG_SEED = 42


# ===================================================================
# Data Loading
# ===================================================================

def load_scored_results(input_dir):
    """Load all available scored JSON files into a nested dict[method][judge]."""
    data = {}
    for method in METHODS:
        for judge in JUDGES:
            path = os.path.join(input_dir, f"{method}_{judge}_scores.json")
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                scored = json.load(f)
            data.setdefault(method, {})[judge] = scored
    return data


def get_per_method_nonempty_indices(data):
    """Return {method: set(sample_idx)} of the samples each method answered (non-empty,
    no error). Used both for the strict all-method intersection and for the pairwise
    (per-pair) common-non-empty subsets."""
    method_non_empty = {}
    for method, j_dict in data.items():
        if not j_dict:
            continue
        any_judge_data = next(iter(j_dict.values()))
        method_non_empty[method] = {
            s["sample_idx"]
            for s in any_judge_data.get("samples", [])
            if not s.get("empty_prediction", False) and s.get("error") is None
        }
    return method_non_empty


def get_common_non_empty_indices(data):
    """Find sample indices that are non-empty across ALL methods present in data."""
    method_non_empty = get_per_method_nonempty_indices(data)
    if not method_non_empty:
        return set()
    common_idx = set.intersection(*method_non_empty.values())
    return sorted(common_idx)


def extract_per_sample_scores(scored, allowed_indices=None):
    """Extract per-sample average scores as a list aligned by sample_idx."""
    samples = scored.get("samples", [])
    by_idx = {}
    for s in samples:
        if s.get("error") is not None:
            continue
        idx = s["sample_idx"]
        if allowed_indices is not None and idx not in allowed_indices:
            continue
        avg = s["summary"]["average_score"]
        by_idx[idx] = avg
    return by_idx


def extract_per_sample_coverage(scored, allowed_indices=None):
    """Extract per-sample coverage (normalized_score) aligned by sample_idx."""
    samples = scored.get("samples", [])
    by_idx = {}
    for s in samples:
        if s.get("error") is not None:
            continue
        idx = s["sample_idx"]
        if allowed_indices is not None and idx not in allowed_indices:
            continue
        cov = s["summary"].get("coverage_rate", s["summary"].get("normalized_score", 0))
        by_idx[idx] = cov
    return by_idx


# ===================================================================
# Bootstrap Confidence Intervals
# ===================================================================

def bootstrap_ci(values, n_bootstrap=N_BOOTSTRAP, ci_level=CI_LEVEL, seed=RNG_SEED):
    """Compute bootstrap confidence interval for the mean."""
    rng = np.random.RandomState(seed)
    arr = np.array(values)
    n = len(arr)
    boot_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means[i] = sample.mean()

    alpha = 1 - ci_level
    lower = float(np.percentile(boot_means, 100 * alpha / 2))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))

    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "ci_lower": round(lower, 4),
        "ci_upper": round(upper, 4),
        "ci_level": ci_level,
        "n": n,
    }


# ===================================================================
# Paired Significance Tests
# ===================================================================

def paired_tests(scores_a, scores_b, label_a="A", label_b="B"):
    """
    Run Wilcoxon signed-rank test and paired t-test on aligned score arrays.
    Returns a dict with test results.
    """
    from scipy.stats import wilcoxon, ttest_rel

    diff = scores_a - scores_b

    # Effect size: Cohen's d for paired samples
    d_mean = diff.mean()
    d_std = diff.std(ddof=1) if len(diff) > 1 else 1e-10
    cohens_d = d_mean / d_std if d_std > 0 else 0.0

    mean_a = float(scores_a.mean())
    mean_b = float(scores_b.mean())
    # Relative improvement of A over B: (mean_A - mean_B) / mean_B * 100.
    # Scale-invariant (same on the 0-5 score scale or the 0-1 coverage scale).
    pct_improve = (mean_a - mean_b) / mean_b * 100 if mean_b != 0 else None

    result = {
        "pair": f"{label_a} vs {label_b}",
        "n_paired": len(diff),
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "mean_diff": round(float(d_mean), 4),
        "pct_improvement_a_over_b": round(pct_improve, 2) if pct_improve is not None else None,
        "std_diff": round(float(d_std), 4),
        "cohens_d": round(float(cohens_d), 4),
    }

    # 95% CI on the MEAN PAIRED DIFFERENCE (mean_diff = mean(scores_a - scores_b)).
    # Two estimates: (1) bootstrap — non-parametric, resamples the diff vector, matching
    # the single-method bootstrap_ci used elsewhere and consistent with the Wilcoxon test;
    # (2) parametric t-interval from the paired t-test. A CI that EXCLUDES 0 is the direct
    # visual answer to "is the gain significant under a paired test", with magnitude.
    try:
        boot = bootstrap_ci(list(diff))  # CI on the mean of the differences
        result["mean_diff_ci95_bootstrap"] = [boot["ci_lower"], boot["ci_upper"]]
        result["bootstrap_ci_excludes_zero"] = bool(boot["ci_lower"] > 0 or boot["ci_upper"] < 0)
    except Exception as e:
        result["bootstrap_ci_error"] = str(e)

    # Wilcoxon signed-rank test (non-parametric)
    try:
        # Need at least some non-zero differences
        if np.any(diff != 0):
            stat_w, p_w = wilcoxon(diff, alternative="two-sided")
            result["wilcoxon_statistic"] = round(float(stat_w), 4)
            result["wilcoxon_p_value"] = float(p_w)
        else:
            result["wilcoxon_statistic"] = None
            result["wilcoxon_p_value"] = 1.0
            result["wilcoxon_note"] = "All differences are zero"
    except Exception as e:
        result["wilcoxon_error"] = str(e)

    # Paired t-test (parametric) + its 95% CI on the mean difference
    try:
        res_t = ttest_rel(scores_a, scores_b)
        result["ttest_statistic"] = round(float(res_t.statistic), 4)
        result["ttest_p_value"] = float(res_t.pvalue)
        try:
            ci_t = res_t.confidence_interval(confidence_level=0.95)
            result["mean_diff_ci95_ttest"] = [round(float(ci_t.low), 4), round(float(ci_t.high), 4)]
            result["ttest_ci_excludes_zero"] = bool(ci_t.low > 0 or ci_t.high < 0)
        except Exception as ce:
            result["ttest_ci_error"] = str(ce)
    except Exception as e:
        result["ttest_error"] = str(e)

    # Significance indicators
    for prefix in ["wilcoxon", "ttest"]:
        p_key = f"{prefix}_p_value"
        if p_key in result and result[p_key] is not None:
            p = result[p_key]
            if p < 0.001:
                result[f"{prefix}_significance"] = "***"
            elif p < 0.01:
                result[f"{prefix}_significance"] = "**"
            elif p < 0.05:
                result[f"{prefix}_significance"] = "*"
            else:
                result[f"{prefix}_significance"] = "n.s."

    return result


# ===================================================================
# Main Analysis
# ===================================================================

def compute_all_statistics(input_dir, common_non_empty_only=False, pairwise_nonempty=False, metric="score"):
    """Compute CIs and paired tests across all available results.

    Sample-selection modes (mutually exclusive; pairwise takes precedence):
      * default: all samples (empty predictions count as their auto-scored 0).
      * common_non_empty_only: strict intersection — only samples non-empty across ALL
        methods (smallest N, most conservative).
      * pairwise_nonempty: for EACH method pair, use the samples where BOTH methods in
        that pair are non-empty (per-pair N, larger and more powerful; isolates
        "when both methods actually answer, is one better?" — no empty-handling confound).
        Per-method CIs likewise use each method's own non-empty samples.
    """
    data = load_scored_results(input_dir)

    if not data:
        print("ERROR: No scored results found in", input_dir)
        sys.exit(1)

    per_method_ne = get_per_method_nonempty_indices(data) if pairwise_nonempty else {}

    allowed_indices = None
    if pairwise_nonempty:
        print("\n[INFO] Pairwise mode: each test/CI uses the relevant method(s)' non-empty samples")
    elif common_non_empty_only:
        allowed_indices = get_common_non_empty_indices(data)
        print(f"\n[INFO] Filtering to N={len(allowed_indices)} samples non-empty across all methods")

    report = {
        "input_dir": input_dir,
        "confidence_intervals": {},
        "paired_tests": {},
        "summary_table": [],
    }

    # --- 1. Confidence Intervals per (method, judge) ---
    print("\n" + "=" * 70)
    print("  95% CONFIDENCE INTERVALS")
    print("=" * 70)

    for method in METHODS:
        if method not in data:
            continue
        for judge in JUDGES:
            if judge not in data[method]:
                continue

            scored = data[method][judge]
            ci_allowed = per_method_ne.get(method) if pairwise_nonempty else allowed_indices
            scores_map = extract_per_sample_scores(scored, ci_allowed)
            coverage_map = extract_per_sample_coverage(scored, ci_allowed)

            if not scores_map:
                continue

            scores_list = list(scores_map.values())
            coverage_list = list(coverage_map.values())

            score_ci = bootstrap_ci(scores_list)
            coverage_ci = bootstrap_ci(coverage_list)

            key = f"{method}_{judge}"
            report["confidence_intervals"][key] = {
                "method": method,
                "judge": judge,
                "score": score_ci,
                "coverage": coverage_ci,
            }

            m_label = METHOD_LABELS.get(method, method)
            j_label = JUDGE_LABELS.get(judge, judge)
            print(
                f"  {m_label:>15s} × {j_label:<15s} | "
                f"Score: {score_ci['mean']:.3f} "
                f"[{score_ci['ci_lower']:.3f}, {score_ci['ci_upper']:.3f}] | "
                f"Coverage: {coverage_ci['mean']:.3f} "
                f"[{coverage_ci['ci_lower']:.3f}, {coverage_ci['ci_upper']:.3f}] | "
                f"n={score_ci['n']}"
            )

            report["summary_table"].append({
                "method": m_label,
                "judge": j_label,
                "avg_score": round(score_ci["mean"], 3),
                "score_ci_lower": score_ci["ci_lower"],
                "score_ci_upper": score_ci["ci_upper"],
                "avg_coverage": round(coverage_ci["mean"], 3),
                "coverage_ci_lower": coverage_ci["ci_lower"],
                "coverage_ci_upper": coverage_ci["ci_upper"],
                "n": score_ci["n"],
            })

    # --- 2. Paired Tests ---
    pairs_to_test = [
        ("memento", "react"),
        ("memento", "react_qr"),
        ("memento", "react_rerank"),
        ("memento", "react_qr_rerank"),
        ("react_qr", "react"),
        ("react_rerank", "react"),
        ("react_qr_rerank", "react"),
        ("react_qr", "react_rerank"),
        ("react_qr", "react_qr_rerank"),
        ("react_rerank", "react_qr_rerank"),
    ]

    print("\n" + "=" * 70)
    print("  PAIRED SIGNIFICANCE TESTS")
    print("=" * 70)

    for method_a, method_b in pairs_to_test:
        if method_a not in data or method_b not in data:
            continue

        for judge in JUDGES:
            if judge not in data.get(method_a, {}) or judge not in data.get(method_b, {}):
                continue

            # In pairwise mode, restrict to samples where BOTH methods in this pair are
            # non-empty (per-pair subset); otherwise use the global allowed_indices.
            pair_allowed = allowed_indices
            if pairwise_nonempty:
                pair_allowed = per_method_ne.get(method_a, set()) & per_method_ne.get(method_b, set())

            # Paired tests on the chosen metric: "score" (avg_score 0-5) or
            # "coverage" (normalized_score 0-1 = avg_score/5).
            _extract = extract_per_sample_coverage if metric == "coverage" else extract_per_sample_scores
            scores_a_map = _extract(data[method_a][judge], pair_allowed)
            scores_b_map = _extract(data[method_b][judge], pair_allowed)

            # Align by sample_idx
            common_idxs = sorted(set(scores_a_map.keys()) & set(scores_b_map.keys()))
            if len(common_idxs) < 5:
                print(f"  SKIP {method_a} vs {method_b} ({judge}): only {len(common_idxs)} common samples")
                continue

            arr_a = np.array([scores_a_map[i] for i in common_idxs])
            arr_b = np.array([scores_b_map[i] for i in common_idxs])

            label_a = METHOD_LABELS.get(method_a, method_a)
            label_b = METHOD_LABELS.get(method_b, method_b)
            j_label = JUDGE_LABELS.get(judge, judge)

            test_result = paired_tests(arr_a, arr_b, label_a, label_b)
            test_result["judge"] = judge

            key = f"{method_a}_vs_{method_b}_{judge}"
            report["paired_tests"][key] = test_result

            w_p = test_result.get("wilcoxon_p_value", "N/A")
            w_sig = test_result.get("wilcoxon_significance", "")
            t_p = test_result.get("ttest_p_value", "N/A")
            t_sig = test_result.get("ttest_significance", "")

            w_p_str = f"{w_p:.4f}" if isinstance(w_p, float) else str(w_p)
            t_p_str = f"{t_p:.4f}" if isinstance(t_p, float) else str(t_p)

            print(
                f"\n  {label_a} vs {label_b} (judge={j_label})"
                f"\n    n={test_result['n_paired']} | "
                f"mean_diff={test_result['mean_diff']:+.4f} | "
                f"Cohen's d={test_result['cohens_d']:.3f}"
                f"\n    Wilcoxon: p={w_p_str} {w_sig} | "
                f"t-test: p={t_p_str} {t_sig}"
            )

    # --- 3. Generate Markdown Table ---
    md_table = generate_markdown_table(report)
    report["markdown_table"] = md_table
    latex_table = generate_latex_table(report)
    report["latex_table"] = latex_table

    print("\n" + "=" * 70)
    print("  MARKDOWN TABLE")
    print("=" * 70)
    print(md_table)

    return report


def generate_markdown_table(report):
    """Generate a markdown summary table."""
    rows = report.get("summary_table", [])
    if not rows:
        return "(no data)"

    lines = [
        "| Method | Judge | Avg Score | 95% CI | Coverage | 95% CI | n |",
        "|--------|-------|-----------|--------|----------|--------|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['judge']} | "
            f"{r['avg_score']:.3f} | "
            f"[{r['score_ci_lower']:.3f}, {r['score_ci_upper']:.3f}] | "
            f"{r['avg_coverage']:.3f} | "
            f"[{r['coverage_ci_lower']:.3f}, {r['coverage_ci_upper']:.3f}] | "
            f"{r['n']} |"
        )

    # Paired tests section
    paired = report.get("paired_tests", {})
    if paired:
        lines.append("")
        lines.append("### Paired Tests (Wilcoxon Signed-Rank + 95% CI on the paired difference)")
        lines.append("| Pair | Judge | Δ Mean | % Improve | 95% CI (Δ, bootstrap) | Cohen's d | Wilcoxon p | Sig | CI excl. 0 |")
        lines.append("|------|-------|--------|-----------|-----------------------|-----------|------------|-----|-----------|")
        for key, t in paired.items():
            p = t.get("wilcoxon_p_value", "N/A")
            p_str = f"{p:.4f}" if isinstance(p, float) else str(p)
            sig = t.get("wilcoxon_significance", "")
            j_label = JUDGE_LABELS.get(t.get("judge", ""), t.get("judge", ""))
            ci = t.get("mean_diff_ci95_bootstrap")
            ci_str = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "N/A"
            excl = "yes" if t.get("bootstrap_ci_excludes_zero") else "no"
            pct = t.get("pct_improvement_a_over_b")
            pct_str = f"{pct:+.1f}%" if pct is not None else "N/A"
            lines.append(
                f"| {t['pair']} | {j_label} | "
                f"{t['mean_diff']:+.4f} | {pct_str} | {ci_str} | {t['cohens_d']:.3f} | {p_str} | {sig} | {excl} |"
            )

    return "\n".join(lines)


def generate_latex_table(report):
    """Generate a LaTeX summary table for the paper."""
    rows = report.get("summary_table", [])
    if not rows:
        return "% no data"

    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{LLM Judge Evaluation Results (0--5 Likert Scale)}",
        r"\label{tab:eval_results}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Method & Judge & Avg Score & 95\% CI & Coverage \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"  {r['method']} & {r['judge']} & "
            f"{r['avg_score']:.3f} & "
            f"[{r['score_ci_lower']:.3f}, {r['score_ci_upper']:.3f}] & "
            f"{r['avg_coverage']:.3f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    # Paired tests table
    paired = report.get("paired_tests", {})
    if paired:
        lines.extend([
            "",
            r"\begin{table}[h]",
            r"\centering",
            r"\caption{Paired Significance Tests (Wilcoxon Signed-Rank)}",
            r"\label{tab:paired_tests}",
            r"\begin{tabular}{llcccc}",
            r"\toprule",
            r"Pair & Judge & $\Delta$ Mean & Cohen's $d$ & $p$-value & Sig. \\",
            r"\midrule",
        ])
        for key, t in paired.items():
            p = t.get("wilcoxon_p_value", None)
            p_str = f"{p:.4f}" if isinstance(p, float) else "N/A"
            sig = t.get("wilcoxon_significance", "")
            j_label = JUDGE_LABELS.get(t.get("judge", ""), t.get("judge", ""))
            lines.append(
                f"  {t['pair']} & {j_label} & "
                f"{t['mean_diff']:+.4f} & {t['cohens_d']:.3f} & {p_str} & {sig} \\\\"
            )
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ])

    return "\n".join(lines)


# ===================================================================
# CLI
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="Compute CIs and paired tests")
    parser.add_argument(
        "--input_dir", default=DEFAULT_INPUT_DIR,
        help="Directory containing scored JSON files (default: eval_results/)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output JSON path (default: <input_dir>/statistics_report.json)",
    )
    parser.add_argument(
        "--common_non_empty_only", action="store_true",
        help="Strict: only samples non-empty across ALL methods (smallest N).",
    )
    parser.add_argument(
        "--pairwise_nonempty", action="store_true",
        help="Per pair: use samples where BOTH methods in the pair are non-empty "
             "(larger, pair-specific N; recommended for the paired significance tests).",
    )
    parser.add_argument(
        "--metric", choices=["score", "coverage"], default="score",
        help="Metric for the paired tests: 'score' (avg_score 0-5) or "
             "'coverage' (normalized_score 0-1 = avg_score/5). Default: score.",
    )
    args = parser.parse_args()

    if args.pairwise_nonempty:
        suffix = "statistics_report_5methods_pairwise"
    elif args.common_non_empty_only:
        suffix = "statistics_report_5methods_common"
    else:
        suffix = "statistics_report_5methods"
    if args.metric == "coverage":
        suffix += "_coverage"
    output_path = args.output or os.path.join(args.input_dir, suffix + ".json")

    report = compute_all_statistics(
        args.input_dir,
        common_non_empty_only=args.common_non_empty_only,
        pairwise_nonempty=args.pairwise_nonempty,
        metric=args.metric,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n  Full report saved to: {output_path}")


if __name__ == "__main__":
    main()
