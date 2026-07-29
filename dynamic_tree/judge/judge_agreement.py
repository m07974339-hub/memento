#!/usr/bin/env python3
"""
judge_agreement.py — Inter-judge agreement analysis for the three LLM judges
(qwen, gpt5mini, gpt4omini) used to score the sales-task methods.

Computes agreement at two granularities, plus method-ranking concordance:

  1. SAMPLE-LEVEL: per (method, sample) average_score (0-5, continuous).
     - Pairwise Pearson & Spearman correlation between judges
     - ICC(2,1) and ICC(2,k): two-way random-effects intraclass correlation
       (absolute agreement) treating the 3 judges as raters of the same items.

  2. POINT-LEVEL: per (method, sample, gt_point) integer score (0-5, ordinal).
     - Pairwise quadratic-weighted Cohen's kappa (gold standard for ordinal raters)
     - Exact-agreement and adjacent (within +/-1) agreement rates.

  3. METHOD-RANKING: do the judges agree on which methods are better?
     - Each judge's mean score per method -> ranking; Kendall's W (concordance).

Empty predictions are EXCLUDED: they are auto-scored 0 by all three judges (no LLM
call), so including them would inflate agreement with trivial perfect ties. Agreement is
therefore measured only where the judges actually made independent judgments.

Non-destructive: reads eval_results/<method>_<judge>_scores.json, writes
eval_results/judge_agreement.json.

Usage:
    python judge_agreement.py
"""
from __future__ import annotations

import json
import os
from itertools import combinations

import numpy as np
from scipy.stats import pearsonr, spearmanr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(BASE_DIR, "eval_results")
METHODS = ["memento", "react", "react_qr", "react_rerank", "react_qr_rerank"]
JUDGES = ["qwen", "gpt5mini", "gpt4omini"]
OUTPUT = os.path.join(EVAL_DIR, "judge_agreement.json")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_all():
    """Return (sample_scores, point_scores).

    sample_scores[(method, sample_idx)][judge] = average_score   (non-empty only)
    point_scores[(method, sample_idx, gt_point_id)][judge] = int score (non-empty only)
    """
    sample_scores, point_scores = {}, {}
    for m in METHODS:
        for j in JUDGES:
            p = os.path.join(EVAL_DIR, f"{m}_{j}_scores.json")
            if not os.path.exists(p):
                print(f"  [warn] missing {os.path.basename(p)}")
                continue
            d = json.load(open(p, encoding="utf-8"))
            for s in d.get("samples", []):
                if s.get("error") is not None or s.get("empty_prediction", False):
                    continue
                idx = s["sample_idx"]
                sample_scores.setdefault((m, idx), {})[j] = s["summary"]["average_score"]
                for e in s.get("evaluation", {}).get("evaluations", []):
                    gid = e.get("gt_point_id")
                    sc = e.get("score")
                    if gid is None or sc is None:
                        continue
                    point_scores.setdefault((m, idx, gid), {})[j] = int(sc)
    return sample_scores, point_scores


def matrix(score_map):
    """Rows = items rated by ALL 3 judges; columns = JUDGES (aligned)."""
    rows = [[d[j] for j in JUDGES] for d in score_map.values() if all(j in d for j in JUDGES)]
    return np.array(rows, dtype=float)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def icc_2way(mat):
    """ICC(2,1) and ICC(2,k): two-way random effects, absolute agreement.
    mat: n_items x k_raters."""
    n, k = mat.shape
    grand = mat.mean()
    row_means = mat.mean(axis=1)
    col_means = mat.mean(axis=0)
    SST = ((mat - grand) ** 2).sum()
    SSR = k * ((row_means - grand) ** 2).sum()          # between subjects
    SSC = n * ((col_means - grand) ** 2).sum()           # between raters
    SSE = SST - SSR - SSC
    MSR = SSR / (n - 1)
    MSC = SSC / (k - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    icc1 = (MSR - MSE) / (MSR + (k - 1) * MSE + k * (MSC - MSE) / n)
    icck = (MSR - MSE) / (MSR + (MSC - MSE) / n)
    return round(float(icc1), 4), round(float(icck), 4)


def quadratic_weighted_kappa(a, b, max_rating=5):
    """Cohen's kappa with quadratic weights on integer ratings 0..max_rating."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    R = max_rating + 1
    O = np.zeros((R, R))
    for x, y in zip(a, b):
        O[x, y] += 1
    w = np.zeros((R, R))
    for i in range(R):
        for jj in range(R):
            w[i, jj] = ((i - jj) ** 2) / ((R - 1) ** 2)
    hist_a = O.sum(axis=1)
    hist_b = O.sum(axis=0)
    E = np.outer(hist_a, hist_b) / O.sum()
    num = (w * O).sum()
    den = (w * E).sum()
    return round(float(1 - num / den), 4) if den > 0 else None


def main():
    import argparse
    global JUDGES, OUTPUT
    ap = argparse.ArgumentParser(description="Inter-judge agreement analysis for a chosen set of judges")
    ap.add_argument("--judges", nargs="+", default=JUDGES,
                    help="Judges to compare (default: qwen gpt5mini gpt4omini). "
                         "e.g. --judges qwen gpt4o gpt54")
    ap.add_argument("--output", default=None, help="Output JSON path (default: derived from judge set)")
    args = ap.parse_args()
    JUDGES = args.judges
    OUTPUT = args.output or os.path.join(EVAL_DIR, "judge_agreement_" + "_".join(JUDGES) + ".json")
    print(f"Judges under analysis: {JUDGES}\n")

    sample_scores, point_scores = load_all()
    smat = matrix(sample_scores)
    pmat = matrix(point_scores)
    report = {"n_sample_items": len(smat), "n_point_items": len(pmat), "judges": JUDGES}

    # --- 1. Sample-level correlations ---
    print("=" * 74)
    print(f"  SAMPLE-LEVEL agreement  (n={len(smat)} non-empty method x sample items)")
    print("=" * 74)
    report["sample_level"] = {"pairwise_correlation": {}}
    print(f"  {'judge pair':<26}{'Pearson r':>12}{'Spearman rho':>16}")
    for a, b in combinations(range(len(JUDGES)), 2):
        pr = pearsonr(smat[:, a], smat[:, b])[0]
        sr = spearmanr(smat[:, a], smat[:, b])[0]
        key = f"{JUDGES[a]} vs {JUDGES[b]}"
        report["sample_level"]["pairwise_correlation"][key] = {
            "pearson": round(float(pr), 4), "spearman": round(float(sr), 4)}
        print(f"  {key:<26}{pr:>12.3f}{sr:>16.3f}")
    icc1, icck = icc_2way(smat)
    report["sample_level"]["icc_2_1"] = icc1
    report["sample_level"]["icc_2_k"] = icck
    print(f"\n  ICC(2,1) single-judge absolute agreement : {icc1}")
    print(f"  ICC(2,k) average-of-{len(JUDGES)}-judges reliability : {icck}")

    # --- 2. Point-level ordinal agreement ---
    print("\n" + "=" * 74)
    print(f"  POINT-LEVEL agreement  (n={len(pmat)} non-empty method x sample x gt_point ratings)")
    print("=" * 74)
    report["point_level"] = {"pairwise_quadratic_weighted_kappa": {}, "pairwise_exact_agreement": {},
                             "pairwise_adjacent_agreement": {}}
    print(f"  {'judge pair':<26}{'QW kappa':>10}{'exact %':>10}{'within±1 %':>12}")
    for a, b in combinations(range(len(JUDGES)), 2):
        qwk = quadratic_weighted_kappa(pmat[:, a], pmat[:, b])
        exact = float(np.mean(pmat[:, a] == pmat[:, b])) * 100
        adj = float(np.mean(np.abs(pmat[:, a] - pmat[:, b]) <= 1)) * 100
        key = f"{JUDGES[a]} vs {JUDGES[b]}"
        report["point_level"]["pairwise_quadratic_weighted_kappa"][key] = qwk
        report["point_level"]["pairwise_exact_agreement"][key] = round(exact, 2)
        report["point_level"]["pairwise_adjacent_agreement"][key] = round(adj, 2)
        print(f"  {key:<26}{qwk:>10}{exact:>9.1f}%{adj:>11.1f}%")

    # --- 3. Method-ranking concordance (Kendall's W) ---
    print("\n" + "=" * 74)
    print("  METHOD-RANKING agreement across judges")
    print("=" * 74)
    # mean score per (judge, method) on all-119 (empty=0) so every method comparable
    means = {j: {} for j in JUDGES}
    for m in METHODS:
        for j in JUDGES:
            p = os.path.join(EVAL_DIR, f"{m}_{j}_scores.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p, encoding="utf-8"))
            vals = [s["summary"]["average_score"] for s in d["samples"] if s.get("error") is None]
            means[j][m] = float(np.mean(vals)) if vals else 0.0
    # ranks per judge (1 = best)
    ranks = {}
    for j in JUDGES:
        order = sorted(METHODS, key=lambda m: means[j].get(m, 0), reverse=True)
        ranks[j] = {m: r + 1 for r, m in enumerate(order)}
    report["method_ranking"] = {
        "mean_score_per_judge": {j: {m: round(means[j].get(m, 0), 4) for m in METHODS} for j in JUDGES},
        "rank_per_judge": {j: ranks[j] for j in JUDGES},
    }
    print(f"  {'method':<18}" + "".join(f"{j:>12}" for j in JUDGES) + "   (mean / rank)")
    for m in METHODS:
        print(f"  {m:<18}" + "".join(f"{means[j][m]:>7.3f}(#{ranks[j][m]})" for j in JUDGES))
    # Kendall's W on the rank matrix (k judges x n methods)
    R = np.array([[ranks[j][m] for m in METHODS] for j in JUDGES], dtype=float)
    n_methods = len(METHODS); k = len(JUDGES)
    Rsum = R.sum(axis=0)
    S = ((Rsum - Rsum.mean()) ** 2).sum()
    W = 12 * S / (k ** 2 * (n_methods ** 3 - n_methods))
    report["method_ranking"]["kendalls_w"] = round(float(W), 4)
    print(f"\n  Kendall's W (rank concordance, 1=perfect): {W:.4f}")

    json.dump(report, open(OUTPUT, "w"), indent=2)
    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
