#!/usr/bin/env python3
"""
Analyze inter-judge agreement (Qwen vs. GPT-5-mini vs. GPT-4o-mini) across the 59 common samples.
"""

import json
from pathlib import Path
import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
UNIFIED_FILE = SCRIPT_DIR / "eval_results" / "unified_evaluation_dataset.json"

JUDGES = ["qwen", "gpt5mini", "gpt4omini"]
METHODS = ["memento", "react", "react_qr"]

def main():
    with open(UNIFIED_FILE, encoding="utf-8") as f:
        data = json.load(f)

    common_59 = [s for s in data["samples"] if s["in_common_59"]]
    print(f"=== INTER-JUDGE AGREEMENT ANALYSIS (N = {len(common_59)} common samples, {len(common_59)*len(METHODS)} method evaluations) ===")

    # Collect all scores for each judge
    scores_by_judge = {j: [] for j in JUDGES}
    for s in common_59:
        for m in METHODS:
            for j in JUDGES:
                val = s["methods"][m]["judges"].get(j, {}).get("average_score")
                if val is not None:
                    scores_by_judge[j].append(float(val))

    print("\n1. Pairwise Inter-Judge Correlation (Pearson r & Spearman rho):")
    pairs = [("qwen", "gpt5mini"), ("qwen", "gpt4omini"), ("gpt5mini", "gpt4omini")]
    for j1, j2 in pairs:
        r, p_r = stats.pearsonr(scores_by_judge[j1], scores_by_judge[j2])
        rho, p_rho = stats.spearmanr(scores_by_judge[j1], scores_by_judge[j2])
        print(f"   - {j1.upper():10s} vs {j2.upper():10s}: Pearson r = {r:.3f} (p={p_r:.2e}) | Spearman rho = {rho:.3f} (p={p_rho:.2e})")

    print("\n2. Consistency in Pairwise Method Preference (Win / Tie / Loss Agreement):")
    # For each sample and method pair, check if both judges agree on who wins
    m_pairs = [("memento", "react"), ("memento", "react_qr"), ("react_qr", "react")]
    for j1, j2 in pairs:
        agreements = 0
        total = 0
        for s in common_59:
            for m1, m2 in m_pairs:
                res1 = s.get("pairwise_comparisons", {}).get(f"{m1}_vs_{m2}", {}).get(j1, {}).get("winner")
                res2 = s.get("pairwise_comparisons", {}).get(f"{m1}_vs_{m2}", {}).get(j2, {}).get("winner")
                if res1 and res2:
                    if res1 == res2:
                        agreements += 1
                    total += 1
        print(f"   - {j1.upper():10s} vs {j2.upper():10s}: Preference Agreement = {agreements/total*100:.1f}% ({agreements}/{total} pairwise comparisons)")

if __name__ == "__main__":
    main()
