#!/usr/bin/env python3
"""
Analyze human evaluation scores from annotations.json, compute statistical significance,
and link human evaluation findings with LLM-as-a-judge results.
"""

import json
from pathlib import Path
import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
ANNOTATIONS_FILE = SCRIPT_DIR / "annotation_ui" / "annotations.json"
UNIFIED_FILE = SCRIPT_DIR / "eval_results" / "unified_evaluation_dataset.json"

METHODS = ["memento", "react", "react_qr"]
JUDGES = ["qwen", "gpt5mini", "gpt4omini"]

def main():
    if not ANNOTATIONS_FILE.exists():
        print("annotations.json not found!")
        return

    with open(ANNOTATIONS_FILE, encoding="utf-8") as f:
        anns = json.load(f)

    with open(UNIFIED_FILE, encoding="utf-8") as f:
        unified_data = json.load(f)
    
    # Map sample_idx to unified sample record
    sample_map = {str(s["sample_idx"]): s for s in unified_data["samples"]}

    human_samples = []
    for s_idx, ann in anns.items():
        overrides = ann.get("overrides", {})
        if not overrides:
            continue
        
        # Check which methods have overrides in this sample
        s_obj = sample_map.get(str(s_idx))
        if not s_obj:
            continue
        num_points = s_obj["num_ground_truth_points"]
        
        m_scores = {}
        for m in METHODS:
            vals = []
            for pt in range(1, num_points + 1):
                key = f"{m}_{pt}"
                if key in overrides:
                    vals.append(float(overrides[key]))
            if vals and len(vals) == num_points:
                m_scores[m] = np.mean(vals)
        
        # We want samples where all 3 methods were evaluated by humans
        if len(m_scores) == 3:
            human_samples.append({
                "sample_idx": s_idx,
                "annotator": ann.get("annotator", "Unknown"),
                "human_scores": m_scores,
                "llm_scores": {
                    m: {j: s_obj["methods"][m]["judges"].get(j, {}).get("average_score", None) for j in JUDGES}
                    for m in METHODS
                }
            })

    print(f"=== HUMAN EVALUATION ANALYSIS (N = {len(human_samples)} samples) ===")
    
    # 1. Average Human Scores & Coverage
    print("\n1. Average Human Scores & Coverage (out of 5.0):")
    for m in METHODS:
        scores = [s["human_scores"][m] for s in human_samples]
        avg = np.mean(scores)
        std = np.std(scores, ddof=1)
        se = std / np.sqrt(len(scores))
        cov = (avg / 5.0) * 100
        print(f"   - {m.upper():10s}: Avg Score = {avg:.3f} ± {se:.3f} (Coverage = {cov:.1f}%)")

    # 2. Pairwise Human Win Rates & Wilcoxon Signed-Rank Tests
    print("\n2. Human Preference (Pairwise Win/Tie/Loss & Statistical Significance):")
    pairs = [("memento", "react"), ("memento", "react_qr"), ("react_qr", "react")]
    for m1, m2 in pairs:
        s1 = np.array([s["human_scores"][m1] for s in human_samples])
        s2 = np.array([s["human_scores"][m2] for s in human_samples])
        diffs = s1 - s2
        
        wins = np.sum(diffs > 1e-6)
        ties = np.sum(np.abs(diffs) <= 1e-6)
        losses = np.sum(diffs < -1e-6)
        n = len(diffs)
        
        # Wilcoxon
        try:
            res = stats.wilcoxon(s1, s2)
            p_val = res.pvalue
        except Exception:
            p_val = 1.0
            
        # Effect size (Cohen's d on differences)
        d = np.mean(diffs) / np.std(diffs, ddof=1) if np.std(diffs, ddof=1) > 0 else 0.0
        
        sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "n.s."))
        
        print(f"   - {m1.upper()} vs {m2.upper()}:")
        print(f"       Win Rate = {wins/n*100:.1f}% ({wins} wins, {ties} ties, {losses} losses)")
        print(f"       Delta Mean = {np.mean(diffs):+.3f} | Cohen's d = {d:.2f} | p-value = {p_val:.4f} ({sig})")

    # 3. Human vs LLM Judge Correlation
    print("\n3. Human vs. LLM-Judge Alignment across these samples:")
    for j in JUDGES:
        all_human = []
        all_llm = []
        for s in human_samples:
            for m in METHODS:
                h_val = s["human_scores"][m]
                l_val = s["llm_scores"][m].get(j)
                if l_val is not None:
                    all_human.append(h_val)
                    all_llm.append(l_val)
        if all_human:
            r, p_r = stats.pearsonr(all_human, all_llm)
            rho, p_rho = stats.spearmanr(all_human, all_llm)
            print(f"   - Judge {j.upper():10s}: Pearson r = {r:.3f} (p={p_r:.4f}) | Spearman rho = {rho:.3f} (p={p_rho:.4f})")

if __name__ == "__main__":
    main()
