#!/usr/bin/env python3
"""
Analyze the original study (human_eval_judge.json) to calculate:
- Human vs. LLM Judge Pearson correlation (r) and Spearman rank correlation (rho)
- Pairwise preference agreement between human annotators and LLM judge
"""

import json
from pathlib import Path
import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
ORIGINAL_FILE = SCRIPT_DIR / "annotation_ui" / "human_eval_judge.json"

def main():
    if not ORIGINAL_FILE.exists():
        print("human_eval_judge.json not found!")
        return

    with open(ORIGINAL_FILE, encoding="utf-8") as f:
        data = json.load(f)

    agents = ["storm", "odr", "qwen", "azure"]
    human_means = []
    llm_means = []
    
    sample_details = []

    for s_idx, s in enumerate(data):
        h_anns = s.get("human_annotations", [])
        l_evals = s.get("llm_evaluations", {})
        
        s_human_scores = {}
        s_llm_scores = {}
        
        for ag in agents:
            # Average across annotators and points for this agent
            ag_vals = []
            for ann in h_anns:
                sc_map = ann.get("scores_by_agent", {}).get(ag, {})
                for pt_id, pt_data in sc_map.items():
                    if isinstance(pt_data, dict) and "score" in pt_data and pt_data["score"] is not None:
                        ag_vals.append(float(pt_data["score"]))
                    elif isinstance(pt_data, (int, float)):
                        ag_vals.append(float(pt_data))
            if ag_vals and ag in l_evals and isinstance(l_evals[ag], list):
                h_mean = np.mean(ag_vals)
                l_vals = [float(pt["score"]) for pt in l_evals[ag] if "score" in pt and pt["score"] is not None]
                if l_vals:
                    l_mean = np.mean(l_vals)
                    s_human_scores[ag] = h_mean
                    s_llm_scores[ag] = l_mean
                    human_means.append(h_mean)
                    llm_means.append(l_mean)
        
        sample_details.append({
            "sample_idx": s_idx,
            "human_scores": s_human_scores,
            "llm_scores": s_llm_scores
        })

    print(f"=== ORIGINAL STUDY ANALYSIS (N = {len(human_means)} agent-sample pairs across {len(data)} samples) ===")
    
    r, p_r = stats.pearsonr(human_means, llm_means)
    rho, p_rho = stats.spearmanr(human_means, llm_means)
    print(f"\n1. Global Correlation across all {len(human_means)} evaluations:")
    print(f"   - Pearson r      : {r:.4f} (p = {p_r:.2e})")
    print(f"   - Spearman rho   : {rho:.4f} (p = {p_rho:.2e})")

    # Pairwise preference agreement
    agreements = 0
    total_pairs = 0
    for s in sample_details:
        h = s["human_scores"]
        l = s["llm_scores"]
        for i in range(len(agents)):
            for j in range(i+1, len(agents)):
                a1, a2 = agents[i], agents[j]
                if a1 in h and a2 in h and a1 in l and a2 in l:
                    h_diff = h[a1] - h[a2]
                    l_diff = l[a1] - l[a2]
                    # If both agree on winner or both tie
                    if (h_diff > 1e-6 and l_diff > 1e-6) or (h_diff < -1e-6 and l_diff < -1e-6) or (abs(h_diff) <= 1e-6 and abs(l_diff) <= 1e-6):
                        agreements += 1
                    total_pairs += 1

    print(f"\n2. Pairwise Preference Agreement:")
    print(f"   - Agreement rate : {agreements/total_pairs*100:.2f}% ({agreements}/{total_pairs} pairwise comparisons)")

if __name__ == "__main__":
    main()
