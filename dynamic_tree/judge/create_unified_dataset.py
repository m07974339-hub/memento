#!/usr/bin/env python3
"""
Create a unified JSON evaluation dataset containing:
- Ground truth pitches and metadata for all 119 samples
- Individual method outputs (Memento, React, React+QR)
- Individual judge evaluations and scores (Qwen, GPT-5-mini, GPT-4o-mini)
- Pairwise method comparisons and win/tie/loss outcomes per sample
- Human annotations and overrides (from annotation_ui/annotations.json)
- Summary statistics for both the 59 common non-empty test set and all 119 samples
"""

import json
from pathlib import Path

# Setup paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
EVAL_DIR = SCRIPT_DIR / "eval_results"
ANNOTATIONS_FILE = SCRIPT_DIR / "annotation_ui" / "annotations.json"
OUTPUT_FILE = EVAL_DIR / "unified_evaluation_dataset.json"

METHODS = ["memento", "react", "react_qr"]
JUDGES = ["qwen", "gpt5mini", "gpt4omini"]

def main():
    print("Building unified evaluation dataset...")
    
    # 1. Load ground truth
    gt_path = PROJECT_DIR / "data" / "ground_truth_as_train_set_minus_6_months_remaining_119_seed42_complement.json"
    with open(gt_path, encoding="utf-8") as f:
        gt_data = json.load(f)
        
    # 2. Load human annotations if available
    human_anns = {}
    if ANNOTATIONS_FILE.exists():
        try:
            with open(ANNOTATIONS_FILE, encoding="utf-8") as f:
                human_anns = json.load(f)
        except Exception as e:
            print(f"Warning: could not load human annotations: {e}")

    # 3. Load all scored method JSONs
    method_scores = {m: {j: {} for j in JUDGES} for m in METHODS}
    for m in METHODS:
        for j in JUDGES:
            p = EVAL_DIR / f"{m}_{j}_scores.json"
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    data = json.load(f)
                    for sample in data.get("samples", []):
                        idx = sample.get("sample_idx", -1)
                        method_scores[m][j][idx] = sample
                        
    # 4. Build sample objects
    samples_list = []
    for i, gt_item in enumerate(gt_data):
        gt_points = gt_item.get("ground_truth_pitch", {}).get("Value_Proposition", [])
        num_points = len(gt_points)
        
        sample_obj = {
            "sample_idx": i,
            "seller_company": gt_item.get("seller_company", ""),
            "customer_company": gt_item.get("customer_company", ""),
            "products": gt_item.get("products", []),
            "ground_truth_points": gt_points,
            "num_ground_truth_points": num_points,
            "methods": {},
            "pairwise_comparisons": {},
            "human_annotations": {}
        }
        
        # Add methods
        all_non_empty = True
        react_scores = []
        
        for m in METHODS:
            sample_obj["methods"][m] = {
                "candidate_text": "",
                "empty_prediction": False,
                "judges": {}
            }
            # Check candidate text from first available judge record
            for j in JUDGES:
                rec = method_scores[m][j].get(i)
                if rec:
                    sample_obj["methods"][m]["candidate_text"] = rec.get("candidate_text", "")
                    sample_obj["methods"][m]["empty_prediction"] = rec.get("empty_prediction", False)
                    if rec.get("empty_prediction", False):
                        all_non_empty = False
                    
                    if rec.get("error") is None:
                        avg_score = rec.get("summary", {}).get("average_score", 0.0)
                        sample_obj["methods"][m]["judges"][j] = {
                            "average_score": avg_score,
                            "coverage_percentage": round((avg_score / 5.0) * 100.0, 2),
                            "evaluations": rec.get("evaluation", {}).get("evaluations", [])
                        }
                        if m == "react":
                            react_scores.append(avg_score)
                    else:
                        sample_obj["methods"][m]["judges"][j] = {
                            "error": rec.get("error")
                        }
                else:
                    all_non_empty = False
                    
        sample_obj["in_common_59"] = all_non_empty
        sample_obj["react_baseline_avg_score"] = round(sum(react_scores)/len(react_scores), 4) if react_scores else 0.0

        # Pairwise comparisons across methods for each judge
        pairs = [("memento", "react"), ("memento", "react_qr"), ("react_qr", "react")]
        for m1, m2 in pairs:
            pair_key = f"{m1}_vs_{m2}"
            sample_obj["pairwise_comparisons"][pair_key] = {}
            for j in JUDGES:
                j1 = sample_obj["methods"][m1]["judges"].get(j, {})
                j2 = sample_obj["methods"][m2]["judges"].get(j, {})
                if "average_score" in j1 and "average_score" in j2:
                    s1 = j1["average_score"]
                    s2 = j2["average_score"]
                    diff = round(s1 - s2, 4)
                    winner = m1 if diff > 1e-6 else (m2 if diff < -1e-6 else "tie")
                    sample_obj["pairwise_comparisons"][pair_key][j] = {
                        f"{m1}_score": s1,
                        f"{m2}_score": s2,
                        "score_diff": diff,
                        "winner": winner
                    }

        # Human annotations
        str_idx = str(i)
        if str_idx in human_anns:
            ann = human_anns[str_idx]
            overrides = ann.get("overrides", {})
            sample_obj["human_annotations"] = {
                "annotator": ann.get("annotator", ""),
                "completed": ann.get("completed", False),
                "flagged": ann.get("flagged", False),
                "notes": ann.get("notes", ""),
                "overrides": overrides
            }
            # Calculate human method averages if available
            method_human_scores = {}
            for m in METHODS:
                m_vals = []
                for pt_id in range(1, num_points + 1):
                    key = f"{m}_{pt_id}"
                    if key in overrides:
                        m_vals.append(float(overrides[key]))
                if m_vals:
                    method_human_scores[m] = round(sum(m_vals)/len(m_vals), 4)
            if method_human_scores:
                sample_obj["human_annotations"]["method_averages"] = method_human_scores

        samples_list.append(sample_obj)

    # Sort common 59 samples by descending react_baseline_avg_score and assign rank
    common_59_sorted = sorted([s for s in samples_list if s["in_common_59"]], key=lambda x: x["react_baseline_avg_score"], reverse=True)
    rank_map = {s["sample_idx"]: rank+1 for rank, s in enumerate(common_59_sorted)}
    for s in samples_list:
        s["rank_in_common_59"] = rank_map.get(s["sample_idx"], None)

    # 5. Compute summary statistics
    def compute_stats(sample_subset):
        stats = {
            "num_samples": len(sample_subset),
            "methods": {m: {} for m in METHODS},
            "pairwise_win_rates": {}
        }
        for m in METHODS:
            for j in JUDGES:
                scores = [s["methods"][m]["judges"].get(j, {}).get("average_score", 0.0) for s in sample_subset if "average_score" in s["methods"][m]["judges"].get(j, {})]
                avg = round(sum(scores)/len(scores), 4) if scores else 0.0
                stats["methods"][m][j] = {
                    "average_score": avg,
                    "average_coverage": round((avg / 5.0) * 100.0, 2)
                }
        pairs = [("memento", "react"), ("memento", "react_qr"), ("react_qr", "react")]
        for m1, m2 in pairs:
            pair_key = f"{m1}_vs_{m2}"
            stats["pairwise_win_rates"][pair_key] = {}
            for j in JUDGES:
                wins = 0
                ties = 0
                losses = 0
                for s in sample_subset:
                    res = s.get("pairwise_comparisons", {}).get(pair_key, {}).get(j)
                    if res:
                        if res["winner"] == m1:
                            wins += 1
                        elif res["winner"] == "tie":
                            ties += 1
                        else:
                            losses += 1
                total = wins + ties + losses
                stats["pairwise_win_rates"][pair_key][j] = {
                    f"{m1}_win_rate": round(wins/total*100, 2) if total else 0.0,
                    "tie_rate": round(ties/total*100, 2) if total else 0.0,
                    f"{m2}_win_rate": round(losses/total*100, 2) if total else 0.0,
                    "counts": {"wins": wins, "ties": ties, "losses": losses}
                }
        return stats

    unified_data = {
        "metadata": {
            "title": "Unified Evaluation Dataset for Memento vs. React & React+QR",
            "total_samples": len(samples_list),
            "common_non_empty_samples": len(common_59_sorted),
            "methods": METHODS,
            "judges": JUDGES,
            "sorted_order_note": "Samples in common_59 are ranked by descending React baseline average score."
        },
        "summary_statistics": {
            "common_59_subset": compute_stats(common_59_sorted),
            "all_119_samples": compute_stats(samples_list)
        },
        "samples": samples_list
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(unified_data, f, indent=2, ensure_ascii=False)
        
    print(f"✓ Unified evaluation dataset saved to: {OUTPUT_FILE}")
    print(f"  Total samples: {len(samples_list)}")
    print(f"  Common 59 samples: {len(common_59_sorted)}")
    print(f"  File size: {OUTPUT_FILE.stat().st_size / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    main()
