#!/usr/bin/env python3
"""
Analyze a prediction run directory by seller/customer stratification.
Also flags which sellers were seen in training (training_60samples_v4).

Usage:
    python analyze_run.py --run_dir outputs/ablation_119_craft_only
"""
import json
import os
import argparse
from collections import defaultdict

TRAINING_DIR = "outputs/training_60samples_v4"
SCORE_KEY = "normalized_score"  # inside result["summary"]


def load_training_sellers(training_dir):
    """Returns dict of seller -> count of training samples."""
    seen = defaultdict(int)
    for batch in sorted(os.listdir(training_dir)):
        batch_path = os.path.join(training_dir, batch)
        if not os.path.isdir(batch_path) or not batch.startswith("batch_"):
            continue
        for sample in os.listdir(batch_path):
            rp = os.path.join(batch_path, sample, "result.json")
            if os.path.exists(rp):
                try:
                    r = json.load(open(rp))
                    if r.get("seller"):
                        seen[r["seller"].strip()] += 1
                except Exception:
                    pass
    return seen


def load_scores(run_dir):
    """Load per-sample scores from scores.json if present, else from score_iterative_experiment."""
    scores_path = os.path.join(run_dir, "scores.json")
    if os.path.exists(scores_path):
        return json.load(open(scores_path))

    # Try to score on the fly
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from score_iterative_experiment import score_experiment
    print("No scores.json found — scoring now (this may take a few minutes)...")
    scores = score_experiment(run_dir, max_workers=50, use_result_json=True)
    # Save for next time
    with open(scores_path, "w") as f:
        json.dump(scores, f, indent=2)
    return scores


def load_sample_meta(run_dir):
    """Load seller/customer/status from result.json for each sample."""
    meta = {}
    for d in sorted(os.listdir(run_dir)):
        rp = os.path.join(run_dir, d, "result.json")
        if not os.path.exists(rp):
            continue
        try:
            r = json.load(open(rp))
        except Exception:
            continue
        meta[d] = {
            "seller": (r.get("seller") or "").strip(),
            "customer": (r.get("customer") or "").strip(),
            "status": r.get("status", "unknown"),
        }
    return meta


def mean(vals):
    return sum(vals) / len(vals) if vals else None


def fmt(v):
    return f"{v:.4f}" if v is not None else "  N/A "


def analyze(run_dir):
    print(f"\n{'='*70}")
    print(f"  Run: {run_dir}")
    print(f"{'='*70}\n")

    training_sellers = load_training_sellers(TRAINING_DIR)  # dict seller -> count
    print(f"Training sellers ({len(training_sellers)}): {sorted(training_sellers)}\n")

    scores_by_sample = load_scores(run_dir)
    meta = load_sample_meta(run_dir)

    # Merge scores + meta
    rows = []
    total = len(meta)
    no_answer = sum(1 for m in meta.values() if m["status"] == "no_answer")

    for sample_name, m in meta.items():
        score_data = scores_by_sample.get(sample_name, {})
        summary = score_data.get("summary", {})
        score = summary.get(SCORE_KEY)
        rows.append({
            "sample": sample_name,
            "seller": m["seller"],
            "customer": m["customer"],
            "status": m["status"],
            "score": score,
            "in_training": training_sellers.get(m["seller"], 0),
        })

    # ── Overall stats ──────────────────────────────────────────────────────
    scored = [r for r in rows if r["score"] is not None]
    print(f"Overall: {len(scored)}/{total} scored | {no_answer} no_answer")
    print(f"  Avg score (scored): {fmt(mean([r['score'] for r in scored]))}")
    seen_scores  = [r["score"] for r in scored if r["in_training"] > 0]
    unseen_scores = [r["score"] for r in scored if r["in_training"] == 0]
    print(f"  Seen in training  ({len(seen_scores):3d} samples): {fmt(mean(seen_scores))}")
    print(f"  Unseen in training({len(unseen_scores):3d} samples): {fmt(mean(unseen_scores))}")

    # ── Per-seller breakdown ───────────────────────────────────────────────
    by_seller = defaultdict(list)
    seller_fail = defaultdict(int)
    seller_total = defaultdict(int)
    for r in rows:
        seller_total[r["seller"]] += 1
        if r["score"] is not None:
            by_seller[r["seller"]].append(r["score"])
        else:
            seller_fail[r["seller"]] += 1

    print(f"\n{'─'*70}")
    print(f"  Per-Seller Analysis")
    print(f"{'─'*70}")
    print(f"  {'Seller':<35} {'N':>3} {'Avg':>8}  {'Train#':>6}")
    print(f"  {'─'*35} {'─'*3} {'─'*8}  {'─'*6}")

    seller_rows = []
    for seller, s_scores in by_seller.items():
        train_count = training_sellers.get(seller, 0)
        seller_rows.append((seller, s_scores, seller_fail[seller], seller_total[seller], train_count))
    seller_rows.sort(key=lambda x: mean(x[1]) or 0, reverse=True)

    for seller, s_scores, fails, tot, train_count in seller_rows:
        tag = f"{train_count:>6}" if train_count > 0 else "     0"
        print(f"  {seller:<35} {len(s_scores):>3} {fmt(mean(s_scores)):>8}  {tag}")

    # ── Sellers in training but missing from this run ──────────────────────
    run_sellers = set(r["seller"] for r in rows)
    missing_train = set(training_sellers.keys()) - run_sellers
    if missing_train:
        print(f"\n  Training sellers NOT in this test set: {sorted(missing_train)}")

    # ── Save output ────────────────────────────────────────────────────────
    out = {
        "run_dir": run_dir,
        "overall": {
            "total": total,
            "scored": len(scored),
            "no_answer": no_answer,
            "avg_score": mean([r["score"] for r in scored]),
            "seen_in_training_avg": mean(seen_scores),
            "unseen_avg": mean(unseen_scores),
        },
        "by_seller": {
            seller: {
                "n_scored": len(s_scores),
                "n_fail": seller_fail[seller],
                "avg_score": mean(s_scores),
                "in_training": train_count,
            }
            for seller, s_scores, _, _, train_count in seller_rows
        },
        "samples": rows,
    }
    out_path = os.path.join(run_dir, "analysis.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved analysis to {out_path}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True, help="Path to prediction run directory")
    args = parser.parse_args()
    analyze(args.run_dir)
