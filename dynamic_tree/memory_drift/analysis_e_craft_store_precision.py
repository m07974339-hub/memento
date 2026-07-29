#!/usr/bin/env python3
"""Analysis E — craft-store PRECISION vs checkpoint (the B-analogue for procedural memory).

B showed declarative-store precision holds as the store grows. This asks the same of the
consolidated craft store: as it churns/grows across batches, does the fraction of noise
stay low and mean quality stay flat? Size-controlled (a rate), so not confounded by growth.

Free: every craft block was already judged in Analysis A (at its first appearance) and those
GPT-4o calls are cached, so we reproduce A's exact judging (cache hits) to recover per-item
scores, then aggregate them over each checkpoint's FULL craft store.
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
from pathlib import Path

import analysis_a_increments as A
from judge import Judge

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def rebuild_scores(run_dir: Path, judge: Judge):
    """Judge every unique craft block once, deterministically -> {norm(text): score}.

    Self-contained (does not depend on A's hash-randomized catalog order); uses A's exact
    intrinsic rubric. Deterministic sorted order => stable prompts => stable cache across reruns.
    """
    ck = {b: A.load_ckpt(run_dir, b) for b in range(1, 7)}

    # union of all craft blocks ever present, dedup by normalized text, sorted for determinism
    uniq = {}
    for b in range(1, 7):
        for blk in A.craft_blocks(ck[b]):
            uniq.setdefault(A.norm(blk["text"]), blk["text"])
    ordered = sorted(uniq.items())  # (norm, text)
    items = [dict(text=t, kind_label="strategy/fact") for _, t in ordered]
    print(f"  judging {len(items)} unique craft blocks (deterministic order)...")
    scores = A.judge_items(judge, items, chunk=10, desc="E_craft_precision")

    craft_score = {norm: sc for (norm, _), sc in zip(ordered, scores) if sc is not None}
    return ck, craft_score


def lookup(norm_text: str, craft_score: dict, keys_norm: list[str]):
    sc = craft_score.get(norm_text)
    if sc is not None:
        return sc
    # reworded block -> nearest scored block
    sm = difflib.SequenceMatcher()
    sm.set_seq2(norm_text)
    best_r, best_k = 0.0, None
    for kn in keys_norm:
        sm.set_seq1(kn)
        if sm.quick_ratio() < best_r:
            continue
        r = sm.ratio()
        if r > best_r:
            best_r, best_k = r, kn
    return craft_score.get(best_k) if best_r >= 0.7 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=str(PROJECT / "outputs/training_sales_60samples_neurips5678"))
    ap.add_argument("--out", default=str(HERE / "results/analysis_e_craft_store_precision.json"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)

    judge = Judge(cache_dir=HERE / "results/cache", system_prompt=A.JUDGE_SYS, max_workers=args.workers)
    ck, craft_score = rebuild_scores(run_dir, judge)
    keys_norm = list(craft_score.keys())

    per_batch = {}
    for b in range(1, 7):
        blocks = A.craft_blocks(ck[b])
        qs, noise, matched = [], [], 0
        for blk in blocks:
            sc = lookup(A.norm(blk["text"]), craft_score, keys_norm)
            if sc is None:
                continue
            matched += 1
            if sc.get("quality") is not None:
                qs.append(float(sc["quality"]))
            noise.append(1 if sc.get("is_noise") else 0)
        per_batch[b] = {
            "n_blocks": len(blocks),
            "n_scored": matched,
            "mean_quality": round(sum(qs) / len(qs), 3) if qs else None,
            "pct_noise": round(sum(noise) / len(noise), 3) if noise else None,
        }

    out = {
        "run_dir": str(run_dir),
        "note": "Full craft-store precision per checkpoint (B-analogue for procedural memory). Scores reused from Analysis A (cached). Near-ceiling judge -> low discrimination, but the point is %noise stays ~0 as the store churns/grows.",
        "per_batch": per_batch,
        "trends": {
            "n_blocks": [per_batch[b]["n_blocks"] for b in range(1, 7)],
            "mean_quality": [per_batch[b]["mean_quality"] for b in range(1, 7)],
            "pct_noise": [per_batch[b]["pct_noise"] for b in range(1, 7)],
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out["trends"], indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
