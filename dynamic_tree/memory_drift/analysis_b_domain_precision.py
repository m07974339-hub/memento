#!/usr/bin/env python3
"""Analysis B1 — domain-memory retrieval PRECISION as a function of checkpoint.

Task-suite framing (the test answers came from a near-identical sibling run, so the
119 test tasks are treated as a fixed held-out task suite). For each checkpoint we
replay MEMENTO's deterministic domain retrieval for every task, then judge how much
of the retrieved memory is relevant to / reflected in that task's final answer.

The contamination question is about PRECISION, not recall: the domain store grows
6x (325 -> 1803 facts), so a naive 'how many relevant facts' count trivially rises.
Instead we ask: of the facts RETRIEVED for a task, what fraction are relevant/used?
If precision holds flat (or rises) as the store grows, retrieval is not pulling in
accumulated noise.

Efficiency: a fact's relevance to a fixed answer is checkpoint-independent, so each
unique (sample, fact) pair is judged once and reused across all 6 checkpoints.

Caveat printed in the summary: the batch-6 point is mildly circular (the generating
memory was near-identical to batch 6); the batch 1->6 trend is the real signal.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from judge import Judge
from replay_retrieval import retrieve_domain, flatten_selected_facts, load_checkpoint_domain

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

JUDGE_SYS = "You evaluate whether retrieved memory facts are relevant to and used in an AI agent's answer. Output ONLY valid JSON."


def build_prompt(seller, customer, products, answer, facts) -> str:
    fact_lines = "\n".join(f"[{i}] {f}" for i, f in enumerate(facts))
    prod = ", ".join(products) if isinstance(products, list) else str(products)
    return f"""An AI sales-research agent answered this task:
- Seller: {seller}
- Customer: {customer}
- Product(s): {prod}

Below are memory facts that were RETRIEVED from the agent's long-term memory for this
task, followed by the agent's FINAL ANSWER (5 sales pitch points). For EACH fact judge:
- "relevant": 1 if the fact is on-topic and could plausibly help answer THIS specific
  task (right seller/product/customer context), else 0.
- "used": 1 if the fact's specific content is actually reflected in or supports a claim
  in the FINAL ANSWER, else 0. (used implies relevant.)

RETRIEVED FACTS:
{fact_lines}

FINAL ANSWER:
{answer}

Return ONLY JSON: {{"items":[{{"idx":0,"relevant":0/1,"used":0/1}}, ...]}} with exactly {len(facts)} entries."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=str(PROJECT / "outputs/training_sales_60samples_neurips5678"))
    ap.add_argument("--test_dir", default=str(PROJECT / "outputs/sales_task_119_test_cases_memento"))
    ap.add_argument("--out", default=str(HERE / "results/analysis_b_domain_precision.json"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    run_dir, test_dir = Path(args.run_dir), Path(args.test_dir)
    results = json.load(open(test_dir / "all_results.json"))
    by_idx = {r["sample_idx"]: r for r in results}

    ckpt_stores = {b: load_checkpoint_domain(run_dir / "checkpoints" / f"checkpoint_batch_{b}.json") for b in range(1, 7)}

    # ---- replay retrieval per (sample, checkpoint); collect union facts per sample ----
    # retrieved[idx][b] = list of fact strings; union[idx] = ordered unique facts
    retrieved, union = {}, {}
    for sd in sorted(test_dir.glob("sample_*")):
        si_path = sd / "sample_input.json"
        idx = int(sd.name.split("_")[1])
        if not si_path.exists() or idx not in by_idx:
            continue
        si = json.load(open(si_path))
        seller = si.get("seller_company", "")
        products = si.get("products", [])
        industry = si.get("industry", "")
        retrieved[idx] = {}
        seen = {}
        for b in range(1, 7):
            sel, _ = retrieve_domain(ckpt_stores[b], seller, products, industry)
            facts = [f["fact"] for f in flatten_selected_facts(sel)]
            retrieved[idx][b] = facts
            for f in facts:
                if f not in seen:
                    seen[f] = len(seen)
        union[idx] = list(seen.keys())

    # ---- judge each sample's union facts once ----
    judge = Judge(cache_dir=HERE / "results/cache", system_prompt=JUDGE_SYS, max_workers=args.workers)
    idxs = [i for i in sorted(union) if union[i]]
    prompts = []
    for i in idxs:
        r = by_idx[i]
        prompts.append(build_prompt(r.get("seller", ""), r.get("customer", ""),
                                    r.get("products", []), r.get("answer", ""), union[i]))
    print(f"Judging {len(prompts)} samples with >=1 retrieved fact (union facts each)...")
    raws = judge.map(prompts, desc="analysis_b1")

    # fact -> {relevant, used} per sample
    verdict = {}  # idx -> {fact: (relevant, used)}
    for i, raw in zip(idxs, raws):
        d = {}
        entries = (raw or {}).get("items", []) if isinstance(raw, dict) else []
        by_j = {e.get("idx"): e for e in entries if isinstance(e, dict)}
        for j, f in enumerate(union[i]):
            e = by_j.get(j) or {}
            rel = int(e.get("relevant", 0) or 0)
            used = int(e.get("used", 0) or 0)
            d[f] = (rel, max(used and rel, used))  # used implies relevant in report
        verdict[i] = d

    # ---- aggregate precision per checkpoint ----
    out = {"run_dir": str(run_dir), "test_dir": str(test_dir),
           "note": "batch-6 point is mildly circular (near-identical sibling memory generated the answers); the 1->6 trend is the signal.",
           "per_checkpoint": {}, "trends": {}}
    for b in range(1, 7):
        per_sample_rel, per_sample_used, retr_counts = [], [], []
        n_with = 0
        for i in idxs:
            facts = retrieved[i][b]
            retr_counts.append(len(facts))
            if not facts:
                continue
            n_with += 1
            rels = [verdict[i].get(f, (0, 0))[0] for f in facts]
            useds = [verdict[i].get(f, (0, 0))[1] for f in facts]
            per_sample_rel.append(sum(rels) / len(rels))
            per_sample_used.append(sum(useds) / len(useds))

        def m(xs):
            return round(sum(xs) / len(xs), 3) if xs else None
        out["per_checkpoint"][b] = {
            "n_samples_with_retrieval": n_with,
            "mean_precision_relevant": m(per_sample_rel),
            "mean_precision_used": m(per_sample_used),
            "mean_facts_retrieved_per_sample": round(sum(retr_counts) / len(retr_counts), 2) if retr_counts else 0,
            "total_facts_retrieved": sum(retr_counts),
        }

    out["trends"] = {
        "mean_precision_relevant": [out["per_checkpoint"][b]["mean_precision_relevant"] for b in range(1, 7)],
        "mean_precision_used": [out["per_checkpoint"][b]["mean_precision_used"] for b in range(1, 7)],
        "mean_facts_retrieved_per_sample": [out["per_checkpoint"][b]["mean_facts_retrieved_per_sample"] for b in range(1, 7)],
        "n_samples_with_retrieval": [out["per_checkpoint"][b]["n_samples_with_retrieval"] for b in range(1, 7)],
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out}")
    print(json.dumps(out["trends"], indent=2))


if __name__ == "__main__":
    main()
