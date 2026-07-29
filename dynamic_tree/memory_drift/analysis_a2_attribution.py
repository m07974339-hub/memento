#!/usr/bin/env python3
"""Analysis A2 — answer/tree-grounded attribution of each batch's INCREMENTS.

Directly tests the claim "later batches increase in quality because their memory is
used more in the final outputs". Everything here is scored against the final ANSWERS
(declarative) or the final QUESTION TREES (procedural), not an intrinsic rubric.

DOMAIN (declarative -> final answers): reuse B's cached (relevant/used) judgments and
re-aggregate them by the batch in which each fact was FIRST added. Free (cache hits).

CRAFT (procedural -> question trees): for each craft strategy, attributed to its
first-added batch, a GPT-4o judge decides in how many of a fixed sample of real
question trees the strategy's guidance is evidenced (how the sub-questions are chosen).

Same task-suite caveat as B: the outputs came from a near-identical sibling run, so
this measures how much each batch's learned content appears in a fixed reference set
of good answers/decompositions; the batch 1->6 trend is the signal.
"""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

import analysis_a_increments as A
from analysis_b_domain_precision import build_prompt as b_build_prompt, JUDGE_SYS as B_SYS
from replay_retrieval import retrieve_domain, flatten_selected_facts, load_checkpoint_domain
from judge import Judge

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
TREE_SYS = "You judge whether a research strategy is evidenced in how a question is decomposed. Output ONLY valid JSON."


# ─────────────────────────── DOMAIN → ANSWERS (free) ───────────────────────────
def domain_attribution(run_dir: Path, test_dir: Path, judge: Judge) -> dict:
    results = json.load(open(test_dir / "all_results.json"))
    by_idx = {r["sample_idx"]: r for r in results}
    ck = {b: A.load_ckpt(run_dir, b) for b in range(1, 7)}
    stores = {b: ck[b]["domain_store"] for b in range(1, 7)}

    # first-added batch per fact text
    first_added, seen = {}, set()
    for b in range(1, 7):
        for item in A.domain_facts(ck[b]).values():
            fs = item["fact"]
            if fs not in seen:
                seen.add(fs)
                first_added[fs] = b

    # reproduce B's union + cached verdicts exactly
    retrieved, union = {}, {}
    for sd in sorted(test_dir.glob("sample_*")):
        si_path = sd / "sample_input.json"
        idx = int(sd.name.split("_")[1])
        if not si_path.exists() or idx not in by_idx:
            continue
        si = json.load(open(si_path))
        seller, products, industry = si.get("seller_company", ""), si.get("products", []), si.get("industry", "")
        retrieved[idx], ordered = {}, {}
        for b in range(1, 7):
            sel, _ = retrieve_domain(stores[b], seller, products, industry)
            facts = [f["fact"] for f in flatten_selected_facts(sel)]
            retrieved[idx][b] = facts
            for f in facts:
                ordered.setdefault(f, len(ordered))
        union[idx] = list(ordered.keys())

    idxs = [i for i in sorted(union) if union[i]]
    prompts = [b_build_prompt(by_idx[i].get("seller", ""), by_idx[i].get("customer", ""),
                              by_idx[i].get("products", []), by_idx[i].get("answer", ""), union[i]) for i in idxs]
    raws = judge.map(prompts, desc="a2_domain(cached)")

    # per (sample, fact) verdict -> attribute to first-added batch
    batch_rel = {b: [] for b in range(1, 7)}
    batch_used = {b: [] for b in range(1, 7)}
    for i, raw in zip(idxs, raws):
        by_j = {e.get("idx"): e for e in ((raw or {}).get("items", []) if isinstance(raw, dict) else []) if isinstance(e, dict)}
        for j, f in enumerate(union[i]):
            e = by_j.get(j) or {}
            rel = int(e.get("relevant", 0) or 0)
            used = int(e.get("used", 0) or 0)
            b = first_added.get(f)
            if b:
                batch_rel[b].append(rel)
                batch_used[b].append(min(used, 1))

    def mean(xs):
        return round(sum(xs) / len(xs), 3) if xs else None
    per_batch = {b: {"n_retrieved_fact_instances": len(batch_rel[b]),
                     "attribution_relevant": mean(batch_rel[b]),
                     "attribution_used": mean(batch_used[b])} for b in range(1, 7)}
    return {
        "per_batch": per_batch,
        "trends": {
            "attribution_relevant": [per_batch[b]["attribution_relevant"] for b in range(1, 7)],
            "attribution_used": [per_batch[b]["attribution_used"] for b in range(1, 7)],
            "n_retrieved_fact_instances": [per_batch[b]["n_retrieved_fact_instances"] for b in range(1, 7)],
        },
    }


# ─────────────────────────── CRAFT → QUESTION TREES ───────────────────────────
def sample_trees(test_dir: Path, k: int, max_subq: int = 15) -> list[dict]:
    results = json.load(open(test_dir / "all_results.json"))
    trees = []
    for r in results:
        qt = r.get("question_tree") or {}
        if not isinstance(qt, dict) or not qt:
            continue
        root = next(iter(qt))
        subqs = qt[root]
        if not isinstance(subqs, list):
            continue
        subqs = [str(s)[:160] for s in subqs if isinstance(s, str)][:max_subq]
        if len(subqs) >= 4:
            trees.append({"idx": r["sample_idx"], "seller": r.get("seller", ""),
                          "customer": r.get("customer", ""), "subqs": subqs})
    # spread deterministically across the suite
    if len(trees) > k:
        step = len(trees) / k
        trees = [trees[int(i * step)] for i in range(k)]
    return trees


def first_added_craft(ck: dict) -> list[dict]:
    """Unique craft strategy blocks -> earliest batch, fuzzy-deduped."""
    seen_norm, out = [], []
    for b in range(1, 7):
        for blk in A.craft_blocks(ck[b]):
            qn = A.norm(blk["text"])
            sm = difflib.SequenceMatcher()
            sm.set_seq2(qn)
            dup = False
            for sn in seen_norm:
                sm.set_seq1(sn)
                if sm.quick_ratio() < 0.75:
                    continue
                if sm.ratio() >= 0.75:
                    dup = True
                    break
            if not dup:
                seen_norm.append(qn)
                out.append({"text": blk["text"], "first_batch": b})
    return out


def build_tree_prompt(trees: list[dict], strategies: list[str]) -> str:
    tree_lines = []
    for t, tr in enumerate(trees):
        qs = "\n".join(f"    - {s}" for s in tr["subqs"])
        tree_lines.append(f"[T{t}] ({tr['seller']} -> {tr['customer']})\n{qs}")
    strat_lines = "\n".join(f"[{i}] {s}" for i, s in enumerate(strategies))
    return f"""MEMENTO decomposes a sales-research request into sub-questions (a 'question tree').
Below are {len(trees)} real question trees (their sub-questions), then learned research
'craft' strategies. For EACH strategy, list the tree ids in which its guidance is
EVIDENCED — the sub-questions were chosen/phrased in a way that reflects the strategy
(e.g. "research the customer's incumbent vendors" is evidenced if a sub-question asks
about current/incumbent providers; "map the buying committee" if a sub-question asks
about decision-makers/stakeholders). A strategy about answer-writing, web-scraping, or
live sales outreach that would NOT surface in question phrasing should get few or none.

QUESTION TREES:
{chr(10).join(tree_lines)}

STRATEGIES:
{strat_lines}

Return ONLY JSON: {{"items":[{{"idx":0,"evidenced_tree_ids":[...]}}, ...]}} with exactly {len(strategies)} entries."""


def craft_attribution(run_dir: Path, test_dir: Path, judge: Judge, k_trees: int, chunk: int) -> dict:
    ck = {b: A.load_ckpt(run_dir, b) for b in range(1, 7)}
    trees = sample_trees(test_dir, k_trees)
    strategies = first_added_craft(ck)
    print(f"  craft: {len(strategies)} unique strategies vs {len(trees)} sampled trees")

    texts = [s["text"] for s in strategies]
    prompts, spans = [], []
    for s in range(0, len(texts), chunk):
        grp = texts[s:s + chunk]
        prompts.append(build_tree_prompt(trees, grp))
        spans.append((s, len(grp)))
    raws = judge.map(prompts, desc="a2_craft_tree")

    counts = [None] * len(texts)
    for (s, n), raw in zip(spans, raws):
        by_j = {e.get("idx"): e for e in ((raw or {}).get("items", []) if isinstance(raw, dict) else []) if isinstance(e, dict)}
        for j in range(n):
            e = by_j.get(j) or {}
            ids = e.get("evidenced_tree_ids") or []
            counts[s + j] = len([x for x in ids if isinstance(x, int)]) if isinstance(ids, list) else 0

    batch_cov = {b: [] for b in range(1, 7)}
    for st, c in zip(strategies, counts):
        if c is not None:
            batch_cov[st["first_batch"]].append(c / max(len(trees), 1))

    def mean(xs):
        return round(sum(xs) / len(xs), 3) if xs else None
    per_batch = {b: {"n_strategies_first_added": len(batch_cov[b]),
                     "mean_tree_coverage": mean(batch_cov[b])} for b in range(1, 7)}
    return {
        "k_trees": len(trees),
        "per_batch": per_batch,
        "trends": {
            "mean_tree_coverage": [per_batch[b]["mean_tree_coverage"] for b in range(1, 7)],
            "n_strategies_first_added": [per_batch[b]["n_strategies_first_added"] for b in range(1, 7)],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=str(PROJECT / "outputs/training_sales_60samples_neurips5678"))
    ap.add_argument("--test_dir", default=str(PROJECT / "outputs/sales_task_119_test_cases_memento"))
    ap.add_argument("--out", default=str(HERE / "results/analysis_a2_attribution.json"))
    ap.add_argument("--k_trees", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    run_dir, test_dir = Path(args.run_dir), Path(args.test_dir)
    jd = Judge(cache_dir=HERE / "results/cache", system_prompt=B_SYS, max_workers=args.workers)
    print("DOMAIN -> answers (reusing cached B judgments)...")
    dom = domain_attribution(run_dir, test_dir, jd)

    jt = Judge(cache_dir=HERE / "results/cache", system_prompt=TREE_SYS, max_workers=args.workers)
    print("CRAFT -> question trees...")
    craft = craft_attribution(run_dir, test_dir, jt, args.k_trees, args.chunk)

    out = {
        "run_dir": str(run_dir), "test_dir": str(test_dir),
        "note": "Answer/tree-grounded attribution of per-batch increments. Task-suite framing: outputs came from a near-identical sibling run; the 1->6 trend is the signal.",
        "domain_to_answers": dom,
        "craft_to_question_trees": craft,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print("\n=== DOMAIN -> answers (attribution of facts by first-added batch) ===")
    print(json.dumps(dom["trends"], indent=2))
    print("\n=== CRAFT -> question trees (coverage of strategies by first-added batch) ===")
    print(json.dumps(craft["trends"], indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
