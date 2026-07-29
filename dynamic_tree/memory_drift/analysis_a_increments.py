#!/usr/bin/env python3
"""Analysis A — intrinsic quality of each checkpoint's memory INCREMENTS.

Core test of "many updates don't add noise / don't drift":

  DOMAIN (declarative, append-only): for each batch, judge the *newly added* facts.
  CRAFT  (procedural, consolidated):  fuzzy-align consecutive checkpoints into
         added / removed / retained; judge the *added* AND *removed* blocks.

The judge is blind to batch index and to whether a block was added or removed
(items are shuffled and stripped of provenance), so scores are unbiased.

Claim supported iff:
  - added-item quality stays flat/rising and %noise stays low across batches, and
  - for craft, removed-item quality <= added/retained quality
    (we prune junk, not load-bearing strategies).
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
import re
from pathlib import Path

from judge import Judge

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

TASK_CONTEXT = (
    "MEMENTO is a memory-augmented agent for B2B sales-prospect research: given a seller, "
    "a customer company, and product(s), it researches the web and produces targeted, "
    "fact-grounded sales pitch points. Its long-term memory stores two things that should "
    "help FUTURE research tasks: (1) DECLARATIVE facts about sellers/products/industries, "
    "and (2) PROCEDURAL 'craft' strategies about how to research and construct pitches. "
    "A high-quality memory item is on-topic, specific, verifiable/actionable, and sound. "
    "A low-quality ('noise') item is vague boilerplate, off-topic scraped junk, an internal "
    "artifact, self-contradictory, or otherwise not useful to a future sales-research task."
)

JUDGE_SYS = "You are a meticulous evaluator of an AI agent's learned memory. Output ONLY valid JSON."


def load_ckpt(run_dir: Path, b: int) -> dict:
    return json.load(open(run_dir / "checkpoints" / f"checkpoint_batch_{b}.json"))


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "").lower().strip())


# ── domain facts ──
def domain_facts(ckpt: dict) -> dict:
    """(category, entity, fact) -> fact text, with render filter not applied (judge sees all)."""
    out = {}
    for cat, bucket in ckpt["domain_store"].items():
        for ent, facts in bucket.items():
            for f in facts or []:
                out[(cat, ent, norm(f))] = {"category": cat, "entity": ent, "fact": f.strip()}
    return out


# ── craft blocks ──
def craft_blocks(ckpt: dict) -> list[dict]:
    """Split craft_knowledge into Strategy:/Fact: blocks."""
    ck = ckpt["craft_knowledge"] or ""
    parts = re.split(r"(?m)^(?=(?:Strategy|Fact)\s*:)", ck)
    blocks = []
    for p in parts:
        p = p.strip()
        if p.startswith("Strategy:"):
            blocks.append({"type": "strategy", "text": p})
        elif p.startswith("Fact:"):
            blocks.append({"type": "fact", "text": p})
    return blocks


def align_craft(prev: list[dict], cur: list[dict], thresh: float = 0.75):
    """Align by text; return (added, removed) block lists.

    Two-stage for speed: (1) drop exact (normalized) matches — the bulk of retained
    blocks; (2) fuzzy-match only the small residuals to catch rewordings, using
    quick_ratio() as a cheap prefilter before the O(n*m) ratio().
    Reworded blocks (ratio >= thresh) count as retained, not churn.
    """
    prev_norm = {norm(b["text"]) for b in prev}
    cur_norm = {norm(b["text"]) for b in cur}

    add_cand = [b for b in cur if norm(b["text"]) not in prev_norm]
    rem_cand = [b for b in prev if norm(b["text"]) not in cur_norm]

    rem_texts = [norm(b["text"]) for b in rem_cand]
    matched_rem = set()
    added = []
    for a in add_cand:
        qa = norm(a["text"])
        sm = difflib.SequenceMatcher()
        sm.set_seq2(qa)
        best_r, best_j = 0.0, -1
        for j, rt in enumerate(rem_texts):
            if j in matched_rem:
                continue
            sm.set_seq1(rt)
            if sm.quick_ratio() < thresh:  # cheap upper bound
                continue
            r = sm.ratio()
            if r > best_r:
                best_r, best_j = r, j
        if best_r >= thresh and best_j >= 0:
            matched_rem.add(best_j)  # reworded -> retained on both sides
        else:
            added.append(a)
    removed = [b for j, b in enumerate(rem_cand) if j not in matched_rem]
    return added, removed


# ── judging ──
def build_prompt(items: list[dict]) -> str:
    lines = []
    for i, it in enumerate(items):
        text = it["fact"] if "fact" in it else it["text"]
        lines.append(f"[{i}] ({it.get('kind_label','item')}) {text}")
    body = "\n".join(lines)
    return f"""{TASK_CONTEXT}

Below are {len(items)} candidate memory items (facts or strategies) that were written into
the agent's long-term memory. Rate EACH item independently on its intrinsic quality as a
memory entry for future sales-research tasks. Do not compare items to each other.

For each item return:
- "relevance": 0 (off-topic/useless), 1 (loosely useful), 2 (clearly useful to sales research)
- "specificity": 0 (vague boilerplate/platitude), 1 (somewhat concrete), 2 (specific, verifiable, actionable)
- "soundness": 0 (incoherent/self-contradictory/nonsense), 1 (plausible), 2 (clearly sound)
- "is_noise": true if this is junk that should NOT be in memory (scraped boilerplate, internal
  artifact, off-topic, meaningless), else false
- "quality": overall 1 (pure noise) to 5 (excellent memory item)

ITEMS:
{body}

Return ONLY JSON: {{"items": [{{"idx": 0, "relevance": .., "specificity": .., "soundness": .., "is_noise": bool, "quality": ..}}, ...]}} with exactly {len(items)} entries."""


def judge_items(judge: Judge, items: list[dict], chunk: int, desc: str) -> list[dict]:
    prompts, spans = [], []
    for s in range(0, len(items), chunk):
        group = items[s:s + chunk]
        prompts.append(build_prompt(group))
        spans.append((s, len(group)))
    raws = judge.map(prompts, desc=desc)
    scores = [None] * len(items)
    for (s, n), raw in zip(spans, raws):
        entries = (raw or {}).get("items", []) if isinstance(raw, dict) else []
        by_idx = {e.get("idx"): e for e in entries if isinstance(e, dict)}
        for j in range(n):
            e = by_idx.get(j)
            if e:
                scores[s + j] = e
    return scores


def summarize(items: list[dict], scores: list[dict]) -> dict:
    valid = [(it, sc) for it, sc in zip(items, scores) if sc]
    n = len(valid)
    if n == 0:
        return {"n": 0}
    def mean(key):
        vals = [float(sc.get(key, 0)) for _, sc in valid if sc.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None
    noise = sum(1 for _, sc in valid if sc.get("is_noise")) / n
    return {
        "n": n, "n_missing": len(items) - n,
        "quality": mean("quality"), "relevance": mean("relevance"),
        "specificity": mean("specificity"), "soundness": mean("soundness"),
        "pct_noise": round(noise, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=str(PROJECT / "outputs/training_sales_60samples_neurips5678"))
    ap.add_argument("--out", default=str(HERE / "results/analysis_a_increments.json"))
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    judge = Judge(cache_dir=HERE / "results/cache", system_prompt=JUDGE_SYS, max_workers=args.workers)

    ckpts = {b: load_ckpt(run_dir, b) for b in range(1, 7)}

    # ---- assemble increments ----
    # DOMAIN: batch1 = all; batch k = newly-added facts
    domain_inc = {}  # batch -> list of items
    prev_keys = set()
    for b in range(1, 7):
        cur = domain_facts(ckpts[b])
        added_keys = set(cur) - prev_keys
        domain_inc[b] = [dict(cur[k], kind_label="declarative fact") for k in added_keys]
        prev_keys |= set(cur)

    # CRAFT: batch1 = all blocks (added); batch k = added + removed vs k-1
    craft_added, craft_removed = {}, {}
    craft_added[1] = [dict(x, kind_label="strategy/fact") for x in craft_blocks(ckpts[1])]
    craft_removed[1] = []
    for b in range(2, 7):
        added, removed = align_craft(craft_blocks(ckpts[b - 1]), craft_blocks(ckpts[b]))
        craft_added[b] = [dict(x, kind_label="strategy/fact") for x in added]
        craft_removed[b] = [dict(x, kind_label="strategy/fact") for x in removed]

    # ---- judge (pool everything into ONE shuffled item list so the judge is blind) ----
    catalog = []  # (bucket, batch, item)
    for b in range(1, 7):
        for it in domain_inc[b]:
            catalog.append(("domain_added", b, it))
        for it in craft_added[b]:
            catalog.append(("craft_added", b, it))
        for it in craft_removed[b]:
            catalog.append(("craft_removed", b, it))

    rng = random.Random(42)
    rng.shuffle(catalog)
    items = [c[2] for c in catalog]
    print(f"Judging {len(items)} memory items (domain_added + craft_added + craft_removed)...")
    scores = judge_items(judge, items, chunk=args.chunk, desc="analysis_a")

    # ---- aggregate ----
    out = {"run_dir": str(run_dir), "per_batch": {}, "counts": {}}
    def subset(bucket, b):
        idxs = [i for i, c in enumerate(catalog) if c[0] == bucket and c[1] == b]
        return [items[i] for i in idxs], [scores[i] for i in idxs]

    for b in range(1, 7):
        rec = {}
        for bucket in ("domain_added", "craft_added", "craft_removed"):
            its, scs = subset(bucket, b)
            rec[bucket] = summarize(its, scs)
        out["per_batch"][b] = rec

    # trend tables
    out["trends"] = {
        "domain_added_quality": [out["per_batch"][b]["domain_added"].get("quality") for b in range(1, 7)],
        "domain_added_pct_noise": [out["per_batch"][b]["domain_added"].get("pct_noise") for b in range(1, 7)],
        "craft_added_quality": [out["per_batch"][b]["craft_added"].get("quality") for b in range(1, 7)],
        "craft_removed_quality": [out["per_batch"][b]["craft_removed"].get("quality") for b in range(1, 7)],
        "craft_added_pct_noise": [out["per_batch"][b]["craft_added"].get("pct_noise") for b in range(1, 7)],
        "craft_removed_pct_noise": [out["per_batch"][b]["craft_removed"].get("pct_noise") for b in range(1, 7)],
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out}")
    print(json.dumps(out["trends"], indent=2))


if __name__ == "__main__":
    main()
