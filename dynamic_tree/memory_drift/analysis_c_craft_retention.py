#!/usr/bin/env python3
"""Analysis C — does craft consolidation FORGET, or just reword/merge?

Directly answers the concern: 'what if a load-bearing strategy present at checkpoint k
got diffed away?' Craft is consolidated (not append-only), so blocks disappear from the
literal text every batch. This asks whether their *guidance* survives in the FINAL store.

Method:
  1. Collect every craft block ever removed at a batch transition (fuzzy diff), dedup.
  2. A block whose text is lexically present in the final (batch-6) store (difflib >= .75)
     is trivially retained.
  3. For the rest ('candidate-lost'), a GPT-4o judge sees the removed strategy + the 5
     most-similar final-store strategies and decides: retained verbatim / reworded-or-merged
     / genuinely lost. For genuinely-lost ones it rates loss severity (0 negligible .. 2
     significant) — so we can tell healthy pruning (lose junk) from harmful forgetting
     (lose valuable strategies).

Healthy consolidation iff: retention rate is high AND genuinely-lost blocks are low-severity.
"""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

import analysis_a_increments as A
from judge import Judge

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
JUDGE_SYS = "You assess whether an AI agent's memory consolidation preserved the guidance of a strategy. Output ONLY valid JSON."


def topk_similar(q_norm: str, pool_norm: list[str], k: int = 5):
    sm = difflib.SequenceMatcher()
    sm.set_seq2(q_norm)
    scored = []
    for i, p in enumerate(pool_norm):
        sm.set_seq1(p)
        if sm.quick_ratio() < 0.2:
            continue
        scored.append((sm.ratio(), i))
    scored.sort(reverse=True)
    return [i for _, i in scored[:k]], (scored[0][0] if scored else 0.0)


def build_prompt(removed_text: str, cand_blocks: list[str]) -> str:
    cands = "\n".join(f"[{i}] {t}" for i, t in enumerate(cand_blocks)) or "(none similar)"
    return f"""MEMENTO is an agent whose ONLY job is: given a seller, a customer company, and
product(s), RESEARCH the web and produce fact-grounded sales PITCH POINTS. It does NOT make
phone calls, send emails, run cadences, dial prospects, or handle live objections — those
are downstream sales-EXECUTION activities outside its scope.

MEMENTO periodically CONSOLIDATES its procedural 'craft' memory (rewording, merging, pruning).
The strategy below was in an earlier memory version but its exact text is NOT in the FINAL
memory. Judge whether its guidance survives, and if truly gone, whether that loss matters
FOR MEMENTO'S RESEARCH-AND-PITCH JOB specifically.

STRATEGY THAT DISAPPEARED:
{removed_text}

MOST-SIMILAR STRATEGIES IN THE FINAL MEMORY:
{cands}

Return JSON with:
- "status": "reworded_or_merged" if its guidance is substantively captured by one of the
  final strategies above (reworded / generalised / merged); else "lost".
- "covered_by": [index] of the final strategy that captures it, or -1 if lost.
- "on_task": (only if lost) true if the strategy is about MEMENTO's actual research→pitch
  job; false if it is about sales EXECUTION MEMENTO never performs (calling, emailing,
  dialing, live objection handling, contact-data enrichment, outreach cadence/timing).
- "loss_severity": (only if lost) how much its loss hurts MEMENTO's research→pitch quality:
  0 negligible (off-task, redundant, or vague), 1 minor, 2 significant (a distinct research
  or pitch-construction strategy with no equivalent remaining). Use 0 if not lost.
- "reason": one short sentence.

Return ONLY JSON: {{"status":"...","covered_by":int,"on_task":bool,"loss_severity":int,"reason":"..."}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=str(PROJECT / "outputs/training_sales_60samples_neurips5678"))
    ap.add_argument("--out", default=str(HERE / "results/analysis_c_craft_retention.json"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    rd = Path(args.run_dir)
    ck = {b: A.load_ckpt(rd, b) for b in range(1, 7)}

    # 1. unique removed blocks across transitions
    removed = {}
    for b in range(2, 7):
        _, rem = A.align_craft(A.craft_blocks(ck[b - 1]), A.craft_blocks(ck[b]))
        for x in rem:
            removed[A.norm(x["text"])] = x["text"]

    # 2. final store
    final_blocks = A.craft_blocks(ck[6])
    final_norm = [A.norm(b["text"]) for b in final_blocks]
    final_text = [b["text"] for b in final_blocks]

    lexically_retained, candidates = [], []
    for qn, qtext in removed.items():
        idxs, best = topk_similar(qn, final_norm, k=5)
        if best >= 0.75:
            lexically_retained.append(qtext)
        else:
            candidates.append((qtext, idxs))

    # 3. judge candidates
    judge = Judge(cache_dir=HERE / "results/cache", system_prompt=JUDGE_SYS, max_workers=args.workers)
    prompts = [build_prompt(qt, [final_text[i] for i in idxs]) for qt, idxs in candidates]
    print(f"{len(removed)} unique removed | {len(lexically_retained)} lexically retained | judging {len(prompts)} candidates...")
    raws = judge.map(prompts, desc="analysis_c")

    reworded, lost = [], []
    for (qt, _), raw in zip(candidates, raws):
        r = raw if isinstance(raw, dict) else {}
        status = r.get("status", "lost")
        if status == "reworded_or_merged":
            reworded.append({"text": qt, "reason": r.get("reason", "")})
        else:
            lost.append({"text": qt, "on_task": bool(r.get("on_task", False)),
                         "loss_severity": int(r.get("loss_severity", 0) or 0),
                         "reason": r.get("reason", "")})

    n = len(removed)
    n_retained = len(lexically_retained) + len(reworded)
    sev = {s: sum(1 for x in lost if x["loss_severity"] == s) for s in (0, 1, 2)}
    n_off_task = sum(1 for x in lost if not x["on_task"])
    n_on_task = sum(1 for x in lost if x["on_task"])
    # "harmful forgetting" = lost AND on-task AND significant
    harmful = [x for x in lost if x["on_task"] and x["loss_severity"] == 2]
    out = {
        "run_dir": str(rd),
        "n_unique_removed": n,
        "n_lexically_retained": len(lexically_retained),
        "n_reworded_or_merged": len(reworded),
        "n_genuinely_lost": len(lost),
        "retention_rate": round(n_retained / n, 3) if n else None,
        "lost_off_task": n_off_task,
        "lost_on_task": n_on_task,
        "lost_severity_counts": sev,
        "n_harmful_forgetting": len(harmful),
        "harmful_forgetting_examples": [{"text": x["text"][:220], "reason": x["reason"]} for x in harmful][:15],
        "off_task_lost_examples": [x["text"][:120] for x in lost if not x["on_task"]][:10],
        "summary": (
            f"{n_retained}/{n} ({round(100*n_retained/n)}%) of ever-removed craft strategies survive in the "
            f"final store (verbatim or reworded/merged). Of {len(lost)} genuinely dropped, {n_off_task} are "
            f"OFF-TASK sales-execution tactics MEMENTO never performs (healthy specialization) and only "
            f"{len(harmful)} are on-task strategies with significant, unreplaced value (candidate forgetting)."
        ),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print("\n" + out["summary"])
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
