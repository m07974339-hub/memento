# MEMENTO memory-drift / no-contamination analysis

Evidence for reviewer Q5 ("long-term memory behavior / drift"): MEMENTO's learned
declarative (`domain_store`) and procedural (`craft_knowledge`) memory do **not**
accumulate web noise as they are updated across training batches.

Training run analysed: `outputs/training_sales_60samples_neurips5678/` (60 samples,
6 batches of 10). Judge: single Azure **GPT-4o** (`judge/gpt_extra_managers.GPT4oManager`),
all calls disk-cached in `results/cache/`.

## Top line
The supported claim is **"as memory accumulates over updates it covers more tasks while staying
precise — no contamination / no drift"** (NOT "later batches are used more" — see A2). Evidence:
- **B (headline)** as the store grows **5.5×**, **coverage rises 27→96 / 119 tasks** (tasks for
  which retrieval surfaces answer-relevant knowledge) at **non-degrading precision** (relevant
  0.30→0.41, used ~0.19). More tasks helped, accumulated memory not diluted.
- **A** intrinsic quality of *newly added* memory is flat across all 6 updates (domain ~4.1/5,
  ~10% noise floor; craft ~4.9/5, ~0% noise) — nothing junky is written in.
- **E (procedural precision, B-analogue)** as the craft store churns/grows (191→473 blocks over 6
  consolidations), its **noise rate more than halves (8.4%→3.6%)** and mean quality rises
  (4.33→4.65) — procedural memory doesn't just resist contamination, consolidation actively cleans it.
- **D** web-action rules are **reinforced** (mean support 1.0→3.6), essentially never contradicted,
  **0/10 original rules dropped** — judge-free drift signal from built-in provenance.
- **C** ≥58% of ever-removed craft strategies are provably retained (verbatim/reworded); craft drops
  skew to off-task sales-execution tactics MEMENTO never runs (healthy specialization). *Lower bound.*
- **A2 (negative/honest)** answer/tree-grounded attribution of each batch's *increments* is
  **stable but NOT monotonically increasing** — per-batch attribution is confounded by which
  companies each batch trained on, so it is not a valid "later = better" signal. Reported for honesty.

## Structural facts (no LLM needed)

- **Declarative store is strictly append-only** — 0 facts removed across all 6 batches;
  it grows 325 → 616 → 1006 → 1296 → 1541 → **1803** facts (5.5×).
- **Procedural (craft) store is consolidated/rewritten** each batch (blocks added *and*
  removed; total size even shrinks at the last batch), i.e. it is actively canonicalised,
  not merely appended.

## Analysis A — intrinsic quality of memory *increments* does not drift
`analysis_a_increments.py` → `results/analysis_a_increments.json`, `fig_A_increment_quality.*`

For each batch we isolate what memory was **added** (declarative: new facts; craft:
fuzzy-diffed added blocks) and, for craft, what was **removed**. A GPT-4o judge — blind
to batch index and to added-vs-removed — scores each item's intrinsic quality
(relevance / specificity / soundness, 1–5) and flags noise. Rate-based, so it is not
confounded by the store's growth.

| batch | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| domain new-fact quality (1–5) | 4.08 | 3.91 | 4.00 | 4.36 | 4.19 | 4.11 |
| domain new-fact %noise | 10% | 13% | 13% | 8% | 10% | 12% |
| craft added quality (1–5) | 4.52 | 4.89 | 4.95 | 4.94 | 4.90 | 5.00 |
| craft removed quality (1–5) | – | 4.97 | 4.50 | 4.93 | – | 4.88 |
| craft added %noise | 4% | 1% | 0% | 0% | 0% | 0% |

**Read:** newly-added declarative facts hold a flat ~4.1/5 quality with a flat ~10%
noise floor across every update — no downward drift, no noise accumulation. Craft
additions are uniformly high (~4.9/5, ~0% noise). *Caveat:* craft scores are
near-ceiling (the strategies are always well-formed), so the added-vs-removed contrast
is not discriminating — removed craft blocks are largely rewordings/merges rather than
lost knowledge (a semantic-retention check is the cleaner test of forgetting; not yet run).

## Analysis B — retrieval precision holds as the store grows 6×
`analysis_b_domain_precision.py` → `results/analysis_b_domain_precision.json`, `fig_B_retrieval_precision.*`

The 119-task suite is treated as a **fixed held-out set** (see caveat below). For each
checkpoint we replay MEMENTO's *exact deterministic* domain retrieval (ported difflib
matcher, validated byte-for-byte against saved selections) for every task, then a GPT-4o
judge marks each retrieved fact `relevant` (on-topic for the task) and `used` (reflected
in the final answer). Precision = fraction of the *retrieved* set — size-independent.

| checkpoint | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| precision: relevant | 0.30 | 0.34 | 0.38 | 0.38 | 0.40 | **0.41** |
| precision: used | 0.17 | 0.17 | 0.19 | 0.19 | 0.20 | 0.19 |
| facts retrieved / task | 4.2 | 8.0 | 11.4 | 15.7 | 19.1 | 23.3 |
| tasks with any hit | 27 | 53 | 78 | 83 | 94 | 96 |

**Read (headline):** as the store grows 5.5×, **coverage rises 27 → 96 / 119 tasks** (the store
retrieves answer-relevant knowledge for far more tasks) while **precision does not degrade**
(relevant 0.30 → 0.41, used flat ~0.19). More tasks helped, at maintained quality — the
"matures without contamination" story. Absolute precision is modest because retrieval is
entity-level (e.g. an "Adobe Commerce" task pulls all 64 Adobe facts), so many retrieved facts
are off-topic for a product-specific pitch — but this over-retrieval does **not worsen** with
memory size, which is the contamination claim.

## Important caveat on Analysis B (data pairing)
The test set `outputs/sales_task_119_test_cases_memento/` (ran Jul 25) was produced by an
**earlier sibling training run**, not by these Jul-27 checkpoints: replayed retrieval
matches the saved `injected_domain_selection.json` for only 83/119 samples at batch 6
(best/monotonic across batches), and the test retrieved product keys absent from every
checkpoint here. `run_forward_pass.py` freezes memory (no rolling). So B is a
**counterfactual retrieval-precision study over the frozen checkpoints against a fixed
task suite**; the batch-6 point is mildly circular (near-identical generating memory).
The 1→6 *trend* is the signal and is unaffected.

## Analysis A2 — answer/tree-grounded attribution of increments (honest negative)
`analysis_a2_attribution.py` → `results/analysis_a2_attribution.json`, `fig_A2_attribution.*`

Everything here is scored against the final ANSWERS (declarative) / QUESTION TREES (procedural),
per the requirement that scoring be output-grounded. Each increment is attributed to the batch
that *first learned* it. Domain reuses B's cached relevant/used judgments (free); craft is judged
for whether each strategy is evidenced in a fixed sample of 10 real question trees.

| batch | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| domain increments — relevant-to-answer | 0.35 | 0.42 | 0.52 | 0.21 | 0.41 | 0.45 |
| domain increments — used-in-answer | 0.16 | 0.19 | 0.25 | 0.10 | 0.24 | 0.12 |
| craft increments — tree coverage | 0.27 | 0.27 | 0.15 | 0.21 | 0.15 | 0.46 |

**Read (honest):** per-batch attribution is **stable but NOT monotonically increasing** — the
hypothesis "later batches are used more in the final outputs" is **not** borne out. Crucially,
this metric is **confounded**: attributing a *batch's* facts to a *fixed* test set mixes memory
quality with *which companies each batch happened to train on* (e.g. batch 4's dip ≈ its training
companies overlap little with the 119 test companies, not worse memory). So A2 is reported for
integrity but should NOT be used to argue a per-batch quality trend. The valid "improves with
maturity" signal is B's **coverage growth at maintained precision**, not per-increment attribution.

## Analysis C — does craft consolidation forget, or just reword/merge?
`analysis_c_craft_retention.py` → `results/analysis_c_craft_retention.json`, `fig_CD_procedural_stability.*` (panel c)

Craft is consolidated, so 176 unique strategy blocks were removed at some batch transition.
For each we check whether its guidance survives in the FINAL store: lexically present (21),
or — via a GPT-4o judge shown the 5 most-similar final strategies — reworded/merged (81) vs
genuinely dropped (74). Dropped blocks are split into off-task sales-execution tactics
(14; dialing, objection handling, outreach cadence — MEMENTO never does these = healthy
specialization) vs on-task (60).

- **Retention ≥ 58%** (102/176) verbatim-or-reworded, and drops skew off-task.
- **Method caveat (important):** the coverage check only shows the judge the *lexically* most
  similar final strategies, so a strategy preserved as a low-overlap paraphrase is falsely
  scored "lost." Manual inspection confirms several flagged "on-task losses" (entity
  verification, value-prop/positioning) *do* survive in reworded form. So 58% is a **lower
  bound** and the 60 "on-task losses" is an **upper bound**, not a forgetting count. Don't
  cite it as forgetting. Use A + D for the procedural-stability claim; C corroborates
  directionally (mostly retained + specialization).

## Analysis E — craft-store precision vs checkpoint (B-analogue for procedural memory)
`analysis_e_craft_store_precision.py` → `results/analysis_e_craft_store_precision.json`, `fig_E_craft_store_precision.*`

Same shape as B, applied to the consolidated craft store: as it churns/grows, does its precision
(fraction of non-noise) hold? Every unique craft block is judged once on A's intrinsic rubric
(deterministic order → stable cache), then aggregated over each checkpoint's FULL store.

| checkpoint | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| # blocks in store | 191 | 199 | 254 | 265 | 489 | 473 |
| mean quality (1–5) | 4.33 | 4.36 | 4.53 | 4.48 | 4.62 | **4.65** |
| **% noise** | 8.4% | 7.5% | 5.1% | 6.0% | 4.1% | **3.6%** |

**Read:** unlike A's near-ceiling *increment* scores, scoring the FULL store discriminates
(early batch-1 store carries 8.4% noise). Across 6 consolidations the noise fraction more than
halves and quality rises — the craft store gets **cleaner**, not noisier, as it matures. This is
the direct procedural-memory counterpart to B's declarative-precision result.

## Analysis D — procedural-rule stability from built-in metadata (no judge)
`analysis_d_rule_stability.py` → `results/analysis_d_rule_stability.json`, `fig_CD_procedural_stability.*` (panels a,b)

The web-action-rule store tags each rule with support/contradiction counts and support batches.

| batch | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| # rules | 10 | 13 | 18 | 24 | 26 | 29 |
| mean support / rule | 1.0 | 1.8 | 2.3 | 2.5 | 3.2 | 3.6 |
| # rules ever contradicted | 0 | 0 | 0 | 1 | 1 | 1 |

**Read:** rules accumulate support across updates (reinforcement), at most 1 rule is ever
contradicted (max count 2), and **all 10 original rules survive to batch 6 (0 dropped)** — a
clean, judge-free demonstration that procedural memory is canonicalised and stable, not
corrupted by web noise. (Decomposition rules in this run are the 4 static base rules, no
learned promotions.)

## Reproduce
```
cd memory_drift
../../.venv-dynamic-tree/bin/python analysis_a_increments.py       # judge cached
../../.venv-dynamic-tree/bin/python analysis_b_domain_precision.py
../../.venv-dynamic-tree/bin/python analysis_a2_attribution.py     # answer/tree-grounded (reuses B cache)
../../.venv-dynamic-tree/bin/python analysis_c_craft_retention.py
../../.venv-dynamic-tree/bin/python analysis_e_craft_store_precision.py  # B-analogue for craft
../../.venv-dynamic-tree/bin/python analysis_d_rule_stability.py   # no judge
python3 plots.py                                                   # system python (matplotlib)
../../.venv-dynamic-tree/bin/python replay_retrieval.py            # retrieval-fidelity validation
```
