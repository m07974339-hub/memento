# dynamic_tree — MEMENTO Adaptive Exploration Tree

Implementation of the **MEMENTO** framework: an adaptive question-decomposition agent that
combines wave-based reflection, tool-augmented sub-question solving, and a four-tier
persistent memory system that is updated across training batches.

This folder contains the dynamic / iterative version of the reverse tree pipeline. The
sibling folder [`../tree_based_method/`](../tree_based_method) is preserved as a reference
to the earlier static tree implementation.

---

## Architecture in one minute

```
                    ┌──────────────────────────────────────────────────────┐
                    │      Persistent Memory (updated across batches)      │
                    │  M1: Craft   M2: Decomp Rules   M3: Web Rules   M4: Domain │
                    └───────────────┬──────────────────────────────────────┘
                                    │
                                    │ per-sample retrieval / fuzzy-match injection
                                    ▼

x ──►  Adaptive Exploration Tree (within-session research)

         Wave 0: Decompose
             └──► Solve sub-questions in parallel
                        │
                        ▼
                    Reflect
                        │
                        ▼
                Reflect-and-Add
                        │
                        └──► Drives Waves 1…N
                               (guided by prior answers + side findings)

         Bottom-up synthesis
         ────────────────────────────────────────────────────────────────

ŷ ◄── Root Answer

After each training batch:
  • Phase A — unsupervised consolidation:  M1, M3, M4 updated from execution traces
  • Phase B — scoring:                     LLM judge on each prediction vs ground truth
  • Phase C — supervised reflection:        M2 updated by support/contradiction analysis
```

The four memory tiers are independent in scope but share a batch-level update cadence.
See `PIPELINE.md` and `implementation_details.md` for the full architecture.

---

## Folder layout

```
dynamic_tree/
├── README.md                        
├── PIPELINE.md                      architecture overview
├── implementation_details.md        deeper engineering notes
│
│  # CORE ENGINE
├── reverse_tree.py                  AET: wave decomposition, reflection, React agent, synthesis
├── optimizer.py                     TreeOptimizer: per-node search-trace analysis
├── utils.py                         web-search service client, scraping cache, helpers
│
│  # LLM BACKENDS
├── qwen.py                          QwenManager — local SGLang (Qwen-2.5-235B-Instruct)
├── gpt_manager.py                   GPTManager — Azure GPT-5-mini wrapper (QwenManager API)
├── llm_client.py                    low-level Azure OpenAI Responses API client
│
│  # DATA + CONFIG
├── sdr_data_loader.py               SDR-Bench dataset loader
├── experiment_defaults.py           default budgets / rule limits / decomposition rules
│
│  # TRAINING (batch update loop)
├── run_training.py                  IterativeTrainer — 3-phase batch loop
├── run_training_gpt.py              launcher: actor/critique/reflection on GPT,
│                                              scorer + per-sample selection on Qwen
│
│  # INFERENCE (unified — replaces every per-ablation script)
├── run_forward_pass.py              load memory from --checkpoint OR --train_out,
│                                    selectively disable tiers via --disable_* / --no_decomp_rules
├── run_forward_pass_gpt.py          same launcher pattern as run_training_gpt.py
│
│  # SCORING
├── score_iterative_experiment.py    Qwen-judge scoring with 0–5 sales-effectiveness rubric
├── score_with_gpt_judge.py          GPT-judge variant for judge-bias analysis
├── evaluate_generated_value_props.py supporting evaluation utilities
│
│  # ANALYSIS / OPERATIONS
├── analyze_run.py                   per-run diagnostics
├── start_qwen35_tmux.sh             launch the local SGLang Qwen cluster
├── prepare_qwen35_env.sh            environment setup
│
├── benchmarks/                      LLM-server diagnostics (latency / throughput / smoke)
└── legacy/                          orphan code retained for reference
```

---

## Quick start

### 1. Configure backends

* **Qwen** — start the local SGLang cluster on 4×8 A100 80GB nodes:
  ```bash
  ./start_qwen35_tmux.sh
  ```
  Expected endpoints: `http://127.0.0.1:31001/v1` … `:31004/v1`.

* **Azure GPT (optional)** — put your keys in a `keystore.env` file:
  ```
  AZURE_OPENAI_KEY_5_mini=...
  AZURE_OPENAI_ENDPOINT=https://<your-endpoint>.cognitiveservices.azure.com
  AZURE_OPENAI_MODEL_5_mini=gpt-5-mini
  AZURE_OPENAI_DEPLOYMENT_5_mini=gpt-5-mini
  AZURE_OPENAI_API_VERSION_5_mini=2025-08-07
  ```

### 2. Train

Qwen-backed training (default):
```bash
python -u run_training.py \
    --data path/to/train_60.json \
    --output_dir outputs/training_60samples_v4 \
    --batch_size 10 --max_agent_steps 10 \
    --question_budget 25 --initial_wave_budget 5 \
    --num_reflection_checkpoints 2 --exploration_budget 3 \
    --max_workers 20
```

GPT-backed training (actor/critique on GPT, scorer + per-sample retrieval on Qwen):
```bash
GPT_REASONING_EFFORT=low python -u run_training_gpt.py \
    --data path/to/train_60.json \
    --output_dir outputs/training_60samples_gpt \
    --batch_size 10 --max_agent_steps 10 \
    --question_budget 25 --initial_wave_budget 5 \
    --num_reflection_checkpoints 2 --exploration_budget 3 \
    --max_workers 20
```

Training writes `final_craft_knowledge.txt`, `final_domain_store.json`,
`final_web_action_rules.json`, `final_decomposition_rules.json` to the output dir.

### 3. Forward pass (inference)

The unified entry point — pass either a checkpoint or a training-output directory, and
selectively disable any tier to reproduce every ablation:

```bash
# Full memory (M1+M2+M3+M4)
python -u run_forward_pass.py \
    --train_out outputs/training_60samples_v4 \
    --data path/to/test_119.json \
    --output_dir outputs/full_119 \
    --max_workers 20 --max_agent_steps 10

# Procedural-only (no declarative)
python -u run_forward_pass.py \
    --train_out outputs/training_60samples_v4 \
    --data path/to/test_119.json \
    --output_dir outputs/procedural_only_119 \
    --disable_domain

# Declarative-only
python -u run_forward_pass.py \
    --train_out outputs/training_60samples_v4 \
    --data path/to/test_119.json \
    --output_dir outputs/declarative_only_119 \
    --disable_craft --disable_decomp_rules --disable_web_action_rules

# Pure baseline (no memory at all, no base rules either)
python -u run_forward_pass.py \
    --train_out outputs/training_60samples_v4 \
    --data path/to/test_119.json \
    --output_dir outputs/baseline_no_memory \
    --disable_craft --disable_domain --disable_web_action_rules --no_decomp_rules
```

GPT variant: replace `run_forward_pass.py` with `run_forward_pass_gpt.py`. Same flags.

### 4. Single-question forward pass (using `ReverseTree` directly)

The scripts above are designed for batched evaluation over a dataset. If you just want to
run the AET on **one** ad-hoc question (no `IterativeTrainer`, no `--data` file, no
scoring), use `ReverseTree.solve()` directly with `solver_mode="iterative_decompose"`.

`solve()` is the public entry point and dispatches to `_solve_iterative_decompose()` (the
dynamic wave-based path) when that solver mode is set.

**Other solver modes** — for legacy / ablation purposes, `solve()` also supports the older
static-tree paths via the `solver_mode` argument: `react_levelwise` (older ReAct node
solver where static tree build-up with levelwise parallelism), `levelwise_retry` 
(newer bounded-retry node solver),`simple_retry` (one query → scrape top results → single 
synthesis with judge-driven retry), and `react_legacy` (sibling-by-sibling ReAct scheduler). 
These build the question tree upfront instead of wave-by-wave and are kept for comparison; 
the dynamic AET path (`iterative_decompose`) is the recommended mode for all new work.


**Minimal example — no memory (cold-start AET on a single question):**

```python
from reverse_tree import ReverseTree

rt = ReverseTree(
    solver_mode="iterative_decompose",   # selects the dynamic / wave-based path
    question_budget=25,                   # total sub-questions across waves
    initial_wave_budget=5,                # wave-0 sub-questions
    num_reflection_checkpoints=2,         # → 3 waves total
    max_agent_steps=10,                   # React cap per sub-question
    enable_exploration=True,
    exploration_budget=3,                 # cold-start web cycles when craft is empty
    max_workers=20,
    output_dir="outputs/single_question_demo",
    base_urls=[                           # local Qwen-SGLang backends
        "http://127.0.0.1:31001/v1",
        "http://127.0.0.1:31002/v1",
        "http://127.0.0.1:31003/v1",
        "http://127.0.0.1:31004/v1",
    ],
)

question = (
    "What Value Proposition should a BDR from Adobe use to pitch Adobe Experience Manager to AAA Northeast?"
)

answer = rt.solve(
    original_question=question,
    max_depth=2,                          # required for compatibility (iterative mode ignores it)
    end_date="2024-01-01",                # optional websearch cutoff (YYYY-MM-DD)
)
print(answer)
```

The run dir (`outputs/single_question_demo/<question-slug>_<timestamp>/`) will contain the
full tree, scratchpad, search trace, and intermediate artifacts.

**Loading trained memory before the call:**

If you already have a trained-memory directory (e.g. `outputs/training_60samples_v4/`),
inject the four tiers into `rt` before calling `solve()`. The pattern matches
`run_forward_pass.py` / `IterativeTrainer._run_single_sample`:

```python
import json

train_out = "outputs/training_60samples_v4"

with open(f"{train_out}/final_craft_knowledge.txt") as f:
    rt.long_term_memory = f.read()         # M1 (craft, also full)
    rt.full_craft_knowledge = rt.long_term_memory

with open(f"{train_out}/final_domain_store.json") as f:
    domain = json.load(f)
# Render the relevant slice for this sample (or pass the whole store as raw text)
rt.domain_knowledge = json.dumps(domain, indent=2)   # M4

with open(f"{train_out}/final_web_action_rules.json") as f:
    web_rules = json.load(f)
rt.web_action_rules = "\n".join(
    item["text"] for item in web_rules.values()
    if item.get("text") and item.get("support_count", 0) > 0
)                                          # M3 (rendered as plain text)

with open(f"{train_out}/final_decomposition_rules.json") as f:
    decomp_rules = json.load(f)
rt.decomposition_rules = "\n".join(
    item["text"] for item in decomp_rules.values() if item.get("text")
)                                          # M2 (rendered as plain text)

answer = rt.solve(question, max_depth=2, end_date="2024-01-01")
```

For per-sample retrieval (filtering M1 / selecting M2 the way `IterativeTrainer` does on
each sample), use `IterativeTrainer._build_ltm_for_sample(sample)` — but that requires
wrapping the question in a sample dict with `seller_company` / `customer_company` /
`products`. For ad-hoc one-off questions, injecting the full text as above is simpler.

**GPT backend for a single question:**

Either set the GPTManager monkey-patch in your own launcher (see
`run_forward_pass_gpt.py` for the pattern), or import GPTManager and swap the actor /
critique directly:

```python
from gpt_manager import GPTManager
rt.actor = GPTManager()
rt.critique = GPTManager()
# Reasoning effort: set env GPT_REASONING_EFFORT=low before launching, or pass per-call.
```

The scorer is not invoked by `solve()` — you only get a scored result through
`score_iterative_experiment.py` / `score_with_gpt_judge.py` after a run completes.

---

### 5. Score predictions

```bash
# Qwen judge (default)
python score_iterative_experiment.py \
    --experiment_dir outputs/full_119 \
    --use_result_json --max_workers 30

# GPT judge
python score_with_gpt_judge.py \
    --experiment_dir outputs/full_119 \
    --output    outputs/full_119/scores_gpt_judge.json \
    --use_result_json --max_workers 30
```

Each writes a `scores.json` with per-sample 0–5 averages and aggregate stats.

---

## LLM-routing policy in GPT runs

| Component | Backend (default) |
|---|---|
| Wave-0 decomposer / reflection / actor / critique / synthesis | **GPT-5-mini** (`reasoning_effort=low` via `GPT_REASONING_EFFORT`) |
| Per-sample selection LLMs: `_filter_craft_for_sample`, `_select_decomposition_rules_for_sample` | **Qwen** (kept on the fast/cheap retrieval model) |
| LLM judge (Phase B scoring) | **Qwen** (kept fixed for fair cross-actor comparison) |

The split is implemented by stashing the original Qwen class before monkey-patching
`qwen.QwenManager → GPTManager`; the two retrieval-style callsites explicitly use
`qwen._OrigQwenManager`.

---

## Default hyperparameters (sales-task)

| Hyperparameter | Value |
|---|---|
| `question_budget` (total sub-questions per sample) | 25 |
| `initial_wave_budget` (wave 0) | 5 |
| `num_reflection_checkpoints` (= waves − 1) | 2 |
| `max_agent_steps` (React cap per sub-question) | 10 |
| `exploration_budget` (cold-start cycles, training only) | 3 |
| `batch_size` (samples per batch) | 10 |
| Concurrent web-search queries (semaphore) | 8 |
| Concurrent content scrapes (semaphore) | 4 |
| Default `reasoning_effort` for GPT runs | `"low"` |
| Search cutoff (per sample) | `published_date` (no offset) |

---

## Notes

* **Web-search service** is shared across runs; the bounded semaphores in `utils.py`
  protect it from being saturated by parallel ablations. Per-run wall time scales roughly
  with the number of concurrent runs once those semaphores hit their cap.
* **`legacy/`** holds the earliest tree variants (`tree_search.py`, `value_function.py`,
  `only_parent_children_reverse_tree.py`) and the predecessor entry points
  (`run_experiment.py`, `run_iterative_experiment.py`, `generate_value_props_from_nodes.py`).
  No active code in this folder imports from `legacy/`.
* **`benchmarks/`** holds standalone diagnostic scripts for the LLM serving cluster.
