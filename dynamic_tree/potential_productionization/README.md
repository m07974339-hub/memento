# SDR Batch Pipeline

Generate detailed sales intelligence reports for `(seller, customer, product)` triplets using `FastReverseTree` (decomposed research + web search) followed by a GPT formatting pass.

```
PAIRS (seller, customer, product)
        │
        ▼
  run_sdr_batch.py        →  output/sdr_batch/run_N/<seller>/<customer>/answer.txt
        │                     (+ answers.json, question_tree.json, cost_summary.json …)
        ▼
  run_format_sdr_batch.py →  output/sdr_batch/run_N/<seller>/<customer>/formatted_answer.txt
        │                     (BDR-ready Markdown, internal scaffolding stripped)
        ▼
  sdr_batch_app.py        →  Streamlit viewer (side-by-side baseline vs pipeline)
```

---

## Prerequisites

### 1. How the LLMs are wired

`FastReverseTree` has two independently-configurable layers:

**Layer 1 — Actor / Critique (orchestration + evaluation)**

By default both are `QwenManager` (local vLLM on `base_urls`). Override them at runtime:

```python
rt.actor   = GPTManager()   # → GPT orchestrates decomposition and directs the tree
rt.critique = GPTManager()  # → GPT evaluates and scores answers at each node
```

If you don't set these, it falls back to Qwen on `base_urls` (`31001–31004`).

**Layer 2 — Leaf solver (how each sub-question is answered)**

Controlled by the `leaf_solver` argument:

| `leaf_solver` | How it works | Web search via | Needs `localhost:8002`? | Needs `base_urls` (Qwen)? |
|---|---|---|---|---|
| `"agent_search"` ← **current** | Single Azure AI Agent call with Bing grounding (`azure_bing_search.py`) | **Azure Bing Search** | **No** | No |
| `"react"` (default) | Multi-step ReAct loop, calls `utils.py` → websearch service | `localhost:8002` (Brightdata / Brave / Tavily / Google) | **Yes** | Yes (or GPT if actor overridden) |

**Current production config (`run_sdr_batch.py`):**
- `leaf_solver="agent_search"` → Azure Bing Search handles all web research
- `rt.actor = GPTManager()` + `rt.critique = GPTManager()` → GPT does all orchestration
- Result: **100% GPT + Azure Bing, no local websearch service, no Qwen required**

Services to start for the **current config**:

- Nothing local — just set the Azure credentials in `keystore.env`

Services needed only if switching to **`leaf_solver="react"`**:

- **Websearch service** on `localhost:8002`: `./start_websearch.sh` from repo root
- **Qwen backends** on `31001–31004`: `./dynamic_tree/start_qwen35_tmux.sh` (only if not overriding actor/critique with GPT)

### 2. API keys

`run_sdr_batch.py` reads `tree_based_method/keystore.env` (env-style `KEY=VALUE` lines). Required:

```env
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://bdr-agent-studio.cognitiveservices.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-5-mini
BRAVE_API_KEY=...          # for websearch
GOOGLE_API_KEY=...         # for websearch
TAVILY_API_KEY=...         # for websearch
BRIGHTDATA_API_KEY=...     # for websearch
```

---

## Running for a new triplet

### Option A — add it to the batch and run all pairs

1. Open `run_sdr_batch.py`.
2. Append your triplet to the `PAIRS` list:
   ```python
   PAIRS = [
       # … existing pairs …
       ("Stripe", "Doordash", "Stripe Connect"),
   ]
   ```
3. Run:
   ```bash
   python run_sdr_batch.py
   ```
   - All pairs in `PAIRS` fire in parallel via `ThreadPoolExecutor`.
   - A new directory `output/sdr_batch/run_N/` is created automatically (N auto-increments).
   - Per-pair output lands in `output/sdr_batch/run_N/<seller_slug>/<customer_slug>/`.

### Option B — run a single sample directly (Python)

Use this to test a new triplet or iterate on a prompt without touching the batch runner:

```python
import sys
sys.path.insert(0, "../")   # make dynamic_tree importable

from fast_reverse_tree import FastReverseTree
from gpt_manager import GPTManager

BASE_URLS = [
    "http://127.0.0.1:31001/v1",
    "http://127.0.0.1:31002/v1",
    "http://127.0.0.1:31003/v1",
    "http://127.0.0.1:31004/v1",
]

rt = FastReverseTree(
    solver_mode="iterative_decompose",
    leaf_solver="agent_search",
    citation_mode="adhoc",
    question_budget=25,
    initial_wave_budget=5,
    num_reflection_checkpoints=2,
    max_workers=10,
    max_attempts=2,
    max_agent_steps=7,
    base_urls=BASE_URLS,
    enable_exploration=False,
)

rt.actor   = GPTManager()   # GPT drives orchestration
rt.critique = GPTManager()  # GPT evaluates answers

result = rt.solve(
    """
    You are an experienced enterprise sales strategist supporting outbound
    account-based selling for a BDR team.

    OBJECTIVE
    Produce a detailed sales intelligence and value proposition report that
    helps 'GNW Consulting' position 'Marketing Automation & Campaign Operations'
    to 'Arizona State University'.

    [... full prompt from prompts/v3.txt with variables filled in ...]
    """,
    max_depth=3,
    end_date="2026-05-13",
)

answer, critique = result
print(answer)
```

> **Tip:** copy the full prompt text from `prompts/v3.txt`, replace `{seller_company}`, `{product_or_service}`, and `{target_customer}` manually, and paste it in. The batch runner does this substitution automatically via `.format()`.

### What gets saved per pair

```
output/sdr_batch/run_N/<seller>/<customer>/
├── config.json                  # seller, customer, product, solver config, end_date
├── answer.txt                   # final synthesized report (raw)
├── formatted_answer.txt         # BDR-ready Markdown (created later by formatter)
├── answers.json                 # every sub-question → {answer, critique, citations}
├── question_tree.json           # the decomposition tree
├── question_metadata.json       # per-question agent traces, search queries, URLs
├── decomposition_metadata.json  # how each node was split
├── cost_summary.json            # LLM calls, durations, URLs scraped
├── scratchpad.txt               # solver's working memory
├── long_term_memory.txt
├── url_cache.json               # URLs hit during this run
└── result.json                  # status, duration, final answer + critique
```

---

## Tunable solver knobs (in `run_sdr_batch.py`)

```python
SOLVER_CONFIG = dict(
    solver_mode="iterative_decompose",  # decompose-then-solve loop
    leaf_solver="agent_search",         # web-search agent for leaf questions
    citation_mode="adhoc",              # inline Markdown link citations
    question_budget=25,                 # total sub-questions across the tree
    initial_wave_budget=5,              # parallel questions in the first wave
    num_reflection_checkpoints=2,       # reflection passes mid-run
    max_workers=10,                     # parallel sub-question solvers
    max_attempts=2,                     # retries per question
    max_agent_steps=20,                 # max ReAct steps per leaf
    enable_exploration=False,           # off = depth-first; on = wider search
)

TODAY    = "May 2026"   # frames "recent" in prompts
END_DATE = "2026-05-13" # search filter: ignore content after this date
```

The prompt itself lives in `prompts/v3.txt` (current production). Older versions kept for reference: `v1.txt`, `v2.txt`. To swap prompts, change `_PROMPT_FILE` near the top of `run_sdr_batch.py`.

---

## Formatting pass

After the batch finishes, run the GPT formatter to produce `formatted_answer.txt` for each pair:

```bash
# format the latest run
python run_format_sdr_batch.py

# format a specific run
python run_format_sdr_batch.py --run run_4

# resume — skip pairs that already have a non-empty formatted_answer.txt
python run_format_sdr_batch.py --run run_4 --skip-existing
```

What the formatter does:

- Drops the standalone "Similar Companies Analysis" section.
- Translates internal scaffolding (`signal (a/b/c/d)`, `Angle 1/2`, `Inferred from X`) into plain BDR language.
- Preserves all facts, numbers, citations, and inline Markdown hyperlinks.

### Handling content-filter false positives

The Azure formatter occasionally returns a refusal (`"I'm sorry, but I cannot assist with that request."` → 49-char output). To detect and retry:

```bash
# find them
grep "out=49 chars" format_run4.log

# delete the bad outputs and retry only those
rm path/to/<seller>/<customer>/formatted_answer.txt
python run_format_sdr_batch.py --run run_4 --skip-existing
```

Most retries pass within 1–2 attempts.

---

## Viewing the reports

```bash
streamlit run sdr_batch_app.py --server.port 8503 --server.headless true --server.address 0.0.0.0
```

The app auto-selects the latest run from `output/sdr_batch/`. Each pair has four tabs:

- **Side-by-Side** — baseline (single GPT call) vs our pipeline, toggle Formatted/Raw.
- **Sub-questions** — every decomposed sub-question with its answer, critique, and source URLs.
- **Sources** — deduped list of every URL the pipeline scraped.
- **Stats** — duration, LLM call counts, search queries, URLs scraped.

---

## File map

```
potential_productionization/
├── README.md                     ← this file
├── run_sdr_batch.py              ← main runner (edit PAIRS to add triplets)
├── run_format_sdr_batch.py       ← GPT formatting pass
├── sdr_batch_app.py              ← Streamlit viewer
├── prompts/
│   ├── v1.txt                    ← original SDR prompt
│   ├── v2.txt                    ← + Angle 1/2 framework, signal types
│   └── v3.txt                    ← + relevance filter, value-prop triples  (current)
└── output/                       ← git-ignored
    └── sdr_batch/
        ├── run_1/
        ├── run_2/
        ├── run_3/
        └── run_N/<seller>/<customer>/…
```

---

## Quickstart

```bash
# 1. no local services needed for the current config (agent_search + GPT)
# just set Azure credentials in tree_based_method/keystore.env

# 2. add your triplet to PAIRS in run_sdr_batch.py, then:
cd dynamic_tree/potential_productionization
python run_sdr_batch.py                                  # ~3-4 min per pair (parallel)
python run_format_sdr_batch.py                           # ~2 min per pair

# 3. browse
streamlit run sdr_batch_app.py --server.port 8503
```
