# Implementation Details

## 2026-03-14 Session Setup

### Purpose
Establish the working docs and record current project context before deeper
implementation work.

### Workspace Notes
- This folder is not currently inside a git repository.
- Both planning files already existed but were empty:
  - `implementation.md`
  - `implementation_details.md`

### Codebase Findings
- `run_experiment.py`
  - Orchestrates the reverse-tree SDR Bench pipeline.
  - Loads seller-specific records, deduplicates by `customer_company`, scrapes
    stories, extracts ground-truth pitch points, and runs experiments.
  - Current constants are `SELLER_COMPANY = "Fujitsu"`, `TRAIN_SIZE = 70`,
    `TEST_SIZE = 5`, and `SEED = 42`.
- `reverse_tree.py`
  - Holds the core decomposition/search engine.
  - Uses one shared `QwenManager` for actor and critique flows.
  - Tracks question trees, search queries, scratchpad state, metadata, visited
    questions, and cost counters.
  - Already has enough run-state capture to support reporting and policy
    experiments.
- `optimizer.py`
  - Provides post-run analysis from a live `ReverseTree` instance or saved
    outputs.
  - Measures redundancy using URL overlap, memory-answered siblings, and
    scratchpad "new info" signals.
- `test_breakdown.py`
  - Minimal smoke test for breakdown generation.
- `test_qwen_concurrent.py`
  - Simple concurrency smoke test for `QwenManager`.

### Current Backlog Candidates
Source: handwritten note file `1. create one more metric to calculate t`.

1. Add an information-gain metric so large gains can stop further child
   generation.
2. Test scratchpad updates at level boundaries instead of only by node count.
3. Produce a report that captures information for different search queries.
4. Evaluate with and without scratchpad under the same environment.
5. Reuse the original script for extracting ground-truth pitch points where
   applicable.
6. Clarify or redesign scratchpad update behavior.
7. Change search end date to publication date minus six months.
8. Allow spawning more queries at a particular tree level.

### Working Interpretation of the Backlog
- Instrumentation should come before behavior changes so the effects of later
  changes are measurable.
- The information-gain metric and query-reporting format should be defined
  before editing search logic.
- Scratchpad experiments should compare identical inputs, seeds, and runtime
  settings.
- Date-bounded search depends on reliable publication-date availability in the
  data or search path.

### Documentation Rules for Future Tasks
- Update `implementation.md` before starting a meaningful task with the task
  goal, current milestone, and next action.
- Use this file for detailed reasoning, hypotheses, experiment design,
  validation notes, and post-task findings.
- When a task finishes, summarize the outcome and decision in
  `implementation.md` and keep the supporting evidence here.

### Immediate Detailed Next Steps
1. Define what counts as information gain in terms of available metadata,
   answers, URLs, or scratchpad deltas.
2. Decide whether scratchpad updates are triggered by depth, breadth/level,
   node budget, or a hybrid rule.
3. Design a per-run report schema that connects each question to search
   queries, URLs, answer quality, and cost counters.
4. Set up a fair comparison plan for scratchpad-on versus scratchpad-off runs.
5. Identify where publication date can be sourced so the search-window rule is
   implementable.

## 2026-03-23 Current Pipeline And Hyperparameters

### Purpose
This section records the current end-to-end runtime flow and the practical
hyperparameters that control behavior, speed, and cost.

### Entry Points
- Main experiment entrypoint: `tree_based_method/run_experiment.py`
- Main solver: `tree_based_method/reverse_tree.py`
- Post-run analysis: `tree_based_method/optimizer.py`
- LLM backend manager: `tree_based_method/qwen.py`
- Websearch client: `tree_based_method/utils.py`
- Websearch service config: `agents/websearch/config.py`

### High-Level Flow
1. Training data is loaded and split in `run_experiment.py`.
2. `Trainer.train()` groups samples into batches.
3. Each sample creates one root question:
   `What Value Proposition should a Business Development Representative from {seller} use to pitch {products} to {customer}.`
4. A fresh `ReverseTree` is created for that sample.
5. `solve()` runs:
   - resets state
   - stores the search cutoff date if present
   - builds a reverse question tree top-down
   - solves the tree bottom-up
6. After solving, post-run analyses may run:
   - redundancy
   - search query analysis
   - root information gain
   - coverage, if ground truth exists
7. Batch-level reflection updates decomposition strategy and long-term memory.
8. Checkpoints and per-run artifacts are saved.

### Input To One Sample Run
Each sample provides:
- `seller_company`
- `customer_company`
- `products`
- `industry`
- optional `published_date`
- optional `ground_truth_pitch`

Derived runtime inputs include:
- current decomposition strategy
- selected long-term memory context
- solver mode
- tree depth
- agent step budget
- worker count
- child budget by depth

### Question Tree Generation
Implemented in `ReverseTree.reverse_tree_generate_questions()` and
`ReverseTree.question_breakdown()`.

Current behavior:
- Tree generation is top-down BFS.
- Questions in the same decomposition layer are broken down in parallel.
- Learned decomposition rules are injected only at root depth.
- The same standard decomposition prompt is used at all depths.
- Each node can be capped by a per-depth child budget.

Relevant hyperparameters:
- `DEFAULT_MAX_DEPTH = 2` in `run_experiment.py`
- `DEFAULT_CHILD_BUDGET_BY_DEPTH = {0: 10, 1: 6}` in `run_experiment.py`
- CLI:
  - `--max-depth`
  - `--child-budget-by-depth`

### Solving Strategy
Current default solver mode is `react_levelwise`.

Implemented in `ReverseTree.solve()`:
- tree is solved from deepest level to root
- nodes inside one level are solved in parallel
- levels themselves are processed sequentially

Important note:
- all nodes at a level can run in parallel up to `min(self.max_workers, len(nodes_at_level))`
- the ReAct loop inside each node is still sequential

Relevant hyperparameters:
- `solver_mode="react_levelwise"` in `ReverseTree.__init__`
- `max_workers=200` in both `Trainer` and `ReverseTree`
- CLI: `--max-workers`

### ReAct Node Solver
Implemented in `ReverseTree.get_answer()`.

This is the current simple ReAct flow, not a separate intra-node evidence tree.

For one node:
1. Build child Q/A context from already-solved children.
2. Start a ReAct loop with up to `max_agent_steps`.
3. At each step, the model chooses one action:
   - `SEARCH_MEMORY`
   - `SEARCH_WEB`
   - `SCRAPE_RESULTS`
   - `GENERATE_ANSWER`
4. If `GENERATE_ANSWER` passes critique, the node is accepted.
5. If max steps are exhausted, one final synthesis pass is forced using all
   accumulated observations.

Current action semantics:
- `SEARCH_MEMORY`
  - searches current scratchpad and long-term memory
- `SEARCH_WEB`
  - calls the local websearch service
  - fetches up to 10 raw results
  - reranks them
  - shows up to 10 result cards to the agent
- `SCRAPE_RESULTS`
  - agent selects result indices from the latest result cards
  - up to 3 URLs can be scraped in one step
- `GENERATE_ANSWER`
  - synthesizes from child context plus all prior observations
  - critique then decides whether the answer is sufficient

Relevant hyperparameters:
- `DEFAULT_MAX_AGENT_STEPS = 15` in `run_experiment.py`
- `ReverseTree.max_agent_steps = 20` class default in `reverse_tree.py`
- effective experiment default is `15`, because `Trainer` passes that into
  `ReverseTree`
- CLI: `--max-agent-steps`
- `SEARCH_WEB` raw fetch count: `10`
- visible ranked cards: `10`
- `SCRAPE_RESULTS` max selected URLs per step: `3`

### Observation And Context Limits
These limits affect prompt size and evidence retention.

In `reverse_tree.py`:
- per prior-step observation clip for ReAct planning: `5000` chars
- scraped content bundle clip before evidence extraction: `30000` chars
- total observation budget for normal `GENERATE_ANSWER`: `40000` chars
- total observation budget for forced final synthesis after max steps: `40000`
  chars

Important detail:
- `_extract_answer_from_web_content()` no longer clips its own output after the
  LLM response

### Scratchpad And Memory Flow
Current sample-specific memory:
- `scratchpad`
- `scratchpad_critique`

Current long-term memory:
- rendered into text and injected into the sample run

Scratchpad update behavior:
- after a level completes, successful Q/A pairs are batch-merged into the
  scratchpad
- typical chunk size is `3`
- legacy child sync path still uses chunk size `2`

Relevant hyperparameters / knobs:
- `ltm_source="accepted_qa"` in `Trainer`
- CLI: `--ltm-source`
- scratchpad chunk sizes in `reverse_tree.py`:
  - `3` in current levelwise solvers
  - `2` in one legacy path

### Critique / Judge
Implemented in `ReverseTree.critique_answer()`.

Current behavior:
- answer is judged for correctness and sufficiency
- accepted answers are stored in `answer_dict`
- rejected answers cause another ReAct iteration if steps remain
- forced final synthesis after max steps returns an answer with a synthetic
  critique marker rather than another judge pass

Current setting:
- critique still uses `thinking=True`

### Websearch Client Behavior
Implemented in `tree_based_method/utils.py`.

Current client behavior:
- all node threads share one global query semaphore
- all node threads share one global content-fetch semaphore
- identical in-flight requests are deduplicated
- timeout starts only when the HTTP request begins, not while waiting for the
  semaphore

Relevant hyperparameters:
- `WEBSEARCH_QUERY_TIMEOUT = 30`
- `WEBSEARCH_CONTENT_TIMEOUT = 20`
- `WEBSEARCH_MAX_INFLIGHT_QUERIES = 8`
- `WEBSEARCH_MAX_INFLIGHT_CONTENT = 4`
- endpoint: `http://localhost:8002/search`

Important current behavior:
- `SEARCH_WEB` uses only the local websearch service
- there is no DuckDuckGo fallback in the current code path

### Websearch Service
Configured in `agents/websearch/config.py` and launched by
`start_websearch.sh`.

Current service defaults:
- `WEBSEARCH_DEFAULT_PROVIDER = "tavily"`
- `WEBSEARCH_CACHE_ENABLED = true`
- `WEBSEARCH_CACHE_TTL_HOURS = 24`
- `WEBSEARCH_MAX_CONCURRENT = 1000`
- `WEBSEARCH_MAX_QUEUE_SIZE = 2000`
- `WEBSEARCH_PROXY_ENABLED = false`
- `WEBSEARCH_PROXY_TIMEOUT = 10`
- `WEBSEARCH_PARALLEL_TIMEOUT = 12`
- `WEBSEARCH_PORT = 8002`

Operational note:
- `start_websearch.sh` currently starts a single uvicorn process
- this means the service itself can still be a bottleneck even if the client is
  semaphore-limited

### LLM Backend Routing
Implemented in `tree_based_method/qwen.py`.

Current backend manager behavior:
- supports multiple OpenAI-compatible base URLs
- uses shared least-inflight load balancing across managers
- has failure cooldown per backend
- allows per-call timeout override

Relevant environment knobs:
- `LLM_BASE_URLS` / `LLM_BASE_URL`
- `LLM_API_KEY`
- `LLM_MODEL_NAME`
- `LLM_SYSTEM_PROMPT`
- `LLM_REASONING_EFFORT`
- `LLM_SELECTION_STRATEGY`
- `LLM_FAILURE_COOLDOWN_SEC`
- `LLM_BACKEND_WEIGHTS`

Default per-call timeout:
- `600s` in `QwenManager.call()` unless the caller overrides it

### Post-Run Analysis
Implemented in `optimizer.py`.

Current analyses:
- redundancy analysis
- search query analysis
- root information gain analysis
- coverage evaluation

Current behavior:
- many post-run LLM calls now use `thinking=False`
- several internal worker caps were removed, so parallelism scales with the
  number of items being analyzed

Relevant hyperparameters:
- `SEARCH_QUERY_ANALYSIS_TIMEOUT_SEC = 120`

Current notable prompt-size clips:
- root fact extraction clips one child answer to `12000` chars
- search query analysis clips one event observation to `2000` chars
- some redundancy helper previews clip answers to `300` chars

### Output Artifacts
Current per-run saves include:
- `question_tree.json`
- `question_metadata.json`
- `answers.json`
- `scratchpad.txt`
- `cost_counters.json`
- `solver_config.json`
- optional post-run reports:
  - `coverage_report.json`
  - `search_query_analysis.json`
  - `root_information_gain_analysis.json`
  - `redundancy_analysis.json`

Saved solver config includes:
- `solver_mode`
- `max_depth`
- `max_attempts`
- `max_agent_steps`
- `max_workers`
- `base_urls`
- `child_budget_by_depth`
- `ltm_source`

### Most Important Knobs In Practice
If only a small set is actively tuned, these currently matter most:
- `DEFAULT_MAX_DEPTH`
- `DEFAULT_MAX_AGENT_STEPS`
- `batch_size`
- `max_workers`
- `max_attempts`
- `DEFAULT_CHILD_BUDGET_BY_DEPTH`
- `WEBSEARCH_QUERY_TIMEOUT`
- `WEBSEARCH_CONTENT_TIMEOUT`
- `WEBSEARCH_MAX_INFLIGHT_QUERIES`
- `WEBSEARCH_MAX_INFLIGHT_CONTENT`
- visible search result cards per `SEARCH_WEB`: `10`
- scrape cap per `SCRAPE_RESULTS`: `3`
- final synthesis observation budget: `40000`

## Search Query Analysis And Reflection

### Purpose
This pipeline evaluates how well search queries performed during solving and
turns repeated patterns into reusable Search Query Rules for later runs.

### Stage 1: Search Traces Are Logged During Solving
During node solving in `reverse_tree.py`, search activity is written into node
metadata as search events. Each event may include:
- query
- step / attempt
- URLs scraped
- URL attempt details
- search errors
- useful / relevant flags
- scrape summary
- observation text

These event records are the raw inputs to the post-run search-query analyzer.

### Stage 2: Per-Run Post-Solve Search Query Analysis
After a sample finishes, `run_experiment.py` creates a `TreeOptimizer` and
calls `analyze_search_queries()`.

That function:
1. reads all node metadata
2. extracts each node's search events
3. decides which nodes are worth analyzing using `_should_analyze_search_node()`

Current selection reasons include:
- `multiple_searches`
- `search_error`
- `zero_scraped_urls`
- `no_useful_content`
- `no_relevant_content`
- `needed_retries`
- `node_failed`

Only nodes with one or more of these signals are sent to the detailed analyzer.

### Stage 3: One LLM Analysis Per Selected Node
Each selected node is analyzed separately in
`optimizer.py::_analyze_single_search_node(...)`.

The prompt for one node includes:
- node question
- node outcome
  - whether it was answered
  - final critique
  - retry count
  - reasons the node was selected for analysis
- ordered search events

For each search event, the prompt includes:
- query
- step
- attempt
- URLs scraped
- URL attempts
- URLs with content
- URL failures
- failure types
- scrape summary
- had useful content
- had relevant content
- search error
- observation
- URL attempt details

The LLM must return JSON with:
- `overall_assessment`
- `queries`
  - exact query
  - label: `good` / `weak` / `bad`
  - reason
- `failure_patterns`
- `recommended_query_rules`

### Observation Clipping In This Stage
In this per-node analysis prompt, each event's `observation` field is clipped to
`2000` characters.

Important clarification:
- this clip is only inside the per-node search-analysis prompt
- it is not a clip on the solver itself
- it is not a clip on saved metadata
- it is not the later batch-level rule-synthesis prompt

### Stage 4: Heuristic Fallback If Node Analysis Fails
If the per-node JSON analysis fails, the code falls back to a heuristic labeler:
- `bad` if:
  - search error
  - zero scraped URLs
  - no useful content
  - no relevant content
- otherwise `weak`

This fallback also emits:
- `overall_assessment`
- `queries`
- `failure_patterns`
- empty `recommended_query_rules`

### Stage 5: Run-Level Search Query Analysis Report
After all selected nodes are analyzed, `analyze_search_queries()` returns a
run-level report containing:
- `summary`
  - analyzed nodes
  - total queries analyzed
  - counts of good / weak / bad
  - repeated wasted query groups
  - analysis failures
- `nodes`
  - the detailed per-node search-query analyses

This report is stored in:
- `run_data["search_query_analysis"]`

and saved in the run folder as:
- `search_query_analysis.json`

### Stage 6: Batch-Level Search Query Reflection
After a batch of runs completes, `run_experiment.py` calls
`_batch_reflect_search_queries(...)`.

This function collects the per-node analyses across the whole batch and builds a
summary for each analyzed node containing:
- question
- customer / industry
- selection reasons
- search count
- overall assessment
- per-query labels
- failure patterns
- candidate query rules from the node analysis

### Stage 7: Batch-Level Rule Synthesis
The batch summary is passed to one synthesis prompt that asks the LLM to update
only the Search Query Rules.

The instruction is to:
- write rules in first person
- focus only on query-writing / retry behavior
- keep good rules
- modify harmful rules
- add missing rules
- abstract away from one-off specifics
- avoid decomposition rules

The output is a bullet-list rule section that becomes the new Search Query
Rules block in the strategy document.

### Stage 8: Reuse In Future Runs
The synthesized Search Query Rules are later injected back into solver prompts,
including:
- search query generation
- search-related planner prompts

So the end-to-end learning loop is:
- solve
- log search traces
- analyze per-node query quality
- aggregate across the batch
- synthesize Search Query Rules
- reuse those rules in future runs

## 2026-03-14 Model Hosting Notes

### Environment Findings
- `tmux 3.2a` is installed.
- System `python3` does not have `pip`, so it is not a good serving target.
- `/home/colligo/miniconda3/bin/python` has:
  - `vllm 0.13.0`
  - `openai 2.14.0`
  - `transformers 5.3.0`
- The local code already expects an OpenAI-compatible server at
  `http://localhost:8000/v1`.
- `/home/colligo` only has about `33G` free, while `/code` has about `5.2T`
  free and is writable.

### Current Live Servers
- Port `8000` is currently served by:
  - `python -m vllm.entrypoints.openai.api_server --model openai/gpt-oss-120b`
  - `--tensor-parallel-size 4`
  - `--max-model-len 65536`
  - `--gpu-memory-utilization 0.92`
  - `--max-num-seqs 256`
  - `--max-num-batched-tokens 131072`
- Port `8001` is also serving `openai/gpt-oss-120b` with the same settings.
- Existing tmux sessions include `vllm` and `vllm2`, which likely correspond to
  those two servers.

### Implementation Decisions
- The repo default model should move from `openai/gpt-oss-120b` to
  `Qwen/Qwen3.5-35B-A3B`.
- The local server should remain on port `8000`.
- A reusable shell launcher should manage replace-vs-abort behavior instead of
  blindly stealing the port.
- A smoke-test client should validate `/v1/models` and a basic chat completion
  after startup.
- The launcher should use a dedicated env instead of the base Conda Python.
- Model and cache files should be placed under `/code`, not under `/home`.
- The official Qwen3.5 model card says:
  - `SGLang`: supported
  - `vLLM`: not supported yet
- The implementation therefore has to pivot from `vLLM` to `SGLang` for the
  actual live server.
- Python `3.13` is also a poor fit for the `sglang` install on this host
  because it triggers a Rust build for `outlines_core`.
- The dedicated serving env should therefore be a Conda Python `3.10` env at
  `/home/colligo/miniconda3/envs/qwen35-sglang-py310`.
- `sglang` then requires a newer `CuDNN` package in that env:
  - `nvidia-cudnn-cu12==9.16.0.29`
- Even after that package upgrade, SGLang still detects `CuDNN 9.10` at
  runtime on this host, so the launcher currently sets
  `SGLANG_DISABLE_CUDNN_CHECK=1` as a pragmatic text-only-serving workaround.
- The old port-`8001` `gpt-oss` server is the process occupying GPUs `4-7`.
- Once that server is retired, the Qwen launcher should return to:
  - `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`
  - `--tp 8`

### Files Added or Updated
- `qwen.py`
  - Default model now targets Qwen3.5.
  - Base URL and model name can be overridden by environment variables.
  - `reasoning_effort` is no longer forced for every request.
- `start_qwen35_tmux.sh`
  - Starts the Qwen server in a named tmux session using `sglang.launch_server`.
  - Refuses to take over a busy port unless `--replace` is supplied.
  - Defaults the tmux session name to `sglang-qwen35`.
- `prepare_qwen35_env.sh`
  - Creates a dedicated Conda Python `3.10` env.
  - Installs `sglang`.
- `smoke_test_llm_server.py`
  - Confirms the server lists models and can answer one chat request.

### Remaining Execution Step
- Install `sglang` into the dedicated serving env, replace the current
  `gpt-oss-120b` listener on port `8000` with the new `Qwen3.5-35B-A3B` tmux
  session, and run the smoke test against it.

### Current Live Status
- `qwen.py` now defaults to `Qwen/Qwen3.5-35B-A3B`.
- A dedicated Conda env exists at
  `/home/colligo/miniconda3/envs/qwen35-sglang-py310`.
- The live launcher is currently:
  - `tmux` session: `sglang-qwen35`
  - port: `8000`
  - target GPUs: `0,1,2,3,4,5,6,7`
  - target tensor parallel: `8`
- The current run has progressed past backend startup and into model weight
  download/loading.
- As of the latest check, `http://localhost:8000/v1` is not listening yet
  because the first weight download/load is still in progress.

## 2026-03-14 Serving Benchmark Plan

### Purpose
Quantify the live `Qwen/Qwen3.5-35B-A3B` deployment on port `8000` so the
`SGLang` choice can be judged with measured latency and throughput instead of
assumptions.

### Benchmark Scope
- Single-request latency:
  - first-token latency
  - total latency
  - output tokens per second
- Long-context impact:
  - approximately `32k`
  - approximately `64k`
  - approximately `100k` prompt tokens
- Concurrent throughput:
  - multiple simultaneous requests against the same `8000` endpoint
  - aggregate output tokens per second
  - request throughput and latency distribution

### Benchmark Design Notes
- Use the local `transformers` tokenizer for `Qwen/Qwen3.5-35B-A3B` so prompt
  sizes are measured in real model tokens instead of rough character counts.
- Use unique synthetic prompt bodies per request to avoid prefix-cache reuse
  distorting the long-context numbers.
- Keep output lengths capped so the long-context measurements mainly reflect
  prefill cost, while the concurrency run reflects practical decode load.
- Execute the actual API benchmark outside the sandbox because localhost
  network calls are blocked inside the sandbox on this host.

### Benchmark Implementation
- Added `benchmark_llm_server.py`.
- The harness:
  - lists the served models from `http://localhost:8000/v1`
  - loads the Qwen tokenizer from the local HF cache
  - falls back to the cached snapshot with `Qwen2TokenizerFast` because the
    local `transformers 4.57.1` package does not recognize model type
    `qwen3_5_moe`
  - builds synthetic prompts to target real prompt-token counts
  - measures streaming TTFT and decode rate for long contexts
  - measures non-stream concurrent throughput for `8` simultaneous requests
  - saves a JSON report under `benchmark_results/`

### Benchmark Results
Source file:
- `benchmark_results/llm_server_benchmark_20260314_104712.json`

Warmup:
- readiness request latency: `0.29s`

## 2026-03-16 Search Query Learning Update

### Purpose
Add a second post-run learning signal besides VP coverage so the system can
learn which search-query patterns waste search budget.

### Implementation Decisions
- Query-quality learning is added as a separate signal from VP coverage.
- Strategy storage stays in one document, but is now split into two sections:
  - `Question Decomposition Rules`
  - `Search Query Rules`
- The two sections are generated independently to avoid interference, then
  merged deterministically.
- Query analysis is selective, not universal:
  - analyze nodes with multiple searches
  - analyze nodes with empty/no-useful searches
  - analyze nodes with explicit search errors
  - analyze nodes that needed retries or failed after searching

### Code Changes
- `reverse_tree.py`
  - added normalized `search_events` to question metadata
  - ReAct and bounded solver paths now log per-query search events
  - strategy section parsing was added so:
    - decomposition prompts use only decomposition rules
    - search planners/query writers use only search-query rules
- `optimizer.py`
  - added `analyze_search_queries()`
  - uses one LLM backtracking pass per selected node to label queries as
    `good`, `weak`, or `bad`
  - emits failure patterns and candidate search-query rules
- `run_experiment.py`
  - computes `search_query_analysis` per run
  - saves `search_query_analysis.json`
  - strategy reflection is now split:
    - VP coverage -> decomposition rules
    - search-query analysis -> search-query rules
  - final strategy is assembled as a two-section document

## 2026-03-16 Search Learning Refinements

### Purpose
Make the new search-query learning signal reliable enough for real runs by:
- preserving richer scrape-failure diagnostics
- preventing malformed ReAct `ACTION_INPUT` parsing from corrupting queries
- separating "scrape succeeded" from "content was actually relevant"

### Key Fixes

#### 1. ReAct `ACTION_INPUT` contamination fix
- The ReAct parser in `reverse_tree.py` was previously too permissive:
  - it captured everything after `ACTION_INPUT:` until end-of-output
  - if the model hallucinated an `OBSERVATION:` block inside the same reply,
    that text became part of the executed search query
- Fixed by:
  - tightening `_parse_agent_action()` to stop at the next section header
  - adding `_sanitize_agent_action_input()` as a second defensive cleanup step
- Result:
  - executed `SEARCH_WEB` queries are now clean again
  - this was a real execution bug, not just a logging bug

#### 2. Per-URL scrape diagnostics
- Added structured scrape metadata to the search pipeline.
- `utils.py` now supports optional metadata return for:
  - `_scrape_via_websearch()`
  - `_scrape_direct()`
  - `scrape_webpage()`
  - `get_formatted_scraped_webpage()`
- Search events now store:
  - `url_attempts`
  - `num_urls_attempted`
  - `num_urls_with_content`
  - `num_urls_failed`
  - `failure_types`
  - `scrape_summary`
- This allows post-run search analysis to distinguish:
  - true scrape failures like `http_error`, `timeout`, `empty_content`
  - from successful but irrelevant pages

#### 3. Compatibility fallback for long-lived processes
- One run exposed:
  - `scrape_webpage() got an unexpected keyword argument 'return_metadata'`
- Root cause:
  - a long-lived Python process had loaded an older `utils.scrape_webpage`
    before the new signature was introduced
- Added a compatibility fallback in `_scrape_url_with_cache()`:
  - if that exact signature mismatch occurs, it falls back to the legacy call
  - and marks the result as `legacy_scrape_webpage`
- This guards the runtime, but a fresh Python restart is still required to get
  the full metadata-returning path consistently

#### 4. `had_useful_content` vs `had_relevant_content`
- Previously we only had a coarse signal equivalent to:
  - "did scraping return text?"
- That was too weak because irrelevant garbage pages looked successful if they
  returned any text at all.
- Added a second metadata field:
  - `had_relevant_content`
- Current behavior:
  - `had_useful_content`
    - tracks whether scraping / extraction yielded content
  - `had_relevant_content`
    - heuristically tracks whether the extracted evidence actually appears
      relevant to the node question
- The initial v1 relevance heuristic is string-based and intentionally cheap:
  - it looks for strong negative phrases in the extractor output, such as
    `No relevant information found.` or unrelated footer/noise descriptions
- Important scope decision:
  - this new relevance signal is used for post-run learning quality
  - it does **not** currently change live ReAct search behavior

#### 5. Search-query analysis now uses scrape diagnostics and relevance
- `optimizer.py -> analyze_search_queries()` now sees more than raw query text.
- Per-event analysis context now includes:
  - URL attempt details
  - scrape summary
  - failure types
  - `had_useful_content`
  - `had_relevant_content`
- This makes it possible to learn rules such as:
  - avoid query patterns that repeatedly land on scrapeable but irrelevant
    pages
  - distinguish "bad search angle" from "good angle but blocked URL"

#### 6. Parallel search-query analysis with progress
- `optimizer.py -> analyze_search_queries()` was made parallel across nodes.
- The per-node LLM analyses now run in a `ThreadPoolExecutor`.
- A `tqdm` progress bar is shown during this phase.
- Added a per-node fallback so one analysis failure does not abort the whole
  run:
  - failed node analyses are downgraded to heuristic labels

### Temporary Debug Prints
- Temporary ReAct runtime prints were added briefly to inspect:
  - chosen action
  - sanitized query
  - scrape summary
  - critique result
- Those prints have since been removed after validation.
- The permanent fixes remain:
  - cleaned query parsing
  - richer search-event metadata
  - relevance split

### Current State
- Search-query learning is now a stable second signal beside VP coverage.
- Strategy updates remain separated:
  - VP coverage -> `Question Decomposition Rules`
  - search-query analysis -> `Search Query Rules`
- The full merged strategy is still what gets printed and persisted after each
  batch.

### Validation
- `py_compile` passed for:
  - `reverse_tree.py`
  - `optimizer.py`
  - `run_experiment.py`
- Synthetic sanity check confirmed:
  - query analysis summary counts are populated
  - recommended search-query rules are extracted
  - final strategy assembly produces the expected two-section structure

Long-context single-request runs:
- target `32k`
  - actual prompt tokens: `32088`
  - TTFT: `1.03s`
  - total latency: `1.22s`
  - completion tokens: `32`
  - decode throughput: `165.88` tokens/s
- target `64k`
  - actual prompt tokens: `63816`
  - TTFT: `1.78s`
  - total latency: `1.99s`
  - completion tokens: `32`
  - decode throughput: `151.32` tokens/s
- target `100k`
  - actual prompt tokens: `100155`
  - TTFT: `3.16s`
  - total latency: `3.39s`
  - completion tokens: `32`
  - decode throughput: `140.89` tokens/s

Concurrent run:
- concurrency: `8`
- request count: `8`
- target prompt tokens per request: about `4.1k`
- wall time: `1.71s`
- request throughput: `4.67` req/s
- aggregate completion throughput: `447.91` completion tokens/s
- aggregate total token throughput: `20258.41` tokens/s
- latency p50: `1.70s`
- latency p95: `1.70s`

### Sanity Check
- Ran one extra non-stream `100k` request and compared:
  - local tokenizer prompt tokens: `99857`
  - server-reported prompt tokens: `99857`
  - server-reported completion tokens: `32`
  - latency: `3.38s`
- This confirms the tokenizer-based prompt sizing is matching the server’s own
  accounting for at least the `100k` case.

### Interpretation
- The current `SGLang` deployment is performing well on this host.
- The measured long-context TTFT is low enough that `SGLang` is not showing an
  obvious practical disadvantage versus the user’s original expectation of
  `vLLM`.
- The bigger cost concern right now is Qwen’s default reasoning output rather
  than the choice of serving engine, since the model is spending completion
  budget on visible thinking traces unless that is explicitly disabled.

## 2026-03-14 Qwen Call Toggle

### Purpose
Make it easy for repo code to opt in or out of Qwen visible reasoning on a
per-call basis without manually constructing `extra_body`.

### Change
- Updated `QwenManager.call()` in `qwen.py` to accept:
  - `thinking: Optional[bool] = None`
- When `thinking` is set:
  - `thinking=False` sends
    `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`
  - `thinking=True` sends
    `extra_body={"chat_template_kwargs": {"enable_thinking": True}}`
- The implementation preserves any existing `extra_body` fields and only
  merges the nested `chat_template_kwargs.enable_thinking` value.
- The return contract is now:
  - if `thinking` is omitted: plain string response for backwards
    compatibility
  - if `thinking=True`: dict with parsed `reasoning` and `message`
  - if `thinking=False`: dict with `reasoning=None` and `message=<full reply>`
- Parsing logic handles the actual server output shape seen on this host:
  - it first supports normal `<think> ... </think>` output
  - it also supports the observed Qwen/SGLang variant where the opening tag is
    replaced by `Thinking Process:` but the closing `</think>` remains

### Expected Usage
- `qwen.call(messages=..., thinking=False, max_tokens=...)`
- `qwen.call(messages=..., thinking=True, max_tokens=...)`

### Validation Plan
- Run one call through `QwenManager.call(..., thinking=False)` and confirm the
  output no longer starts with the visible `Thinking Process:` trace.

### Validation Result
- Verified live against `http://localhost:8000/v1`:
  - `thinking=True` returned:
    - `{"reasoning": "...", "message": "42"}`
  - `thinking=False` returned:
    - `{"reasoning": None, "message": "42"}`
  - omitting `thinking` still returned the original plain string beginning with
    `Thinking Process:`

## 2026-03-14 Qwen Call-Site Migration

### Purpose
Align the main reverse-tree experiment files with the new structured
`QwenManager.call()` return contract.

### Files Updated
- `reverse_tree.py`
- `optimizer.py`
- `run_experiment.py`

### Contract Applied
- Every `QwenManager.call()` in those three files now passes an explicit
  `thinking=` value.
- Every updated call reads `["full_text"]` from the returned dict.

### Thinking Decisions
- `thinking=True`
  - reverse-tree decomposition in `question_breakdown()`
    - this already had a caller-facing `thinking` flag and stores the raw
      decomposition trace in `thinking_reverse_tree`
  - search-query generation in `generate_search_queries()`
    - keep the raw query-generation trace in `thinking_search_queries`
- `thinking=False`
  - JSON extraction, critique, memory recall, answer generation, scratchpad
    synthesis, long-term-memory extraction, coverage checks, reflection
    synthesis, and ground-truth extraction
  - these outputs are consumed as clean structured artifacts or reused in later
    prompts, so hidden reasoning would only pollute parsing and stored memory

### Validation
- `py_compile` passed for:
  - `reverse_tree.py`
  - `optimizer.py`
  - `run_experiment.py`
- Live sanity check:
  - `ReverseTree.question_breakdown(..., thinking=True)` returned:
    - parsed `questions` as a Python list
    - `raw` as a string beginning with `Thinking Process:`
  - this confirms the explicit `thinking=True` + `["full_text"]` path works in
    the live runtime.

## 2026-03-14 Direct JSON From Thinking Calls

### Purpose
Remove the unnecessary second LLM pass for list-producing tasks that already
benefit from hidden reasoning, while keeping the older extractor as a safety
fallback.

### Change
- Updated `reverse_tree.py` so these paths now:
  1. call Qwen with `thinking=True` or caller-controlled `thinking`
  2. require the final answer to be ONLY a valid JSON list
  3. parse `response["message"]` directly
  4. fall back to `_extract_questions(...)` only if direct JSON parsing fails
- Affected methods:
  - `question_breakdown()`
  - `generate_search_queries()`
- Added helper methods:
  - `_parse_json_list_strict()`
  - `_parse_or_repair_list_response()`

### Rationale
- This preserves hidden reasoning in `response["reasoning"]` /
  `response["full_text"]` while avoiding a second formatting call in the common
  case.
- It reduces latency and cost for decomposition/query-generation steps.
- It keeps the old extractor available as a repair path for malformed JSON.

### Validation
- `py_compile` passed for `reverse_tree.py`.
- Live checks against `http://localhost:8000/v1` succeeded:
  - `question_breakdown(..., thinking=True)` returned a parsed list of `4`
    questions while still storing a raw response beginning with
    `Thinking Process:`
  - `generate_search_queries(...)` returned a parsed list of `5` search queries
    while still storing a raw response beginning with `Thinking Process:`

## 2026-03-20 Decomposition Rule Learner And Search-Card ReAct Update

### Purpose
Improve two live parts of the system:
- make decomposition-rule learning incremental instead of batch-overwrite
- stop the ReAct solver from blindly scraping the top search results

### Decomposition Rule Learner

#### Design Change
- `run_experiment.py` no longer rewrites the full decomposition strategy after
  each batch.
- Batch reflection now emits raw incremental updates:
  - `rules_to_keep`
  - `rules_to_add`
  - `rules_to_weaken`
  - `rules_to_remove_candidate`
- A second LLM call canonicalizes those raw rules into cleaner generic
  first-person rules before they are merged into persistent state.

#### Rule State
- The tracked object is now the canonical rule, not the raw phrasing.
- Each rule stores:
  - `text`
  - `kind`
  - `support_batches`
  - `contradiction_batches`
  - `support_count`
  - `contradiction_count`
  - `raw_variants`
  - `last_updated_batch`
- Support and contradiction are counted by batch membership, not by raw-string
  frequency.

#### Merge Behavior
- `rules_to_keep` and `rules_to_add` contribute support evidence.
- `rules_to_weaken` and `rules_to_remove_candidate` contribute contradiction
  evidence.
- Contradiction-only updates do not create brand-new rules anymore.
- Batch ids now come from the real batch number rather than being inferred from
  strategy-history length.

#### Saved Artifacts
- Added batch-level artifacts for inspection:
  - `decomposition_rule_updates_raw.json`
  - `decomposition_rule_updates_canonical.json`
  - `decomposition_canonicalization_prompt.txt`
  - `decomposition_canonicalization_response.txt`

#### Runtime Visibility
- Added explicit progress prints during decomposition reflection:
  - `Synthesizing raw decomposition rule updates...`
  - `Canonicalizing decomposition rule updates...`
  - `Merging canonical decomposition rule state...`

### ReAct Search Flow

#### Design Change
- `reverse_tree.py` now separates candidate retrieval from scraping.
- `SEARCH_WEB` no longer immediately scrapes the top URLs.
- It first returns ranked result cards with:
  - title
  - domain
  - URL
  - snippet
- The agent then decides whether to:
  - run `SCRAPE_RESULTS`
  - reformulate with another `SEARCH_WEB`
  - or `GENERATE_ANSWER`

#### New Tooling
- Added `SCRAPE_RESULTS`.
- The model chooses which result indices to open.
- Scraping is capped to at most `3` selected results.

#### Ranking And Logging
- Added lightweight pre-scrape ranking based on:
  - query/question token overlap
  - simple domain heuristics
  - snippet presence
- Search metadata now stores:
  - candidate results shown to the model
  - selected result indices
  - scraped URLs
  - per-URL scrape attempts
  - scrape summary

### ReAct Prompt Tightening
- The solver prompt was updated so the model is told:
  - broad questions are often too large for one search or one page
  - think in smaller evidence targets before searching
  - do not invent observations, scraped content, or future actions

### Child Context Prompting
- Child Q/A context is now phrased as:
  - `You already know the answers to these previously solved questions:`
- This keeps previously solved subtree answers available without framing them
  as uncertain hints.

### Current Scope
- These are the active changes from this line of work.
- An experimental `atomic_parallel` solver was tried briefly and then removed.
- The current live solver modes remain:
  - `react_levelwise`
  - `react_legacy`
  - `levelwise_retry`

### Validation
- `python3 -m py_compile tree_based_method/run_experiment.py`
- `python3 -m py_compile tree_based_method/reverse_tree.py`
