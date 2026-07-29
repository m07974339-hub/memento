# Legal Task — SCOTUS Outcome Prediction Pipeline

Adapts the reverse-tree dynamic-tree pipeline to predict US Supreme Court case outcomes.
The model decomposes a prediction question into sub-questions, runs a ReAct web-search agent
on each (date-restricted to before the decision), and synthesises bottom-up to a final prediction.
Between batches it learns craft/domain/decomp/web-action rules via `run_training.py`.

## Files

## Files

| File | Purpose |
|---|---|
| `reverse_tree.py` | Modified from sales — legal decomposition prompts, `task_mode="legal"`, PII removal for anti-leakage |
| `run_training.py` | Modified from sales — defines `IterativeTrainer` with `LEGAL_TASK_CONTEXT`, `LEGAL_PIPELINE_CONTEXT`, legal domain store. Core training class imported by all run scripts. |
| `prepare_legal_data.py` | Loads Oyez SCOTUS data, formats cases into train/test records. Run once before anything else. |
| `filter_leaked_cases.py` | **Input data cleaning** — issues the bare case-name query with a 5-year date cutoff and LLM-judges whether results reveal the outcome; removes leaky cases |
| `run_test_eval.py` | Main prediction script — evaluates one config on the test set, batched. Pass `--checkpoint` to load trained caches; omit for baseline. Run twice in parallel (baseline + final) in separate tmux sessions. |
| `run_test_eval_gpt.py` | GPT-backed version of `run_test_eval.py` — monkey-patches `QwenManager → GPTManager` for actor/reflection while keeping Qwen as judge for comparability with prior runs. |
| `score_run_folder.py` | Standalone scoring — walks an output folder and LLM-judges each prediction against ground truth |
| `parametric_leak_filter.py` | **Output analysis** — scans model answers for parametric leakage signals (U.S. Reports citations, justice names, vote breakdowns); re-scores results on clean subset only |

## Data (`data/`)

| File | Description |
|---|---|
| `legal_test_120.json` | Main held-out test set (120 SCOTUS cases, post-2010, leak-filtered) |
| `legal_train_60_v2.json` | Training set (60 cases, v2) |
| `legal_clean_pool_v2.json` | Full cleaned pool after `filter_leaked_cases.py` — source for all train/test splits |

## Typical workflow

```
# 1. Prep data
python prepare_legal_data.py

# 2. Filter leaky cases
python filter_leaked_cases.py --oyez_path <path> --out_dir experiment_data

# 3a. Baseline prediction (no caches)
python run_test_eval.py \
    --test_data data/legal_test_120.json \
    --out_dir outputs/test_baseline \
    --batch_size 10

# 3b. Trained prediction (with checkpoint)
python run_test_eval.py \
    --test_data data/legal_test_120.json \
    --checkpoint outputs/<training_run>/checkpoints/checkpoint_batch_6.json \
    --out_dir outputs/test_final \
    --batch_size 10

# 4. Score
python score_run_folder.py outputs/test_final

# 5. Check for parametric leakage in results
python parametric_leak_filter.py
```

## Dependencies

Expects the rest of `dynamic_tree/` to be on the Python path — specifically `qwen.py`,
`optimizer.py`, `sdr_data_loader.py`, and `run_training.py` (with legal constants).
The vLLM server should be running on ports 31001–31004 before running any pipeline script.
