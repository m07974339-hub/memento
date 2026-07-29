#!/usr/bin/env python3
"""GPT-backed launcher for run_training.py.

- Actor / critique / reflection / consolidation calls: routed through Azure GPT
  by monkey-patching qwen.QwenManager -> gpt_manager.GPTManager.
- Scorer (score_iterative_experiment.model): kept on Qwen so judging is
  consistent with all prior runs (fair comparison).

CLI args are forwarded verbatim to run_training.main().

Example:
    python -u run_training_gpt.py \
        --data experiment_data/ground_truth_as_train_set_minus_6_months_sample_60_seed42.json \
        --batch_size 10 --max_agent_steps 10 --question_budget 25 \
        --num_reflection_checkpoints 2 --exploration_budget 3 \
        --output_dir outputs/training_60samples_gpt --max_workers 20
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qwen  # noqa: E402

# Step 1: Pre-import the scorer so its module-level `model = QwenManager(...)`
# binds to the REAL Qwen client (Qwen-judge for fair comparison).
import score_iterative_experiment  # noqa: E402,F401

print(
    f"[run_training_gpt] Scorer locked to Qwen "
    f"(score_iterative_experiment.model = {type(score_iterative_experiment.model).__name__})",
    flush=True,
)

# Step 2a: stash original Qwen as qwen._OrigQwenManager so the two
# retrieval-style selection LLM calls in run_training keep using Qwen.
qwen._OrigQwenManager = qwen.QwenManager

# Step 2b: Now patch qwen.QwenManager -> GPTManager. All subsequent
# `from qwen import QwenManager` calls (in run_training / reverse_tree)
# will pick up GPTManager. The scorer's `model` instance is unaffected
# because it was already constructed in Step 1.
from gpt_manager import GPTManager  # noqa: E402

qwen.QwenManager = GPTManager
print(
    "[run_training_gpt] Stashed _OrigQwenManager (Qwen) for craft/decomp selection; "
    "patched qwen.QwenManager -> GPTManager for everything else.",
    flush=True,
)

# Step 3: Hand off to run_training's main().
import run_training  # noqa: E402

if __name__ == "__main__":
    run_training.main()
