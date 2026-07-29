#!/usr/bin/env python3
"""Run score_iterative_experiment with GPT (Azure gpt-5-mini) as the judge.

The scorer's `model` is built from `qwen.QwenManager` at module-import time.
By monkey-patching qwen.QwenManager -> GPTManager BEFORE we import
score_iterative_experiment, the module-level `model = QwenManager(...)` line
constructs a GPTManager instead, so all judge calls hit Azure GPT.

Usage:
    python -u score_with_gpt_judge.py \
        --experiment_dir outputs/full_119_gpt \
        --output outputs/full_119_gpt/scores_gpt_judge.json \
        --use_result_json --max_workers 30
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qwen  # noqa: E402
from gpt_manager import GPTManager  # noqa: E402

# Patch BEFORE score_iterative_experiment is imported.
qwen.QwenManager = GPTManager
print("[score_with_gpt_judge] Patched qwen.QwenManager -> GPTManager (judge)", flush=True)

import score_iterative_experiment  # noqa: E402

print(
    f"[score_with_gpt_judge] Judge model class: "
    f"{type(score_iterative_experiment.model).__name__}",
    flush=True,
)

if __name__ == "__main__":
    score_iterative_experiment.main()
