#!/usr/bin/env python3
"""GPT-backed launcher for run_forward_pass.py.

Same routing pattern as run_ablation_full_gpt.py:
- Actor / critique / reflection / synthesis: Azure GPT (gpt-5-mini).
- Per-sample selection LLMs (_filter_craft_for_sample,
  _select_decomposition_rules_for_sample): kept on Qwen via _OrigQwenManager
  (preserved before the monkey-patch).
- Scorer (score_iterative_experiment.model): kept on Qwen for fair comparison.

CLI args are forwarded verbatim to run_forward_pass.main(). Use
`GPT_REASONING_EFFORT=low` (or pass via env) to control reasoning effort.
"""
from __future__ import annotations

import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qwen  # noqa: E402

# Step 1: lock scorer to Qwen by pre-importing the scoring module so its
# module-level `model = QwenManager(...)` instance is built before the patch.
import score_iterative_experiment  # noqa: E402,F401
print(
    f"[run_forward_pass_gpt] Scorer locked to Qwen "
    f"(score_iterative_experiment.model = {type(score_iterative_experiment.model).__name__})",
    flush=True,
)

# Step 2: stash original Qwen for craft/decomp selection callsites
qwen._OrigQwenManager = qwen.QwenManager

# Step 3: patch QwenManager -> GPTManager for actor/critique/reflection/synthesis
from gpt_manager import GPTManager  # noqa: E402
qwen.QwenManager = GPTManager
print(
    "[run_forward_pass_gpt] Stashed _OrigQwenManager (Qwen) for craft/decomp selection; "
    "patched qwen.QwenManager -> GPTManager for everything else.",
    flush=True,
)

# Step 4: run the forward-pass script (top-level execution).
script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_forward_pass.py")
runpy.run_path(script_path, run_name="__main__")
