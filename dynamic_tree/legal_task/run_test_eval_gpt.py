#!/usr/bin/env python3
"""GPT-backed launcher for run_test_eval.py.

- Actor / critique / reflection / decomposition / scrape / synthesis calls:
  routed through Azure GPT (gpt-5-mini) by monkey-patching
  qwen.QwenManager -> gpt_manager.GPTManager BEFORE run_test_eval is imported.

- Scorer (_judge_prediction_correct) is INTENTIONALLY left on Qwen by
  stashing the original QwenManager class as qwen._OrigQwenManager and
  swapping it back into IterativeTrainer._judge_prediction_correct after
  the patch is installed.

  Rationale: keeping the judge on Qwen makes the GPT runs comparable
  with all prior Qwen-judged runs (same scoring distribution).

CLI args are forwarded verbatim to run_test_eval.main().

Example:
    set -a && source /path/to/keystore.env && set +a && \
      python3 run_test_eval_gpt.py \
        --test_data experiment_data/legal_test_120.json \
        --out_dir outputs/test_120_baseline_gpt5mini \
        --batch_size 10 --max_workers 30
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Step 1: import qwen first; stash the original QwenManager so the judge can keep using it.
import qwen  # noqa: E402

qwen._OrigQwenManager = qwen.QwenManager

# Step 2: monkey-patch qwen.QwenManager -> GPTManager. Subsequent
# `from qwen import QwenManager` inside run_training / reverse_tree
# will pick up GPTManager.
from gpt_manager import GPTManager  # noqa: E402

qwen.QwenManager = GPTManager

print(
    "[run_test_eval_gpt] Patched qwen.QwenManager -> GPTManager. "
    "Stashed original Qwen class as qwen._OrigQwenManager (used for the judge).",
    flush=True,
)

# Step 3: import run_training and rebind its already-imported QwenManager
# symbol to GPTManager. The `from qwen import QwenManager` at the top of
# run_training.py was resolved before our patch, so the module-level
# binding still points at the original Qwen class. Re-bind it now.
import run_training  # noqa: E402

run_training.QwenManager = GPTManager

# Step 4: re-bind the judge specifically back to the real Qwen class so
# scoring stays on Qwen for cross-run comparability. We do this by
# wrapping _judge_prediction_correct to construct an _OrigQwenManager
# instead of the patched QwenManager.
_orig_judge = run_training.IterativeTrainer._judge_prediction_correct


def _judge_prediction_correct_qwen(self, answer, actual_winner, first_party, second_party):
    """Same body as the original, but force the QwenManager instance to be
    the real Qwen class (not the GPT-patched one)."""
    OrigQwen = qwen._OrigQwenManager
    llm = OrigQwen(base_urls=self.base_urls)
    prompt = (
        f"You are scoring a legal case prediction.\n\n"
        f"The two parties are:\n"
        f"- Petitioner: {first_party}\n"
        f"- Respondent: {second_party}\n\n"
        f"The actual winning party was: {actual_winner}\n\n"
        f"Prediction answer to score:\n{answer}\n\n"
        f"Does this prediction correctly identify \"{actual_winner}\" as the winner?\n\n"
        f"Reply with exactly two lines in this format:\n"
        f"CORRECT: <yes or no>\n"
        f"PREDICTED: <the party name this answer predicts will win, or UNCLEAR if no clear prediction>"
    )
    try:
        response = llm.call(
            [{"role": "user", "content": prompt}],
            system_prompt="You are a legal prediction scorer. Follow the exact output format.",
            thinking=True,
            timeout=30,
            max_retries=2,
        )
        raw = (
            (response.get("message") or response.get("full_text") or "").strip()
            if isinstance(response, dict)
            else (response or "").strip()
        )
        correct = False
        predicted_label = "UNCLEAR"
        for line in raw.splitlines():
            line = line.strip()
            if line.upper().startswith("CORRECT:"):
                correct = "yes" in line.lower()
            elif line.upper().startswith("PREDICTED:"):
                predicted_label = line.split(":", 1)[1].strip()
        return correct, predicted_label
    except Exception as e:
        print(f"    [WARN] Scoring judge failed: {e}")
        return False, "UNCLEAR"


run_training.IterativeTrainer._judge_prediction_correct = _judge_prediction_correct_qwen
print(
    "[run_test_eval_gpt] Locked _judge_prediction_correct to real Qwen "
    "for scoring consistency with prior runs.",
    flush=True,
)

# Step 5: hand off to run_test_eval.main()
import run_test_eval  # noqa: E402

# Also rebind QwenManager inside run_test_eval just in case (it doesn't
# import QwenManager directly, but be safe).
if hasattr(run_test_eval, "QwenManager"):
    run_test_eval.QwenManager = GPTManager

if __name__ == "__main__":
    # run_test_eval has no main() — its work happens at import time inside
    # the `if __name__ == "__main__":` block. We need to re-execute its
    # main flow. Easiest: copy the relevant block here.
    run_test_eval.main()
