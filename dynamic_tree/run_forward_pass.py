"""
Forward pass only — no learning, no consolidation, no scoring.

Loads memory from EITHER a training checkpoint or a training-output directory
that contains the final_*.json/.txt aggregate artifacts, then runs inference
on a held-out test set. Per-tier memory injection can be disabled via flags.

Usage examples:

    # Full memory from checkpoint
    python run_forward_pass.py \
        --checkpoint outputs/training_60samples_v4/checkpoints/latest.json \
        --data .../test_119.json \
        --output_dir outputs/forward_pass_full

    # Full memory from final_* artifacts (no checkpoint needed)
    python run_forward_pass.py \
        --train_out outputs/training_60samples_v4 \
        --data .../test_119.json \
        --output_dir outputs/forward_pass_full

    # Baseline / no memory (procedural + declarative wiped, decomp rules fully empty)
    python run_forward_pass.py \
        --train_out outputs/training_60samples_v4 \
        --data .../test_119.json \
        --output_dir outputs/baseline_no_memory \
        --disable_craft --disable_domain --disable_web_action_rules --no_decomp_rules

    # Procedural-only (craft + decomp + web rules, no domain store)
    python run_forward_pass.py \
        --train_out outputs/training_60samples_v4 \
        --data .../test_119.json \
        --output_dir outputs/procedural_only \
        --disable_domain
"""

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

from run_training import IterativeTrainer


def _load_artifacts_from_train_out(trainer, train_out_dir):
    """Load M1..M4 from the four final_* files produced by a training run.
    Alternative to _load_checkpoint(), useful when a full checkpoint isn't
    available but the final aggregated artifacts are.
    """
    craft_path = os.path.join(train_out_dir, "final_craft_knowledge.txt")
    domain_path = os.path.join(train_out_dir, "final_domain_store.json")
    web_rules_path = os.path.join(train_out_dir, "final_web_action_rules.json")
    decomp_rules_path = os.path.join(train_out_dir, "final_decomposition_rules.json")

    if os.path.exists(craft_path):
        with open(craft_path) as f:
            trainer.craft_knowledge = f.read()
    if os.path.exists(domain_path):
        with open(domain_path) as f:
            trainer.domain_store = json.load(f)
    if os.path.exists(web_rules_path):
        with open(web_rules_path) as f:
            trainer.web_action_rule_state = json.load(f)
    if os.path.exists(decomp_rules_path):
        with open(decomp_rules_path) as f:
            trainer.decomposition_rule_state = json.load(f)
    trainer.meta_reflection_learnings = ""


def main():
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="Path to a training checkpoint JSON (e.g. checkpoints/latest.json)")
    src.add_argument("--train_out", help="Path to a training output directory containing final_*.json/.txt artifacts")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_workers", type=int, default=5)
    parser.add_argument("--base_urls", nargs="+", default=None,
                        help="Qwen SGLang endpoints to round-robin across (default: DEFAULT_BASE_URLS in run_training.py)")
    parser.add_argument("--start_idx", type=int, default=0, help="Resume from this sample index")
    parser.add_argument("--question_budget", type=int, default=25)
    parser.add_argument("--initial_wave_budget", type=int, default=5)
    parser.add_argument("--num_reflection_checkpoints", type=int, default=2)
    parser.add_argument("--max_agent_steps", type=int, default=10)
    parser.add_argument("--disable_web_action_rules", action="store_true",
                        help="Reset web action rules to base bootstrap (empty/default state)")
    parser.add_argument("--disable_craft", action="store_true",
                        help="Wipe craft knowledge")
    parser.add_argument("--disable_domain", action="store_true",
                        help="Wipe domain store")
    parser.add_argument("--disable_decomp_rules", action="store_true",
                        help="Reset decomposition rules to the 4 base default rules")
    parser.add_argument("--no_decomp_rules", action="store_true",
                        help="Wipe decomposition rules COMPLETELY (no base rules either). "
                             "Mutually exclusive with --disable_decomp_rules.")
    args = parser.parse_args()

    if args.disable_decomp_rules and args.no_decomp_rules:
        parser.error("--disable_decomp_rules and --no_decomp_rules are mutually exclusive")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    with open(args.data) as f:
        samples = json.load(f)
    print(f"Loaded {len(samples)} samples from {args.data}")

    # Build trainer and load memory from either a checkpoint or a train_out dir.
    trainer = IterativeTrainer(
        data_path=args.data,
        output_dir=args.output_dir,
        question_budget=args.question_budget,
        initial_wave_budget=args.initial_wave_budget,
        num_reflection_checkpoints=args.num_reflection_checkpoints,
        max_agent_steps=args.max_agent_steps,
        max_workers=args.max_workers,
        exploration_budget=0,  # no exploration during inference
        base_urls=args.base_urls,
    )
    if args.checkpoint:
        trainer._load_checkpoint(args.checkpoint)
        memory_source = f"checkpoint: {args.checkpoint}"
    else:
        _load_artifacts_from_train_out(trainer, args.train_out)
        memory_source = f"train_out: {args.train_out}"

    # _load_checkpoint() restores base_urls from the checkpoint's saved config
    # (baked in from whenever training originally ran) — an explicit --base_urls
    # on this invocation must win over that stale value.
    if args.base_urls:
        trainer.base_urls = list(args.base_urls)

    disabled = []
    if args.disable_web_action_rules:
        trainer.web_action_rule_state = trainer._bootstrap_web_action_rule_state()
        disabled.append("web_action_rules")
    if args.disable_craft:
        trainer.craft_knowledge = ""
        disabled.append("craft_knowledge")
    if args.disable_domain:
        trainer.domain_store = {"seller_information": {}, "product_information": {}, "industry_patterns": {}}
        disabled.append("domain_store")
    if args.disable_decomp_rules:
        trainer.decomposition_rule_state = trainer._bootstrap_decomposition_rule_state()
        disabled.append("decomposition_rules (reset to base)")
    if args.no_decomp_rules:
        trainer.decomposition_rule_state = {}
        disabled.append("decomposition_rules (fully wiped, no base)")
    if disabled:
        print(f"\n[INFO] Disabled artifacts: {', '.join(disabled)}")
    print(f"\nLoaded memory from {memory_source}")
    print(f"  Craft knowledge: {len(trainer.craft_knowledge or '')} chars")
    print(f"  Web action rules: {len(trainer._visible_web_action_rules_from_state(trainer.web_action_rule_state))} active")
    print(f"  Decomposition rules: {len(trainer._visible_decomposition_rules_from_state(trainer.decomposition_rule_state))} active")
    print(f"  Domain store entries: seller={len((trainer.domain_store or {}).get('seller_information', {}))}, "
          f"product={len((trainer.domain_store or {}).get('product_information', {}))}, "
          f"industry={len((trainer.domain_store or {}).get('industry_patterns', {}))}")

    # Skip already-done samples
    samples_to_run = samples[args.start_idx:]
    print(f"\nRunning forward pass on {len(samples_to_run)} samples "
          f"(indices {args.start_idx}–{args.start_idx + len(samples_to_run) - 1})")
    print(f"Output: {args.output_dir}")
    print(f"Workers: {args.max_workers}")
    print("=" * 70)

    results = []
    completed = 0
    failed = 0

    def run_one(sample, global_idx):
        try:
            result = trainer._run_single_sample(
                sample=sample,
                sample_idx=global_idx,
                batch_dir=args.output_dir,
            )
            return global_idx, result
        except Exception as e:
            print(f"[ERROR] Sample {global_idx} failed: {e}")
            traceback.print_exc()
            return global_idx, {"sample_idx": global_idx, "status": "error", "error": str(e)}

    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {
            pool.submit(run_one, sample, args.start_idx + i): (args.start_idx + i)
            for i, sample in enumerate(samples_to_run)
        }
        for fut in as_completed(futures):
            idx, result = fut.result()
            results.append(result)
            if result.get("status") == "success":
                completed += 1
                score = result.get("score")
                coverage = result.get("coverage")
                print(f"  ✓ Sample {idx} done | score={score} coverage={coverage}")
            else:
                failed += 1
                print(f"  ✗ Sample {idx} failed: {result.get('error', '?')[:80]}")

            # Save incremental results
            all_results_path = os.path.join(args.output_dir, "all_results.json")
            with open(all_results_path, "w") as f:
                json.dump(sorted(results, key=lambda r: r.get("sample_idx", 0)), f, indent=2, default=str)

    print("\n" + "=" * 70)
    print(f"Forward pass complete: {completed} succeeded, {failed} failed")
    print(f"Results saved to {args.output_dir}/all_results.json")


if __name__ == "__main__":
    main()
