"""
Run iterative decomposition experiment on the 119-sample dataset.

Usage:
    python run_iterative_experiment.py \
        --data experiment_data/ground_truth_as_train_set_minus_6_months_remaining_119_seed42_complement.json \
        --batch_size 5 \
        --question_budget 25 \
        --initial_wave_budget 5 \
        --num_reflection_checkpoints 2 \
        --output_dir outputs/iterative_decompose_run

Samples within a batch are processed in parallel.
"""

import argparse
import json
import logging
import os
import re
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from dateutil.relativedelta import relativedelta
from pathlib import Path

from reverse_tree import ReverseTree


DEFAULT_BASE_URLS = [
    "http://127.0.0.1:31001/v1",
    "http://127.0.0.1:31002/v1",
    "http://127.0.0.1:31003/v1",
    "http://127.0.0.1:31004/v1",
]


def compute_search_cutoff(published_date_str: str, months_back: int = 0) -> str:
    """published_date minus N months → YYYY-MM-DD string."""
    if not published_date_str:
        return None
    try:
        dt = datetime.strptime(published_date_str, "%Y-%m-%d")
        cutoff = dt - relativedelta(months=months_back)
        return cutoff.strftime("%Y-%m-%d")
    except ValueError:
        return None


def generate_question(sample: dict) -> str:
    seller = sample["seller_company"]
    customer = sample["customer_company"]
    products = sample["products"]
    if isinstance(products, list):
        products = ", ".join(products)
    return (
        f"What Value Proposition should a BDR from {seller} "
        f"use to pitch {products} to {customer}?"
    )


def run_single_sample(
    sample: dict,
    sample_idx: int,
    args: argparse.Namespace,
) -> dict:
    """Run one sample with the iterative decompose solver. Returns result dict."""
    question = generate_question(sample)
    published_date = sample.get("published_date", "")
    end_date = compute_search_cutoff(published_date, months_back=0)

    seller = sample["seller_company"]
    customer = sample["customer_company"]
    products = sample["products"]
    if isinstance(products, list):
        products_str = ", ".join(products[:2])
    else:
        products_str = str(products)[:60]

    print(f"\n{'='*70}")
    print(f"  SAMPLE {sample_idx}: {seller} → {customer} | {products_str}")
    print(f"  Published: {published_date} | Search cutoff: {end_date}")
    print(f"{'='*70}")

    sample_output_dir = os.path.join(args.output_dir, f"sample_{sample_idx:03d}")
    os.makedirs(sample_output_dir, exist_ok=True)

    # Save the raw sample input
    with open(os.path.join(sample_output_dir, "sample_input.json"), "w") as f:
        json.dump(sample, f, indent=2, default=str)

    rt = ReverseTree(
        solver_mode="iterative_decompose",
        question_budget=args.question_budget,
        initial_wave_budget=args.initial_wave_budget,
        num_reflection_checkpoints=args.num_reflection_checkpoints,
        max_workers=args.max_workers,
        max_agent_steps=args.max_agent_steps,
        base_urls=args.base_urls,
        output_dir=sample_output_dir,
    )

    result = {
        "sample_idx": sample_idx,
        "seller": seller,
        "customer": customer,
        "products": sample["products"],
        "question": question,
        "published_date": published_date,
        "end_date": end_date,
        "status": "pending",
        "answer": None,
        "critique": None,
        "error": None,
        "duration_seconds": None,
        "questions_asked": 0,
        "tree_nodes": 0,
    }

    start_time = datetime.now()
    try:
        answer, critique = rt.solve(question, max_depth=2, end_date=end_date)
        result["answer"] = answer
        result["critique"] = critique
        result["status"] = "success" if answer else "no_answer"
        usage = rt.get_usage_stats()
        result["questions_asked"] = usage["tree_nodes"]
        result["tree_nodes"] = usage["tree_nodes"]
        result["scratchpad_size"] = usage["scratchpad_chars"]
        result["reflection_log"] = rt.reflection_log
        result["cost_counters"] = rt.cost_counters
        result["usage_stats"] = usage

        with open(os.path.join(sample_output_dir, "usage_summary.json"), "w") as f:
            json.dump(usage, f, indent=2, default=str)
    except Exception as e:
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"  [ERROR] Sample {sample_idx}: {e}")
        traceback.print_exc()

    result["duration_seconds"] = (datetime.now() - start_time).total_seconds()

    # Save per-sample result
    with open(os.path.join(sample_output_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"\n  [SAMPLE {sample_idx} DONE] status={result['status']} "
          f"duration={result['duration_seconds']:.0f}s "
          f"questions={result['questions_asked']}")

    return result


def run_batch(
    samples: list[dict],
    batch_idx: int,
    start_idx: int,
    args: argparse.Namespace,
) -> list[dict]:
    """Run a batch of samples in parallel."""
    print(f"\n{'#'*70}")
    print(f"  BATCH {batch_idx + 1} | {len(samples)} samples "
          f"(indices {start_idx}–{start_idx + len(samples) - 1})")
    print(f"{'#'*70}")

    results = []

    with ThreadPoolExecutor(max_workers=len(samples)) as pool:
        futures = {}
        for i, sample in enumerate(samples):
            sample_idx = start_idx + i
            future = pool.submit(run_single_sample, sample, sample_idx, args)
            futures[future] = sample_idx

        for future in as_completed(futures):
            sample_idx = futures[future]
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                print(f"  [FATAL] Sample {sample_idx} crashed: {e}")
                results.append({
                    "sample_idx": sample_idx,
                    "status": "fatal_error",
                    "error": str(e),
                })

    # Sort by index
    results.sort(key=lambda r: r.get("sample_idx", 0))
    return results


def main():
    parser = argparse.ArgumentParser(description="Run iterative decompose experiment")
    parser.add_argument(
        "--data",
        default="/home/colligo/webasasignal/tree_based_method/experiment_data/ground_truth_as_train_set_minus_6_months_remaining_119_seed42_complement.json",
        help="Path to JSON file with samples",
    )
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--question_budget", type=int, default=25)
    parser.add_argument("--initial_wave_budget", type=int, default=5)
    parser.add_argument("--num_reflection_checkpoints", type=int, default=2)
    parser.add_argument("--max_workers", type=int, default=200, help="LLM concurrency per sample")
    parser.add_argument("--max_agent_steps", type=int, default=10, help="Max ReAct agent steps per node")
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory (auto-generated if not set)",
    )
    parser.add_argument("--base_urls", nargs="+", default=None)
    parser.add_argument("--start_idx", type=int, default=0, help="Start from this sample index")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples to process")

    args = parser.parse_args()
    args.base_urls = args.base_urls or list(DEFAULT_BASE_URLS)

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = f"outputs/iterative_decompose_{timestamp}"
    os.makedirs(args.output_dir, exist_ok=True)

    # Set up logging: tee stdout+stderr to a log file in the output folder
    log_path = os.path.join(args.output_dir, "experiment.log")
    log_file = open(log_path, "a", buffering=1)  # line-buffered

    class Tee:
        """Write to both the original stream and a log file."""
        def __init__(self, original, log_file):
            self.original = original
            self.log_file = log_file
        def write(self, data):
            self.original.write(data)
            self.log_file.write(data)
        def flush(self):
            self.original.flush()
            self.log_file.flush()

    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    print(f"Logging to: {log_path}")

    # Load data
    with open(args.data) as f:
        all_samples = json.load(f)

    # Slice
    samples = all_samples[args.start_idx:]
    if args.max_samples:
        samples = samples[:args.max_samples]

    print(f"Loaded {len(all_samples)} samples, processing {len(samples)} "
          f"(start_idx={args.start_idx}, max_samples={args.max_samples})")
    print(f"Config: budget={args.question_budget}, initial_wave={args.initial_wave_budget}, "
          f"checkpoints={args.num_reflection_checkpoints}, batch_size={args.batch_size}, "
          f"batch_size={args.batch_size}")
    print(f"Output: {args.output_dir}")

    # Save config
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    all_results = []
    total_batches = (len(samples) + args.batch_size - 1) // args.batch_size

    for batch_idx in range(total_batches):
        batch_start = batch_idx * args.batch_size
        batch_samples = samples[batch_start:batch_start + args.batch_size]
        global_start_idx = args.start_idx + batch_start

        batch_results = run_batch(batch_samples, batch_idx, global_start_idx, args)
        all_results.extend(batch_results)

        # Save running results after each batch
        with open(os.path.join(args.output_dir, "all_results.json"), "w") as f:
            json.dump(all_results, f, indent=2, default=str)

        # Print batch summary
        success = sum(1 for r in batch_results if r.get("status") == "success")
        errors = sum(1 for r in batch_results if "error" in (r.get("status") or ""))
        avg_duration = sum(r.get("duration_seconds", 0) or 0 for r in batch_results) / max(len(batch_results), 1)

        print(f"\n{'─'*70}")
        print(f"  BATCH {batch_idx + 1}/{total_batches} COMPLETE")
        print(f"  Success: {success}/{len(batch_results)} | Errors: {errors}")
        print(f"  Avg duration: {avg_duration:.0f}s")
        print(f"  Total progress: {len(all_results)}/{len(samples)}")
        print(f"{'─'*70}")

    # Final summary
    total_success = sum(1 for r in all_results if r.get("status") == "success")
    total_errors = sum(1 for r in all_results if "error" in (r.get("status") or ""))
    total_duration = sum(r.get("duration_seconds", 0) or 0 for r in all_results)

    print(f"\n{'='*70}")
    print(f"  EXPERIMENT COMPLETE")
    print(f"  Samples: {len(all_results)} | Success: {total_success} | Errors: {total_errors}")
    print(f"  Total duration: {total_duration:.0f}s ({total_duration/3600:.1f}h)")
    print(f"  Results saved to: {args.output_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
