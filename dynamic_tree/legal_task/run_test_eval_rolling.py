"""
Run a single forward-pass evaluation on a held-out test set — rolling-window variant
of run_test_eval.py.

run_test_eval.py processes samples in strictly SEQUENTIAL chunks of --batch_size: it
opens a ThreadPoolExecutor per chunk and blocks until every sample in that chunk
finishes before starting the next chunk at all. A single slow sample in a chunk holds
the other (batch_size - 1) worker slots idle for the rest of that chunk's duration —
no rolling reuse of freed slots.

This script instead submits ALL samples to ONE ThreadPoolExecutor sized to
--batch_size, matching the pattern used by ../run_forward_pass.py (sales task): the
instant any sample finishes, the next queued sample immediately takes its slot. Same
config, same checkpoint-loading/base_urls-reassert fix, same scoring at the end —
only the concurrency model differs.

Usage:
    # Baseline (no caches)
    python run_test_eval_rolling.py \
        --test_data data/legal_new_cases_2025_term.json \
        --out_dir outputs/test_baseline_rolling \
        --batch_size 3

    # With trained caches
    python run_test_eval_rolling.py \
        --test_data data/legal_new_cases_2025_term.json \
        --checkpoint ../data/learned_caches_legal/legal_checkpoint_batch_6.json \
        --out_dir outputs/test_final_rolling \
        --batch_size 3
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

script_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(script_dir))

from run_training import IterativeTrainer  # noqa: E402


DEFAULT_BASE_URLS = [
    "http://127.0.0.1:31001/v1",
    "http://127.0.0.1:31002/v1",
    "http://127.0.0.1:31003/v1",
    "http://127.0.0.1:31004/v1",
]


def main():
    parser = argparse.ArgumentParser(description="Single-config test evaluation with rolling-window concurrency")
    parser.add_argument("--test_data", required=True, help="Path to test JSON")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to checkpoint JSON (omit for empty-caches baseline)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=10,
                        help="Max samples running concurrently at any time (rolling window, not per-chunk)")
    parser.add_argument("--base_urls", nargs="+", default=None)
    parser.add_argument("--question_budget", type=int, default=25)
    parser.add_argument("--initial_wave_budget", type=int, default=8)
    parser.add_argument("--num_reflection_checkpoints", type=int, default=2)
    parser.add_argument("--max_agent_steps", type=int, default=10)
    parser.add_argument("--max_workers", type=int, default=200)
    parser.add_argument("--exploration_budget", type=int, default=3)
    parser.add_argument("--legal_cutoff_months", type=int, default=60,
                        help="Months before decided_date to cap web search (anti-leakage), default 60 (5 years)")
    args = parser.parse_args()

    base_urls = args.base_urls or DEFAULT_BASE_URLS
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    log_path = os.path.join(out_dir, "test_eval.log")
    log_file = open(log_path, "w", buffering=1)

    class _Tee:
        def __init__(self, orig, lf):
            self.orig = orig
            self.lf = lf
        def write(self, s):
            self.orig.write(s)
            self.lf.write(s)
        def flush(self):
            self.orig.flush()
            self.lf.flush()

    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    sys.stdout = _Tee(orig_stdout, log_file)
    sys.stderr = _Tee(orig_stderr, log_file)

    try:
        # Load test data
        with open(args.test_data) as f:
            samples = json.load(f)
        print(f"[TEST] Loaded {len(samples)} samples from {args.test_data}")

        # Drop structurally-unscoreable cases: the binary petitioner-vs-respondent
        # judge cannot score a case whose disposition is not a merits win for either
        # party (e.g. dismissed as improvidently granted / DIG). Such a case counts
        # against every method no matter what it predicts, so exclude it up front.
        # Detected by winning_party being a non-merits-disposition keyword (this does
        # NOT drop acronym-labelled winners like "USPS"/"FCC", which are real wins).
        _NON_MERITS = {
            "dismissal", "dismissed", "dig", "dismissed as improvidently granted",
            "per curiam", "remanded", "vacated", "vacated and remanded",
        }
        _before = len(samples)
        _dropped = [s.get("name", "?") for s in samples
                    if (s.get("winning_party", "") or "").strip().lower() in _NON_MERITS]
        samples = [s for s in samples
                   if (s.get("winning_party", "") or "").strip().lower() not in _NON_MERITS]
        if _dropped:
            print(f"[TEST] Dropped {len(_dropped)} non-binary/unscoreable case(s): {_dropped}")
            print(f"[TEST] {len(samples)}/{_before} cases remain after filtering")

        # Build trainer — same forward-pass config as training
        # (no batch-level consolidation happens because we never call _batch_consolidate)
        trainer = IterativeTrainer(
            batch_size=args.batch_size,
            question_budget=args.question_budget,
            initial_wave_budget=args.initial_wave_budget,
            num_reflection_checkpoints=args.num_reflection_checkpoints,
            max_agent_steps=args.max_agent_steps,
            max_workers=args.max_workers,
            exploration_budget=args.exploration_budget,
            base_urls=base_urls,
            output_dir=out_dir,
            data_path=args.test_data,
            task_mode="legal",
            legal_search_cutoff_months=args.legal_cutoff_months,
        )

        label = "baseline" if args.checkpoint is None else "final"
        if args.checkpoint:
            trainer._load_checkpoint(args.checkpoint)
            # _load_checkpoint() restores base_urls from the checkpoint's saved
            # config (baked in from whenever training originally ran) — an
            # explicit --base_urls on this invocation must win over that stale
            # value (same issue found in the sales run_forward_pass.py).
            if args.base_urls:
                trainer.base_urls = list(args.base_urls)
            # Same clobber applies to max_workers: _load_checkpoint() restores it
            # from the checkpoint's saved config (200 for the legal checkpoint),
            # silently overriding an explicit --max_workers. This value propagates
            # to ReverseTree's intra-sample node concurrency, so leaving it at 200
            # oversubscribes the few LLM endpoints and causes cascading timeouts.
            # Reassert the CLI value so it actually binds.
            trainer.max_workers = args.max_workers
            print(f"[TEST] Loaded checkpoint: {args.checkpoint}")
        else:
            print(f"[TEST] Using empty caches (baseline)")

        print(f"[TEST] Label: {label} | {len(samples)} samples | rolling max_concurrent={args.batch_size}")
        print(f"[TEST] Output: {out_dir}")
        print(f"[TEST] Base URLs: {base_urls}")

        # ── Rolling-window execution: ALL samples submitted at once to a pool
        # sized to --batch_size, so a finished sample's slot is reused
        # immediately instead of sitting idle until its whole chunk finishes. ──
        batch_dir = os.path.join(out_dir, "batch_001")
        os.makedirs(batch_dir, exist_ok=True)
        trainer._save_memory_snapshot(batch_dir, suffix="before")

        all_runs = []
        start_time = datetime.now()
        completed = 0
        failed = 0

        print(f"\n{'='*70}")
        print(f"  Running {len(samples)} samples | rolling window of {args.batch_size}")
        print(f"{'='*70}")

        with ThreadPoolExecutor(max_workers=args.batch_size) as pool:
            futures = {
                pool.submit(trainer._run_single_sample, sample, idx, batch_dir): idx
                for idx, sample in enumerate(samples)
            }
            for future in as_completed(futures):
                sample_idx = futures[future]
                try:
                    run_data = future.result()
                except Exception as e:
                    print(f"  [FATAL] Sample {sample_idx}: {e}")
                    run_data = {"sample_idx": sample_idx, "status": "fatal_error", "error": str(e)}

                all_runs.append(run_data)
                if run_data.get("status") == "success":
                    completed += 1
                else:
                    failed += 1

                elapsed = (datetime.now() - start_time).total_seconds()
                print(f"  [{completed + failed}/{len(samples)}] Sample {sample_idx} "
                      f"status={run_data.get('status')} | elapsed={elapsed:.0f}s | "
                      f"succeeded={completed} failed={failed}")

                # Intermediate checkpoint — save partial runs in case of failure
                with open(os.path.join(out_dir, "runs_partial.json"), "w") as f:
                    json.dump(
                        [{k: v for k, v in r.items() if k != "answers"}
                         for r in sorted(all_runs, key=lambda r: r.get("sample_idx", 0))],
                        f, indent=2, default=str,
                    )

        all_runs.sort(key=lambda r: r.get("sample_idx", 0))

        # Score all accumulated runs at once
        successful_runs = [r for r in all_runs if r.get("status") == "success"]
        sample_lookup = {}
        for run in successful_runs:
            idx = run.get("sample_idx", 0)
            if 0 <= idx < len(samples):
                sample_lookup[idx] = (run, samples[idx])

        print(f"\n{'='*70}")
        print(f"  SCORING {len(sample_lookup)} successful runs (out of {len(all_runs)} total)")
        print(f"{'='*70}")

        scores = trainer._score_batch_legal(
            sample_lookup,
            batch_number=1,
            batch_dir=out_dir,
            successful_runs=successful_runs,
        )

        num_correct = sum(1 for s in scores.values() if s.get("correct"))
        num_scored = len(scores)
        accuracy = num_correct / num_scored if num_scored > 0 else 0.0

        result = {
            "label": label,
            "checkpoint": args.checkpoint,
            "test_data": args.test_data,
            "num_samples": len(samples),
            "num_success": len(successful_runs),
            "num_scored": num_scored,
            "num_correct": num_correct,
            "accuracy": round(accuracy, 3),
            "per_sample": {
                str(idx): {
                    "name": samples[idx].get("name", ""),
                    "term": samples[idx].get("term"),
                    "correct": s["correct"],
                    "predicted_winner": s["predicted_winner"],
                    "actual_winner": s["actual_winner"],
                }
                for idx, s in scores.items()
            },
            "duration_seconds": (datetime.now() - start_time).total_seconds(),
            "timestamp": datetime.now().isoformat(),
        }

        with open(os.path.join(out_dir, "result.json"), "w") as f:
            json.dump(result, f, indent=2)

        print(f"\n{'='*70}")
        print(f"  TEST EVAL COMPLETE | label={label}")
        print(f"  Accuracy: {accuracy:.3f} ({num_correct}/{num_scored} scored)")
        print(f"  Success rate: {len(successful_runs)}/{len(samples)}")
        print(f"  Duration: {result['duration_seconds']:.0f}s")
        print(f"{'='*70}")

    except Exception as e:
        print(f"\n[TEST ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_file.close()


if __name__ == "__main__":
    main()
