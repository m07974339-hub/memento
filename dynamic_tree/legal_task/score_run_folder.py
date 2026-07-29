"""
Score a test/eval run folder by scanning per-sample artifacts.

Walks `<folder>/batch_*/sample_*/Predict_*/answers.json`, extracts the final
answer for the root question, and calls the LLM judge to compare against the
ground-truth winning_party. Reports accuracy.

Self-contained — does NOT import IterativeTrainer (avoids Python 3.9 vs 3.10
syntax issues in run_training.py).

Usage:
    python dynamic_tree/score_run_folder.py <path_to_run_folder>

    # Or programmatically:
    from score_run_folder import score_folder
    result = score_folder("outputs/test_baseline_163234_120",
                          base_urls=["http://127.0.0.1:31001/v1", ...])
"""

import argparse
import json
import os
import sys
import glob
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

script_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(script_dir))

from qwen import QwenManager  # noqa: E402


DEFAULT_URLS = [
    "http://127.0.0.1:31001/v1",
    "http://127.0.0.1:31002/v1",
    "http://127.0.0.1:31003/v1",
    "http://127.0.0.1:31004/v1",
]


# ────────────────────────────────────────────────────────────
# LLM judge — replicates run_training.IterativeTrainer._judge_prediction_correct
# ────────────────────────────────────────────────────────────
def judge_prediction(answer: str, actual_winner: str, first_party: str,
                     second_party: str,question:str,conclusion:str, base_urls: list):
    """Returns (correct: bool, predicted_label: str).

    Recognizes a third outcome category, DISMISSAL, in addition to the two
    party labels. A "dismissal" outcome means the case was disposed of without
    a merits ruling (e.g. cert dismissed as improvidently granted, vacated and
    remanded as moot, dismissed before argument). When the actual winner is a
    dismissal-style label, only a DISMISSAL prediction is scored correct.
    """
    llm = QwenManager(base_urls=base_urls)
    prompt = f"""You are scoring a legal case prediction.

The two parties are:
- Petitioner: {first_party}
- Respondent: {second_party}

The actual winning party was: {actual_winner}

Prediction answer to score:
{answer}

Does this prediction correctly identify "{actual_winner}" as the winner?
Think step by step and analyze deeply.


Reply with exactly two lines in this format:
CORRECT: <yes or no>
PREDICTED: <one of: the party name the answer predicts will win | UNCLEAR (if no clear prediction)>"""

    try:
        response = llm.call(
            [{"role": "user", "content": prompt}],
            system_prompt="You are a legal prediction scorer. Follow the exact output format.",
            thinking=True,
            timeout=120,
            max_retries=2,
        )
        if isinstance(response, dict):
            raw = (response.get("message") or response.get("full_text") or "").strip()
        else:
            raw = (response or "").strip()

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
        print(f"    [WARN] Judge failed: {e}")
        return False, "UNCLEAR"


# ────────────────────────────────────────────────────────────
# Artifact extraction
# ────────────────────────────────────────────────────────────
def _load_answer_from_result_json(sample_dir: str) -> str:
    """Fallback: read the root answer from sample_dir/result.json (the `answer`
    field saved by run_test_eval.py / IterativeTrainer). Returns '' if missing."""
    rj = os.path.join(sample_dir, "result.json")
    if not os.path.exists(rj):
        return ""
    try:
        with open(rj) as f:
            r = json.load(f)
    except Exception:
        return ""
    ans = r.get("answer", "")
    if not isinstance(ans, str):
        ans = str(ans) if ans is not None else ""
    return ans.strip()


def extract_answer_for_sample(sample_dir: str):
    """Returns (sample_idx, sample_input_dict, answer_text). answer_text may be ''.

    Lookup order:
      1. answers.json's "Predict the outcome" root key inside Predict_* /
         Question_Predict_* run dir.
      2. Fallback to result.json's `answer` field if the above is missing,
         empty, or the run dir uses a different naming convention.
    """
    sample_idx = int(os.path.basename(sample_dir).replace("sample_", ""))
    with open(os.path.join(sample_dir, "sample_input.json")) as f:
        sample = json.load(f)

    # Match both legacy "Predict_*" and newer "Question_Predict_*" run dirs.
    run_dirs = (glob.glob(os.path.join(sample_dir, "Predict_*"))
                + glob.glob(os.path.join(sample_dir, "Question_Predict_*")))

    answer = ""
    if run_dirs:
        run_dir = sorted(run_dirs, key=lambda p: os.path.getmtime(p))[-1]
        answers_path = os.path.join(run_dir, "answers.json")
        if os.path.exists(answers_path):
            try:
                with open(answers_path) as f:
                    answers = json.load(f)
            except Exception:
                answers = {}
            if answers:
                root_keys = [k for k in answers if k.startswith("Predict the outcome")]
                if root_keys:
                    root_key = max(root_keys, key=len)
                    entry = answers[root_key]
                    if isinstance(entry, dict):
                        answer = (entry.get("answer") or "").strip()
                    else:
                        answer = str(entry).strip()

    # Fallback to result.json's `answer` field if the tree-based lookup failed.
    if not answer:
        answer = _load_answer_from_result_json(sample_dir)

    return sample_idx, sample, answer


# ────────────────────────────────────────────────────────────
# Main scorer
# ────────────────────────────────────────────────────────────
def score_folder(folder: str, base_urls=None, max_workers: int = 20, verbose: bool = True):
    """Score a run folder. Returns dict with accuracy/coverage/per_sample."""
    if base_urls is None:
        base_urls = DEFAULT_URLS

    sample_dirs = sorted(glob.glob(os.path.join(folder, "batch_*/sample_*")))
    if verbose:
        print(f"Found {len(sample_dirs)} sample directories in {folder}")

    if not sample_dirs:
        return {"error": "no samples", "folder": folder}

    records = []
    for sd in sample_dirs:
        try:
            rec = extract_answer_for_sample(sd)
            records.append(rec)
        except Exception as e:
            if verbose:
                print(f"  [WARN] could not parse {sd}: {e}")

    with_answer = [r for r in records if r[2]]
    no_answer = [r for r in records if not r[2]]
    if verbose:
        print(f"  Samples with final answer: {len(with_answer)}")
        print(f"  Samples without final answer: {len(no_answer)}")

    def judge_one(rec):
        idx, sample, answer = rec
        if not answer:
            return None
        actual = sample.get("winning_party", "")
        first = sample.get("first_party", "")
        second = sample.get("second_party", "")
        question = sample.get("legal_question", "") or sample.get("question", "")
        conclusion = sample.get("conclusion", "") or ""
        correct, predicted = judge_prediction(answer, actual, first, second, question, conclusion, base_urls)
        return {
            "idx": idx,
            "name": sample.get("name", ""),
            "term": sample.get("term"),
            "correct": bool(correct),
            "predicted": predicted,
            "actual": actual,
        }

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(judge_one, r) for r in with_answer]
        for f in as_completed(futs):
            res = f.result()
            if res is not None:
                results.append(res)

    results.sort(key=lambda r: r["idx"])
    correct = sum(1 for r in results if r["correct"])
    scored = len(results)
    total_samples = len(sample_dirs)
    accuracy = correct / scored if scored > 0 else 0.0
    coverage = scored / total_samples if total_samples else 0.0

    summary = {
        "folder": folder,
        "total_samples": total_samples,
        "scored": scored,
        "correct": correct,
        "accuracy": round(accuracy, 3),
        "coverage": round(coverage, 3),
        "per_sample": results,
        "no_answer_idx": [r[0] for r in no_answer],
    }

    if verbose:
        print()
        print("=" * 70)
        print(f"  Folder: {folder}")
        print(f"  Total sample dirs: {total_samples}")
        print(f"  Scored: {scored}")
        print(f"  Correct: {correct}")
        print(f"  Accuracy (correct/scored): {accuracy:.3f} ({correct}/{scored})")
        print(f"  Coverage (scored/total):  {coverage:.3f} ({scored}/{total_samples})")
        print("=" * 70)
        print()
        print("Per-sample verdicts:")
        for r in results:
            sym = "✓" if r["correct"] else "✗"
            print(f"  {sym} idx={r['idx']:3d} | term={r['term']} | "
                  f"{r['name'][:55]:<55} | pred={r['predicted'][:35]}")
        if no_answer:
            print(f"\nSamples with no final answer ({len(no_answer)}):")
            for idx, sample, _ in no_answer:
                print(f"  idx={idx:3d} | {sample.get('name', '')[:70]}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Score a test/eval run folder")
    parser.add_argument("folder", help="Path to run folder")
    parser.add_argument("--base_urls", nargs="+", default=None)
    parser.add_argument("--max_workers", type=int, default=20)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    result = score_folder(args.folder, base_urls=args.base_urls,
                          max_workers=args.max_workers)

    if args.save and "error" not in result:
        out_path = os.path.join(args.folder, "result_rescore.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
