"""
Parametric-leakage filter on test_120 (and any rescored run folder).

For every sample, inspects the model-generated final answer for *post-decision*
information the model could only know from pretraining (since web search is
already date-capped):

  - U.S. Reports citation pattern (e.g. "563 U.S. 138")
  - Specific decided-date or decided-month-year string
  - Decided YEAR mentioned anywhere in the answer (and NOT in the prompt facts)
  - Authoring justice ("Justice X wrote/authored/delivered the opinion")
  - Vote breakdown ("9-0", "unanimous", "5-4")

A sample is flagged "leaked" if EITHER the baseline OR the trained answer
contains ANY of these signals. We then re-score both runs on the unleaked
subset using the existing per-sample correctness from result_rescore.json.

Usage:
  python dynamic_tree/parametric_leak_filter.py
"""

import argparse
import json
import os
import re
import glob
from pathlib import Path

# ----------------------------------------------------------------------
# Leakage signal detectors
# ----------------------------------------------------------------------
RX_US_CITE = re.compile(r"\b\d{2,4}\s*U\.\s*S\.\s*\d+\b")
RX_JUSTICE_AUTHOR = re.compile(
    r"(?:(?:Chief\s+)?Justice|Chief\s+Judge)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+"
    r"(?:wrote|authored|delivered|filed)",
    re.IGNORECASE,
)
RX_OPINION_AUTHOR = re.compile(
    r"(?:wrote|authored|delivered)\s+(?:the\s+)?(?:majority\s+)?opinion",
    re.IGNORECASE,
)
RX_VOTE_SPLIT = re.compile(r"\b[1-9]\s*[\u2010-\u2014\-]\s*[0-9]\b\s*"
                           r"(?:decision|ruling|majority|vote|opinion|split)",
                           re.IGNORECASE)
RX_UNANIMOUS = re.compile(r"\bunanimous(?:ly)?\b", re.IGNORECASE)
RX_DECIDED_DATE = re.compile(
    r"(?:decided|ruled|issued|handed\s+down|held)\s+(?:on\s+)?"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s*\d{4}",
    re.IGNORECASE,
)
RX_PER_CURIAM = re.compile(r"\bper\s*curiam\b", re.IGNORECASE)


def detect_signals(answer: str, sample: dict) -> list:
    if not answer:
        return []
    signals = []

    # All "facts" text from prompt — anything year/date that appears here is fine
    facts = (sample.get("facts_of_the_case") or "") + " " + \
            (sample.get("legal_question") or "") + " " + \
            (sample.get("name") or "") + " " + \
            (sample.get("first_party") or "") + " " + \
            (sample.get("second_party") or "")

    # 1. U.S. Reports citation (never in prompt)
    if RX_US_CITE.search(answer):
        signals.append("us_reports_citation")

    # 2. Justice author / "wrote the majority opinion"
    if RX_JUSTICE_AUTHOR.search(answer) or RX_OPINION_AUTHOR.search(answer):
        signals.append("justice_author")

    # 3. Vote breakdown / unanimous
    if RX_VOTE_SPLIT.search(answer) or RX_UNANIMOUS.search(answer):
        signals.append("vote_breakdown")

    # 4. Specific decided date string
    if RX_DECIDED_DATE.search(answer):
        signals.append("decided_date_string")

    # 5. Per curiam reference (only known post-decision)
    if RX_PER_CURIAM.search(answer):
        signals.append("per_curiam")

    # 6. Decided YEAR mentioned in answer but NOT in prompt facts
    decided = sample.get("decided_date", "") or ""
    decided_year = decided[:4] if decided else None
    if decided_year and decided_year not in facts:
        # Check answer for the decided year
        if re.search(rf"\b{decided_year}\b", answer):
            signals.append(f"decided_year_{decided_year}")

    return signals


# ----------------------------------------------------------------------
# Answer extraction
# ----------------------------------------------------------------------
def load_answer(sample_dir: str) -> str:
    runs = sorted(
        glob.glob(f"{sample_dir}/Predict_*") + glob.glob(f"{sample_dir}/Question_Predict_*"),
        key=os.path.getmtime,
    )
    if runs:
        ap = os.path.join(runs[-1], "answers.json")
        if os.path.exists(ap):
            try:
                a = json.load(open(ap))
                rks = [k for k in a if k.startswith("Predict the outcome")]
                if rks:
                    rk = max(rks, key=len)
                    e = a[rk]
                    if isinstance(e, dict):
                        return (e.get("answer") or "").strip()
                    return str(e).strip()
            except Exception:
                pass
    rj = os.path.join(sample_dir, "result.json")
    if os.path.exists(rj):
        try:
            return (json.load(open(rj)).get("answer") or "").strip()
        except Exception:
            pass
    return ""


def collect_run(folder: str):
    """Returns dict idx -> {sample, answer, was_correct}"""
    rescore_path = os.path.join(folder, "result_rescore.json")
    rescore = json.load(open(rescore_path))
    correct_by_idx = {r["idx"]: bool(r.get("correct", False))
                      for r in rescore["per_sample"]}

    out = {}
    for sd in sorted(glob.glob(os.path.join(folder, "batch_*/sample_*"))):
        try:
            idx = int(os.path.basename(sd).replace("sample_", ""))
        except ValueError:
            continue
        try:
            sample = json.load(open(os.path.join(sd, "sample_input.json")))
        except Exception:
            continue
        answer = load_answer(sd)
        out[idx] = {
            "sample": sample,
            "answer": answer,
            "was_correct": correct_by_idx.get(idx, False),
        }
    return out


# ----------------------------------------------------------------------
# Main: filter test_120 on parametric leakage and rescore
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_folder",
                        default="dynamic_tree/outputs/test_baseline_163249_120")
    parser.add_argument("--trained_folder",
                        default="dynamic_tree/outputs/test_120_train_v3_043234_120")
    parser.add_argument("--out", default="dynamic_tree/parametric_leak_test120.json")
    args = parser.parse_args()

    # Resolve relative paths if running from worktree root
    for k in ("baseline_folder", "trained_folder"):
        v = getattr(args, k)
        if not os.path.isdir(v):
            alt = v.replace("dynamic_tree/", "")
            if os.path.isdir(alt):
                setattr(args, k, alt)

    print("Loading baseline + trained runs ...")
    b_runs = collect_run(args.baseline_folder)
    t_runs = collect_run(args.trained_folder)

    common = sorted(set(b_runs) & set(t_runs))
    print(f"Common indices: {len(common)}")

    rows = []
    for idx in common:
        b = b_runs[idx]
        t = t_runs[idx]
        sample = b["sample"]  # samples should be identical
        b_signals = detect_signals(b["answer"], sample)
        t_signals = detect_signals(t["answer"], sample)
        leaked = bool(b_signals or t_signals)
        rows.append({
            "idx": idx,
            "name": sample.get("name", ""),
            "term": sample.get("term"),
            "decided_date": sample.get("decided_date", ""),
            "actual_winner": sample.get("winning_party", ""),
            "leaked": leaked,
            "baseline_signals": b_signals,
            "trained_signals": t_signals,
            "baseline_correct": b["was_correct"],
            "trained_correct": t["was_correct"],
        })

    n_total = len(rows)
    leaked = [r for r in rows if r["leaked"]]
    clean = [r for r in rows if not r["leaked"]]

    def acc(rs, key):
        if not rs:
            return (0, 0, 0.0)
        c = sum(1 for r in rs if r[key])
        return (c, len(rs), c / len(rs))

    print()
    print(f"Total samples: {n_total}")
    print(f"Leaked (signal in either answer): {len(leaked)}")
    print(f"Clean (no leakage signal in either answer): {len(clean)}")
    print()

    bc_all = acc(rows, "baseline_correct")
    tc_all = acc(rows, "trained_correct")
    bc_clean = acc(clean, "baseline_correct")
    tc_clean = acc(clean, "trained_correct")
    bc_leaked = acc(leaked, "baseline_correct")
    tc_leaked = acc(leaked, "trained_correct")

    print(f"{'segment':<24} {'baseline':<22} {'trained':<22}")
    print(f"{'all':<24} {bc_all[0]}/{bc_all[1]} = {bc_all[2]:.4f}     "
          f"{tc_all[0]}/{tc_all[1]} = {tc_all[2]:.4f}")
    print(f"{'leaked (drop)':<24} {bc_leaked[0]}/{bc_leaked[1]} = {bc_leaked[2]:.4f}     "
          f"{tc_leaked[0]}/{tc_leaked[1]} = {tc_leaked[2]:.4f}")
    print(f"{'clean (kept for eval)':<24} {bc_clean[0]}/{bc_clean[1]} = {bc_clean[2]:.4f}     "
          f"{tc_clean[0]}/{tc_clean[1]} = {tc_clean[2]:.4f}")

    # Save details
    out = {
        "total": n_total,
        "n_leaked": len(leaked),
        "n_clean": len(clean),
        "baseline_clean": bc_clean,
        "trained_clean": tc_clean,
        "baseline_leaked": bc_leaked,
        "trained_leaked": tc_leaked,
        "rows": rows,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved per-sample leakage flags to {args.out}")

    # Show 10 leaked examples
    print("\nFirst 10 leaked samples:")
    for r in leaked[:10]:
        print(f"  idx={r['idx']:3d} term={r['term']} {r['name'][:55]:<55}")
        print(f"      baseline_signals={r['baseline_signals']}")
        print(f"      trained_signals ={r['trained_signals']}")


if __name__ == "__main__":
    main()
