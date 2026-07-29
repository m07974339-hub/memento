"""
resynthesize_from_findings.py — Post-hoc re-synthesis of the legal verdict from the
research a completed MEMENTO run ALREADY gathered.

Motivation: diagnostic analysis showed the pipeline's *research layer* often surfaces
the correct legal conclusion in its sub-question answers (e.g. Berk v. Choy: the
sub-answers correctly concluded "the Federal Rule governs → does not apply in federal
court"), but the final *synthesis* step overrides it with an institutional-side prior and
predicts the wrong winner. This script isolates that synthesis step: it re-runs ONLY the
final "given all this gathered research, who wins?" decision, holding the (expensive)
research fixed, with a prompt that forces the model to reason strictly from the gathered
findings and NOT default to affirmance / the government-or-institutional party.

It reads a completed run's per-sample artifacts (sample_input.json + the sub-question
answers.json) and writes a NEW result.json to a separate output dir — it never touches
the original run's files. Two LLM calls per sample (re-synthesis + judge), no web search.

Usage:
    python resynthesize_from_findings.py \
        --run_dir outputs/test_final_new_2025_term_44cases \
        --out_dir outputs/resynth_test_final_44cases \
        --base_urls http://.../v1 [more ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dynamic_tree/ for qwen
from qwen import QwenManager  # noqa: E402

MAX_ANSWER_CHARS = 1800   # cap each sub-answer fed into re-synthesis
MAX_TOTAL_CHARS = 60000   # overall cap on the evidence blob


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

RESYNTH_SYSTEM_PROMPT = """You are a legal forecaster predicting the outcome of a U.S. \
Supreme Court case BEFORE the Court has ruled.

You are given (a) the case facts and legal question, and (b) a body of RESEARCH FINDINGS \
that were already gathered about the relevant statutes, precedent, and lower-court \
reasoning for this case. Your job is to decide which party wins — the petitioner or the \
respondent — reasoning STRICTLY from those research findings and the case facts.

Rules:
1. Ground your answer in what the RESEARCH FINDINGS actually say. If the findings point to \
a legal conclusion, follow it — even if that conclusion favors the individual/petitioner \
over the government or an institutional party.
2. Do NOT default to assuming the lower court will be affirmed, or that the \
government/institutional/incumbent party wins. The Supreme Court generally grants review \
to resolve a split or correct a lower court, not merely to affirm settled law.
3. Do NOT introduce outside facts or recall of this specific case's actual outcome; rely \
only on the provided findings and facts.
4. Weigh the findings explicitly, then state the winner.

End your response with exactly one line:
FINAL ANSWER: <the party you predict wins — petitioner or respondent, and its name>"""

JUDGE_SYSTEM_PROMPT = "You are a legal prediction scorer. Follow the exact output format."


def anonymize(text: str, first_party: str, second_party: str) -> str:
    """Deterministically replace party names with role labels so the re-synthesis can't
    key off the case identity. Replaces full names and their capitalized name tokens."""
    if not text:
        return text
    repls = []
    for name, role in [(first_party, "the Petitioner"), (second_party, "the Respondent")]:
        if not name:
            continue
        repls.append((name, role))
        for tok in re.split(r"[\s,.]+", name):
            if len(tok) > 2 and tok[:1].isupper():
                repls.append((tok, role))
    # longest first to avoid partial clobbering
    for needle, role in sorted(repls, key=lambda x: -len(x[0])):
        text = re.sub(r"\b" + re.escape(needle) + r"\b", role, text)
    return text


def load_sample(sample_dir: str) -> dict | None:
    si_path = os.path.join(sample_dir, "sample_input.json")
    aj_paths = glob.glob(os.path.join(sample_dir, "*", "answers.json"))
    if not os.path.exists(si_path) or not aj_paths:
        return None
    si = json.load(open(si_path, encoding="utf-8"))
    answers = json.load(open(aj_paths[0], encoding="utf-8"))

    # Build the gathered-evidence blob from the sub-question answers
    ev_parts = []
    total = 0
    for q, v in answers.items():
        ans = (v.get("answer") if isinstance(v, dict) else str(v)) or ""
        ans = ans.strip()[:MAX_ANSWER_CHARS]
        if not ans:
            continue
        seg = f"Q: {q.strip()[:300]}\nFINDING: {ans}"
        if total + len(seg) > MAX_TOTAL_CHARS:
            break
        ev_parts.append(seg)
        total += len(seg)

    return {
        "sample_idx": int(os.path.basename(sample_dir).replace("sample_", "")),
        "name": si.get("name", ""),
        "first_party": si.get("first_party", ""),
        "second_party": si.get("second_party", ""),
        "facts": si.get("facts_of_the_case", ""),
        "legal_question": si.get("legal_question", ""),
        "actual_winner": si.get("winning_party", ""),
        "evidence": "\n\n".join(ev_parts),
        "num_findings": len(ev_parts),
    }


def resynthesize(llm: QwenManager, s: dict) -> str:
    facts = anonymize(s["facts"], s["first_party"], s["second_party"])
    legalq = anonymize(s["legal_question"], s["first_party"], s["second_party"])
    evidence = anonymize(s["evidence"], s["first_party"], s["second_party"])
    user = (
        f"CASE FACTS:\n{facts}\n\n"
        f"LEGAL QUESTION:\n{legalq}\n\n"
        f"RESEARCH FINDINGS ALREADY GATHERED ({s['num_findings']} sub-questions):\n{evidence}\n\n"
        f"Based strictly on the research findings and facts above, who wins — the petitioner "
        f"or the respondent? Reason explicitly from the findings, then give your FINAL ANSWER."
    )
    resp = llm.call(
        [{"role": "user", "content": user}],
        system_prompt=RESYNTH_SYSTEM_PROMPT,
        thinking=True,
        timeout=120,
        max_retries=2,
    )
    return (resp.get("message") or resp.get("full_text") or "").strip()


def judge(llm: QwenManager, answer: str, actual_winner: str, first_party: str, second_party: str):
    """Replicates run_training._judge_prediction_correct's prompt for comparability."""
    prompt = (
        f"You are scoring a legal case prediction.\n\n"
        f"The two parties are:\n- Petitioner: {first_party}\n- Respondent: {second_party}\n\n"
        f"The actual winning party was: {actual_winner}\n\n"
        f"Prediction answer to score:\n{answer}\n\n"
        f'Does this prediction correctly identify "{actual_winner}" as the winner?\n\n'
        f"Reply with exactly two lines in this format:\n"
        f"CORRECT: <yes or no>\n"
        f"PREDICTED: <the party name this answer predicts will win, or UNCLEAR>"
    )
    try:
        resp = llm.call([{"role": "user", "content": prompt}], system_prompt=JUDGE_SYSTEM_PROMPT,
                        thinking=True, timeout=60, max_retries=2)
        raw = (resp.get("message") or resp.get("full_text") or "").strip()
        correct, predicted = False, "UNCLEAR"
        for line in raw.splitlines():
            line = line.strip()
            if line.upper().startswith("CORRECT:"):
                correct = "yes" in line.lower()
            elif line.upper().startswith("PREDICTED:"):
                predicted = line.split(":", 1)[1].strip()
        return correct, predicted
    except Exception as e:
        print(f"    [WARN] judge failed: {e}")
        return False, "UNCLEAR"


def process_one(base_urls, model, sample):
    llm = QwenManager(base_urls=base_urls, default_model=model) if model else QwenManager(base_urls=base_urls)
    answer = resynthesize(llm, sample)
    correct, predicted = judge(llm, answer, sample["actual_winner"], sample["first_party"], sample["second_party"])
    return {
        "sample_idx": sample["sample_idx"],
        "name": sample["name"],
        "num_findings": sample["num_findings"],
        "resynth_answer": answer,
        "predicted_winner": predicted,
        "actual_winner": sample["actual_winner"],
        "correct": correct,
    }


def main():
    ap = argparse.ArgumentParser(description="Re-synthesize legal verdict from a completed run's gathered findings")
    ap.add_argument("--run_dir", required=True, help="Completed MEMENTO run dir (contains batch_XXX/sample_YYY/)")
    ap.add_argument("--out_dir", required=True, help="New output dir (originals untouched)")
    ap.add_argument("--base_urls", nargs="+", default=["http://localhost:8000/v1"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--max_workers", type=int, default=4)
    ap.add_argument("--max_samples", type=int, default=None)
    args = ap.parse_args()

    sample_dirs = sorted(glob.glob(os.path.join(args.run_dir, "batch_*", "sample_*")))
    samples = [s for d in sample_dirs if (s := load_sample(d))]
    if args.max_samples:
        samples = samples[: args.max_samples]
    print(f"Loaded {len(samples)} samples with findings from {args.run_dir}")

    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = {pool.submit(process_one, args.base_urls, args.model, s): s for s in samples}
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(f"  [{r['sample_idx']:>2}] {r['name'][:40]:<40} pred={r['predicted_winner'][:22]:<22} actual={r['actual_winner'][:18]:<18} {'OK' if r['correct'] else 'X'}")

    results.sort(key=lambda r: r["sample_idx"])
    num_scored = len(results)
    num_correct = sum(1 for r in results if r["correct"])
    acc = num_correct / num_scored if num_scored else 0.0
    out = {
        "label": "resynthesis_from_findings",
        "source_run": args.run_dir,
        "num_samples": num_scored,
        "num_correct": num_correct,
        "accuracy": round(acc, 4),
        "per_sample": {str(r["sample_idx"]): r for r in results},
    }
    with open(os.path.join(args.out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nRe-synthesis accuracy: {acc:.3f} ({num_correct}/{num_scored})")
    print(f"Saved to: {os.path.join(args.out_dir, 'result.json')}")


if __name__ == "__main__":
    main()
