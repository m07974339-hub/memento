#!/usr/bin/env python3
"""
Extract the web sources (cited URLs) that fed each batch's memory updates.

For a training run produced by run_training.py, every sample's ReverseTree run dir
contains an answers.json with per-question {answer, critique, direct_citations,
all_citations}. Post-batch consolidation (run_training.py:_batch_consolidate) turns
these samples into memory updates:

  DECLARATIVE  = domain store   <- _build_run_evidence: ACCEPTED Q/A only
                                   (critique is_correct AND is_sufficient, or empty)
  PROCEDURAL   = craft knowledge + web action rules
                                   craft <- the run's learnings (whole episode)
                                   web rules <- all search-behaviour traces
                                   => union of citations across ALL questions

"used" = all_citations (pages whose content made it into an answer).

Output: one record per batch with the two URL sets + a per-sample breakdown for audit.
"""
import argparse
import json
import os
from pathlib import Path


def _accepted(payload: dict) -> bool:
    """Mirror run_training.py::_build_run_evidence acceptance exactly."""
    if not isinstance(payload, dict):
        return False
    if not payload.get("answer"):
        return False
    crit = payload.get("critique") or {}
    if isinstance(crit, dict) and crit:
        return bool(crit.get("is_correct") and crit.get("is_sufficient"))
    return True  # empty/missing critique -> kept (same as _build_run_evidence)


def _find_rt_dir(sample_dir: Path):
    """The ReverseTree run dir is the one subdir containing answers.json.
    Note: its name can contain a literal newline, so we discover it, not guess it."""
    for child in sample_dir.iterdir():
        if child.is_dir() and (child / "answers.json").exists():
            return child
    return None


def _citations(payload: dict) -> set:
    urls = payload.get("all_citations") or []
    return {u for u in urls if isinstance(u, str) and u.strip()}


def extract_batch(batch_dir: Path):
    per_sample = []
    for sample_dir in sorted(batch_dir.glob("sample_*")):
        result_path = sample_dir / "result.json"
        status = None
        if result_path.exists():
            try:
                status = json.loads(result_path.read_text()).get("status")
            except Exception:
                status = None
        # consolidation only consumes successful runs
        if status != "success":
            per_sample.append({"sample": sample_dir.name, "status": status,
                               "skipped": True, "reason": f"status={status}"})
            continue

        rt = _find_rt_dir(sample_dir)
        if rt is None:
            per_sample.append({"sample": sample_dir.name, "status": status,
                               "skipped": True, "reason": "no answers.json"})
            continue

        answers = json.loads((rt / "answers.json").read_text())
        decl, proc = set(), set()
        n_acc = 0
        for q, payload in answers.items():
            cites = _citations(payload)
            proc |= cites  # craft + web rules: whole episode
            if _accepted(payload):
                n_acc += 1
                decl |= cites  # domain store: accepted evidence only
        per_sample.append({
            "sample": sample_dir.name,
            "status": status,
            "num_questions": len(answers),
            "num_accepted": n_acc,
            "declarative_urls": sorted(decl),
            "procedural_urls": sorted(proc),
        })

    decl_union, proc_union = set(), set()
    used = [s for s in per_sample if not s.get("skipped")]
    for s in used:
        decl_union |= set(s["declarative_urls"])
        proc_union |= set(s["procedural_urls"])

    return {
        "batch": batch_dir.name,
        "samples_used": len(used),
        "samples_skipped": len(per_sample) - len(used),
        "declarative_domain": {
            "description": "cited sources behind ACCEPTED Q/A folded into the domain store",
            "num_urls": len(decl_union),
            "urls": sorted(decl_union),
        },
        "procedural_craft_and_web_rules": {
            "description": "cited sources across all questions (craft learnings + web action rules)",
            "num_urls": len(proc_union),
            "urls": sorted(proc_union),
        },
        "per_sample": per_sample,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="outputs/training_sales_60samples_neurips5678")
    ap.add_argument("--out", default=None,
                    help="output JSON (default: <run_dir>/memory_source_urls.json)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_path = Path(args.out) if args.out else run_dir / "memory_source_urls.json"

    batches = []
    for batch_dir in sorted(run_dir.glob("batch_*")):
        if batch_dir.is_dir():
            batches.append(extract_batch(batch_dir))

    # cumulative view across batches (memory as of end of batch N)
    cum_decl, cum_proc = set(), set()
    for b in batches:
        cum_decl |= set(b["declarative_domain"]["urls"])
        cum_proc |= set(b["procedural_craft_and_web_rules"]["urls"])
        b["cumulative"] = {
            "declarative_num_urls": len(cum_decl),
            "procedural_num_urls": len(cum_proc),
        }

    report = {
        "run_dir": str(run_dir),
        "granularity": "all_citations (cited sources)",
        "memory_mapping": {
            "declarative": "domain store (entity facts)",
            "procedural": "craft knowledge + web action rules",
        },
        "batches": batches,
        "totals": {
            "declarative_unique_urls": len(cum_decl),
            "procedural_unique_urls": len(cum_proc),
            "union_unique_urls": len(cum_decl | cum_proc),
        },
    }
    out_path.write_text(json.dumps(report, indent=2))

    # console summary
    print(f"Wrote {out_path}\n")
    print(f"{'batch':<12}{'used':>5}{'skip':>5}{'decl_urls':>11}{'proc_urls':>11}")
    for b in batches:
        print(f"{b['batch']:<12}{b['samples_used']:>5}{b['samples_skipped']:>5}"
              f"{b['declarative_domain']['num_urls']:>11}"
              f"{b['procedural_craft_and_web_rules']['num_urls']:>11}")
    print(f"\nTOTAL unique  declarative={report['totals']['declarative_unique_urls']}  "
          f"procedural={report['totals']['procedural_unique_urls']}  "
          f"union={report['totals']['union_unique_urls']}")


if __name__ == "__main__":
    main()
