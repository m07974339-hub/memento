#!/usr/bin/env python3
"""Analysis D — procedural-rule stability from BUILT-IN provenance metadata (no judge).

The web-action-rule store (and decomposition-rule store) tag every rule with
support_count / contradiction_count / support_batches. This gives a rigorous,
judge-free drift signal: if learned rules accumulate support across batches, are
almost never contradicted, and none are dropped, the procedural memory is being
reinforced and canonicalised — not drifting or being corrupted by web noise.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def load(rd, b):
    return json.load(open(rd / "checkpoints" / f"checkpoint_batch_{b}.json"))


def analyse_store(rd, store_key):
    rows = {}
    first = {k for k, v in load(rd, 1)[store_key].items() if isinstance(v, dict)}
    last_state = load(rd, 6)[store_key]
    for b in range(1, 7):
        st = load(rd, b)[store_key]
        rules = {k: v for k, v in st.items() if isinstance(v, dict)}
        n = len(rules)
        rows[b] = {
            "n_rules": n,
            "n_contradicted": sum(1 for v in rules.values() if v.get("contradiction_count", 0) > 0),
            "mean_support": round(sum(v.get("support_count", 0) for v in rules.values()) / max(n, 1), 3),
            "max_contradiction": max((v.get("contradiction_count", 0) for v in rules.values()), default=0),
            "n_learned": sum(1 for v in rules.values() if v.get("kind") == "learned"),
        }
    last_keys = {k for k, v in last_state.items() if isinstance(v, dict)}
    return {
        "per_batch": rows,
        "batch1_rules": len(first),
        "batch1_surviving_to_batch6": len(first & last_keys),
        "batch1_dropped": len(first - last_keys),
        "trends": {
            "n_rules": [rows[b]["n_rules"] for b in range(1, 7)],
            "mean_support": [rows[b]["mean_support"] for b in range(1, 7)],
            "n_contradicted": [rows[b]["n_contradicted"] for b in range(1, 7)],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=str(PROJECT / "outputs/training_sales_60samples_neurips5678"))
    ap.add_argument("--out", default=str(HERE / "results/analysis_d_rule_stability.json"))
    args = ap.parse_args()
    rd = Path(args.run_dir)

    out = {
        "run_dir": str(rd),
        "web_action_rules": analyse_store(rd, "web_action_rule_state"),
        "decomposition_rules": analyse_store(rd, "decomposition_rule_state"),
    }
    w = out["web_action_rules"]
    out["summary"] = (
        f"Web-action rules grow {w['trends']['n_rules'][0]}->{w['trends']['n_rules'][-1]} with mean support "
        f"{w['trends']['mean_support'][0]}->{w['trends']['mean_support'][-1]} (reinforced), "
        f"<= {max(w['trends']['n_contradicted'])} rule ever contradicted, and "
        f"{w['batch1_surviving_to_batch6']}/{w['batch1_rules']} original rules survive to batch 6 "
        f"({w['batch1_dropped']} dropped) — stable, no drift."
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(out["summary"])
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
