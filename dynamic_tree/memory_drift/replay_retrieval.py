#!/usr/bin/env python3
"""Offline, deterministic replay of MEMENTO's domain-memory retrieval.

Ports the exact difflib-based selection logic from run_training.py
(`_render_relevant_domain_for_sample` / `_best_matching_keys` / `_is_good_fact`)
so we can reconstruct which domain facts *would* be injected for a given sample
from ANY checkpoint's domain_store — no LLM, no web, fully reproducible.

This lets Analysis B measure retrieval precision as a function of checkpoint
without re-running the pipeline.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

CATEGORIES = ["seller_information", "product_information", "industry_patterns"]

_BANNED = [
    "i should ", "we should ", "do not ",
    "no public data", "not publicly disclosed", "cannot be determined",
    "insufficient information", "no definitive evidence",
    "no retrievable public data", "no available information",
    "unknown whether", "question unanswered",
]


def normalize_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_good_fact(fact: str) -> bool:
    """Mirror run_training.py::_is_good_fact — the render-time fact filter."""
    text = (fact or "").strip()
    if not text:
        return False
    lowered = text.lower()
    if any(p in lowered for p in _BANNED):
        return False
    if "?" in text:
        return False
    return True


def best_matching_keys(bucket: dict, query: str, limit: int = 3, cutoff: float = 0.62) -> list:
    """Mirror run_training.py::_best_matching_keys exactly."""
    if not bucket or not query:
        return []
    norm_query = normalize_text(query)
    if not norm_query:
        return []
    scored = []
    for key in bucket:
        norm_key = normalize_text(key)
        if not norm_key:
            continue
        score = difflib.SequenceMatcher(None, norm_query, norm_key).ratio()
        if norm_query == norm_key:
            score = 1.0
        elif norm_query in norm_key or norm_key in norm_query:
            score = max(score, 0.9)
        scored.append((score, key))
    scored.sort(reverse=True, key=lambda x: x[0])
    return [k for s, k in scored if s >= cutoff][:limit]


def retrieve_domain(domain_store: dict, seller: str, products, industry: str) -> tuple[dict, dict]:
    """Reconstruct the injected domain subset + selection for one sample.

    Returns (selected_facts, selection) where selected_facts maps
    category -> {entity: [facts...]} (render-filtered), mirroring what
    `_render_relevant_domain_for_sample` would produce.
    """
    products = products or []
    if isinstance(products, str):
        products = [products]

    selected = {c: {} for c in CATEGORIES}
    selection = {}

    seller_bucket = domain_store.get("seller_information") or {}
    matched_sellers = best_matching_keys(seller_bucket, seller, limit=2, cutoff=0.62)
    for key in matched_sellers:
        selected["seller_information"][key] = list(seller_bucket[key])
    selection["seller_information"] = matched_sellers

    product_bucket = domain_store.get("product_information") or {}
    selection["product_information"] = {}
    for product in products:
        matched = best_matching_keys(product_bucket, product, limit=3, cutoff=0.58)
        selection["product_information"][product] = matched
        for key in matched:
            selected["product_information"][key] = list(product_bucket[key])

    industry_bucket = domain_store.get("industry_patterns") or {}
    matched_industry = best_matching_keys(industry_bucket, industry, limit=2, cutoff=0.62)
    for key in matched_industry:
        selected["industry_patterns"][key] = list(industry_bucket[key])
    selection["industry_patterns"] = matched_industry

    return selected, selection


def flatten_selected_facts(selected: dict) -> list[dict]:
    """Flatten to a list of {category, entity, fact} for render-filtered facts."""
    out = []
    for cat in CATEGORIES:
        for entity, facts in (selected.get(cat) or {}).items():
            for f in facts or []:
                if is_good_fact(f):
                    out.append({"category": cat, "entity": entity, "fact": f.strip()})
    return out


def load_checkpoint_domain(ckpt_path) -> dict:
    with open(ckpt_path) as f:
        return json.load(f)["domain_store"]


# ── self-test / validation against saved injected_domain_selection.json ──
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="outputs/training_sales_60samples_neurips5678")
    ap.add_argument("--test_dir", default="outputs/sales_task_119_test_cases_memento")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    test_dir = Path(args.test_dir)

    # Drive replay from sample_input.json (the exact input the pipeline saw),
    # NOT all_results.json (whose "industry" is a display fallback, e.g. "general"
    # where the pipeline actually saw "").
    sample_dirs = sorted(test_dir.glob("sample_*"))

    # For each checkpoint, count how many samples' replayed selection exactly
    # matches the saved injected_domain_selection.json — identifies which
    # checkpoint inference used AND validates the replay.
    for b in range(1, 7):
        ds = load_checkpoint_domain(run_dir / "checkpoints" / f"checkpoint_batch_{b}.json")
        exact = 0
        total = 0
        for sd in sample_dirs:
            sel_path = sd / "injected_domain_selection.json"
            si_path = sd / "sample_input.json"
            if not sel_path.exists() or not si_path.exists():
                continue
            saved = json.load(open(sel_path))
            si = json.load(open(si_path))
            _, repl = retrieve_domain(
                ds, si.get("seller_company", ""), si.get("products", []), si.get("industry", "")
            )
            total += 1
            # compare seller + industry lists and product dict
            same = (
                saved.get("seller_information") == repl.get("seller_information")
                and saved.get("industry_patterns") == repl.get("industry_patterns")
                and saved.get("product_information") == repl.get("product_information")
            )
            if same:
                exact += 1
        print(f"checkpoint_batch_{b}: exact-match selection {exact}/{total}")
