"""
Prepare legal case data from Oyez SCOTUS dataset for the Reverse Tree pipeline.

Loads oyez_pretty.json, filters to usable cases (facts + question + winning_party),
strips HTML, extracts decided_date from timeline, and creates train/test splits.

Usage:
    python prepare_legal_data.py \
        --input ../tree_based_method/oyez_pretty.json \
        --output_dir experiment_data \
        --train_size 60 \
        --test_size 119 \
        --cutoff_year 2000 \
        --seed 42
"""

import argparse
import json
import os
import re
import random
from datetime import datetime
from typing import Optional


def strip_html(text: str) -> str:
    """Remove HTML tags from text."""
    if not text:
        return ""
    return re.sub(r"<[^>]+>", "", text).strip()


def extract_decided_date(timeline: list) -> Optional[str]:
    """Extract the 'Decided' date from the timeline field as YYYY-MM-DD."""
    if not timeline:
        return None
    for event in timeline:
        if event is None:
            continue
        if event.get("event") == "Decided" and event.get("dates"):
            # dates is a list of unix timestamps
            ts = event["dates"][0]
            try:
                dt = datetime.fromtimestamp(ts, tz=None)
                return dt.strftime("%Y-%m-%d")
            except (ValueError, OSError):
                continue
    return None


def extract_winning_party(case: dict) -> Optional[str]:
    """Extract winning_party from decisions."""
    for d in (case.get("decisions") or []):
        if d.get("winning_party"):
            return d["winning_party"]
    return None


def parse_term(term_value) -> Optional[int]:
    """Parse term field to integer year."""
    try:
        return int(str(term_value)[:4])
    except (ValueError, TypeError):
        return None


def process_case(case: dict) -> Optional[dict]:
    """Convert raw Oyez case to pipeline-ready format. Returns None if unusable."""
    facts = strip_html(case.get("facts_of_the_case"))
    question = strip_html(case.get("question"))
    winning_party = extract_winning_party(case)

    if not facts or not question or not winning_party:
        return None

    term = parse_term(case.get("term"))
    if term is None:
        return None

    decided_date = extract_decided_date(case.get("timeline"))
    if not decided_date:
        return None  # only include cases with a known decision date

    conclusion = strip_html(case.get("conclusion"))

    return {
        "name": case.get("name", ""),
        "first_party": case.get("first_party", ""),
        "second_party": case.get("second_party", ""),
        "first_party_label": case.get("first_party_label", "Petitioner"),
        "second_party_label": case.get("second_party_label", "Respondent"),
        "facts_of_the_case": facts,
        "legal_question": question,
        "conclusion": conclusion or "",
        "winning_party": winning_party,
        "term": term,
        "decided_date": decided_date,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare legal data for Reverse Tree pipeline")
    parser.add_argument("--input", default="../tree_based_method/oyez_pretty.json",
                        help="Path to oyez_pretty.json")
    parser.add_argument("--output_dir", default="experiment_data",
                        help="Output directory for train/test JSON files")
    parser.add_argument("--train_size", type=int, default=60)
    parser.add_argument("--test_size", type=int, default=119)
    parser.add_argument("--cutoff_year", type=int, default=2000,
                        help="Train on cases with term < cutoff_year, test on >= cutoff_year")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load raw data
    with open(args.input) as f:
        raw_cases = json.load(f)
    print(f"Loaded {len(raw_cases)} raw cases from {args.input}")

    # Process and filter
    usable = []
    for case in raw_cases:
        processed = process_case(case)
        if processed:
            usable.append(processed)
    print(f"Usable cases (facts + question + winning_party): {len(usable)}")

    # Temporal split
    train_pool = [c for c in usable if c["term"] < args.cutoff_year]
    test_pool = [c for c in usable if c["term"] >= args.cutoff_year]
    print(f"Train pool (term < {args.cutoff_year}): {len(train_pool)}")
    print(f"Test pool (term >= {args.cutoff_year}): {len(test_pool)}")

    # Sample
    rng = random.Random(args.seed)
    if len(train_pool) < args.train_size:
        print(f"WARNING: train pool ({len(train_pool)}) < requested train_size ({args.train_size}), using all")
        train_set = train_pool
    else:
        train_set = rng.sample(train_pool, args.train_size)

    if len(test_pool) < args.test_size:
        print(f"WARNING: test pool ({len(test_pool)}) < requested test_size ({args.test_size}), using all")
        test_set = test_pool
    else:
        test_set = rng.sample(test_pool, args.test_size)

    # Sort by term for readability
    train_set.sort(key=lambda c: c["term"])
    test_set.sort(key=lambda c: c["term"])

    # Stats
    print(f"\nTrain set: {len(train_set)} cases, terms {train_set[0]['term']}–{train_set[-1]['term']}")
    print(f"Test set: {len(test_set)} cases, terms {test_set[0]['term']}–{test_set[-1]['term']}")

    # Check decided_date coverage
    train_with_date = sum(1 for c in train_set if c["decided_date"])
    test_with_date = sum(1 for c in test_set if c["decided_date"])
    print(f"Train with decided_date: {train_with_date}/{len(train_set)}")
    print(f"Test with decided_date: {test_with_date}/{len(test_set)}")

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, f"legal_train_{len(train_set)}.json")
    test_path = os.path.join(args.output_dir, f"legal_test_{len(test_set)}.json")

    with open(train_path, "w") as f:
        json.dump(train_set, f, indent=2, ensure_ascii=False)
    print(f"\nSaved train set to {train_path}")

    with open(test_path, "w") as f:
        json.dump(test_set, f, indent=2, ensure_ascii=False)
    print(f"Saved test set to {test_path}")

    # Print a few samples
    print("\n=== Sample train case ===")
    s = train_set[0]
    print(f"Name: {s['name']}")
    print(f"Term: {s['term']} | Decided: {s['decided_date']}")
    print(f"Facts: {s['facts_of_the_case'][:200]}...")
    print(f"Question: {s['legal_question'][:200]}")
    print(f"Winner: {s['winning_party']}")

    print("\n=== Sample test case ===")
    s = test_set[0]
    print(f"Name: {s['name']}")
    print(f"Term: {s['term']} | Decided: {s['decided_date']}")
    print(f"Facts: {s['facts_of_the_case'][:200]}...")
    print(f"Question: {s['legal_question'][:200]}")
    print(f"Winner: {s['winning_party']}")


if __name__ == "__main__":
    main()
