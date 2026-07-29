"""
Scrape new SCOTUS case data directly from the Oyez API (api.oyez.org) and produce a
JSON file in the same schema as data/legal_clean_pool_v2.json, so it can be dropped
into the Reverse Tree pipeline the same way.

Reuses the exact same field-extraction logic as prepare_legal_data.py (strip_html,
extract_decided_date, extract_winning_party, parse_term) — just sourced live from the
API instead of a static oyez_pretty.json dump.

Only cases with a "Decided" timeline event are included (facts_of_the_case,
legal_question, conclusion, winning_party, decided_date all required), matching how
the existing pool was built — pending/undecided cases are skipped.

Usage:
    python scrape_oyez_new_cases.py --term 2025 --output data/legal_new_cases_2025_term.json
"""

import argparse
import json
import os
import re
import time
from datetime import datetime
from typing import Optional

import requests

OYEZ_API_BASE = "https://api.oyez.org"
HEADERS = {"User-Agent": "Mozilla/5.0 (research script; contact: repo owner)"}


def strip_html(text: str) -> str:
    """Remove HTML tags and decode entities, e.g. '<p>AT&amp;T</p>' -> 'AT&T'."""
    if not text:
        return ""
    import html
    no_tags = re.sub(r"<[^>]+>", "", text)
    return html.unescape(no_tags).strip()


def extract_decided_date(timeline: Optional[list]) -> Optional[str]:
    """Extract the 'Decided' date from the timeline field as YYYY-MM-DD."""
    if not timeline:
        return None
    for event in timeline:
        if event is None:
            continue
        if event.get("event") == "Decided" and event.get("dates"):
            ts = event["dates"][0]
            try:
                dt = datetime.fromtimestamp(ts, tz=None)
                return dt.strftime("%Y-%m-%d")
            except (ValueError, OSError):
                continue
    return None


def extract_winning_party(case: dict) -> Optional[str]:
    """Extract winning_party from the decisions list."""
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
    """Convert a raw Oyez case-detail response to pipeline-ready format. None if unusable."""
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


def fetch_term_listing(term: int) -> list:
    """Fetch the list of cases for a given term (docket numbers + timeline only)."""
    url = f"{OYEZ_API_BASE}/cases"
    resp = requests.get(url, params={"filter": f"term:{term}", "per_page": 0}, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_case_detail(term: int, docket_number: str) -> dict:
    """Fetch the full case detail (facts, question, conclusion, decisions, etc.)."""
    url = f"{OYEZ_API_BASE}/cases/{term}/{docket_number}"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def main():
    parser = argparse.ArgumentParser(description="Scrape new decided SCOTUS cases from Oyez")
    parser.add_argument("--term", type=int, required=True, help="Term year, e.g. 2025")
    parser.add_argument("--output", default=None, help="Output JSON path (default: data/legal_new_cases_<term>_term.json)")
    parser.add_argument("--sleep", type=float, default=0.3, help="Delay between per-case requests (seconds)")
    parser.add_argument("--dedupe_against", default="data/legal_clean_pool_v2.json",
                         help="Existing pool file to skip duplicates against (by case name), or 'none' to disable")
    args = parser.parse_args()

    output_path = args.output or f"data/legal_new_cases_{args.term}_term.json"

    existing_names = set()
    if args.dedupe_against and args.dedupe_against.lower() != "none" and os.path.exists(args.dedupe_against):
        with open(args.dedupe_against) as f:
            existing_names = {c["name"] for c in json.load(f)}
        print(f"Loaded {len(existing_names)} existing case names from {args.dedupe_against} for dedup")

    print(f"Fetching term {args.term} case listing from Oyez...")
    listing = fetch_term_listing(args.term)
    print(f"Found {len(listing)} total cases in term {args.term}")

    decided = [c for c in listing if any((t or {}).get("event") == "Decided" for t in (c.get("timeline") or []))]
    print(f"{len(decided)} of those have a 'Decided' timeline event")

    results = []
    skipped_dupe = 0
    skipped_unusable = 0

    for i, case in enumerate(decided, 1):
        docket = case.get("docket_number")
        name = case.get("name", "")
        if not docket:
            continue
        if name in existing_names:
            skipped_dupe += 1
            continue

        print(f"  [{i}/{len(decided)}] {name} ({docket})")
        try:
            detail = fetch_case_detail(args.term, docket)
        except requests.RequestException as e:
            print(f"    [!] fetch failed: {e}")
            skipped_unusable += 1
            time.sleep(args.sleep)
            continue

        processed = process_case(detail)
        if processed is None:
            skipped_unusable += 1
        else:
            results.append(processed)

        time.sleep(args.sleep)

    print(f"\nUsable new cases: {len(results)}")
    print(f"Skipped (already in existing pool): {skipped_dupe}")
    print(f"Skipped (missing facts/question/winning_party/decided_date): {skipped_unusable}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {output_path}")

    if results:
        s = results[0]
        print("\n=== Sample scraped case ===")
        print(f"Name: {s['name']}")
        print(f"Term: {s['term']} | Decided: {s['decided_date']}")
        print(f"Facts: {s['facts_of_the_case'][:200]}...")
        print(f"Winner: {s['winning_party']}")


if __name__ == "__main__":
    main()
