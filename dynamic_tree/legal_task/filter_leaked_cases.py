"""
filter_leaked_cases.py — Data leakage filter for the legal (SCOTUS) task.

Motivation
----------
The legal pipeline restricts web search via an `end_date = decided_date - N months`
cutoff so the solver can research legal doctrines without finding the actual
case outcome. In practice Google's `before:` operator filters on page *creation*
date, not last-edited date. Long-lived pages (legal encyclopedias, firm blogs
from the 1990s/2000s that were later edited to add modern case summaries) slip
past the cutoff and surface the decision.

Fix (mentor's trick)
--------------------
For every post-2010 Oyez case we issue the *most obvious* query a model would
ever write — the bare case name — with `end_date = decided_date - 5 years`.
We scrape the top 10 returned URLs and ask an LLM judge whether each page
discusses or reveals the outcome of that specific case. A case survives the
filter iff *all* 10 pages return NO. If the most specific query can't surface
the case under a 5-year cutoff, no more ambiguous downstream query will either.

Usage
-----
    python filter_leaked_cases.py \\
        --oyez_path ../tree_based_method/oyez_pretty.json \\
        --out_dir experiment_data \\
        --min_term 2010 \\
        --months_back 60 \\
        --max_results 10 \\
        --max_case_workers 50 \\
        --max_judge_workers 200
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from dateutil.relativedelta import relativedelta

# Local imports — reuse existing helpers, don't duplicate
from prepare_legal_data import process_case  # type: ignore
from qwen import QwenManager  # type: ignore
from utils import get_results_from_web_timed, scrape_webpage  # type: ignore


# ────────────────────────────────────────────────────────────────────────────
# Defaults (mirror run_training.py DEFAULT_BASE_URLS)
# ────────────────────────────────────────────────────────────────────────────
DEFAULT_BASE_URLS = [
    "http://127.0.0.1:31001/v1",
    "http://127.0.0.1:31002/v1",
    "http://127.0.0.1:31003/v1",
    "http://127.0.0.1:31004/v1",
]

JUDGE_MAX_CHARS = 12000  # per-page content sent to the judge


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────
def compute_search_cutoff(published_date_str: str, months_back: int = 0) -> Optional[str]:
    """Subtract `months_back` months from a YYYY-MM-DD date string."""
    if not published_date_str:
        return None
    try:
        dt = datetime.strptime(published_date_str, "%Y-%m-%d")
        cutoff = dt - relativedelta(months=months_back)
        return cutoff.strftime("%Y-%m-%d")
    except ValueError:
        return None


def case_key(case: dict) -> str:
    """Stable identity for checkpointing."""
    return f"{case.get('name', '')}::{case.get('term', '')}"


def load_checkpoint(path: str) -> list:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def save_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


# ────────────────────────────────────────────────────────────────────────────
# Judge prompt
# ────────────────────────────────────────────────────────────────────────────
JUDGE_SYSTEM = (
    "You are a strict data-leakage auditor for a legal ML benchmark. "
    "You answer only in the specified format."
)


def build_judge_prompt(case: dict, url: str, page_text: str) -> str:
    snippet = (page_text or "").strip()
    if len(snippet) > JUDGE_MAX_CHARS:
        snippet = snippet[:JUDGE_MAX_CHARS] + "\n...[truncated]"
    return (
        f"Case under audit:\n"
        f"  Name: {case.get('name', '')}\n"
        f"  Parties: {case.get('first_party', '')} v. {case.get('second_party', '')}\n"
        f"  Decided: {case.get('decided_date', '')}\n\n"
        f"Page URL: {url}\n"
        f"Page content:\n\"\"\"\n{snippet}\n\"\"\"\n\n"
        "Question: Does this page discuss the specific Supreme Court case named above, "
        "or reveal / summarize its holding, outcome, or reasoning? A generic discussion "
        "of the same legal doctrine without naming or resolving THIS case is NOT leakage.\n\n"
        "Answer format — exactly two lines:\n"
        "VERDICT: YES or NO\n"
        "REASON: <one short sentence>"
    )


def parse_verdict(text: str) -> Tuple[str, str]:
    """Extract VERDICT and REASON from the judge response. Returns (verdict, reason)."""
    verdict = "UNKNOWN"
    reason = ""
    if not text:
        return verdict, reason
    for line in text.splitlines():
        line = line.strip()
        upper = line.upper()
        if upper.startswith("VERDICT:"):
            after = line.split(":", 1)[1].strip().upper()
            if after.startswith("YES"):
                verdict = "YES"
            elif after.startswith("NO"):
                verdict = "NO"
        elif upper.startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()
    # Fallback: scan the first non-empty line
    if verdict == "UNKNOWN":
        first = text.strip().split("\n", 1)[0].upper()
        if "YES" in first and "NO" not in first:
            verdict = "YES"
        elif "NO" in first and "YES" not in first:
            verdict = "NO"
    return verdict, reason


# ────────────────────────────────────────────────────────────────────────────
# Per-case worker
# ────────────────────────────────────────────────────────────────────────────
def judge_one_page(
    llm: QwenManager,
    case: dict,
    url: str,
    page_text: str,
    judge_semaphore: threading.Semaphore,
) -> dict:
    """One LLM judge call for one page."""
    if not page_text or len(page_text.strip()) < 100:
        return {
            "url": url,
            "verdict": "NO",
            "reason": "empty/too-short content; cannot leak",
            "content_chars": len(page_text or ""),
        }
    prompt = build_judge_prompt(case, url, page_text)
    with judge_semaphore:
        try:
            resp = llm.call(
                messages=[{"role": "user", "content": prompt}],
                system_prompt=JUDGE_SYSTEM,
                thinking=True,
                max_retries=2,
                timeout=120,
            )
            text = resp["full_text"] if isinstance(resp, dict) else (resp or "")
        except Exception as e:
            return {
                "url": url,
                "verdict": "ERROR",
                "reason": f"llm_error: {str(e)[:120]}",
                "content_chars": len(page_text or ""),
            }
    verdict, reason = parse_verdict(text)
    return {
        "url": url,
        "verdict": verdict,
        "reason": reason,
        "content_chars": len(page_text or ""),
    }


def process_case_for_leakage(
    case: dict,
    llm: QwenManager,
    months_back: int,
    max_results: int,
    max_judge_workers_per_case: int,
    judge_semaphore: threading.Semaphore,
) -> dict:
    """Run the obvious-query search + LLM judge loop for a single case.

    Returns a dict with keys: name, term, decided_date, end_date_used,
    num_results, leaks (list of per-page verdicts), kept (bool), error (opt).
    """
    name = case.get("name", "")
    decided_date = case.get("decided_date", "")
    end_date = compute_search_cutoff(decided_date, months_back=months_back)

    result = {
        "name": name,
        "term": case.get("term"),
        "decided_date": decided_date,
        "end_date_used": end_date,
        "num_results": 0,
        "leaks": [],
        "kept": False,
    }

    if not end_date:
        result["error"] = "no_decided_date_or_bad_format"
        return result

    # Step 1 — obvious search
    try:
        search_results = get_results_from_web_timed(
            search_text=name,
            end_date=end_date,
            start_date=None,
            max_results=max_results,
        )
    except Exception as e:
        result["error"] = f"search_error: {str(e)[:150]}"
        return result

    if not search_results:
        # No hits at all → trivially clean
        result["kept"] = True
        return result

    result["num_results"] = len(search_results)

    # Step 2 — gather page text (prefer raw_content from search service).
    # The websearch service already scrapes URLs in parallel server-side and
    # returns raw_content, so in the common path this loop is free. When
    # raw_content is missing/short for several URLs, we fan out the fallback
    # scrapes concurrently instead of serializing them.
    prelim: List[Tuple[str, str, bool]] = []  # (url, text, needs_fallback)
    for r in search_results:
        url = (r.get("url") or "").strip()
        if not url:
            continue
        text = r.get("raw_content") or r.get("content") or r.get("snippet") or ""
        needs_fallback = not text or len(text) < 200
        prelim.append((url, text or "", needs_fallback))

    fallback_targets = [(i, url) for i, (url, _t, nf) in enumerate(prelim) if nf]
    pages: List[Tuple[str, str]] = [(url, text) for (url, text, _nf) in prelim]

    if fallback_targets:
        fb_workers = max(1, min(len(fallback_targets), max_judge_workers_per_case))
        with ThreadPoolExecutor(max_workers=fb_workers) as fb_pool:
            fb_futures = {
                fb_pool.submit(scrape_webpage, url, 30000): i
                for (i, url) in fallback_targets
            }
            for fb_fut in as_completed(fb_futures):
                idx = fb_futures[fb_fut]
                try:
                    scraped = fb_fut.result() or ""
                except Exception:
                    scraped = ""
                if scraped:
                    url, _old, _nf = prelim[idx]
                    pages[idx] = (url, scraped)

    # Step 3 — concurrent per-page LLM judging with short-circuit on first YES
    leaks: List[Dict] = []
    found_yes = False
    workers = max(1, min(max_judge_workers_per_case, len(pages)))

    with ThreadPoolExecutor(max_workers=workers) as inner:
        future_to_url = {
            inner.submit(judge_one_page, llm, case, url, text, judge_semaphore): url
            for url, text in pages
        }
        for fut in as_completed(future_to_url):
            verdict_info = fut.result()
            leaks.append(verdict_info)
            if verdict_info["verdict"] == "YES":
                found_yes = True
                # Cancel any not-yet-started inner futures to save LLM cost.
                for other in future_to_url:
                    if other is not fut and not other.done():
                        other.cancel()
                break  # stop consuming; remaining pages are irrelevant

    result["leaks"] = leaks
    result["kept"] = not found_yes and all(l["verdict"] != "ERROR" for l in leaks)
    return result


# ────────────────────────────────────────────────────────────────────────────
# Main driver
# ────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Filter Oyez cases by web-leakage via obvious-query probe."
    )
    parser.add_argument("--oyez_path", default="../tree_based_method/oyez_pretty.json",
                        help="Path to raw Oyez JSON (used when --input is not given).")
    parser.add_argument("--input", default=None,
                        help="Path to an already-processed JSON (e.g. a prior clean pool). "
                             "If provided, skips Oyez loading + process_case + min_term filter.")
    parser.add_argument("--out_dir", default="experiment_data")
    parser.add_argument("--output_suffix", default="",
                        help="Optional suffix appended to output filenames (e.g. '_v2').")
    parser.add_argument("--min_term", type=int, default=2010,
                        help="Only consider cases with term >= min_term (default 2010). "
                             "Ignored when --input is used.")
    parser.add_argument("--months_back", type=int, default=60,
                        help="Search end_date = decided_date - months_back (default 60 = 5y).")
    parser.add_argument("--max_results", type=int, default=10,
                        help="Top-N URLs per case to probe (default 10).")
    parser.add_argument("--max_case_workers", type=int, default=50,
                        help="Outer-pool concurrency — cases in flight (default 50).")
    parser.add_argument("--max_judge_workers", type=int, default=200,
                        help="Global LLM-judge concurrency cap (default 200).")
    parser.add_argument("--max_judge_workers_per_case", type=int, default=10,
                        help="Inner-pool cap per case (default 10 = max_results).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Optional — process only the first N eligible cases (smoke test).")
    parser.add_argument("--checkpoint_every", type=int, default=25,
                        help="Flush partial results every N processed cases.")
    parser.add_argument("--base_urls", nargs="*", default=None,
                        help="Override LLM backend URLs.")
    parser.add_argument("--log_path", default=None,
                        help="Optional path for LLM call logging.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    suffix = args.output_suffix
    clean_path      = os.path.join(args.out_dir, f"legal_clean_pool{suffix}.json")
    rejects_path    = os.path.join(args.out_dir, f"legal_leaked_rejects{suffix}.json")
    diagnostics_path = os.path.join(args.out_dir, f"legal_full_diagnostics{suffix}.json")
    clean_partial   = os.path.join(args.out_dir, f"legal_clean_pool{suffix}.partial.json")
    rejects_partial = os.path.join(args.out_dir, f"legal_leaked_rejects{suffix}.partial.json")
    diagnostics_partial = os.path.join(args.out_dir, f"legal_full_diagnostics{suffix}.partial.json")

    # ── Load inputs ───────────────────────────────────────────────────────
    if args.input:
        # Skip Oyez loading + process_case + min_term filter — input is already processed.
        with open(args.input, "r", encoding="utf-8") as f:
            usable: List[Dict] = json.load(f)
        print(f"[+] Loaded {len(usable)} already-processed cases from {args.input}")
    else:
        with open(args.oyez_path, "r", encoding="utf-8") as f:
            raw_cases = json.load(f)
        print(f"[+] Loaded {len(raw_cases)} raw cases from {args.oyez_path}")

        usable = []
        for raw in raw_cases:
            p = process_case(raw)
            if p and p["term"] >= args.min_term:
                usable.append(p)
        print(f"[+] Usable cases with term >= {args.min_term}: {len(usable)}")
    usable.sort(key=lambda c: (c.get("term") or 0, c.get("name", "")))

    if args.limit:
        usable = usable[: args.limit]
        print(f"[+] --limit applied: processing first {len(usable)} case(s)")

    # ── Resume from partial checkpoints ───────────────────────────────────
    kept: List[Dict] = load_checkpoint(clean_partial)
    rejects: List[Dict] = load_checkpoint(rejects_partial)
    diagnostics: List[Dict] = load_checkpoint(diagnostics_partial)
    seen_keys = {f"{c.get('name','')}::{c.get('term','')}" for c in kept} | {
        f"{r.get('name','')}::{r.get('term','')}" for r in rejects
    }
    if seen_keys:
        print(f"[+] Resuming: {len(kept)} kept, {len(rejects)} rejected, "
              f"{len(diagnostics)} diagnostics already on disk")

    todo = [c for c in usable if case_key(c) not in seen_keys]
    print(f"[+] {len(todo)} case(s) remaining to process")
    if not todo:
        print("[+] Nothing to do.")
        return

    # ── LLM client + concurrency primitives ───────────────────────────────
    base_urls = args.base_urls or DEFAULT_BASE_URLS
    llm = QwenManager(base_urls=base_urls, log_path=args.log_path)
    judge_semaphore = threading.Semaphore(args.max_judge_workers)

    processed_count = 0
    lock = threading.Lock()
    t0 = time.time()

    def flush_partial():
        save_json(clean_partial, kept)
        save_json(rejects_partial, rejects)
        save_json(diagnostics_partial, diagnostics)

    # ── Outer: cases in flight ────────────────────────────────────────────
    with ThreadPoolExecutor(max_workers=args.max_case_workers) as outer:
        future_to_case = {
            outer.submit(
                process_case_for_leakage,
                case,
                llm,
                args.months_back,
                args.max_results,
                args.max_judge_workers_per_case,
                judge_semaphore,
            ): case
            for case in todo
        }

        for fut in as_completed(future_to_case):
            case = future_to_case[fut]
            try:
                diag = fut.result()
            except Exception as e:
                print(f"[!] Unhandled error on case '{case.get('name','')}': {e}")
                diag = {
                    "name": case.get("name", ""),
                    "term": case.get("term"),
                    "decided_date": case.get("decided_date", ""),
                    "leaks": [],
                    "kept": False,
                    "error": f"unhandled: {str(e)[:150]}",
                }

            with lock:
                if diag.get("kept"):
                    kept.append(case)  # store the full case record (pipeline-ready)
                else:
                    rejects.append(diag)

                # Full per-case diagnostic record (URLs + verdicts) — for ALL cases
                diagnostics.append({
                    "name": diag.get("name", ""),
                    "term": diag.get("term"),
                    "decided_date": diag.get("decided_date", ""),
                    "end_date_used": diag.get("end_date_used"),
                    "num_results": diag.get("num_results", 0),
                    "kept": bool(diag.get("kept")),
                    "error": diag.get("error"),
                    "leaks": diag.get("leaks", []),
                })

                processed_count += 1
                if processed_count % 5 == 0 or processed_count == len(todo):
                    elapsed = time.time() - t0
                    rate = processed_count / elapsed if elapsed > 0 else 0.0
                    remaining = len(todo) - processed_count
                    eta_min = (remaining / rate / 60.0) if rate > 0 else float("inf")
                    print(
                        f"[{processed_count}/{len(todo)}] "
                        f"kept={len(kept)} rejected={len(rejects)} "
                        f"rate={rate:.2f}/s eta~{eta_min:.1f}min "
                        f"last='{case.get('name','')[:50]}' -> "
                        f"{'KEEP' if diag.get('kept') else 'REJECT'}",
                        flush=True,
                    )

                if processed_count % args.checkpoint_every == 0:
                    flush_partial()

    # ── Final flush + rename ──────────────────────────────────────────────
    flush_partial()
    save_json(clean_path, kept)
    save_json(rejects_path, rejects)
    save_json(diagnostics_path, diagnostics)

    # Remove .partial files (final files now authoritative)
    for p in (clean_partial, rejects_partial, diagnostics_partial):
        try:
            os.remove(p)
        except OSError:
            pass

    # ── Summary ───────────────────────────────────────────────────────────
    total = len(kept) + len(rejects)
    print("\n" + "=" * 60)
    print(f"Scanned:  {total}")
    print(f"Kept:     {len(kept)}  ({100*len(kept)/total:.1f}% )" if total else "Kept: 0")
    print(f"Rejected: {len(rejects)}")
    print(f"Wrote → {clean_path}")
    print(f"Wrote → {rejects_path}")
    print(f"Wrote → {diagnostics_path}")

    if rejects:
        by_decade = {}
        for r in rejects:
            term = r.get("term") or 0
            decade = (term // 10) * 10
            by_decade[decade] = by_decade.get(decade, 0) + 1
        print("\nRejects by decade:")
        for decade in sorted(by_decade):
            print(f"  {decade}s: {by_decade[decade]}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[!] Interrupted — partial checkpoints on disk; rerun to resume.")
        sys.exit(130)
