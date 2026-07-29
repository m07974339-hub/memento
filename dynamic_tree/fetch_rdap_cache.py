#!/usr/bin/env python3
"""
Pre-fetch RDAP domain-registration dates into a cache, decoupled from scoring.

Registry RDAP endpoints rate-limit under concurrency, so this runs at LOW
concurrency with retries+backoff, saves incrementally (resumable), and retries
previously-unresolved domains on each re-run to improve coverage over time.

  python fetch_rdap_cache.py                       # first pass
  python fetch_rdap_cache.py                       # re-run: retries the misses
  python fetch_rdap_cache.py --workers 2 --retries 4   # gentler / more thorough

Cache: <run_dir>/rdap_cache.json  { registrable_domain: "<ISO date>" | null }
Then run credibility_composite.py, which reads this cache with no network.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from credibility_composite import hostname, registrable, rdap_registration_date


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory_urls",
                    default="outputs/training_sales_60samples_neurips5678/memory_source_urls.json")
    ap.add_argument("--cache", default=None, help="default: <run_dir>/rdap_cache.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=15)
    ap.add_argument("--save_every", type=int, default=25)
    ap.add_argument("--retry_nulls", action="store_true", default=True,
                    help="re-attempt domains previously cached as null (default on)")
    args = ap.parse_args()

    mem = json.loads(Path(args.memory_urls).read_text())
    cache_path = Path(args.cache) if args.cache else \
        Path(args.memory_urls).parent / "rdap_cache.json"

    # unique registrable domains across both memory types, all batches
    urls = set()
    for b in mem["batches"]:
        for g in ("declarative_domain", "procedural_craft_and_web_rules"):
            urls |= set(b[g]["urls"])
    domains = sorted({registrable(hostname(u)) for u in urls if hostname(u)})

    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if args.retry_nulls:
        todo = [d for d in domains if not cache.get(d)]       # missing OR null
    else:
        todo = [d for d in domains if d not in cache]         # only missing

    resolved_before = sum(1 for d in domains if cache.get(d))
    print(f"{len(domains)} unique domains | already resolved: {resolved_before} | "
          f"to fetch: {len(todo)} | workers={args.workers} retries={args.retries}")

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(rdap_registration_date, d, args.timeout, args.retries): d
                for d in todo}
        for fut in as_completed(futs):
            d = futs[fut]
            try:
                cache[d] = fut.result()
            except Exception:
                cache[d] = None
            done += 1
            if done % args.save_every == 0:
                cache_path.write_text(json.dumps(cache, indent=2))
                print(f"   ...{done}/{len(todo)}  (saved; resolved so far "
                      f"{sum(1 for v in cache.values() if v)})")

    cache_path.write_text(json.dumps(cache, indent=2))
    resolved = sum(1 for d in domains if cache.get(d))
    print(f"\nWrote {cache_path}")
    print(f"Resolved registration date: {resolved}/{len(domains)} "
          f"({100*resolved/len(domains):.0f}%)  [+{resolved - resolved_before} this run]")


if __name__ == "__main__":
    main()
