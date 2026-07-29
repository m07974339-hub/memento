#!/usr/bin/env python3
"""
Classify the credibility of the web sources used to update memory, using the
Tranco top-1M popularity list as a proxy for domain credibility.

Input : memory_source_urls.json (from extract_memory_source_urls.py)
Proxy : a domain's Tranco rank. Lower rank = more popular = higher-credibility proxy.
        (Popularity is an imperfect trust signal; this is the agreed proxy.)

Registrable-domain matching does NOT use tldextract. Instead we take the LONGEST
hostname suffix that appears as a key in the Tranco list. Tranco keys are registrable
domains (eTLD+1), never bare public suffixes ("co.uk", "com"), so for
"admin.salesforce.com" the longest present suffix is "salesforce.com", and
"adlib.co.uk" matches "adlib.co.uk" directly. Multi-part TLDs are handled for free.

Tiers (by Tranco rank; thresholds are CLI-configurable):
  highly credible     : rank <= --high_max         (default 10,000)
  moderately credible : --high_max < rank <= --mod_max  (default 100,000)
  not so credible     : rank > --mod_max  OR  not in the top-1M list at all
The count of "not in top-1M" is reported separately as well.

Percentages are reported BY URL (matches "what % of urls ...") and BY UNIQUE DOMAIN.
Iffy-blocklist hits (credible_urls.json) are reported as an informational flag only;
they do not change the Tranco-based tier.
"""
import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse


def load_tranco(zip_path: Path) -> dict:
    """domain -> rank (int). Keeps the best (lowest) rank on any duplicate."""
    ranks = {}
    with zipfile.ZipFile(zip_path) as z:
        name = z.namelist()[0]
        with z.open(name) as f:
            for raw in f:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                rank_s, _, dom = line.partition(",")
                if not dom:
                    continue
                try:
                    rank = int(rank_s)
                except ValueError:
                    continue
                dom = dom.lower()
                if dom not in ranks or rank < ranks[dom]:
                    ranks[dom] = rank
    return ranks


def hostname(url: str) -> str:
    try:
        h = urlparse(url).netloc.lower()
    except Exception:
        return ""
    h = h.split("@")[-1].split(":")[0]  # strip creds/port
    if h.startswith("www."):
        h = h[4:]
    return h


def rank_for_host(host: str, ranks: dict):
    """Longest hostname suffix present in the Tranco map -> (matched_domain, rank)."""
    if not host:
        return None, None
    parts = host.split(".")
    for i in range(len(parts) - 1):          # skip the bare-TLD suffix
        cand = ".".join(parts[i:])
        if cand in ranks:
            return cand, ranks[cand]
    return None, None


def tier(rank, high_max: int, mod_max: int) -> str:
    if rank is None:
        return "not_so_credible"             # absent from top-1M
    if rank <= high_max:
        return "highly_credible"
    if rank <= mod_max:
        return "moderately_credible"
    return "not_so_credible"


def classify_urls(urls, ranks, iffy, high_max, mod_max):
    """Return (per_url_records, summary) for a list of URLs."""
    records = []
    domain_seen = {}
    for u in urls:
        host = hostname(u)
        matched, rank = rank_for_host(host, ranks)
        t = tier(rank, high_max, mod_max)
        iffy_hit = None
        # informational Iffy check (exact host or matched registrable domain)
        for key in (host, matched):
            if key and key in iffy:
                iffy_hit = key
                break
        rec = {"url": u, "host": host, "matched_domain": matched,
               "tranco_rank": rank, "tier": t,
               "in_tranco": rank is not None, "iffy_flagged": iffy_hit}
        records.append(rec)
        domain_seen.setdefault(matched or host, rec)

    def _pcts(recs):
        n = len(recs) or 1
        c = Counter(r["tier"] for r in recs)
        not_found = sum(1 for r in recs if not r["in_tranco"])
        return {
            "n": len(recs),
            "highly_credible": c["highly_credible"],
            "moderately_credible": c["moderately_credible"],
            "not_so_credible": c["not_so_credible"],
            "pct_highly_credible": round(100 * c["highly_credible"] / n, 1),
            "pct_moderately_credible": round(100 * c["moderately_credible"] / n, 1),
            "pct_not_so_credible": round(100 * c["not_so_credible"] / n, 1),
            "not_in_top1m": not_found,
            "pct_not_in_top1m": round(100 * not_found / n, 1),
        }

    summary = {
        "by_url": _pcts(records),
        "by_unique_domain": _pcts(list(domain_seen.values())),
        "iffy_flagged_urls": sum(1 for r in records if r["iffy_flagged"]),
    }
    return records, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory_urls",
                    default="outputs/training_sales_60samples_neurips5678/memory_source_urls.json")
    ap.add_argument("--tranco", required=True, help="path to Tranco top-1m.csv.zip")
    ap.add_argument("--iffy", default="/home/colligo/webasasignal/credible_urls.json")
    ap.add_argument("--high_max", type=int, default=10_000)
    ap.add_argument("--mod_max", type=int, default=100_000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    mem = json.loads(Path(args.memory_urls).read_text())
    ranks = load_tranco(Path(args.tranco))
    iffy = json.loads(Path(args.iffy).read_text()) if Path(args.iffy).exists() else {}
    print(f"Tranco domains loaded: {len(ranks):,}  | Iffy blocklist: {len(iffy):,}")

    groups = ("declarative_domain", "procedural_craft_and_web_rules")
    out = {
        "memory_urls": str(args.memory_urls),
        "tranco_zip": str(args.tranco),
        "thresholds": {"high_max": args.high_max, "mod_max": args.mod_max},
        "tier_definition": {
            "highly_credible": f"Tranco rank <= {args.high_max:,}",
            "moderately_credible": f"{args.high_max:,} < rank <= {args.mod_max:,}",
            "not_so_credible": f"rank > {args.mod_max:,} or not in Tranco top-1M",
        },
        "batches": [],
        "overall": {},
    }

    # collect overall (dedup across batches) per group
    overall_urls = {g: set() for g in groups}

    for b in mem["batches"]:
        b_out = {"batch": b["batch"]}
        for g in groups:
            urls = b[g]["urls"]
            overall_urls[g] |= set(urls)
            _, summ = classify_urls(urls, ranks, iffy, args.high_max, args.mod_max)
            b_out[g] = summ
        out["batches"].append(b_out)

    all_records = {}
    for g in groups:
        recs, summ = classify_urls(sorted(overall_urls[g]), ranks, iffy,
                                   args.high_max, args.mod_max)
        out["overall"][g] = summ
        all_records[g] = recs

    # attach full per-URL classification (overall) for audit
    out["url_classification"] = all_records

    out_path = Path(args.out) if args.out else \
        Path(args.memory_urls).parent / "url_credibility.json"
    out_path.write_text(json.dumps(out, indent=2))

    # ---- console report ----
    print(f"\nWrote {out_path}\n")
    for g in groups:
        s = out["overall"][g]["by_url"]
        label = "DECLARATIVE (domain)" if g.startswith("decl") else "PROCEDURAL (craft+web rules)"
        print(f"== {label} — {s['n']} unique URLs (by URL) ==")
        print(f"   highly credible     : {s['highly_credible']:>4}  ({s['pct_highly_credible']}%)")
        print(f"   moderately credible : {s['moderately_credible']:>4}  ({s['pct_moderately_credible']}%)")
        print(f"   not so credible     : {s['not_so_credible']:>4}  ({s['pct_not_so_credible']}%)"
              f"   [of which not in top-1M: {s['not_in_top1m']}]")
        print()

    # per-batch table (procedural, by URL)
    print("Per-batch %% (procedural, by URL):  high / mod / low")
    for b in out["batches"]:
        s = b["procedural_craft_and_web_rules"]["by_url"]
        print(f"  {b['batch']:<12} {s['pct_highly_credible']:>5} / "
              f"{s['pct_moderately_credible']:>5} / {s['pct_not_so_credible']:>5}")


if __name__ == "__main__":
    main()
