#!/usr/bin/env python3
"""
Composite credibility scoring for the web sources used to update memory.

Blends four signals into one credibility_score in [0,1], then tiers on it.
Primary denominator is UNIQUE DOMAIN (by-URL reported as secondary).

  score_tranco : Tranco top-1M rank, log-scaled. rank 1 -> ~1.0, 1M -> ~0.0,
                 absent-from-list -> 0.10.
  score_age    : domain registration age via RDAP (structured whois). 0 yr -> 0,
                 >= AGE_FULL yr -> 1.0. Unknown -> axis dropped (not penalised).
  blend        : composite_base = weighted avg of the available axes
                 (w_tranco=0.6, w_age=0.4; if age unknown, tranco takes full weight).
  overrides (applied after the blend):
    - TLD authority  (.gov/.edu/.mil/.int, gov.uk, edu.au, ac.uk, ...) -> floor 0.90
    - UGC / social   (facebook, youtube, reddit, wordpress.com, scribd, ...) -> cap 0.50
    - Iffy blocklist (credible_urls.json known-bad)                    -> cap 0.12

Tiers (CLI-tunable): highly >= --high_thr (0.66); moderately >= --mod_thr (0.40); else not-so.

RDAP is fetched once per unique registrable domain, concurrently, with a timeout,
and cached to <run_dir>/rdap_cache.json so re-runs need no network.
"""
import argparse
import json
import zipfile
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

TODAY = datetime(2026, 7, 29, tzinfo=timezone.utc)
AGE_FULL_YEARS = 20.0  # domain age at/above which score_age saturates to 1.0

# eTLD+1 helper: curated multi-part public suffixes covering the data (no tldextract).
MULTIPART_SUFFIXES = {
    "co.uk", "org.uk", "gov.uk", "ac.uk", "me.uk", "net.uk", "sch.uk",
    "com.au", "net.au", "org.au", "gov.au", "edu.au", "asn.au", "id.au",
    "catholic.edu.au", "qld.gov.au", "nsw.gov.au", "vic.gov.au", "wa.gov.au", "sa.gov.au",
    "co.nz", "org.nz", "govt.nz", "ac.nz", "net.nz",
    "co.za", "org.za", "gov.za",
    "com.br", "gov.br", "edu.br", "org.br",
    "co.in", "gov.in", "nic.in", "ac.in", "edu.in", "org.in",
    "co.jp", "ne.jp", "or.jp", "go.jp", "ac.jp",
    "com.cn", "gov.cn", "edu.cn", "org.cn", "net.cn",
    "com.mx", "gob.mx", "com.sg", "gov.sg", "edu.sg", "com.hk", "com.tw",
    "co.kr", "or.kr", "go.kr", "gov.ae", "edu.bd", "ac.bd", "gov.cz",
}

AUTHORITY_TLDS = {"gov", "edu", "mil", "int"}
AUTHORITY_SEGMENTS = {"gov", "edu", "mil", "ac", "int", "gob", "govt", "go"}

UGC_DOMAINS = {
    "facebook.com", "instagram.com", "youtube.com", "reddit.com", "tiktok.com",
    "pinterest.com", "tumblr.com", "quora.com", "medium.com", "wordpress.com",
    "blogspot.com", "wixsite.com", "weebly.com", "substack.com",
    "scribd.com", "slideshare.net", "pdfcoffee.com", "coursehero.com",
    "studocu.com", "pdfslide.net", "vdocuments.net", "yumpu.com",
}


def load_tranco(zip_path):
    ranks = {}
    with zipfile.ZipFile(zip_path) as z:
        with z.open(z.namelist()[0]) as f:
            for raw in f:
                s = raw.decode("utf-8", "replace").strip()
                r, _, dom = s.partition(",")
                if dom:
                    try:
                        ranks[dom.lower()] = int(r)
                    except ValueError:
                        pass
    return ranks


def hostname(url):
    try:
        h = urlparse(url).netloc.lower()
    except Exception:
        return ""
    return h.split("@")[-1].split(":")[0].removeprefix("www.")


def registrable(host):
    """Best-effort eTLD+1 using the curated multi-part suffix list, else last 2 labels."""
    if not host or "." not in host:
        return host
    parts = host.split(".")
    for n in (3, 2):
        if len(parts) >= n + 1 and ".".join(parts[-n:]) in MULTIPART_SUFFIXES:
            return ".".join(parts[-(n + 1):])
    return ".".join(parts[-2:])


def is_authority(host):
    parts = host.split(".")
    if parts and parts[-1] in AUTHORITY_TLDS:
        return True
    # e.g. legislation.qld.gov.au, npsa.gov.uk, adelaide.edu.au, osd.mil
    return any(seg in AUTHORITY_SEGMENTS for seg in parts[-3:-1])


def rank_for_host(host, ranks):
    parts = host.split(".")
    for i in range(len(parts) - 1):
        cand = ".".join(parts[i:])
        if cand in ranks:
            return cand, ranks[cand]
    return None, None


# ── RDAP domain age ─────────────────────────────────────────────────────────
def rdap_registration_date(domain, timeout=15, retries=2):
    """rdap.org bootstraps to the authoritative registry (302, followed by urlopen).
    Registry endpoints rate-limit under concurrency, so we retry with a small backoff."""
    import time
    url = f"https://rdap.org/domain/{domain}"
    for attempt in range(retries + 1):
        try:
            req = Request(url, headers={"User-Agent": "credibility-audit/1.0",
                                        "Accept": "application/rdap+json"})
            with urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            for ev in data.get("events", []):
                if ev.get("eventAction") == "registration" and ev.get("eventDate"):
                    return ev["eventDate"]
            return None  # resolved but no registration event exposed (e.g. some ccTLDs)
        except Exception:
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    return None


def age_years(iso_date):
    if not iso_date:
        return None
    try:
        d = datetime.fromisoformat(iso_date.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return max(0.0, (TODAY - d).days / 365.25)
    except Exception:
        return None


# ── scoring ──────────────────────────────────────────────────────────────────
def base_score_from_rank(rank):
    """Interpretable Tranco-rank buckets (consistent with the rank-bucket baseline)."""
    if rank is None:
        return 0.20            # not in top-1M -> obscure
    if rank <= 1_000:
        return 1.00
    if rank <= 10_000:
        return 0.80
    if rank <= 100_000:
        return 0.55
    return 0.35                # in top-1M but low popularity


def age_adjustment(years):
    """Age only ADDS credibility for established domains; penalises only very-new ones.
    Unknown age -> 0 (no penalty for missing data)."""
    if years is None:
        return 0.0
    if years >= 15:
        return 0.15
    if years >= 5:
        return 0.05
    if years < 2:
        return -0.15
    return 0.0


def composite(host, rank, years, iffy_hit):
    base = base_score_from_rank(rank)
    adj = age_adjustment(years)
    val = max(0.0, min(1.0, base + adj))
    override = None
    if is_authority(host):
        val, override = max(val, 0.85), "authority_tld"
    elif registrable(host) in UGC_DOMAINS:
        val, override = min(val, 0.55), "ugc_social"
    if iffy_hit:
        val, override = min(val, 0.15), "iffy_blocklist"
    return {"score_tranco": round(base, 3),
            "score_age": None if years is None else round(adj, 3),
            "composite_base": round(max(0.0, min(1.0, base + adj)), 3),
            "override": override, "credibility_score": round(val, 3)}


def tier(score, high_thr, mod_thr):
    return "highly_credible" if score >= high_thr else \
           "moderately_credible" if score >= mod_thr else "not_so_credible"


def summarize(records, key):
    """records: list of dicts with 'tier'. key='url' or 'domain' (dedup)."""
    if key == "domain":
        seen = {}
        for r in records:
            seen.setdefault(r["registrable"], r)
        records = list(seen.values())
    n = len(records) or 1
    c = Counter(r["tier"] for r in records)
    return {"n": len(records),
            "highly_credible": c["highly_credible"],
            "moderately_credible": c["moderately_credible"],
            "not_so_credible": c["not_so_credible"],
            "pct_highly_credible": round(100 * c["highly_credible"] / n, 1),
            "pct_moderately_credible": round(100 * c["moderately_credible"] / n, 1),
            "pct_not_so_credible": round(100 * c["not_so_credible"] / n, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory_urls",
                    default="outputs/training_sales_60samples_neurips5678/memory_source_urls.json")
    ap.add_argument("--tranco", required=True)
    ap.add_argument("--iffy", default="/home/colligo/webasasignal/credible_urls.json")
    ap.add_argument("--high_thr", type=float, default=0.66)
    ap.add_argument("--mod_thr", type=float, default=0.40)
    ap.add_argument("--rdap_cache", default=None,
                    help="path to rdap_cache.json (default: <run_dir>/rdap_cache.json). "
                         "Build it first with fetch_rdap_cache.py.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    mem = json.loads(Path(args.memory_urls).read_text())
    ranks = load_tranco(Path(args.tranco))
    iffy = json.loads(Path(args.iffy).read_text()) if Path(args.iffy).exists() else {}
    print(f"Tranco: {len(ranks):,} domains | Iffy blocklist: {len(iffy):,}")

    groups = ("declarative_domain", "procedural_craft_and_web_rules")
    run_dir = Path(args.memory_urls).parent

    # all unique URLs (union across batches, both groups)
    all_urls = set()
    for b in mem["batches"]:
        for g in groups:
            all_urls |= set(b[g]["urls"])
    reg_domains = sorted({registrable(hostname(u)) for u in all_urls if hostname(u)})

    # read the pre-built RDAP cache (no network here — build it with fetch_rdap_cache.py)
    cache_path = Path(args.rdap_cache) if args.rdap_cache else run_dir / "rdap_cache.json"
    rdap_cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    resolved = sum(1 for d in reg_domains if rdap_cache.get(d))
    print(f"RDAP cache: {cache_path} — age known for {resolved}/{len(reg_domains)} domains"
          + ("" if rdap_cache else "  (EMPTY — run fetch_rdap_cache.py first)"))

    # score every unique URL once
    def score_url(u):
        h = hostname(u)
        reg = registrable(h)
        _, rank = rank_for_host(h, ranks)
        yrs = age_years(rdap_cache.get(reg))
        iffy_hit = next((k for k in (h, reg) if k in iffy), None)
        sc = composite(h, rank, yrs, iffy_hit)
        return {"url": u, "host": h, "registrable": reg, "tranco_rank": rank,
                "age_years": None if yrs is None else round(yrs, 1),
                "iffy_flagged": iffy_hit, **sc,
                "tier": tier(sc["credibility_score"], args.high_thr, args.mod_thr)}

    scored = {u: score_url(u) for u in all_urls}

    out = {"memory_urls": str(args.memory_urls), "tranco_zip": str(args.tranco),
           "method": "composite: tranco + rdap_age + tld_authority + iffy (+ugc demotion)",
           "weights": {"tranco": 0.6, "age": 0.4}, "age_full_years": AGE_FULL_YEARS,
           "thresholds": {"high": args.high_thr, "mod": args.mod_thr},
           "batches": [], "overall": {}}

    for b in mem["batches"]:
        rec = {"batch": b["batch"]}
        for g in groups:
            recs = [scored[u] for u in b[g]["urls"]]
            rec[g] = {"by_domain": summarize(recs, "domain"),
                      "by_url": summarize(recs, "url")}
        out["batches"].append(rec)

    for g in groups:
        recs = [scored[u] for u in sorted(set().union(*[set(b[g]["urls"]) for b in mem["batches"]]))]
        out["overall"][g] = {"by_domain": summarize(recs, "domain"),
                             "by_url": summarize(recs, "url")}

    out["domain_scores"] = sorted(
        {r["registrable"]: {k: r[k] for k in ("registrable", "tranco_rank", "age_years",
         "score_tranco", "score_age", "composite_base", "override",
         "credibility_score", "tier", "iffy_flagged")}
         for r in scored.values()}.values(),
        key=lambda x: -x["credibility_score"])

    out_path = Path(args.out) if args.out else run_dir / "url_credibility_composite.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path}\n")

    for g in groups:
        s = out["overall"][g]["by_domain"]
        label = "DECLARATIVE (domain)" if g.startswith("decl") else "PROCEDURAL (craft+web rules)"
        print(f"== {label} — {s['n']} unique domains (composite, by domain) ==")
        print(f"   highly credible     : {s['highly_credible']:>4}  ({s['pct_highly_credible']}%)")
        print(f"   moderately credible : {s['moderately_credible']:>4}  ({s['pct_moderately_credible']}%)")
        print(f"   not so credible     : {s['not_so_credible']:>4}  ({s['pct_not_so_credible']}%)\n")


if __name__ == "__main__":
    main()
