"""
SDR batch runner — 50 seller/customer/product pairs.
Uses the detailed 11-section enterprise sales intelligence prompt.
Output: output/sdr_batch/run_N/<seller_slug>/<customer_slug>/
"""
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fast_reverse_tree import FastReverseTree
from gpt_manager import GPTManager

# ── 50 pairs: (seller, customer, product) ────────────────────────────────────

PAIRS = [
    # Adobe
    ("Adobe",           "Taj Hotels",   "Adobe RTCDP"),
    ("Adobe",           "Apollo Hospitals",   "Adobe Acrobat Studio"),
    ("Adobe",           "Company Three",            "Adobe Premiere Pro"),
    ("Adobe",           "Ryan Murphy Photography",  "Adobe Lightroom"),
    ("Adobe",           "Arizona State University", "Adobe Experience Platform"),
    ("Adobe",           "Accenture",                "Adobe Workfront"),
    ("Adobe",           "Deloitte",                 "Adobe Workfront Fusion"),
    ("Adobe",           "Fidelity Investments",     "Adobe Acrobat AI Assistant"),
    ("Adobe",           "Wells Fargo",              "Adobe Document Cloud"),
    ("Adobe",           "Gap Inc.",                 "Adobe Experience Manager Sites"),
    ("Adobe",           "Mondelez International",   "Adobe GenStudio for Performance Marketing"),

    # Microsoft
    ("Microsoft",       "Accenture",                "Microsoft Fabric"),
    ("Microsoft",       "Deloitte",                 "Microsoft Fabric"),
    ("Microsoft",       "Fidelity Investments",     "Copilot for Sales"),
    ("Microsoft",       "Wells Fargo",              "Microsoft Dynamics 365 Sales"),
    ("Microsoft",       "Honeywell",                "Microsoft Fabric"),
    ("Microsoft",       "Siemens",                  "Microsoft Viva Insights"),
    ("Microsoft",       "Caterpillar",              "Microsoft Visio"),
    ("Microsoft",       "Goldman Sachs",            "Microsoft Fabric"),
    ("Microsoft",       "T-Mobile",                 "Microsoft Viva Insights"),
    # Salesforce
    ("Salesforce",      "Carrefour",                "Salesforce Commerce Cloud"),
    ("Salesforce",      "Mango",                    "Salesforce Commerce Cloud"),
    ("Salesforce",      "Wayfair",                  "Salesforce Commerce Cloud"),
    ("Salesforce",      "Airbnb",                   "Salesforce Heroku"),
    ("Salesforce",      "Hims & Hers Health",       "Salesforce Service Cloud"),
    ("Salesforce",      "Target",                   "Salesforce Service Cloud"),
    ("Salesforce",      "Progressive Insurance",    "Salesforce Service Cloud"),
    ("Salesforce",      "Box",                      "Salesforce Sales Cloud"),
    # Walmart
    ("Walmart",         "Allbirds",                 "Walmart Marketplace"),
    ("Walmart",         "Anker",                    "Walmart Fulfillment Services (WFS)"),
    ("Walmart",         "Brooklinen",               "Walmart Luminate Shopper Behavior Dataset"),
    ("Walmart",         "Buck Mason",               "Walmart Marketplace"),
    ("Walmart",         "e.l.f. Cosmetics",         "Walmart Connect"),
    ("Walmart",         "Glossier",                 "Walmart Marketplace"),
    ("Walmart",         "Lululemon",                "Walmart Connect"),
    ("Walmart",         "Mango",                    "Walmart Connect"),
    ("Walmart",         "Kellogg's",                "Walmart Connect"),
    # GNW Consulting
    ("GNW Consulting",  "Arizona State University", "GNW Marketing Operations & CRM Consolidation (Salesforce/Marketo)"),
    ("GNW Consulting",  "Hims & Hers Health",       "Adobe Real-Time CDP"),
    ("GNW Consulting",  "Affirm",                   "GNW Marketing Operations & CRM Consolidation (Salesforce/Marketo)"),
    ("GNW Consulting",  "Mondelez International",   "Adobe Real-Time CDP"),
    ("GNW Consulting",  "ServiceNow",               "GNW Multi-Touch Attribution Services"),
    # Aiden
    ("Aiden",           "Erasmus MC",               "Mendix"),
    ("Aiden",           "DNB Norway",               "Aiden Managed Cloud Services"),
    ("Aiden",           "NN Group",                 "Mendix"),
    ("Aiden",           "AGID Italy",               "Integration Platform"),
    ("Aiden",           "Ramboll",                  "SAP S/4HANA Cloud"),
    # Datacolor
    ("Datacolor",       "Company Three",            "Datacolor SpyderX2 Ultra"),
    ("Datacolor",       "Kelly Wearstler",          "Datacolor ColorReader Pro"),
    ("Datacolor",       "Ryan Murphy Photography",  "Datacolor SpyderX2 Pro"),
    ("Datacolor",       "Flügger",                  "Datacolor Paint"),
    ("Datacolor",       "Arvind Limited",           "Datacolor 800 Spectrophotometer"),
]

BASE_URLS = [
    "http://127.0.0.1:31001/v1",
    "http://127.0.0.1:31002/v1",
    "http://127.0.0.1:31003/v1",
    "http://127.0.0.1:31004/v1",
]

TODAY    = "May 2026"
END_DATE = "2026-05-13"

SOLVER_CONFIG = dict(
    solver_mode="iterative_decompose",
    leaf_solver="agent_search",
    citation_mode="adhoc",
    question_budget=25,
    initial_wave_budget=5,
    num_reflection_checkpoints=2,
    max_workers=10,
    max_attempts=2,
    max_agent_steps=20,
    enable_exploration=False,
)

_OUT_DIR   = Path(__file__).parent / "output" / "sdr_batch"
_PROMPT_FILE = Path(__file__).parent / "prompts" / "v3.txt"

SDR_PROMPT = _PROMPT_FILE.read_text(encoding="utf-8")


def _slug(name: str) -> str:
    return (
        name.replace(" ", "_")
            .replace(".", "_")
            .replace("/", "-")
            .replace("'", "")
            .replace("+", "plus")
    )


def _get_run_dir() -> Path:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p for p in _OUT_DIR.iterdir() if p.is_dir() and p.name.startswith("run_")]
    next_n = max(
        (int(p.name.split("_")[1]) for p in existing if p.name.split("_")[1].isdigit()),
        default=0,
    ) + 1
    return _OUT_DIR / f"run_{next_n}"


def _load_keystore():
    keystore = Path(__file__).resolve().parents[2] / "tree_based_method" / "keystore.env"
    if not keystore.exists():
        return
    for line in keystore.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _run_one(seller: str, customer: str, product: str, run_dir: Path) -> dict:
    out_dir = run_dir / _slug(seller) / _slug(customer)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt = SDR_PROMPT.format(
        seller_company=seller,
        product_or_service=product,
        target_customer=customer,
    )

    config = {
        "seller": seller, "customer": customer, "product": product,
        "today": TODAY, "end_date": END_DATE,
        "solver": SOLVER_CONFIG,
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n{'='*60}\n  START: {seller} → {customer}\n  Product: {product}\n{'='*60}")

    start = datetime.now()
    try:
        rt = FastReverseTree(**SOLVER_CONFIG, base_urls=BASE_URLS, output_dir=str(out_dir))
        rt.actor = GPTManager()
        rt.critique = GPTManager()
        answer, critique = rt.solve(prompt, max_depth=3, end_date=END_DATE)
        duration = (datetime.now() - start).total_seconds()

        (out_dir / "answer.txt").write_text(answer or "", encoding="utf-8")

        # answers dict (question → answer + citations)
        answers_dict = {}
        for q, (ans, crit) in rt.answer_dict.items():
            meta = rt.question_metadata.get(q, {})
            answers_dict[q] = {
                "answer": ans,
                "critique": crit,
                "direct_citations": meta.get("direct_citations", []),
                "all_citations": meta.get("all_citations", []),
            }
        with open(out_dir / "answers.json", "w") as f:
            json.dump(answers_dict, f, indent=2, default=str)

        # full per-question metadata (agent traces, search queries, sources, etc.)
        with open(out_dir / "question_metadata.json", "w") as f:
            json.dump(rt.question_metadata, f, indent=2, default=str)

        # question decomposition tree
        with open(out_dir / "question_tree.json", "w") as f:
            json.dump(rt.question_reverse_tree, f, indent=2, default=str)

        # decomposition metadata (how each node was split)
        with open(out_dir / "decomposition_metadata.json", "w") as f:
            json.dump(rt.decomposition_metadata, f, indent=2, default=str)

        # cost / usage stats
        with open(out_dir / "cost_summary.json", "w") as f:
            json.dump(rt.get_usage_stats(), f, indent=2, default=str)

        # scratchpad and long-term memory snapshots
        (out_dir / "scratchpad.txt").write_text(rt.scratchpad or "(empty)", encoding="utf-8")
        (out_dir / "long_term_memory.txt").write_text(rt.long_term_memory or "(empty)", encoding="utf-8")

        # url cache (keys only — full content is large)
        with open(out_dir / "url_cache.json", "w") as f:
            json.dump(
                {"total_cached_urls": len(rt.url_cache), "urls": list(rt.url_cache.keys())},
                f, indent=2,
            )

        result = {
            "seller": seller, "customer": customer, "product": product,
            "status": "success", "duration_seconds": duration,
            "answer": answer, "critique": critique,
        }
        with open(out_dir / "result.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

        print(f"\n  [DONE] {seller} → {customer} ({duration:.1f}s)")
        return result

    except Exception as exc:
        duration = (datetime.now() - start).total_seconds()
        err = {
            "seller": seller, "customer": customer, "product": product,
            "status": "error", "duration_seconds": duration,
            "error": str(exc), "traceback": traceback.format_exc(),
        }
        with open(out_dir / "result.json", "w") as f:
            json.dump(err, f, indent=2, default=str)
        print(f"\n  [ERROR] {seller} → {customer}: {exc}")
        return err


def main():
    _load_keystore()
    run_dir = _get_run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSDR batch run: {len(PAIRS)} pairs | output: {run_dir}\n")

    results = []
    with ThreadPoolExecutor(max_workers=len(PAIRS)) as pool:
        futures = {pool.submit(_run_one, s, c, p, run_dir): (s, c, p) for s, c, p in PAIRS}
        for future in as_completed(futures):
            results.append(future.result())

    success = [r for r in results if r["status"] == "success"]
    errors  = [r for r in results if r["status"] == "error"]
    print(f"\n{'='*60}\n  DONE: {len(success)}/{len(PAIRS)} succeeded")
    for r in errors:
        print(f"  FAILED: {r['seller']} → {r['customer']}: {r.get('error')}")

    with open(run_dir / "batch_summary.json", "w") as f:
        json.dump({
            "run_date": datetime.now().isoformat(),
            "total": len(PAIRS), "success": len(success), "errors": len(errors),
            "results": [
                {
                    "seller": r["seller"], "customer": r["customer"],
                    "product": r.get("product"), "status": r["status"],
                    "duration_seconds": r.get("duration_seconds"),
                    "error": r.get("error"),
                }
                for r in results
            ],
        }, f, indent=2)

    print(f"\nSummary saved to: {run_dir / 'batch_summary.json'}")


if __name__ == "__main__":
    main()
