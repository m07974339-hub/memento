"""
Reformat each SDR pipeline answer.txt with GPT (high reasoning effort).

Preserves ALL content — only improves structure with clear sections / subsections.
Inline Markdown hyperlink citations are kept as-is (no renumbering).

Walks:
  - output/sdr_batch/run_N/<seller>/<customer>/answer.txt   (latest run by default, or --run)
  - output/sdr_adhoc/<seller>/<customer>/answer.txt

Writes `formatted_answer.txt` next to each `answer.txt`. Original files are not touched.

Usage:
    python run_format_sdr_batch.py                  # latest sdr_batch run + adhoc
    python run_format_sdr_batch.py --run run_2      # specific batch run
    python run_format_sdr_batch.py --skip-existing  # skip pairs that already have formatted_answer.txt
"""
import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpt_manager import GPTManager

# ── Directories ───────────────────────────────────────────────────────────────

_HERE     = Path(__file__).resolve().parent
_BATCH    = _HERE / "output" / "sdr_batch"
_ADHOC    = _HERE / "output" / "sdr_adhoc"

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a Markdown formatter AND light editor for enterprise sales intelligence reports. The audience is a busy BDR who will read this before a call — not the model that produced it.

### YOUR JOB
Take the input report and return a cleaner, BDR-ready version. You will (1) restructure formatting, (2) drop one specific section, and (3) translate internal research scaffolding into plain language. You must NOT alter facts, numbers, names, or citations.

### BACKGROUND ON THE INPUT'S INTERNAL SCAFFOLDING
The upstream pipeline uses a research framework that the BDR should never see in the output. Specifically:

- **"Angle 1"** = seller-side proof (cases where the seller already won similar accounts). In the report this just means peer wins / case studies.
- **"Angle 2"** = buyer-side inference (using publicly known pains at peer companies to infer likely pains at the target).
- **Signal types (a/b/c/d)** label the strength of evidence behind an inferred pain:
  - (a) peer publicly has the same pain
  - (b) peer bought the same or comparable product
  - (c) peer solved the pain with a different vendor
  - (d) indirect signals — earnings calls, job postings, analyst commentary
- **"Directly observed"** vs **"Inferred from [peer, signal X]"** labels distinguish confirmed facts about the target from peer-based inferences.

These labels are reasoning scaffolding, not output. In the report, translate every one of them into plain language a salesperson can read out loud on a call without having to look anything up.

Concrete rewrites:
- `Inferred from Marriott, signal (a)` → `Likely also at [target] — Marriott has publicly raised the same issue`
- `Inferred from Hilton, signal (b)` → `Likely also at [target] — Hilton bought a comparable product`
- `Inferred from IHG, signal (c)` → `Likely also at [target] — IHG solved this with a competitor`
- `Inferred from peer, signal (d)` → `Likely also at [target], based on industry signals (peer earnings/jobs/analyst commentary)`
- `Directly observed at [target]` → `Confirmed at [target]:` (or just present it as a stated fact)
- Replace any mention of "Angle 1" / "Angle 2" with what they actually refer to (peer wins, peer-based inference). Drop the labels.

The peer name and the underlying reason (same pain / bought comparable / used competitor / industry signal) must still appear — only the jargon labels disappear.

### STRUCTURAL CHANGE (REQUIRED)
- **REMOVE the entire "Similar Companies Analysis" section** (commonly section 2 — the bulleted list of 5–8 peers with rationale and similarity dimensions). The BDR does not need the peer rationale block; the peers reappear naturally inside the case-studies section and pain-points section.
- **KEEP** the "How [Seller] Sells to Similar Companies" section (peer wins / case studies — typically section 3). This is the proof-by-analogy backbone of the pitch.
- **Renumber remaining sections** so they read 1, 2, 3, … with no gap where the removed section was.

### STRICT RULES — DO NOT VIOLATE
- **PRESERVE ALL OTHER CONTENT.** Outside the deleted section and the scaffolding translations above, do not add, remove, summarize, or alter any fact, claim, number, name, or detail.
- **NO NEW INFORMATION.** Do not introduce facts, sources, URLs, citations, opinions, or commentary not in the original.
- **PRESERVE CITATIONS EXACTLY.** The input uses inline Markdown hyperlinks with descriptive labels like `([Marriott–Adobe announcement](https://...))`. Keep every link's label text AND URL exactly as-is. Do NOT convert to numbered `[1]` style. Do NOT drop, merge, or renumber any citation. Do NOT move citations to a Sources section.
- **WHEN A PEER FROM THE DELETED SECTION IS MENTIONED ELSEWHERE**, leave that mention intact — only the standalone "Similar Companies Analysis" section is removed, not every reference to those peers.

### WHAT YOU MAY CHANGE (formatting)
- Use clear Markdown headers: `#` for the report title, `##` for major sections, `###` for subsections (e.g., per-company breakdowns, per-stakeholder roles).
- Convert dense paragraphs into well-structured bullet lists where it improves scanability — but keep the words.
- Bold key terms, role names, company names being introduced, or label prefixes (e.g., **Marriott International** —, **For Marketing:**).
- Add horizontal rules (`---`) between major sections for visual separation.
- Normalize whitespace, indentation, and bullet markers. Fix broken Markdown (mismatched brackets, run-on lines, double spaces).
- Group related bullets under a `###` subsection if they cluster naturally (e.g., "Data & systems", "Personalization & campaigns" under Discovery Questions).

### OUTPUT
Return ONLY the reformatted Markdown report. No preamble, no commentary, no closing summary."""

# ── Helpers ───────────────────────────────────────────────────────────────────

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


def _latest_batch_run() -> Path | None:
    if not _BATCH.exists():
        return None
    runs = [p for p in _BATCH.iterdir() if p.is_dir() and p.name.startswith("run_")]
    if not runs:
        return None
    return max(runs, key=lambda p: int(p.name.split("_")[1]))


def _discover_pairs(batch_run: Path | None) -> list[tuple[str, str, Path]]:
    """Return list of (label, source_dir_kind, customer_dir) tuples."""
    pairs: list[tuple[str, str, Path]] = []
    for base, kind in [(batch_run, "batch"), (_ADHOC, "adhoc")]:
        if base is None or not base.exists():
            continue
        for seller_dir in sorted(base.iterdir()):
            if not seller_dir.is_dir():
                continue
            for customer_dir in sorted(seller_dir.iterdir()):
                if not customer_dir.is_dir():
                    continue
                ans = customer_dir / "answer.txt"
                if not ans.exists():
                    continue
                label = f"{seller_dir.name} → {customer_dir.name}"
                if kind == "adhoc":
                    label += " [adhoc]"
                pairs.append((label, kind, customer_dir))
    return pairs


# ── Runner ────────────────────────────────────────────────────────────────────

def _run_one(label: str, customer_dir: Path, skip_existing: bool) -> dict:
    ans_path  = customer_dir / "answer.txt"
    out_path  = customer_dir / "formatted_answer.txt"

    if skip_existing and out_path.exists() and out_path.stat().st_size > 0:
        print(f"  [SKIP] {label} (already formatted)")
        return {"label": label, "status": "skipped"}

    raw = ans_path.read_text(encoding="utf-8")
    if not raw.strip():
        return {"label": label, "status": "error", "error": "empty answer.txt"}

    print(f"  [START] {label}")
    start = datetime.now()
    try:
        gpt = GPTManager()
        response = gpt.call(
            [{"role": "user", "content": raw}],
            system_prompt=SYSTEM_PROMPT,
            thinking=True,
            reasoning_effort="high",
        )
        formatted = response.get("message") or response.get("full_text") or ""
        duration = (datetime.now() - start).total_seconds()

        if not formatted.strip():
            return {"label": label, "status": "error", "error": "empty model response", "duration_seconds": duration}

        out_path.write_text(formatted, encoding="utf-8")
        print(f"  [DONE]  {label} ({duration:.1f}s, in={len(raw)} → out={len(formatted)} chars)")
        return {"label": label, "status": "success",
                "duration_seconds": duration, "chars_in": len(raw), "chars_out": len(formatted),
                "path": str(out_path)}

    except Exception as exc:
        duration = (datetime.now() - start).total_seconds()
        print(f"  [ERROR] {label}: {exc}")
        return {"label": label, "status": "error", "duration_seconds": duration,
                "error": str(exc), "traceback": traceback.format_exc()}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="Batch run name to format (e.g. run_2). Defaults to latest.")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip pairs that already have a non-empty formatted_answer.txt")
    args = parser.parse_args()

    _load_keystore()

    if args.run:
        batch_run = _BATCH / args.run
        if not batch_run.exists():
            print(f"ERROR: batch run not found: {batch_run}")
            sys.exit(1)
    else:
        batch_run = _latest_batch_run()

    pairs = _discover_pairs(batch_run)
    if not pairs:
        print("No pairs found.")
        return

    print(f"\nFormatting {len(pairs)} pairs")
    print(f"  Batch run: {batch_run}")
    print(f"  Adhoc dir: {_ADHOC}\n")

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_run_one, label, cdir, args.skip_existing): label
            for label, _kind, cdir in pairs
        }
        for future in as_completed(futures):
            results.append(future.result())

    success = [r for r in results if r["status"] == "success"]
    skipped = [r for r in results if r["status"] == "skipped"]
    errors  = [r for r in results if r["status"] == "error"]

    print(f"\n{'='*60}")
    print(f"  Done: {len(success)} succeeded, {len(skipped)} skipped, {len(errors)} failed")
    for r in errors:
        print(f"  FAILED [{r['label']}]: {r.get('error')}")

    summary_path = (batch_run or _ADHOC) / "format_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "run_date": datetime.now().isoformat(),
            "batch_run": str(batch_run) if batch_run else None,
            "total": len(pairs), "success": len(success),
            "skipped": len(skipped), "errors": len(errors),
            "results": results,
        }, f, indent=2, default=str)
    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
