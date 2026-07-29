"""
Streamlit app: SDR batch — baseline (left) vs our pipeline (right).
Run: streamlit run sdr_batch_app.py
"""
import json
from pathlib import Path
import streamlit as st

# ── Paths ─────────────────────────────────────────────────────────────────────

_HERE         = Path(__file__).resolve().parent
_BATCH        = _HERE / "output" / "sdr_batch"
_ADHOC        = _HERE / "output" / "sdr_adhoc"
_BASELINE_DIR = _HERE / "output" / "baseline" / "run_6" / "baselines"

SKIP_PAIRS = {
    ("Adobe", "Company Three"),
    ("Adobe", "Deloitte"),
}

# Baseline dirs per pair (override when baseline is in a different run)
_BASELINE_DIR_OVERRIDES = {
    ("Adobe", "Apollo Hospitals"): _HERE / "output" / "baseline" / "run_5" / "baselines",
}

# ── Baseline filename mapping: (seller_display, customer_display) → filename ─

BASELINE_MAP = {
    # Adobe
    ("Adobe", "Apollo Hospitals"):         "Adobe__apollohospitals_com_baseline.txt",
    ("Adobe", "Taj Hotels"):               "Adobe__taj_hotels_baseline.txt",
    ("Adobe", "Accenture"):                "Adobe__accenture_com_baseline.txt",
    ("Adobe", "Arizona State University"): "Adobe__asu_edu_baseline.txt",
    ("Adobe", "Company Three"):            "Adobe__companythree_com_baseline.txt",
    ("Adobe", "Deloitte"):                 "Adobe__deloitte_com_baseline.txt",
    ("Adobe", "Fidelity Investments"):     "Adobe__fidelity_com_baseline.txt",
    ("Adobe", "Gap Inc."):                 "Adobe__gap_com_baseline.txt",
    ("Adobe", "Mondelez International"):   "Adobe__mondelezinternational_com_baseline.txt",
    ("Adobe", "Ryan Murphy Photography"):  "Adobe__ryanmurphyphoto_com_baseline.txt",
    ("Adobe", "Wells Fargo"):              "Adobe__wellsfargo_com_baseline.txt",
    # Aiden
    ("Aiden", "AGID Italy"):   "Aiden__agid_gov_it_baseline.txt",
    ("Aiden", "DNB Norway"):   "Aiden__dnb_no_baseline.txt",
    ("Aiden", "Erasmus MC"):   "Aiden__erasmusmc_nl_baseline.txt",
    ("Aiden", "NN Group"):     "Aiden__nn_group_com_baseline.txt",
    ("Aiden", "Ramboll"):      "Aiden__ramboll_com_baseline.txt",
    # Datacolor
    ("Datacolor", "Arvind Limited"):          "Datacolor__arvind_com_baseline.txt",
    ("Datacolor", "Company Three"):           "Datacolor__companythree_com_baseline.txt",
    ("Datacolor", "Flügger"):                 "Datacolor__flugger_com_baseline.txt",
    ("Datacolor", "Kelly Wearstler"):         "Datacolor__kellywearstler_com_baseline.txt",
    ("Datacolor", "Ryan Murphy Photography"): "Datacolor__ryanmurphyphoto_com_baseline.txt",
    # GNW Consulting
    ("GNW Consulting", "Affirm"):                   "GNW_Consulting__affirm_com_baseline.txt",
    ("GNW Consulting", "Arizona State University"): "GNW_Consulting__asu_edu_baseline.txt",
    ("GNW Consulting", "Hims & Hers Health"):       "GNW_Consulting__hims_com_baseline.txt",
    ("GNW Consulting", "Mondelez International"):   "GNW_Consulting__mondelezinternational_com_baseline.txt",
    ("GNW Consulting", "ServiceNow"):               "GNW_Consulting__servicenow_com_baseline.txt",
    # Microsoft
    ("Microsoft", "Accenture"):          "Microsoft__accenture_com_baseline.txt",
    ("Microsoft", "Caterpillar"):        "Microsoft__caterpillar_com_baseline.txt",
    ("Microsoft", "Deloitte"):           "Microsoft__deloitte_com_baseline.txt",
    ("Microsoft", "Fidelity Investments"): "Microsoft__fidelity_com_baseline.txt",
    ("Microsoft", "Goldman Sachs"):      "Microsoft__gs_com_baseline.txt",
    ("Microsoft", "Honeywell"):          "Microsoft__honeywell_com_baseline.txt",
    ("Microsoft", "Siemens"):            "Microsoft__siemens_com_baseline.txt",
    ("Microsoft", "T-Mobile"):           "Microsoft__t_mobile_com_baseline.txt",
    ("Microsoft", "Wells Fargo"):        "Microsoft__wellsfargo_com_baseline.txt",
    # Salesforce
    ("Salesforce", "Airbnb"):               "Salesforce__airbnb_com_baseline.txt",
    ("Salesforce", "Box"):                  "Salesforce__box_com_baseline.txt",
    ("Salesforce", "Carrefour"):            "Salesforce__carrefour_com_baseline.txt",
    ("Salesforce", "Hims & Hers Health"):   "Salesforce__hims_com_baseline.txt",
    ("Salesforce", "Mango"):                "Salesforce__mango_com_baseline.txt",
    ("Salesforce", "Progressive Insurance"):"Salesforce__progressive_com_baseline.txt",
    ("Salesforce", "Target"):               "Salesforce__target_com_baseline.txt",
    ("Salesforce", "Wayfair"):              "Salesforce__wayfair_com_baseline.txt",
    # Walmart
    ("Walmart", "Allbirds"):       "Walmart__allbirds_com_baseline.txt",
    ("Walmart", "Anker"):          "Walmart__anker_com_baseline.txt",
    ("Walmart", "Brooklinen"):     "Walmart__brooklinen_com_baseline.txt",
    ("Walmart", "Buck Mason"):     "Walmart__buckmason_com_baseline.txt",
    ("Walmart", "e.l.f. Cosmetics"): "Walmart__elfcosmetics_com_baseline.txt",
    ("Walmart", "Glossier"):       "Walmart__glossier_com_baseline.txt",
    ("Walmart", "Kellogg's"):      "Walmart__kelloggs_com_baseline.txt",
    ("Walmart", "Lululemon"):      "Walmart__lululemon_com_baseline.txt",
    ("Walmart", "Mango"):          "Walmart__mango_com_baseline.txt",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_pairs(run_dir: Path) -> list[dict]:
    pairs = []

    # First pass: collect all (seller, customer) keys already in the batch run
    batch_keys: set[tuple[str, str]] = set()
    for seller_dir in sorted(run_dir.iterdir()) if run_dir.exists() else []:
        if not seller_dir.is_dir():
            continue
        for customer_dir in sorted(seller_dir.iterdir()):
            if not customer_dir.is_dir():
                continue
            cfg_path = customer_dir / "config.json"
            cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
            s = cfg.get("seller",   seller_dir.name.replace("_", " "))
            c = cfg.get("customer", customer_dir.name.replace("_", " "))
            batch_keys.add((s, c))

    dirs_to_scan = []
    if _ADHOC.exists():
        dirs_to_scan.append(_ADHOC)
    dirs_to_scan.append(run_dir)
    for base_dir in dirs_to_scan:
        for seller_dir in sorted(base_dir.iterdir()):
            if not seller_dir.is_dir():
                continue
            for customer_dir in sorted(seller_dir.iterdir()):
                if not customer_dir.is_dir():
                    continue
                cfg_path = customer_dir / "config.json"
                cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
                seller   = cfg.get("seller",   seller_dir.name.replace("_", " "))
                customer = cfg.get("customer", customer_dir.name.replace("_", " "))
                if (seller, customer) in SKIP_PAIRS:
                    continue
                # Skip adhoc pair if it already exists in the selected batch run
                if base_dir == _ADHOC and (seller, customer) in batch_keys:
                    continue
                product  = cfg.get("product",  "")
                label    = f"{seller} → {customer}"
                if base_dir == _ADHOC:
                    label += " [adhoc]"
                pairs.append({
                    "label":    label,
                    "seller":   seller,
                    "customer": customer,
                    "product":  product,
                    "path":     customer_dir,
                })
    return pairs


def _load_json(path: Path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _all_sources(question_metadata: dict) -> list[str]:
    seen, urls = set(), []
    for meta in question_metadata.values():
        for url in meta.get("urls_scraped", []):
            if url not in seen:
                seen.add(url)
                urls.append(url)
    return urls


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(page_title="SDR: Baseline vs Pipeline", layout="wide")
st.title("SDR Reports — Baseline vs Our Pipeline")

# ── Run selector ──────────────────────────────────────────────────────────────

if not _BATCH.exists():
    st.error(f"No batch output found at {_BATCH}")
    st.stop()

run_dirs = sorted(
    [p for p in _BATCH.iterdir() if p.is_dir() and p.name.startswith("run_")],
    key=lambda p: int(p.name.split("_")[1]),
)
if not run_dirs:
    st.error("No runs found.")
    st.stop()

run_names  = [p.name for p in run_dirs]
chosen_run = st.selectbox("Pipeline run", run_names, index=len(run_names) - 1)
run_dir    = _BATCH / chosen_run

# ── Pair selector ─────────────────────────────────────────────────────────────

pairs = _load_pairs(run_dir)
if not pairs:
    st.error("No completed pairs in this run.")
    st.stop()

selected = st.selectbox("Select a pair", [p["label"] for p in pairs])
pair     = next(p for p in pairs if p["label"] == selected)

# ── Metadata banner ───────────────────────────────────────────────────────────

m1, m2, m3 = st.columns(3)
m1.markdown(f"**Seller**\n\n{pair['seller']}")
m2.markdown(f"**Customer**\n\n{pair['customer']}")
m3.markdown(f"**Product**\n\n{pair['product']}")
st.divider()

# ── Load artifacts ────────────────────────────────────────────────────────────

out_dir = pair["path"]
raw_path       = out_dir / "answer.txt"
formatted_path = out_dir / "formatted_answer.txt"
raw_text       = raw_path.read_text(encoding="utf-8")       if raw_path.exists()       else None
formatted_text = formatted_path.read_text(encoding="utf-8") if formatted_path.exists() else None

baseline_fname = BASELINE_MAP.get((pair["seller"], pair["customer"]))
if baseline_fname:
    bdir = _BASELINE_DIR_OVERRIDES.get((pair["seller"], pair["customer"]), _BASELINE_DIR)
    baseline_path = bdir / baseline_fname
    baseline_text = baseline_path.read_text(encoding="utf-8") if baseline_path.exists() else "_Baseline file not found._"
else:
    baseline_text = "_No baseline mapping for this pair._"

question_metadata = _load_json(out_dir / "question_metadata.json") or {}
cost_summary      = _load_json(out_dir / "cost_summary.json") or {}
answers_json      = _load_json(out_dir / "answers.json") or {}

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_compare, tab_questions, tab_sources, tab_stats = st.tabs([
    "Side-by-Side", "Sub-questions", "Sources", "Stats"
])

# ── Tab 1: Side-by-side ───────────────────────────────────────────────────────

with tab_compare:
    col_base, col_ours = st.columns(2)

    with col_base:
        st.subheader("Baseline")
        st.caption("Single GPT call — consumer + product research")
        st.markdown(baseline_text)

    with col_ours:
        st.subheader("Our Pipeline")
        st.caption(f"FastReverseTree — iterative decompose · adhoc citations · run: {chosen_run}")

        if formatted_text and raw_text:
            view_mode = st.radio(
                "View",
                ["Formatted", "Raw"],
                index=0,
                horizontal=True,
                key=f"view_{pair['label']}",
                label_visibility="collapsed",
            )
            st.markdown(formatted_text if view_mode == "Formatted" else raw_text)
        elif formatted_text:
            st.caption("_Only formatted version available_")
            st.markdown(formatted_text)
        elif raw_text:
            st.caption("_Formatted version not yet generated_")
            st.markdown(raw_text)
        else:
            st.markdown("_Pipeline answer not found._")

# ── Tab 2: Sub-questions ─────────────────────────────────────────────────────

with tab_questions:
    if not answers_json:
        st.info("No sub-question data found.")
    else:
        st.caption(f"{len(answers_json)} sub-questions answered")

        def _level(q):
            return question_metadata.get(q, {}).get("tree_level", 99)

        for q in sorted(answers_json.keys(), key=_level):
            meta  = question_metadata.get(q, {})
            level = meta.get("tree_level", "?")
            with st.expander(f"[L{level}] {q}"):
                ans  = answers_json[q].get("answer") or "_No answer._"
                crit = answers_json[q].get("critique")
                st.markdown(ans)
                if crit:
                    st.caption(f"**Critique:** {crit}")
                urls = meta.get("urls_scraped", [])
                if urls:
                    st.markdown("**Sources used:**")
                    for url in urls:
                        st.markdown(f"- {url}")

# ── Tab 3: Sources ────────────────────────────────────────────────────────────

with tab_sources:
    all_urls = _all_sources(question_metadata)
    if not all_urls:
        st.info("No URLs found.")
    else:
        st.caption(f"{len(all_urls)} unique URLs scraped")
        for url in all_urls:
            st.markdown(f"- {url}")

# ── Tab 4: Stats ──────────────────────────────────────────────────────────────

with tab_stats:
    if not cost_summary:
        st.info("No cost summary found.")
    else:
        duration = cost_summary.get("solve_duration_seconds", 0)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Duration",       f"{duration:.0f}s")
        c2.metric("LLM Calls",      cost_summary.get("total_llm_calls", 0))
        c3.metric("Search Queries", cost_summary.get("num_search_queries", 0))
        c4.metric("URLs Scraped",   cost_summary.get("num_urls_scraped_total", 0))
        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Questions")
            qa = cost_summary.get("questions_answered", {})
            st.markdown(f"- Total answered: **{qa.get('total', 0)}**")
            st.markdown(f"- Tree nodes: **{cost_summary.get('tree_nodes', 0)}**")
            st.markdown(f"- Reflection actions: **{cost_summary.get('reflection_actions', 0)}**")
        with col_b:
            st.subheader("LLM Breakdown")
            for k, v in cost_summary.get("llm_calls_breakdown", {}).items():
                if v:
                    st.markdown(f"- {k.replace('_', ' ').title()}: **{v}**")
        with st.expander("Full cost_summary.json"):
            st.json(cost_summary)
