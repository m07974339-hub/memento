#!/usr/bin/env python3
"""Publication figures for the MEMENTO memory-drift analyses.

Run with a python that has matplotlib (e.g. system python3):
    python3 plots.py

Design: change-over-batch -> line charts; small multiples instead of dual axes;
colorblind-safe Okabe-Ito categorical hues in fixed order; thin marks; recessive
axes/grid; selective direct end-labels; single-series panels drop the legend.
"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RUN = HERE.parent / "outputs/training_sales_60samples_neurips5678"

# Okabe-Ito (colorblind-safe), fixed order
BLUE, VERM, GREEN, ORANGE = "#0072B2", "#D55E00", "#009E73", "#E69F00"
INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#d9d9d9"

mpl.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.linewidth": 0.8, "figure.dpi": 130, "savefig.dpi": 200,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})
BATCHES = [1, 2, 3, 4, 5, 6]


def style(ax, title, ylabel, xlabel="Training batch (memory update)"):
    ax.set_title(title, fontsize=11.5, weight="bold", loc="left", pad=8)
    ax.set_xlabel(xlabel, fontsize=10, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=10, color=MUTED)
    ax.set_xticks(BATCHES)
    ax.grid(True, axis="y", color=GRID, lw=0.7, alpha=0.9)
    ax.set_axisbelow(True)


def line(ax, x, y, color, label, ls="-"):
    xy = [(a, b) for a, b in zip(x, y) if b is not None]
    if not xy:
        return
    xs, ys = zip(*xy)
    ax.plot(xs, ys, color=color, lw=2, ls=ls, marker="o", ms=5,
            mfc=color, mec="white", mew=1.0, label=label, zorder=3)


def endlabel(ax, x, y, color, txt, dy=0):
    xy = [(a, b) for a, b in zip(x, y) if b is not None]
    if not xy:
        return
    lx, ly = xy[-1]
    ax.annotate(txt, (lx, ly), xytext=(6, dy), textcoords="offset points",
                color=color, fontsize=9.5, weight="bold", va="center")


def fig_a():
    d = json.load(open(RES / "analysis_a_increments.json"))
    t = d["trends"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # panel a: intrinsic quality (1-5)
    line(ax1, BATCHES, t["domain_added_quality"], BLUE, "Domain: new facts")
    line(ax1, BATCHES, t["craft_added_quality"], GREEN, "Craft: added")
    line(ax1, BATCHES, t["craft_removed_quality"], ORANGE, "Craft: removed", ls="--")
    style(ax1, "a  Quality of memory added each batch", "Mean judged quality (1–5)")
    ax1.set_ylim(3.4, 5.15)
    ax1.legend(frameon=False, fontsize=9, loc="lower right")

    # panel b: %noise flagged
    line(ax2, BATCHES, [x * 100 if x is not None else None for x in t["domain_added_pct_noise"]], BLUE, "Domain: new facts")
    line(ax2, BATCHES, [x * 100 if x is not None else None for x in t["craft_added_pct_noise"]], GREEN, "Craft: added")
    style(ax2, "b  Noise rate in added memory", "Items flagged as noise")
    ax2.yaxis.set_major_formatter(PercentFormatter())
    ax2.set_ylim(-1, 20)
    ax2.legend(frameon=False, fontsize=9, loc="upper right")

    fig.suptitle("Analysis A — intrinsic quality of memory increments does not drift across updates",
                 fontsize=12.5, weight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"fig_A_increment_quality.{ext}", bbox_inches="tight")
    plt.close(fig)


def store_sizes():
    sizes = []
    for b in BATCHES:
        ds = json.load(open(RUN / "checkpoints" / f"checkpoint_batch_{b}.json"))["domain_store"]
        sizes.append(sum(len(v) for bucket in ds.values() for v in bucket.values()))
    return sizes


def fig_b():
    d = json.load(open(RES / "analysis_b_domain_precision.json"))
    t = d["trends"]
    sizes = store_sizes()
    cov = t["n_samples_with_retrieval"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # panel a: retrieval precision holds/rises
    line(ax1, BATCHES, t["mean_precision_relevant"], BLUE, "Relevant to task")
    line(ax1, BATCHES, t["mean_precision_used"], GREEN, "Used in answer")
    style(ax1, "a  Retrieval precision holds", "Mean precision (of retrieved facts)",
          xlabel="Checkpoint (memory maturity)")
    ax1.set_ylim(0, 0.5)
    endlabel(ax1, BATCHES, t["mean_precision_relevant"], BLUE, f"{t['mean_precision_relevant'][-1]:.2f}")
    endlabel(ax1, BATCHES, t["mean_precision_used"], GREEN, f"{t['mean_precision_used'][-1]:.2f}")
    ax1.legend(frameon=False, fontsize=9, loc="lower right")

    # panel b: coverage grows (tasks the memory can help)
    line(ax2, BATCHES, cov, ORANGE, "Tasks with relevant retrieval")
    style(ax2, "b  Coverage grows (tasks helped)", "Tasks with ≥1 relevant fact (/119)",
          xlabel="Checkpoint (memory maturity)")
    ax2.set_ylim(0, 119)
    endlabel(ax2, BATCHES, cov, ORANGE, f"{cov[-1]}/119")
    ax2.annotate(f"{cov[0]}/119", (BATCHES[0], cov[0]), xytext=(6, 8),
                 textcoords="offset points", color=ORANGE, fontsize=9.5, weight="bold")

    # panel c: store growth context
    line(ax3, BATCHES, sizes, VERM, "Domain facts in store")
    style(ax3, "c  Store size grows 5.5× (context)", "Total facts in domain store",
          xlabel="Checkpoint (memory maturity)")
    ax3.set_ylim(0, max(sizes) * 1.12)
    endlabel(ax3, BATCHES, sizes, VERM, f"{sizes[-1]:,}")

    fig.suptitle("Analysis B — as the store grows 5.5×, coverage rises (27→96 tasks) at non-degrading precision: more tasks helped, no contamination",
                 fontsize=11, weight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"fig_B_retrieval_precision.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_cd():
    """Procedural memory: web-rule reinforcement/stability (D) + craft retention (C)."""
    d = json.load(open(RES / "analysis_d_rule_stability.json"))
    w = d["web_action_rules"]["trends"]
    c = json.load(open(RES / "analysis_c_craft_retention.json"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # (a) web-rule mean support (reinforcement)
    line(ax1, BATCHES, w["mean_support"], GREEN, "Mean support count")
    style(ax1, "a  Web-action rules get reinforced", "Mean support count / rule")
    ax1.set_ylim(0, max(w["mean_support"]) * 1.2)
    endlabel(ax1, BATCHES, w["mean_support"], GREEN, f"{w['mean_support'][-1]:.1f}")
    ax1.text(0.03, 0.90, f"{d['web_action_rules']['batch1_surviving_to_batch6']}/"
             f"{d['web_action_rules']['batch1_rules']} original rules survive\n"
             f"{d['web_action_rules']['batch1_dropped']} dropped",
             transform=ax1.transAxes, fontsize=9, color=MUTED, va="top")

    # (b) contradictions (corruption)
    line(ax2, BATCHES, w["n_contradicted"], VERM, "Rules ever contradicted")
    style(ax2, "b  Contradicted rules stay ~0", "# rules with any contradiction")
    ax2.set_ylim(0, 5)

    # (c) craft retention composition (horizontal stacked bar)
    verbatim = c["n_lexically_retained"]
    reworded = c["n_reworded_or_merged"]
    off_task = c["lost_off_task"]
    on_task = c["lost_on_task"]
    segs = [("Retained verbatim", verbatim, GREEN, None),
            ("Reworded / merged", reworded, "#66c2a5", None),
            ("Dropped: off-task tactic", off_task, ORANGE, None),
            ("Dropped: on-task (upper bound)", on_task, VERM, "//")]
    left = 0
    for label, val, color, hatch in segs:
        ax3.barh(0, val, left=left, color=color, height=0.5, label=f"{label} ({val})",
                 edgecolor="white", linewidth=1.5, hatch=hatch)
        left += val
    ax3.set_title("c  Fate of ever-removed craft strategies", fontsize=11.5, weight="bold", loc="left", pad=8)
    ax3.set_yticks([])
    ax3.set_xlim(0, left)
    ax3.set_xlabel("# unique removed craft strategies", fontsize=10, color=MUTED)
    ax3.spines["left"].set_visible(False)
    ax3.legend(frameon=False, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ret = round(100 * (verbatim + reworded) / left)
    ax3.text(0.02, 0.95, f"retention ≥ {ret}% (lower bound)", transform=ax3.transAxes,
             fontsize=9, color=MUTED, va="top")

    fig.suptitle("Procedural memory is reinforced and stable across updates (web-action rules) and mostly retained through craft consolidation",
                 fontsize=11.5, weight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"fig_CD_procedural_stability.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_a2():
    """Answer/tree-grounded attribution of increments by first-added batch (honest: flat/noisy)."""
    d = json.load(open(RES / "analysis_a2_attribution.json"))
    dom = d["domain_to_answers"]["trends"]
    craft = d["craft_to_question_trees"]["trends"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    line(ax1, BATCHES, dom["attribution_relevant"], BLUE, "Relevant to answer")
    line(ax1, BATCHES, dom["attribution_used"], GREEN, "Used in answer")
    style(ax1, "a  Domain increments → final answers", "Attribution (fraction of the batch's added facts)",
          xlabel="Batch that first learned the fact")
    ax1.set_ylim(0, 0.6)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")

    line(ax2, BATCHES, craft["mean_tree_coverage"], VERM, "Strategy evidenced in trees")
    style(ax2, "b  Craft increments → question trees", "Mean tree coverage of the batch's added strategies",
          xlabel="Batch that first learned the strategy")
    ax2.set_ylim(0, 0.6)

    fig.suptitle("Answer/tree-grounded attribution per batch is STABLE but NOT monotonically increasing (confounded by per-batch entity mix)",
                 fontsize=11, weight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"fig_A2_attribution.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_e():
    """B-analogue for procedural (craft) memory: precision improves as the store consolidates."""
    d = json.load(open(RES / "analysis_e_craft_store_precision.json"))
    t = d["trends"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    line(ax1, BATCHES, [x * 100 for x in t["pct_noise"]], VERM, "Noise rate")
    style(ax1, "a  Craft-store noise rate falls", "Blocks flagged as noise",
          xlabel="Checkpoint (memory maturity)")
    ax1.yaxis.set_major_formatter(PercentFormatter())
    ax1.set_ylim(0, 10)
    endlabel(ax1, BATCHES, [x * 100 for x in t["pct_noise"]], VERM, f"{t['pct_noise'][-1]*100:.1f}%")
    ax1.annotate(f"{t['pct_noise'][0]*100:.1f}%", (BATCHES[0], t["pct_noise"][0] * 100),
                 xytext=(6, 8), textcoords="offset points", color=VERM, fontsize=9.5, weight="bold")

    line(ax2, BATCHES, t["mean_quality"], GREEN, "Mean quality")
    style(ax2, "b  Craft-store mean quality rises", "Mean judged quality (1–5)",
          xlabel="Checkpoint (memory maturity)")
    ax2.set_ylim(3.4, 5.0)
    endlabel(ax2, BATCHES, t["mean_quality"], GREEN, f"{t['mean_quality'][-1]:.2f}")
    ax2.text(0.03, 0.10, f"store churns {t['n_blocks'][0]}→{t['n_blocks'][-1]} blocks",
             transform=ax2.transAxes, fontsize=9, color=MUTED)

    fig.suptitle("Analysis E — procedural (craft) memory precision IMPROVES as it consolidates (noise 8.4%→3.6%): no contamination",
                 fontsize=11.5, weight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"fig_E_craft_store_precision.{ext}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_a()
    fig_b()
    fig_cd()
    fig_a2()
    fig_e()
    print("Wrote fig_A / fig_B / fig_CD / fig_A2 / fig_E (png+pdf) to", RES)
