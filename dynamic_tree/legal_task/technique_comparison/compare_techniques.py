"""
compare_techniques.py — Pairwise statistical comparison of legal-task prediction
techniques on the same 44 new 2025-term SCOTUS cases: MEMENTO (full pipeline) vs.
parametric-only baseline, and MEMENTO vs. ReAct baseline.

For each pair, builds a 2x2 agreement contingency table (technique A correct/
incorrect x technique B correct/incorrect) and runs McNemar's test on the
discordant cells, since both techniques are scored on the exact same paired
samples (not independent groups) — a plain two-sample test would be invalid here.

No scipy dependency: the chi-square (df=1) p-value is derived from the standard
normal CDF (math.erf), and the exact test uses the binomial distribution directly
via math.comb.

Usage:
    python compare_techniques.py
"""

import json
import math
import os


def load_memento(path):
    """MEMENTO's result.json: per_sample is a dict keyed by string sample_idx."""
    d = json.load(open(path))
    return {int(k): bool(v["correct"]) for k, v in d["per_sample"].items()}


def load_list_style(path):
    """parametric_only / react_baseline's all_results.json: a list of per-sample records."""
    d = json.load(open(path))
    return {int(r["sample_idx"]): bool(r.get("correct", False)) for r in d}


def confusion_matrix(a, b, common_idx):
    """2x2 table: rows = technique A correct/incorrect, cols = technique B correct/incorrect."""
    return {
        "a_correct_b_correct": sum(1 for i in common_idx if a[i] and b[i]),
        "a_correct_b_incorrect": sum(1 for i in common_idx if a[i] and not b[i]),
        "a_incorrect_b_correct": sum(1 for i in common_idx if not a[i] and b[i]),
        "a_incorrect_b_incorrect": sum(1 for i in common_idx if not a[i] and not b[i]),
    }


def normal_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def mcnemar_chi2(b, c):
    """Chi-square McNemar's test with continuity correction (df=1)."""
    if b + c == 0:
        return {"statistic": 0.0, "p_value": 1.0, "note": "no discordant pairs"}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = min(1.0, 2 * (1 - normal_cdf(math.sqrt(stat))))
    return {"statistic": round(stat, 4), "p_value": round(p_value, 6)}


def mcnemar_exact(b, c):
    """Exact two-sided binomial McNemar's test on discordant pairs.
    n = b + c, k = min(b, c), under H0 X ~ Binomial(n, 0.5)."""
    n = b + c
    if n == 0:
        return {"p_value": 1.0, "note": "no discordant pairs"}
    k = min(b, c)
    cdf_k = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    p_value = min(1.0, 2 * cdf_k)
    return {"p_value": round(p_value, 6)}


def compare(name_a, dict_a, name_b, dict_b):
    common = sorted(set(dict_a) & set(dict_b))
    missing_from_a = sorted(set(dict_b) - set(dict_a))
    missing_from_b = sorted(set(dict_a) - set(dict_b))

    cm = confusion_matrix(dict_a, dict_b, common)
    b = cm["a_correct_b_incorrect"]
    c = cm["a_incorrect_b_correct"]

    acc_a = sum(dict_a[i] for i in common) / len(common)
    acc_b = sum(dict_b[i] for i in common) / len(common)

    n_discordant = b + c
    return {
        "technique_a": name_a,
        "technique_b": name_b,
        "n_common_samples": len(common),
        "missing_from_a_present_in_b_only": missing_from_a,
        "missing_from_b_present_in_a_only": missing_from_b,
        "accuracy_a": round(acc_a, 4),
        "accuracy_b": round(acc_b, 4),
        "confusion_matrix": cm,
        "n_discordant_pairs": n_discordant,
        "mcnemar_chi2_continuity_corrected": mcnemar_chi2(b, c),
        "mcnemar_exact_binomial": mcnemar_exact(b, c),
        "recommended_test": "exact_binomial" if n_discordant < 25 else "chi2_continuity_corrected",
    }


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    memento = load_memento(os.path.join(base, "memento", "result.json"))
    parametric = load_list_style(os.path.join(base, "parametric_only", "all_results.json"))
    react = load_list_style(os.path.join(base, "react_baseline", "all_results.json"))

    results = {
        "memento_vs_parametric": compare("memento", memento, "parametric_only", parametric),
        "memento_vs_react": compare("memento", memento, "react_baseline", react),
    }

    out_path = os.path.join(base, "comparison_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
