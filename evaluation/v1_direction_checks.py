"""Direction checks for V1: bootstrap CIs vs PrivacyRISQ and vs V2.

Reuses the canonical normalization/score conventions from compare_versions.py,
but vectorizes the incident bootstrap so that condition-level and paired
difference intervals can be reported for several comparisons.

Run from the repository root:
    python3 evaluation/v1_direction_checks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_versions import (  # noqa: E402
    CATEGORIES,
    PRIMARY,
    ROOT,
    normalize,
    read_semicolon,
)

DRAWS = 10_000
SEED = 20261020

PATHS = {
    "expert": ROOT / "data/sample_experts.csv",
    "privacyrisq": ROOT / "data/sample_ref.csv",
    "claude_v1": ROOT / "data/llm_run/out/main/claude/labels.csv",
    "deepseek_v1": ROOT / "data/llm_run/out/main/deepseek/labels.csv",
    "claude_v2": ROOT / "data/llm_run/runs/v2_two_step/main/claude/labels.csv",
    "deepseek_v2": ROOT / "data/llm_run/runs/v2_two_step/main/deepseek/labels.csv",
}
PRIMARY_IDX = [CATEGORIES.index(c) for c in PRIMARY]


def load(condition: str, path: Path) -> dict[str, dict]:
    rows, _ = read_semicolon(path, condition)
    return {incident: normalize(row, condition) for incident, row in rows.items()}


def matrix(records: dict[str, dict], ids: list[str], uncertain_as_empty: bool = False):
    """(n, 7) label matrix; optionally map UNCERTAIN to an empty set."""
    out = np.zeros((len(ids), len(CATEGORIES)), dtype=bool)
    for row, incident in enumerate(ids):
        if uncertain_as_empty and records[incident]["is_uncertain"]:
            continue
        for col, category in enumerate(CATEGORIES):
            out[row, col] = category in records[incident]["labels"]
    return out


def metrics_from_counts(gold, pred):
    """Compute the five aggregates from boolean (n, 7) matrices."""
    tp = np.sum(gold & pred, axis=0)
    fp = np.sum(~gold & pred, axis=0)
    fn = np.sum(gold & ~pred, axis=0)
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(7), where=denominator > 0)
    micro_denominator = 2 * tp.sum() + fp.sum() + fn.sum()
    micro = 2 * tp.sum() / micro_denominator if micro_denominator else 0.0
    intersection = np.sum(gold & pred, axis=1)
    union = np.sum(gold | pred, axis=1)
    jaccard = np.where(union > 0, intersection / np.maximum(union, 1), 1.0).mean()
    exact = np.all(gold == pred, axis=1).mean()
    return {
        "macro_f1_primary": f1[PRIMARY_IDX].mean(),
        "macro_f1_all_seven": f1.mean(),
        "micro_f1": micro,
        "jaccard": jaccard,
        "exact_match": exact,
        "per_category_f1": f1,
    }


def bootstrap(gold, a, b, draws=DRAWS, seed=SEED):
    """Percentile intervals for a, b and paired delta (b - a)."""
    rng = np.random.default_rng(seed)
    keys = ["macro_f1_primary", "macro_f1_all_seven", "micro_f1", "jaccard", "exact_match"]
    n = gold.shape[0]
    point_a = metrics_from_counts(gold, a)
    point_b = metrics_from_counts(gold, b)
    samples_a = {k: [] for k in keys}
    samples_b = {k: [] for k in keys}
    per_cat_a = [[] for _ in CATEGORIES]
    per_cat_b = [[] for _ in CATEGORIES]
    for _ in range(draws):
        idx = rng.integers(0, n, size=n)
        ma, mb = metrics_from_counts(gold[idx], a[idx]), metrics_from_counts(gold[idx], b[idx])
        for key in keys:
            samples_a[key].append(ma[key])
            samples_b[key].append(mb[key])
        for col in range(len(CATEGORIES)):
            per_cat_a[col].append(ma["per_category_f1"][col])
            per_cat_b[col].append(mb["per_category_f1"][col])

    def interval(values):
        values = np.asarray(values, dtype=float)
        return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))

    result = {"n": n, "point_a": point_a, "point_b": point_b, "ci_a": {}, "ci_b": {}}
    for key in keys:
        result["ci_a"][key] = interval(samples_a[key])
        result["ci_b"][key] = interval(samples_b[key])
    result["delta"] = {key: point_b[key] - point_a[key] for key in keys}
    result["delta_ci"] = {
        key: interval(np.asarray(samples_b[key]) - np.asarray(samples_a[key])) for key in keys
    }
    result["category_delta"] = {}
    result["category_delta_ci"] = {}
    for col, category in enumerate(CATEGORIES):
        ca = np.asarray(per_cat_a[col])
        cb = np.asarray(per_cat_b[col])
        result["category_delta"][category] = point_b["per_category_f1"][col] - point_a["per_category_f1"][col]
        result["category_delta_ci"][category] = interval(cb - ca)
    return result


def fmt(value):
    return f"{value:.3f}"


def print_comparison(label, result):
    print(f"\n== {label} (paired n={result['n']}) ==")
    print(f"{'metric':<24}{'A':>8}{'A 95% CI':>18}{'B':>8}{'B 95% CI':>18}"
          f"{'B-A':>9}{'95% CI for B-A':>22}")
    for key in ["macro_f1_primary", "macro_f1_all_seven", "micro_f1", "jaccard", "exact_match"]:
        ca, cb = result["ci_a"][key], result["ci_b"][key]
        cd = result["delta_ci"][key]
        print(f"{key:<24}{fmt(result['point_a'][key]):>8}"
              f"{'[' + fmt(ca[0]) + ', ' + fmt(ca[1]) + ']':>18}"
              f"{fmt(result['point_b'][key]):>8}"
              f"{'[' + fmt(cb[0]) + ', ' + fmt(cb[1]) + ']':>18}"
              f"{result['delta'][key]:>+9.3f}"
              f"{'[' + fmt(cd[0]) + ', ' + fmt(cd[1]) + ']':>22}")
    print("Per-category F1 delta (B - A):")
    for category in CATEGORIES:
        low, high = result["category_delta_ci"][category]
        marker = " *" if low > 0 or high < 0 else ""
        print(f"  {category:<3} {result['category_delta'][category]:>+7.3f}  [{fmt(low)}, {fmt(high)}]{marker}")


def main():
    data = {name: load(name, path) for name, path in PATHS.items()}
    ids = sorted(data["expert"])
    assert all(set(data[name]) == set(ids) for name in PATHS if name != "expert")
    gold = matrix(data["expert"], ids)
    none_n = sum(not data["expert"][i]["labels"] for i in ids)
    print(f"Expert: n={len(ids)}, NONE={none_n}, support="
          f"{ {c: int(gold[:, col].sum()) for col, c in enumerate(CATEGORIES)} }")

    comparisons = []
    for model in ["claude", "deepseek"]:
        v1 = matrix(data[f"{model}_v1"], ids)
        base = matrix(data["privacyrisq"], ids)
        comparisons.append((f"{model} V1 (B) vs PrivacyRISQ (A), full n=100", gold, base, v1))

        v2 = data[f"{model}_v2"]
        v2_full = matrix(v2, ids, uncertain_as_empty=True)
        comparisons.append(
            (f"{model} V2 (B) vs V1 (A), full n=100, UNCERTAIN as empty", gold, v1, v2_full)
        )
        decided = [i for i in ids if not v2[i]["is_uncertain"]]
        comparisons.append(
            (f"{model} V2 (B) vs V1 (A), common-decided n={len(decided)}",
             matrix(data["expert"], decided),
             matrix(data[f"{model}_v1"], decided),
             matrix(v2, decided))
        )

    for label, reference, a, b in comparisons:
        print_comparison(label, bootstrap(reference, a, b))


if __name__ == "__main__":
    main()
