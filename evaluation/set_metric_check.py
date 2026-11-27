"""Set-level metrics (Jaccard, exact match) for every condition.

The aggregate table reported Jaccard and exact match only for the random
baseline: PrivacyRISQ's empty label sets had been treated as "no output" in the
original evaluation, so the set-level metrics were never printed for it. Under
the all-negative convention used for V1 they are defined, and the canonical
evaluator already yields them.

Run from the repository root:
    python3 evaluation/set_metric_check.py
Writes:
    evaluation/results/set_metrics.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_versions import ROOT, read_semicolon, normalize, score  # noqa: E402

SINGLE_STEP = [
    ("privacyrisq", "data/sample_ref.csv"),
    ("claude_v1", "data/llm_run/out/main/claude/labels.csv"),
    ("deepseek_v1", "data/llm_run/out/main/deepseek/labels.csv"),
]
TWO_STEP = [
    ("claude_v2", "data/llm_run/runs/v2_two_step/main/claude/labels.csv"),
    ("deepseek_v2", "data/llm_run/runs/v2_two_step/main/deepseek/labels.csv"),
]
EXPECTED = {
    ("privacyrisq", "all"): (0.119, 0.040, 4),
    ("claude_v1", "all"): (0.654, 0.480, 48),
    ("deepseek_v1", "all"): (0.686, 0.510, 51),
}


def load(condition: str, relative: str) -> dict[str, dict]:
    rows, _ = read_semicolon(ROOT / relative, condition)
    return {incident: normalize(row, condition) for incident, row in rows.items()}


def row(condition: str, scope: str, result: dict) -> dict:
    return {
        "condition": condition,
        "scope": scope,
        "n": result["n"],
        "primary_macro_f1": round(result["macro_f1_primary"], 4),
        "all_seven_macro_f1": round(result["macro_f1_all_seven"], 4),
        "micro_f1": round(result["micro_f1"], 4),
        "jaccard": round(result["jaccard"], 4),
        "exact_match": round(result["exact_match"], 4),
        "exact_count": result["exact_match_count"],
        "exact_denominator": result["n"],
    }


def main() -> None:
    expert_records = load("expert", "data/sample_experts.csv")
    expert = {incident: record["labels"] for incident, record in expert_records.items()}
    ids = sorted(expert)

    rows = []
    for condition, relative in SINGLE_STEP:
        records = load(condition, relative)
        prediction = {incident: record["labels"] for incident, record in records.items()}
        rows.append(row(condition, "all", score(expert, prediction, ids)))

    for condition, relative in TWO_STEP:
        records = load(condition, relative)
        decided = [i for i in ids if not records[i]["is_uncertain"]]
        rows.append(row(condition, "decided", score(expert, {i: records[i]["labels"] for i in decided}, decided)))

        forced = {
            i: (frozenset() if records[i]["is_uncertain"] else records[i]["labels"])
            for i in ids
        }
        rows.append(row(condition, "forced", score(expert, forced, ids)))

    out = ROOT / "evaluation/results/set_metrics.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    failures = 0
    for entry in rows:
        key = (entry["condition"], entry["scope"])
        if key not in EXPECTED:
            continue
        jaccard, exact, count = EXPECTED[key]
        ok = (
            abs(entry["jaccard"] - jaccard) < 5e-4
            and abs(entry["exact_match"] - exact) < 5e-4
            and entry["exact_count"] == count
        )
        failures += 0 if ok else 1
        print(
            f"{'PASS' if ok else 'FAIL'} {key[0]}/{key[1]}: "
            f"J={entry['jaccard']:.3f} exact={entry['exact_match']:.3f} "
            f"({entry['exact_count']}/{entry['exact_denominator']})"
        )

    for entry in rows:
        print(
            f"{entry['condition']:>12s}/{entry['scope']:<7s} n={entry['n']:>3d} "
            f"J={entry['jaccard']:.3f} exact={entry['exact_match']:.3f}"
        )

    print(f"\nwrote {out.relative_to(ROOT)}")
    if failures:
        sys.exit(f"{failures} verification check(s) failed")


if __name__ == "__main__":
    main()