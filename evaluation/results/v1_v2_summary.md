# V1/V2 and self-consistency results

## Verified reference

Expert CSV: n=100, NONE=50, non-empty=50; category supports: L=22, I=39, Nr=2, D=2, DD=45, U=1, Nc=0.
Primary Macro-F1 categories: L, I, DD (threshold: five expert positives from the existing evaluator/methodology).

## Version-specific results

| Model | Version | View | Eligible | Scored n | UNCERTAIN | Coverage | Abstention | Primary Macro-F1 | All-seven Macro-F1 | Micro-F1 | Jaccard | Exact | Selective risk |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| claude | v1 | version_full_sample | 100 | 100 | -- | 1.000 | -- | 0.628 | 0.364 | 0.692 | 0.654 | 0.480 | -- |
| claude | v2 | version_full_sample_abstention_aware | 100 | 53 | 47 | 0.530 | 0.470 | -- | -- | -- | -- | -- | 0.321 |
| claude | v2 | decided_subset | 100 | 53 | 0 | 0.530 | 0.470 | 0.652 | 0.280 | 0.803 | 0.812 | 0.679 | 0.321 |
| claude | v2 | full_sample_uncertain_as_empty_secondary | 100 | 100 | 47 | 0.530 | 0.470 | 0.550 | 0.236 | 0.667 | 0.760 | 0.690 | -- |
| claude | v1 | common_available | 100 | 100 | -- | 1.000 | -- | 0.628 | 0.364 | 0.692 | 0.654 | 0.480 | -- |
| claude | v2 | common_available | 100 | 53 | 47 | 0.530 | 0.470 | 0.652 | 0.280 | 0.803 | 0.812 | 0.679 | -- |
| claude | v1 | common_decided | 100 | 53 | -- | 0.530 | -- | 0.654 | 0.375 | 0.746 | 0.722 | 0.472 | -- |
| claude | v2 | common_decided | 100 | 53 | 0 | 0.530 | 0.470 | 0.652 | 0.280 | 0.803 | 0.812 | 0.679 | -- |
| deepseek | v1 | version_full_sample | 100 | 100 | -- | 1.000 | -- | 0.642 | 0.275 | 0.680 | 0.686 | 0.510 | -- |
| deepseek | v2 | version_full_sample_abstention_aware | 100 | 57 | 43 | 0.570 | 0.430 | -- | -- | -- | -- | -- | 0.316 |
| deepseek | v2 | decided_subset | 100 | 57 | 0 | 0.570 | 0.430 | 0.728 | 0.312 | 0.820 | 0.819 | 0.684 | 0.316 |
| deepseek | v2 | full_sample_uncertain_as_empty_secondary | 100 | 100 | 43 | 0.570 | 0.430 | 0.634 | 0.272 | 0.717 | 0.787 | 0.710 | -- |
| deepseek | v1 | common_available | 100 | 100 | -- | 1.000 | -- | 0.642 | 0.275 | 0.680 | 0.686 | 0.510 | -- |
| deepseek | v2 | common_available | 100 | 57 | 43 | 0.570 | 0.430 | 0.728 | 0.312 | 0.820 | 0.819 | 0.684 | -- |
| deepseek | v1 | common_decided | 100 | 57 | -- | 0.570 | -- | 0.671 | 0.288 | 0.711 | 0.700 | 0.439 | -- |
| deepseek | v2 | common_decided | 100 | 57 | 0 | 0.570 | 0.430 | 0.728 | 0.312 | 0.820 | 0.819 | 0.684 | -- |

## Paired common-decided changes

| Model | Metric | V1 | V2 | Absolute change | 95% paired CI | Paired n | V2 coverage |
|---|---|---:|---:|---:|---|---:|---:|
| claude | macro_f1_primary | 0.654 | 0.652 | -0.002 | [-0.052, 0.047] | 53 | 0.530 |
| claude | macro_f1_all_seven | 0.375 | 0.280 | -0.096 | [-0.159, 0.018] | 53 | 0.530 |
| claude | micro_f1 | 0.746 | 0.803 | 0.057 | [-0.020, 0.131] | 53 | 0.530 |
| claude | jaccard | 0.722 | 0.812 | 0.090 | [0.005, 0.181] | 53 | 0.530 |
| claude | exact_match | 0.472 | 0.679 | 0.208 | [0.075, 0.358] | 53 | 0.530 |
| deepseek | macro_f1_primary | 0.671 | 0.728 | 0.057 | [-0.032, 0.144] | 57 | 0.570 |
| deepseek | macro_f1_all_seven | 0.288 | 0.312 | 0.024 | [-0.014, 0.062] | 57 | 0.570 |
| deepseek | micro_f1 | 0.711 | 0.820 | 0.109 | [0.045, 0.174] | 57 | 0.570 |
| deepseek | jaccard | 0.700 | 0.819 | 0.119 | [0.045, 0.194] | 57 | 0.570 |
| deepseek | exact_match | 0.439 | 0.684 | 0.246 | [0.123, 0.386] | 57 | 0.570 |

## Abstention selection diagnostic

V1 quality stratified by V2 deciding versus abstaining is descriptive and helps identify whether V2 abstains on cases V1 found harder.

| Model | Stratum | n | V1 primary Macro-F1 | V1 exact match | V2 coverage |
|---|---|---:|---:|---:|---:|
| claude | V1 on V2-decided IDs | 53 | 0.654 | 0.472 | 0.530 |
| claude | V1 on V2-abstained IDs | 47 | 0.539 | 0.489 | 0.530 |
| claude | V2 on decided IDs | 53 | 0.652 | 0.679 | 0.530 |
| deepseek | V1 on V2-decided IDs | 57 | 0.671 | 0.439 | 0.570 |
| deepseek | V1 on V2-abstained IDs | 43 | 0.559 | 0.605 | 0.570 |
| deepseek | V2 on decided IDs | 57 | 0.728 | 0.684 | 0.570 |

## Self-consistency repeatability

Separate archived check: 20 matched incidents per model, three passes at temperature 1.0. This is not part of the 100-case V1/V2 comparison.

| Model | n | Passes | Changed at least once | Stable all three | P1/P2 agreement | P1/P3 | P2/P3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| claude | 20 | 3 | 6 | 14 | 15/20 | 15/20 | 17/20 |
| deepseek | 20 | 3 | 6 | 14 | 14/20 | 17/20 | 16/20 |

## Definitions and caveats

- Paired common-decided subset: identical Incident IDs in V1 and V2, retaining only cases where V2 outcome is not UNCERTAIN; each comparison has its own paired n.
- V1 blank labelsets are not NONE. V1 has no explicit case outcome; V1 NONE metrics are not applicable.
- V2 selective risk = incorrect exact-set decisions / V2 decided cases. Coverage = decided / eligible; abstention rate = UNCERTAIN / eligible. Abstentions are separate from errors.
- Full-sample secondary sensitivity maps UNCERTAIN to an empty label set; it does not count abstentions as ordinary errors and is explicitly separate from selective metrics.
- Bootstrap confidence intervals are paired percentile intervals over incident-level resampling (10,000 draws; seed 20261020). No statistical significance test is performed.
- V1 sources are the identical `out/main` and `runs/v1_single_step/main` label CSVs, counted once. V2 files are the author-designated final valid tables; archived V2 run metadata does not override them.
- Older `data/llm_run/evaluation/metrics.json` used L=23 and I=38; the current expert file gives L=22 and I=39.

- claude_v1: out/main and versioned runs V1 label CSVs are byte-data-equivalent by incident labels; counted once
- deepseek_v1: out/main and versioned runs V1 label CSVs are byte-data-equivalent by incident labels; counted once
- Older metrics.json records L=23, I=38; current expert CSV verifies L=22, I=39.
- Older metrics.json records L=23, I=38; current expert CSV verifies L=22, I=39.
- V2 uses author-designated final labels.csv tables; manifests/errors are archived metadata and do not invalidate them.
- V1 duplicate CSV copies were verified identical and are counted as one shared V1 dataset.

Reproduce from repository root: `python3 evaluation/compare_versions.py`.
