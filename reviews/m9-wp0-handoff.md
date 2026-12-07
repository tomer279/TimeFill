# M9 WP0 handoff

WP: M9 WP0 — contract, scaffolding, and the block-linear discrepancy.
Branch: `m8-wp3-scaffolding`. WP0 is uncommitted on this branch. `main...HEAD` below is the already-committed M8 work, not the WP0 diff.

## Pytest

`py -3 -m pytest tests/test_m9_contract.py -q --tb=short`

```
........                                                                 [100%]
8 passed in 5.20s
```

`py -3 -m pytest tests/test_m9_contract.py tests/test_baselines_locf_linear.py tests/test_m8_contract.py tests/test_m7_5_config.py -q --tb=short`

```
..........................                                               [100%]
26 passed in 6.56s
```

No failures.

## `git diff --stat main...HEAD`

```
 ASSUMPTIONS.md                              |  42 +++
 README.md                                   |  17 +-
 app/plot_impute.py                          |  57 +++-
 app/streamlit_app.py                        |   8 +
 app/window_adapter.py                       | 125 +-------
 configs/ablation/bench_row1_m2.yaml         |   4 +-
 configs/ablation/bench_row2_wp1.yaml        |   4 +-
 configs/ablation/bench_row3_wp1_wp2.yaml    |   4 +-
 configs/ablation/bench_row6_m75.yaml        |   4 +-
 configs/bench_m3.yaml                       |   3 +
 configs/bench_m7_5.yaml                     |   7 +-
 configs/bench_m7_5_thin.yaml                |   5 +-
 configs/bench_m8.yaml                       |  59 ++++
 docs/m7_5_results.md                        |  17 +-
 docs/m8_results.md                          |  46 +++
 docs/milestone_8_walkthrough.md             | 300 ++++++++++++++++++
 plan.md                                     |  75 +++--
 scripts/prepare_m2_data.py                  |  61 +++-
 scripts/run_m3_benchmark.py                 | 176 ++++++++++-
 scripts/run_m8_gap_slice.py                 | 293 ++++++++++++++++++
 scripts/run_m8_routed.py                    | 329 ++++++++++++++++++++
 src/baselines/route.py                      | 452 ++++++++++++++++++++++++++++
 src/data/real/beijing.py                    | 107 ++++++-
 src/data/real/specs.py                      |  19 +-
 src/data/real/windows.py                    |  10 +-
 src/data/real_config.py                     |   5 +-
 src/eval/m2_val_impute.py                   |   1 +
 src/eval/m3_data.py                         |   6 +
 src/eval/metrics.py                         |  33 +-
 src/train/adapt_m7.py                       |   1 +
 src/train/real_loop.py                      |   7 +
 src/train/real_pool.py                      |   4 +
 src/train/real_val_select.py                |  82 +++--
 tests/test_m3_split_pin_integration.py      |  18 ++
 tests/test_m8_contract.py                   | 118 ++++++++
 tests/test_m8_gap_slice.py                  | 208 +++++++++++++
 tests/test_m8_route.py                      | 243 +++++++++++++++
 tests/test_m8_routed.py                     |  62 ++++
 tests/test_metrics.py                       |  20 ++
 tests/test_plot_pad.py                      |  75 +++++
 tests/test_prepare_writes_split_manifest.py |  43 +++
 tests/test_real_loader.py                   |  10 +
 tests/test_wp4_train_hygiene.py             |  60 ++++
 tests/test_wp7_wiring.py                    |  65 ++++
 tests/test_wp_b2_ingest_correctness.py      |  44 +++
 45 files changed, 3095 insertions(+), 234 deletions(-)
```

## Changed files (this WP, uncommitted)

configs/bench_m9.yaml
configs/bench_m9_thin.yaml
src/eval/m9_config.py
scripts/m9_audit_block_linear.py
tests/test_m9_contract.py
ASSUMPTIONS.md
docs/EVAL.md
docs/milestone_9_walkthrough.md

Already dirty before this WP, and not part of it: `plan.md`, `.cursor/`, `scripts/external_eval/`.

## Decisions and shortcuts

- Fills match, so `linear_impl` was not added. `docs/milestone_9_walkthrough.md` line 209. `ASSUMPTIONS.md` line 1139. `src/baselines/linear.py` was not edited.
- Truth for MAE is the inverse transform under `m_native`. The imputers see the `m_eval` context and `original_unit_means()`. `scripts/m9_audit_block_linear.py` lines 174 and 181.
- An edge target is an `m_eval` gap that touches time 0 or the last time. A native gap that reaches the border counts as part of that run. `scripts/m9_audit_block_linear.py` lines 67–85. Recorded in `docs/milestone_9_walkthrough.md` lines 189–191.
- `BenchM9Config.validate` requires the §3 `baselines` and `report` blocks to equal the locked dicts. `src/eval/m9_config.py` lines 161–164. Unknown methods raise `ValueError` naming the method. Lines 174–175.
- `run_m3_benchmark.py` is not taught the new methods. Both bench files say that runner `KeyError`s until WP3. `configs/bench_m9.yaml` lines 2–3. `configs/bench_m9_thin.yaml` line 2.
- The audit script prints the table and always returns 0. It does not write a CSV and it does not compare the M2 scaler mean. `scripts/m9_audit_block_linear.py` `main`, from line 252. The M2 vs M7.5 mean note (CO 899 vs 1262, O3 equal) is only in the walkthrough, lines 211–214.
- `src/eval/__init__.py` does not export `BenchM9Config`.

## Unresolved from the plan review

- `tests/test_m9_contract.py` line 396 only checks that the 16-window script exits 0. It does not check columns, mask seed 0, or that both imputers ran.
- `test_bench_m9_validate_accepts_both_configs` still passes if `validate()` is empty, once the two YAML files exist. The reject test locks an unknown method name only.
- Nothing fails if the walkthrough table, the `ASSUMPTIONS.md` section, or the EVAL stub is dropped.
- The review left the numeric meaning of "fills differ" to the user. The script has no cutoff. This run's max abs difference was `4.9e-4`, and the walkthrough calls that a match.
- `plan.md` still names `docs/milestone_9_plan.md`. That file is not in the repo. `plan.md` was already modified and was left untouched.
- The reference-script copy-check is not a pytest. A fresh run matched `reference_linear_locf_results.json` (block-8 linear MAE delta 0; one MCAR linear delta `1.4e-14`). `scripts/external_eval/step1.json` was deleted afterward.
