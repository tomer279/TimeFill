# M9 WP1 handoff

WP: M9 WP1 — per-feature gradient-boosted imputer.
Branch: `m8-wp3-scaffolding`. WP1 is uncommitted on this branch. `main...HEAD` below is the already-committed work through M8 and the committed part of later milestones, not the WP1 diff.

## Pytest

`py -3 -m pytest tests/test_m9_gbm.py -q --tb=short`

```
........                                                                 [100%]
8 passed in 10.31s
```

`py -3 -m pytest tests/test_m9_contract.py tests/test_baselines_locf_linear.py tests/test_m9_gbm.py -q --tb=short`

```
....................................                                     [100%]
36 passed in 18.28s
```

No failures.

## `git diff --stat main...HEAD`

```
 ASSUMPTIONS.md                                     |  77 +++
 README.md                                          |  17 +-
 app/plot_impute.py                                 |  57 ++-
 app/streamlit_app.py                               |   8 +
 app/window_adapter.py                              | 125 +----
 configs/ablation/bench_row1_m2.yaml                |   4 +-
 configs/ablation/bench_row2_wp1.yaml               |   4 +-
 configs/ablation/bench_row3_wp1_wp2.yaml           |   4 +-
 configs/ablation/bench_row6_m75.yaml               |   4 +-
 configs/bench_m3.yaml                              |   3 +
 configs/bench_m7_5.yaml                            |   7 +-
 configs/bench_m7_5_thin.yaml                       |   5 +-
 configs/bench_m8.yaml                              |  59 +++
 configs/bench_m9.yaml                              |  84 ++++
 configs/bench_m9_thin.yaml                         |  83 ++++
 docs/EVAL.md                                       |  16 +
 docs/m7_5_results.md                               |  17 +-
 docs/m8_results.md                                 |  46 ++
 docs/milestone_8_walkthrough.md                    | 300 ++++++++++++
 docs/milestone_9_walkthrough.md                    | 527 ++++++++++++++++++++
 plan.md                                            | 158 ++++--
 reviews/m9-wp0-handoff.md                          | 105 ++++
 scripts/external_eval/README.md                    |  21 +
 scripts/external_eval/common.py                    | 110 +++++
 scripts/external_eval/reference_gbm_residual.py    | 103 ++++
 .../reference_gbm_residual_results.json            |   1 +
 scripts/external_eval/reference_linear_locf.py     |  23 +
 .../reference_linear_locf_results.json             | 182 +++++++
 scripts/m9_audit_block_linear.py                   | 470 ++++++++++++++++++
 scripts/prepare_m2_data.py                         |  61 ++-
 scripts/run_m3_benchmark.py                        | 176 ++++++-
 scripts/run_m8_gap_slice.py                        | 293 +++++++++++
 scripts/run_m8_routed.py                           | 329 +++++++++++++
 src/baselines/route.py                             | 452 +++++++++++++++++
 src/data/real/beijing.py                           | 107 ++++-
 src/data/real/specs.py                             |  19 +-
 src/data/real/windows.py                           |  10 +-
 src/data/real_config.py                            |   5 +-
 src/eval/m2_val_impute.py                          |   1 +
 src/eval/m3_data.py                                |   6 +
 src/eval/m9_config.py                              | 254 ++++++++++
 src/eval/metrics.py                                |  33 +-
 src/train/adapt_m7.py                              |   1 +
 src/train/real_loop.py                             |   7 +
 src/train/real_pool.py                             |   4 +
 src/train/real_val_select.py                       |  82 +++-
 tests/test_m3_split_pin_integration.py             |  18 +
 tests/test_m8_contract.py                          | 118 +++++
 tests/test_m8_gap_slice.py                         | 208 ++++++++
 tests/test_m8_route.py                             | 243 ++++++++++
 tests/test_m8_routed.py                            |  62 +++
 tests/test_m9_contract.py                          | 534 +++++++++++++++++++++
 tests/test_metrics.py                              |  20 +
 tests/test_plot_pad.py                             |  75 +++
 tests/test_prepare_writes_split_manifest.py        |  43 ++
 tests/test_real_loader.py                          |  10 +
 tests/test_wp4_train_hygiene.py                    |  60 +++
 tests/test_wp7_wiring.py                           |  65 +++
 tests/test_wp_b2_ingest_correctness.py             |  44 ++
 59 files changed, 5705 insertions(+), 255 deletions(-)
```

## Changed files (this WP, uncommitted)

pyproject.toml
src/baselines/gbm.py
tests/test_m9_gbm.py

Not part of this WP: `.cursor/`. `src/baselines/__init__.py` was left unchanged.

## Decisions and shortcuts

- Optional extra only. `pyproject.toml` lines 53–56. `src/baselines/__init__.py` lines 32–34 still import only LOCF and linear. Sklearn is imported inside `src/baselines/gbm.py` line 999.
- Fit families are MCAR 0.1, 0.3, 0.5 and block 8. `src/baselines/gbm.py` lines 64–69. The cell budget is split evenly with no refill, `max_cells_per_feature // 4`. Lines 70–72 and 157–165. The subsample stream is `default_rng(123)`, line 867, and that seed is stored in `fit_meta` at line 1039.
- Both manifest hashes are required on fit and checked on load. Lines 76–78, 767–778, and 1169–1186.
- Hidden cells are replaced with the sentinel before the scaler and before the feature channels. Lines 498–517 and 568–570. Distance sentinel is 99 and the observed-value sentinel is −99. Lines 49–50.
- Restore uses a mask of ones, then copies observed cells from the input. Lines 1069–1073. That keeps log1p and the nonnegative clip on predictions and leaves observed values exact.
- `early_stopping` stays sklearn's default `"auto"`. Shortcut comment at line 1009.
- Done-when on the M7.5 train split: fit 31.7 s, six models, about 160k–162k rows each. MCAR 10% with `MaskComposer` and `PRNGKey(0)` on the test split: MAE 26.7502 on 40,737 target cells (sklearn 1.7.2). Saved under `artifacts/m9/baselines/gbm/`, which is gitignored. The walkthrough was not edited because the result is within 1 of 26.7.

## Unresolved from the plan review

- The spec does not say to split `max_cells_per_feature` across the four families. The even split with no refill is a choice. The unit tests use a cap that never binds, so a different split still passes them.
- The spec does not name the subsample seed. 123 is a choice. No test reads it.
- The spec does not say what to do with a native gap that is also `m_eval == 0`. Those cells are predicted. No test has a native gap.
- The review left those three to the user. They were not confirmed after the tests were written.
