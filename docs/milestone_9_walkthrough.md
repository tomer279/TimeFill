# Milestone 9 — External evidence (stronger baselines + literature protocol)

**Status:** planned (WP0 audit recorded below)
**Spec:** this file. `docs/milestone_9_plan.md` is not in the repo.
**Depends on:** M7.5 (claim checkpoint, split pinning, per-feature metrics), M8 (routing contract)
**Primary M9 track:** **3 — Stronger baseline** (see `plan.md` § M9). Tracks 1
(hosted checkpoint) and 2 (second domain) stay optional follow-ons.

This milestone turns an **external evaluation** (December 2026) into evidence
that lives in the repo. The repo's claims are still made only against LOCF and
linear, and the probabilistic claims compare TimeFill with point methods
scored as `K = 1` ensembles. A reviewer cannot judge from the README how good
TimeFill is against a **competent** imputer, or where it sits relative to the
published literature.

The external evaluation already answered the first question once, outside
the repo. M9 makes that answer **reproducible, paired, and part of the claim
tables**, then adds the literature-protocol run that a reviewer would ask for
next.

It is an **evidence** milestone: no change to the TimeFill model, training,
sampler, or app path. If a WP finds a bug in the model path, it is logged and
handled in a follow-up, not fixed inside M9.

Roles (see `docs/workflow.md`): **grok-build** implements each WP; **ponytail**
reviews the WP plan before code is written; Claude reviews the diff and the
result tables.

---

## 1. Why: findings → work packages

Numbers below come from the external evaluation's numpy reimplementation of
the M3 protocol, shipped as reference code in `scripts/external_eval/` (see
§2.6). It used the same `data/processed/m2/windows.npz`, the same entity split
(test = Changping, Shunyi; val = Huairou, Wanliu), and the M2 scaler std for
normalized metrics. Masks were drawn with numpy, so they are the same
**distribution** as the repo's masks, not the same cells.

| # | Finding | Evidence | Severity | WP |
|---|---|---|---|---|
| E1 | Claims compare only to LOCF / linear. A gradient-boosting (GBM) imputer trained in ~45 s on CPU is much stronger than linear (MAE 26.7 vs 32.8 at MCAR 10%), so "beats linear" understates and under-proves the method | `scripts/external_eval/reference_gbm_residual_results.json` | High (evidence) | WP1, WP3 |
| E2 | CRPS / coverage "wins" are against degenerate `K = 1` baselines. Linear + an empirical residual bank (calibrated on val) reaches CRPS 26.1 and coverage_90 0.89 at MCAR 10%, close to M3 TimeFill (26.2 / 0.90). M7.5 TimeFill (17.1) still wins clearly, but the repo does not show it against a fair probabilistic baseline | same file | High (evidence) | WP2, WP3 |
| E3 | Against GBM + residual bank, M7.5 TimeFill wins every protocol and every feature (external, unpaired): MAE −8 to −14%, CRPS −11 to −18%. Not in the repo, not paired, no CIs | §1.1 table | Opportunity | WP3, WP4 |
| E4 | Linear block-8 MAE does not reproduce: reference 63.7 ± 0.6 (5 mask seeds) vs repo 66.54 ± 1.45 (M7.5) / 68.46 (M3). MCAR rows match within noise. The gap is mostly CO (reference 304 vs repo 325) | `reference_linear_locf_results.json`, `artifacts/m7_5/bench_grid/per_feature.csv` | Medium (correctness of a baseline) | WP0 |
| E5 | No paired statistics. Seed-mean ± std across 9 pairs exists, but there is no per-window paired difference or CI between methods on identical masks | `artifacts/m7_5/bench_grid/` | Medium | WP4 |
| E6 | Headline tables are pooled original units, so CO dominates them (~80% of pooled linear MAE). Per-feature numbers exist but are not the headline; no normalized aggregate is reported | `per_feature.csv`, README | Medium | WP4, WP7 |
| E7 | No run in a published protocol. Literature numbers on the same raw data (BeijingAir in PyPOTS / TSI-Bench: 132 features, 24 steps) can only be used as a rough anchor via the ratio to linear. External ratios: TimeFill 0.60–0.72, CSDI ≈ 0.91, ImputeFormer 0.55–0.85, SAITS > 1 at point 10% | `docs/` external eval doc | High (portfolio) | WP5 |
| E8 | Cost is not reported next to quality: TimeFill ≈ 49 min of CPU per protocol on the 1,094 test windows (`K = 50`, 100 steps) vs seconds for GBM | `docs/m8_results.md` | Medium | WP6 |
| E9 | Test = 2 suburban stations only; no check that the ranking holds for other held-out stations | split manifest | Low–Medium | WP8 (stretch) |

### 1.1 External reference numbers (targets for regression checks)

Seed-mean, original units, test split. TimeFill = `artifacts/m7_5/bench_grid/metrics_summary.csv`
(`n_seeds = 9`, median point estimate). Baselines = reference scripts (GBM: 3 mask
seeds; linear: 5). Cells: MAE / CRPS.

| Protocol | TimeFill M7.5 | GBM + residual bank | Linear + residual bank |
|---|---:|---:|---:|
| MCAR 10% | 22.86 / 17.08 | 26.68 / 20.91 | 32.75 / 26.14 |
| MCAR 30% | 26.58 / 19.83 | 30.11 / 23.43 | 38.04 / 29.98 |
| MCAR 50% | 33.03 / 24.59 | 35.75 / 27.63 | 46.25 / 35.91 |
| Block 8 | 41.22 / 30.34 | 47.22 / 35.83 | 63.38 / 47.67 |

Normalized MAE (per-feature MAE ÷ M2 scaler std, cell-weighted): TimeFill
0.091 / 0.107 / 0.136 / 0.168; GBM 0.109 / 0.124 / 0.148 / 0.208; linear
0.134 / 0.155 / 0.189 / 0.282.

The ported baselines in WP1–WP2 should land **near** these numbers on the
repo's own masks (within ~1 MAE for GBM; linear depends on WP0's outcome). A
large miss means the port differs from the reference, and the WP explains why.

---

## 2. Ground rules (read before every WP)

1. **Frozen claim artifacts.** Never write to `artifacts/m2/`, `artifacts/m3/`,
   `artifacts/m7/`, `artifacts/m7_5/`, or `artifacts/m8/`. All M9 outputs go
   to `artifacts/m9/<wp-or-run>/`. A rerun into a non-empty folder needs
   `--overwrite` (same rule as M7.5).
2. **No model changes.** The TimeFill checkpoint for every Beijing table is
   `artifacts/m7_5/train/checkpoints/` (with `model_config.json`,
   `feature_scaler.npz`, `split_manifest.json`). The benchmark refuses a
   mismatched split, as in M7.5. WP5 trains a **new** TimeFill on the
   literature protocol under `artifacts/m9/literature/`; it does not touch
   the Beijing checkpoint.
3. **Same masks for every method.** In one comparison, every method sees the
   identical `m_eval` produced by the repo's `MaskComposer` from the logged
   `seeds.mask`. Baselines never draw their own masks (the reference scripts
   used numpy masks; the port must not).
4. **Baselines are fit honestly.** Models (GBM) fit on **train** windows only.
   Residual banks are fit on **val** windows only. Nothing is fit on test.
   The fitted artifacts are saved under `artifacts/m9/baselines/` with the
   split manifest hash they were fit against, and refuse to load on mismatch.
5. **Legacy configs unchanged.** New methods are opt-in names in `methods:`
   of new configs (`configs/bench_m9*.yaml`). `bench_m3.yaml`,
   `bench_m7_5.yaml`, `bench_m8.yaml` keep producing what they produce now.
   The existing test suite passes unchanged.
6. **Reference code is read-only.** `scripts/external_eval/` is the
   reference implementation from the external evaluation. Port from it; do
   not import from it in `src/`; do not edit it except to fix its paths.
7. **One WP per session / PR**, tests in the same WP, `pytest -q` green
   before review.
8. **Claims only after numbers.** README and results docs change only in
   WP7, after WP3–WP6 numbers exist. Report losses as plainly as wins.

---

## 3. Config surface (new keys)

```yaml
# configs/bench_m9.yaml (new). Same data / protocols / seeds as bench_m7_5.yaml.
real_config: configs/real_m7_5.yaml
methods:
  - timefill
  - locf
  - linear
  - linear_resid      # linear point fill + val residual bank -> K samples
  - gbm               # GBM point fill (median, K = 1 for point metrics)
  - gbm_resid         # GBM point fill + val residual bank -> K samples
baselines:
  edge_policy: train_feature_mean   # unchanged
  point_metrics: degenerate_k1      # unchanged for locf / linear / gbm
  resid_bank:
    k_samples: 50                   # quantile levels (k + 0.5) / K
    fit_split: val
    fit_mask_seeds: [201, 202, 203, 204]   # one per protocol family; never the test seeds
    distance_bins: [1.5, 2.5, 4.5, 8.5, 50]   # gap distance buckets (steps)
    level_bins: 5                   # quantiles of the point prediction
    min_cell_count: 30              # fewer -> fall back to the feature's global bank
  gbm:
    fit_split: train
    fit_mask_seeds: [101, 102, 103, 104]
    max_cells_per_feature: 200000
    loss: absolute_error
    max_iter: 300
    learning_rate: 0.1
    max_leaf_nodes: 63
    random_state: 0
    artifact_dir: artifacts/m9/baselines
report:
  normalized_metrics: true          # per-feature / std, cell-weighted
  paired:
    reference_method: timefill
    bootstrap: {unit: window, n_boot: 2000, seed: 0, ci: 0.95}
save_predictions: true              # per-cell point + K samples per method -> npz
artifact_dir: artifacts/m9/bench
```

Every new key gets a `validate()` check and a row in a new **Milestone 9**
section of `ASSUMPTIONS.md` (key, default, why).

---

## 4. Work packages

### WP0 — Contract, scaffolding, and the block-linear discrepancy (E4)

- Add `configs/bench_m9.yaml` and `configs/bench_m9_thin.yaml` (thin: 1 seed
  pair, `max_windows: 64`, `K = 8`, `solver_steps = 20`; smoke only).
- Add the **Milestone 9** section to `ASSUMPTIONS.md` and an **M9** section
  stub to `docs/EVAL.md` (v1 / M7.5 tables untouched).
- Copy-check `scripts/external_eval/`: it runs from the repo root
  (`python scripts/external_eval/reference_linear_locf.py`) and reproduces its
  committed JSON within noise.
- **Block-linear audit.** Write `scripts/m9_audit_block_linear.py`:
  1. Draw block-8 masks with the repo's `MaskComposer` (mask seed 0).
  2. Run the repo's `LinearImputer` and the reference `linear()` from
     `scripts/external_eval/common.py` on **those same masks**, both in
     original units with the same edge fallback.
  3. Report MAE overall, per feature, and split into interior cells vs edge
     cells (gap touches window start or end).
  4. If they differ: find the cause (edge fallback value, normalized-vs-original
     space of the fill, log1p round trip, mask restriction, block placement),
     and write it in `docs/milestone_9_walkthrough.md`.
  Outcomes: (a) the repo is right and the reference differs → note it, keep
  the repo; (b) the repo has a bug → **do not fix the frozen M3 / M7.5
  tables**; fix it behind a flag (`baselines.linear_impl: legacy | fixed`,
  legacy default) and use `fixed` in `bench_m9.yaml`, with the change listed
  in the claim checklist.
- **Tests:** configs parse and validate; legacy configs unchanged; the audit
  script runs on a 16-window slice in < 30 s; a hermetic test where both
  linear implementations agree on an interior gap and on a leading gap.
- **Done when:** the audit table is in the walkthrough with a one-line
  conclusion, and `pytest` is green with no behavior change.

**Audit (WP0), test split, mask seed 0, block length 8, M7.5 scaler.**
Truth is the inverse transform under `m_native`. Both fills see the same
`m_eval` context and the same `original_unit_means()`. An edge target is a
scored cell in an `m_eval` gap that touches time 0 or the last time. A native
gap that reaches the border is part of that run. 3.89% of target cells are
edge (50,909 targets).

| Slice | Repo MAE | Reference MAE |
|---|---:|---:|
| Overall | 68.390 | 68.390 |
| Interior | 62.341 | 62.341 |
| Edge | 217.943 | 217.943 |
| PM2.5 | 18.928 | 18.928 |
| PM10 | 25.893 | 25.893 |
| SO2 | 5.366 | 5.366 |
| NO2 | 12.768 | 12.768 |
| CO | 335.586 | 335.586 |
| O3 | 18.090 | 18.090 |

Max absolute fill difference on target cells: `4.9e-4` (float32 rounding).
Mean absolute fill difference: `4.4e-6`.

Seed 0 matches `artifacts/m7_5/bench_grid/metrics_by_rate.csv`: linear,
block 8, mask seed 0, MAE 68.3902, 50,909 targets. The same mask scored
with the M2 mean is `artifacts/m3/metrics_by_rate.csv` MAE 68.461. Changing
the edge mean moves this seed by 0.07.

Same truth and the same M7.5 mean, block length 8. Population sd.
Regenerate with
`py -3 scripts/m9_audit_block_linear.py --config configs/bench_m9.yaml --mask-seeds 0-19 --reference-seeds 40`.

| Draw | Seeds | Mean | sd | Min | Max | Edge fraction |
|---|---:|---:|---:|---:|---:|---:|
| JAX `MaskComposer` | 0–19 | 64.71 | 2.07 | 60.29 | 68.39 | 0.0387 |
| Numpy `draw_mask` | 0–39 | 64.03 | 1.28 | 61.02 | 66.95 | 0.0365 |

Both draws place one block per window and feature, with the start uniform
on `0 .. T-8`. They are not the same draw: JAX spreads more (sd 2.07 vs
1.28) and has slightly more edge targets (3.87% vs 3.65%). Edge cells cost
about 218 MAE and interior cells about 62, so that edge gap is about half
of the 0.68 difference in means. Seed 0 (68.39) is the high end of the JAX
draws and sits above these 40 numpy seeds.

**Conclusion:** the fills match, so there is no `linear_impl` flag. The edge
mean is worth 0.07 on seed 0, not the published gap. M7.5's block-8 linear
66.54 is the mean of JAX seeds 0, 1, and 2 (68.39, 65.12, 66.11). Those
three values and 66.54 sit inside the 20-seed range above. The reference
script's 63.7 is five numpy seeds on raw values and the M2 mean, a different
comparison.

### WP1 — GBM imputer baseline (E1)

- New `src/baselines/gbm.py` with `GbmImputer`, ported from
  `scripts/external_eval/reference_gbm_residual.py`:
  - One `HistGradientBoostingRegressor` per feature, `loss="absolute_error"`.
  - Features per target cell are built **only from the context mask**
    `m_eval`: for each of the F features at time t, the linear fill, LOCF,
    NOCB, distance to the previous and next observation, the window mean of
    observed cells, and the observed value (sentinel −99 when missing). Add the
    position in the window (t / T). Work in normalized units from the M7.5
    scaler (including its log1p transform), and restore to original units with
    the scaler.
  - `fit(train_windows, scaler, cfg)` draws masks with `MaskComposer` from
    `gbm.fit_mask_seeds` (one per protocol family: MCAR 0.1 / 0.3 / 0.5, block 8),
    and subsamples at most `max_cells_per_feature` target cells.
  - `impute(x_obs, m_eval) -> fill (B, T, F)` in original units; observed
    cells are passed through unchanged.
  - `save()` / `load()` under `artifacts/m9/baselines/gbm/` with a
    `fit_meta.json`: sklearn version, config, split-manifest hash, fit time,
    and rows per feature.
- Add `scikit-learn` to an optional extra (`[baselines]`), not to the core
  install; skip GBM tests cleanly when it is missing.
- **Leakage guards:**
  - Feature builder never reads `x` at cells where `m_eval == 0`: test with a
    spy array that raises on such reads, or by filling those cells with NaN /
    1e9 and asserting identical features.
  - Fit refuses windows from val or test (checked against the split manifest).
- **Tests:** shapes for F ∈ {1, 6}; observed cells pass through; the leakage
  test above; save/load round trip gives identical predictions; manifest
  mismatch on load raises.
- **Done when:** `GbmImputer` fits on the M7.5 train split in < 5 min on CPU
  and its MCAR 10% test MAE on mask seed 0 is within ~1.0 of the reference
  value in §1.1 (26.7), or the walkthrough explains the gap.

**Result (WP1).** Train fit took 31.7 s. MCAR 10%, `MaskComposer` mask seed 0,
test split: MAE 26.75 on 40,737 cells. Those are the benchmark's masks, not a
cell-matched rerun of the reference numpy draw. Reference seed 0 is 26.28;
the §1.1 three-seed mean is 26.68. Linear on this same mask is 32.46
(`artifacts/m7_5/bench_grid/metrics_by_rate.csv`).

### WP2 — Residual-bank probabilistic wrapper (E2)

- New `src/baselines/residual_bank.py` with `ResidualBankEnsemble(point_imputer)`:
  - `fit(val_windows, scaler, cfg)`: draw val masks from
    `resid_bank.fit_mask_seeds`; collect residuals `truth − point` in
    normalized units on target cells; bucket them by (feature, gap-distance
    bin, level bin of the point prediction). Store `K` quantiles per bucket at
    levels `(k + 0.5) / K`, plus a global per-feature bank used when a bucket
    has fewer than `min_cell_count` cells.
  - `sample(x_obs, m_eval) -> (B, K, T, F)`: point fill + the bucket's
    quantiles, restored to original units; observed cells are constant across K.
  - It wraps any point imputer: `linear_resid = ResidualBankEnsemble(LinearImputer)`,
    `gbm_resid = ResidualBankEnsemble(GbmImputer)`.
- Scoring uses the existing `ImputationEvaluator` unchanged (same CRPS and
  coverage code as TimeFill). The point estimate for MAE is the wrapped
  point fill; this is stated in the table notes.
- **Tests:** bucket assignment is correct on a hand-built case; empty buckets
  fall back to the global bank; on synthetic data with Gaussian noise
  σ = 1 around a known point fill, coverage_90 is 0.9 ± 0.02; samples on
  observed cells equal the observation; fit refuses train or test windows.
- **Done when:** both wrapped methods run on `bench_m9_thin.yaml`.

WP2 close: `save` records the resid config and the point-imputer class; a GBM bank also stores the sha256 of `gbm/fit_meta.json`, and `load` rejects a different imputer. `save(directory, overwrite=False)`. `py -3 scripts/m9_residual_smoke.py` fit both banks on all val windows and scored the first 64 val windows (`smoke.split`), mask seed 0, `k_samples` 50. MCAR 10%: linear_resid MAE 24.47, CRPS 19.23, coverage_90 0.893; gbm_resid MAE 21.23, CRPS 16.66, coverage_90 0.881. That slice overlaps the fit split. `--split test --overwrite` scores the first 64 test windows without refitting on them: MCAR 10% coverage_90 is 0.895 (linear_resid) and 0.877 (gbm_resid); CRPS is 18.29 and 14.87 against the reference 26.14 and 20.91. Sixty-four windows and one mask seed are not that table. WP3 loads the saved GBM before wrapping; an unsaved GBM has no `fit_meta` path.

### WP3 — M9 benchmark run on the M7.5 grid (E1, E2, E3)

- Extend the benchmark runner so `methods:` accepts the new names. Fit
  artifacts are loaded if present (matching manifest hash) or fit once and
  saved; fit time is logged and never counted in impute wall time.
- `save_predictions: true` writes, per protocol × seed pair,
  `artifacts/m9/bench/preds/<protocol>_m<mask>_s<sample>.npz` with the target
  mask, truth, and each method's point fill and samples (float16 samples are
  fine). This is what WP4 needs. TimeFill must run again to produce these;
  there is no way to get per-cell TimeFill outputs from `bench_grid/`.
- **Compute budget:** TimeFill is the cost (~49 min of CPU per protocol at
  `K = 50` / 100 steps). Run the **full 3 × 3 seed grid for all baselines**
  (cheap) and TimeFill on **mask seeds 0, 1, 2 × sample seed 1** (3 pairs,
  5 protocols incl. block 16, ≈ 12 h CPU; GPU much less). Record the choice in
  the walkthrough. The 9-pair TimeFill numbers in `bench_grid/` stay the
  seed-variance reference.
- Outputs: `artifacts/m9/bench/metrics_by_rate.{csv,json}`,
  `metrics_summary.csv` (mean ± std), `per_feature.csv`, `normalized.csv`,
  and a comparison panel with TimeFill, GBM, and linear on the same window.
- **Consistency check:** TimeFill numbers on the shared seed pairs must match
  `artifacts/m7_5/bench_grid/metrics_by_rate.csv` for the same (mask, sample)
  pair within float tolerance. A mismatch blocks WP7.
- **Done when:** every method has a row on every protocol, and the
  consistency check passes.

WP3 budget: baselines keep all 9 seed pairs. TimeFill keeps mask seeds
0, 1, and 2 at sample seed 1. Each baseline mask is repeated three times,
so the summary sample standard deviation is about `sqrt(3/4)` of the
three-mask standard deviation. `aggregate_seed_metric_rows` is unchanged.
The numeric consistency check runs only on the uncapped claim grid
(`K = 50`, 100 steps, full test windows), after each protocol and again
at the end. `consistency.json` then records `n_matched` (15 on this
grid: 3 TimeFill pairs × 5 protocols). Every run, including thin, checks
that each method has its seed-pair rows on each protocol. A non-claim
run writes `{"ok": false, "skipped": true, "n_matched": ...}` so an old
`ok: true` cannot linger. A sample that does not fit in float16 stays
float32 in that prediction array.
`--smoke` refuses `artifacts/m9/bench`. The thin file's 64 windows and
`K = 8` cannot match `artifacts/m7_5/bench_grid/`. TimeFill's stored
point and its normalized MAE are the median of the float32 samples.
Metric tables are rewritten after each seed pair. Fit time goes to
`fit_times.json` and is not an impute-time column.

WP3 close: `py -3 scripts/run_m3_benchmark.py --config configs/bench_m9.yaml` exited 0 in 11 h 35 min. The three baselines were loaded from saved fits, not refit. `consistency.json` is `ok: true` with `n_matched` 15. All 15 TimeFill sample-seed-1 rows match `artifacts/m7_5/bench_grid/metrics_by_rate.csv`; the largest gap on MAE, RMSE, CRPS, both coverages, and `n_target_cells` is 1.9e-6. LOCF and linear at sample seed 1 match that file exactly. Every method has a row on every protocol, and `metrics_summary.csv` has `n_seeds` 9 for each baseline and 3 for TimeFill. `preds/` has 45 files. GBM MAE is 26.77 / 30.50 / 36.10 against the §1.1 means 26.68 / 30.11 / 35.75, inside the ~1 MAE band. Block 8 is 50.10 against 47.22, and linear on the same masks is 66.54 against 63.38 (ratios 0.753 and 0.745). Normalized block-8 GBM MAE is 0.2088 against the §1.1 figure 0.208, so the original-unit gap is the CO scale and the different block-mask draws already noted for linear in E4, not a GBM port error. `preds/mcar50_m2_s1.npz` stores `timefill_samples` as float32 because one CO draw is 120,341 at window 391, where the truth is about 4,700. It is the only value in that array past the float16 range. MAE uses the median, so the point metrics ignore it. WP4 should cast sample arrays to float32 when loading.

### WP4 — Paired statistics, per-feature and normalized headline (E5, E6)

- New `src/eval/paired.py`, working from the WP3 prediction files:
  - Per window, compute MAE and CRPS on its target cells for each method.
  - The paired difference `method − timefill` per window, then a **window
    bootstrap** (`n_boot = 2000`) for the mean difference and its 95% CI, per
    protocol and per feature. Pool the seed pairs by averaging per-window
    values across them before bootstrapping, so windows stay the unit.
  - Win rate: the fraction of windows where TimeFill has the lower MAE.
- Normalized aggregate: per-feature MAE / CRPS divided by the **M2 scaler
  std in original units** (fixed reference, so numbers compare across
  checkpoints and with the external evaluation), cell-weighted over features.
  Write the std vector used into the output metadata.
- Outputs: `artifacts/m9/bench/paired.csv`
  (protocol, feature|all, metric, method, mean_diff, ci_lo, ci_hi, win_rate, n_windows)
  and `artifacts/m9/bench/headline.csv`: one row per protocol × method with
  normalized MAE, normalized CRPS, coverage_90, and the pooled
  original-unit MAE.
- **Tests:** the bootstrap CI contains the true difference on synthetic data
  with a known shift (≥ 93 of 100 repeats); per-feature cell-weighted means
  reproduce the pooled metric; the std vector written equals the M2 scaler.
- **Done when:** for every protocol the paired table says whether TimeFill vs
  `gbm_resid` CIs exclude zero, for MAE and CRPS, overall and per feature.

WP4 close: `py -3 scripts/m9_paired.py --config configs/bench_m9.yaml` exited 0. `paired.csv` has 350 rows and `headline.csv` has 30. Every TimeFill vs `gbm_resid` interval excludes zero, for MAE and CRPS, overall and per feature. The difference is `gbm_resid − timefill`. Overall MAE gaps are 3.82, 3.79, 3.00, 8.81, and 14.51 on mcar10, mcar30, mcar50, block 8, and block 16. Pairing uses mask seeds at sample seed 1. The win rate is strict and uses that row's metric. `protocol` is the filename slug. The std vector is the M2 scaler, written to `headline_meta.json`; `normalized_std.json` is unchanged. A window with no targets is dropped, and a window that is empty on only some mask seeds is the mean of the seeds that have targets. The interval is the percentile interval of the resampled window means. `feature = all` stays the original-unit window mean. The normalized number is the headline, which is what keeps CO from dominating the claim. A `K = 1` method uses its stored float32 point as the single draw, because the saved sample is float16 and was breaking exact-match coverage. Residual and TimeFill coverage is still recomputed from the saved samples, so it can sit about 0.003 away from `metrics_summary.csv`. Point-method coverage is an exact-match rate. Paired rows weight windows equally and the headline weights cells, so neither copies `metrics_summary.csv`.

### WP5 — Literature-protocol run: BeijingAir in PyPOTS / TSI-Bench (E7)

Goal: one table where TimeFill, CSDI, SAITS, BRITS, linear, and LOCF are all
run **by us, in one harness, on the published BeijingAir protocol**, so the
comparison is direct rather than a ratio to linear.

- **Verify before coding.** Check the current PyPOTS / BenchPOTS /
  TSI-Bench docs for: the BeijingAir loader and preprocessing (132 features =
  12 stations × 11, 24 steps, splits, normalization), the missing patterns
  (point, subsequence, block) and their parameters, the metric definitions
  (MAE / MSE / MRE on normalized values), and the supported models'
  default hyper-parameters. Write the exact protocol into
  `docs/EVAL.md` § M9 before training anything. Do not rely on numbers or
  APIs quoted in this plan; they are from memory and secondary sources.
- **Data path:** `scripts/prepare_m9_beijingair.py` builds the PyPOTS dataset
  and writes it as `data/processed/m9_beijingair/` in the repo's tensor
  contract (`(B, T, F)`, mask `1 = observed`, sentinel 0.0) plus the
  protocol's held-out masks, so TimeFill and the PyPOTS models score the
  **same cells**.
- **TimeFill on F = 132:** new config `configs/real_m9_beijingair.yaml` from
  `real_m7_5.yaml` (`seq_len = 24`, `n_features = 132`, `tcn_v2`, no log1p
  unless the protocol's normalization allows it; state the choice). Train
  under `artifacts/m9/literature/timefill/`. If F = 132 makes the model or
  sampler too slow, record the cost; do not change the architecture inside M9.
- **Baselines in the same harness:** PyPOTS CSDI, SAITS, BRITS with their
  documented defaults (no tuning beyond what the docs or TSI-Bench used),
  plus linear and LOCF; GBM from WP1 if it scales to F = 132 (optional).
  Train each on the same train split; log versions and seeds.
- **Seeds:** 3 seeds for each trained model if compute allows, else 1 for
  CSDI / TimeFill and say so.
- **Scoring:** the protocol's own metrics (normalized MAE / MSE / MRE), and
  for the probabilistic models (TimeFill, CSDI) also CRPS and coverage_90 on
  the same cells.
- Outputs: `artifacts/m9/literature/results.csv` and
  `docs/m9_literature.md` with the table, the protocol, the compute used,
  and a column of published numbers **for reference only** (with citations),
  next to our own runs.
- **Tests:** the prepare script's shapes and mask conventions on a small
  slice; held-out cells are never visible to any method (assert the context
  masks); metric functions match PyPOTS's on a fixed toy array.
- **Done when:** the table exists with our runs of linear, CSDI and TimeFill
  at minimum, and our linear / CSDI numbers are within a reasonable distance of
  the published ones (or the gap is explained). **No win is claimed until it
  is measured here.**
- Compute: GPU strongly recommended (CSDI and TimeFill). This WP can run in
  parallel with WP3–WP4.

**WP5 decisions** (recorded here; the seed line is a deviation from the spec):

- Train and score only the Table 2 cell: point missing, rate 0.1.
  `subseq` and `block` are documented, not trained.
- CSDI and TimeFill point metrics are the mean of `K=50` draws.
- The spec allows one seed only for CSDI and TimeFill, and asks for 3
  seeds for the other methods when compute allows. SAITS and BRITS are
  cheap at about 850 train windows, so the results table is keyed by
  method and seed and those two should be run at seeds 0, 1, and 2.
  This code does not launch that GPU work. CSDI and TimeFill stay at
  one seed.
- CSDI width is the CSDI paper appendix (4 layers, 64 channels, 8 heads,
  embeddings 128 / 16 / 128) plus the PyPOTS constructor defaults. The
  TSI-Bench HPO file is not in this repo. The run records the parameter
  count next to the published 244,833.
- The check against published 0.112 is PyPOTS `Lerp` and `LOCF`
  (`lerp`, `locf_pypots`). Repo `linear` and `locf` fill window edges
  with the train mean, so they are separate rows.
- TimeFill train windows store the protocol context mask as the native
  mask, with the sentinel on hidden cells. Val and test native masks
  stay the dataset's own missingness. The trainer still draws its mixed
  masks on top of that. Scoring uses the protocol indicating mask, saved
  before the train alignment.
- Width 64 cannot represent 132 features: the output convolution maps
  64 channels to 132 values. That run's validation loss stalled near
  0.42, and its scored MAE is 1.373. That row stays out of
  `docs/m9_literature.md`. The width-64 checkpoint stays in
  `artifacts/m9/literature/timefill`.
- Deviation from "keep the architecture": same `tcn_v2` and the same
  trainer, only `hidden_channels` raised from 64 to 256 because 64 is
  below F = 132. A 5-epoch probe reached validation loss 0.435 while
  width 64 was at 0.800. The 200-epoch run used that schedule and wrote
  `artifacts/m9/literature/timefill_w256`. Scored with
  `--methods timefill --seed 0 --overwrite`: MAE 0.154, MSE 0.119,
  MRE 0.204, CRPS 0.116, coverage_90 0.766. No win is claimed.
- BRITS reference MAE is 0.127 (0.001). In Table 2, 0.142 (0.001) is
  Transformer.

WP5 close: BeijingAir, 10% point missing, one harness. `lerp` MAE 0.114
against published 0.112, and CSDI MAE 0.102 against 0.102. TimeFill at
`hidden_channels` 256 has MAE 0.154, CRPS 0.116, and coverage_90 0.766,
behind CSDI on MAE, CRPS, and coverage, and behind PyPOTS linear on MAE.
The width change is a deviation from keeping the architecture; the
width-64 MAE 1.373 stays on record. CSDI and TimeFill are one seed and
the mean of K=50. SAITS is 0.146 ± 0.001 and BRITS is 0.124 ± 0.001
over 3 seeds. No win is claimed. The table is `docs/m9_literature.md`.

### WP6 — Cost and quality trade-off (E8)

- `scripts/m9_cost_curve.py` on the Beijing test split, mask seed 0, sample
  seed 1, protocols MCAR 30% and block 8: TimeFill at
  `K ∈ {8, 20, 50}` × `solver_steps ∈ {20, 50, 100}`, plus linear, GBM,
  `gbm_resid`.
- Record per method: impute wall time per window (excluding compile, which is
  reported separately), fit time for baselines, MAE, CRPS, coverage_90, and the
  hardware (CPU model / GPU, JAX backend).
- Output `artifacts/m9/cost/cost_curve.csv` and a figure: CRPS vs seconds per
  window, log x-axis, one point per setting.
- **Done when:** the cheapest TimeFill setting that still beats `gbm_resid`
  on CRPS (if any) is named in the walkthrough. That is the honest latency
  story for M8 and for the app defaults (`K = 8`, 20 steps).

WP6 close: `py -3 scripts/m9_cost_curve.py --config configs/bench_m9.yaml --overwrite`
on an AMD Ryzen 9 8945HS (CPU only, JAX CPU backend) ran 3 h 22 min.
TimeFill at K=50, 100 steps took 2319 s on MCAR 30% and 2265 s on block 8
(M8: 2985 s and 2938 s, a different session, same clock). The cheapest
TimeFill setting that beats `gbm_resid` on CRPS on both protocols is K=8,
20 steps, the app default: MCAR 22.45 vs 23.06, block 8 32.11 vs 37.82, at
0.065-0.070 s per window. That uses CRPS with the spread averaged over
K(K-1) pairs, which removes the small-K penalty for random draws.
`gbm_resid`'s 50 fixed quantiles are already scored exactly, so its score
is unchanged (`artifacts/m9/cost/fair_crps.csv`, from
`py -3 scripts/m9_fair_crps.py --config configs/bench_m9.yaml`, about 16 min).
With the score used in
the M9 tables, K=8, 20 steps loses on MCAR (26.81), and the cheapest
setting that wins on both is K=8, 50 steps (22.21, 0.169 s per window).
This is one seed pair on the M7.5 checkpoint, not a WP4 paired interval.
The demo's M2 model was not timed. A calibrated 8-sample 90% interval
covers about 0.70 of outcomes, so the K=8 coverage_90 of about 0.81 is not
under-coverage.

### WP7 — Claims and docs

- `docs/m9_results.md` in the style of `docs/m7_5_results.md`, with a claim
  checklist (pass / fail / pending), for example:

  | Claim | Status | Notes |
  |---|---|---|
  | TimeFill MAE < GBM on every protocol, paired 95% CI excludes 0 | | |
  | TimeFill CRPS < `gbm_resid` on every protocol, paired CI excludes 0 | | |
  | Wins hold per feature (≥ 5 of 6 features per protocol) | | |
  | coverage_90 of TimeFill within 0.85–0.95, and of `gbm_resid` reported next to it | | |
  | Block-linear discrepancy explained (WP0) | | |
  | Literature protocol: TimeFill vs CSDI measured in one harness | | |
  | Cost curve reported with hardware | | |

- README **Evidence**: the headline table becomes normalized MAE / CRPS /
  coverage_90 for TimeFill, `gbm_resid`, linear, and LOCF, with the paired CI
  column; pooled original-unit numbers move below it with a one-line note
  that CO dominates them. Add the WP5 table (or a link to it) with its scope.
  Remove the sentence "no claim vs CSDI / BRITS / Transformer" only if WP5
  measured them; otherwise keep it.
- `docs/EVAL.md` § M9: the new methods, residual-bank rules, paired
  statistics, the literature protocol.
- Update `plan.md` § M9 status and the README **Future work** list.
- **Done when:** every claim in README points to a file under
  `artifacts/m9/` or an earlier frozen folder, and every failed claim is
  listed as failed.

### WP8 — Station robustness (E9, stretch)

- Leave-two-stations-out folds: 3 extra folds with different held-out test
  pairs (pick pairs that mix urban and suburban stations; write the list in
  the config). Each fold needs its own TimeFill train (~96 min of CPU each at
  M7.5 settings), GBM fit, and residual bank.
- Report the TimeFill − `gbm_resid` paired difference per fold. Only the sign
  and size across folds matter here; do not merge fold numbers into the
  claim table.
- Skip if compute is short; WP7 then lists this as an open limitation.

---

## 5. Suggested order and effort

| Order | WP | Size | Notes |
|---|---|---|---|
| 1 | WP0 | S | The block-linear answer may change a baseline; do it first |
| 2 | WP1 | M | |
| 3 | WP2 | S–M | |
| 4 | WP3 | L (compute) | ≈ 12 h CPU for TimeFill at 3 seed pairs |
| 5 | WP4 | M | Needs WP3 predictions |
| 6 | WP6 | S–M (compute) | Can run while WP4 is coded |
| — | WP5 | L (compute, GPU) | Parallel track after WP0; longest pole |
| 7 | WP7 | S | After WP3, WP4, WP6 (and WP5 if done) |
| 8 | WP8 | L (compute) | Stretch |

If time is short: WP0–WP4 + WP7 is a complete milestone (the Beijing claims
become paired and against a strong baseline). WP5 is what turns "strong
against our baselines" into "measured against the field"; it is worth doing
next even if it slips out of M9.

---

## 6. Exit criteria (Definition of Done)

1. `bench_m9.yaml` results on test for TimeFill, LOCF, linear,
   `linear_resid`, GBM, and `gbm_resid` on MCAR 10/30/50%, block 8 and block 16
   (extension), with seed mean ± std, per-feature, and normalized tables.
2. Paired window-bootstrap CIs for TimeFill vs every baseline, MAE and CRPS,
   overall and per feature.
3. WP0 audit written up; any baseline fix sits behind a legacy-default flag.
4. Cost curve with hardware noted.
5. `docs/m9_results.md` claim checklist filled honestly; README Evidence
   updated as in WP7.
6. All earlier claim artifacts (`artifacts/m2|m3|m7|m7_5|m8`) byte-identical
   to before M9; `pytest` green.
7. WP5: either the literature table exists, or `docs/m9_results.md` says
   plainly it was not run and why.

**Expectations (from the external evaluation; report either way):**
TimeFill beats `gbm_resid` by ~8–14% MAE and ~11–18% CRPS on every protocol.
If the paired CIs on the repo's own masks do not support that, the claim is
narrowed, not the protocol.

---

## 7. Workflow (ponytail + grok-build)

Same loop as `docs/workflow.md`, with grok-build in the implementer role:

1. **Branch** `m9/wp-<n>`.
2. **Plan (grok-build, no edits):**
   > Read WP\<n> in this walkthrough, plus §2 and §3. Don't edit
   > anything. Propose the changes file by file, the tests you'll add, and any
   > place where the spec is unclear or doesn't match the code.
3. **Plan review (ponytail):** give it the proposal, the WP section, and §2:
   > Does this meet the Done-when criteria and the ground rules? Anything
   > missing, risky, or touching files it shouldn't (especially frozen
   > artifacts or `src/` model code)?
   If they disagree, the spec decides; if the spec is silent, you decide and
   write it in `docs/milestone_9_walkthrough.md`.
4. **Tests first (grok-build):** implement only the agreed tests; show the
   new ones fail (or, for config-only changes, pass with legacy defaults).
   Commit `WP<n>: tests`.
5. **Implement (grok-build):** make the tests pass without weakening them.
   You run `pytest -q` and the thin bench yourself. Commit
   `WP<n>: implementation`.
6. **Diff review (Claude):** send the WP name, `pytest` output, and the list of
   changed files. For WP3 / WP5 / WP6, review the **result tables** instead of
   the code.
7. **Fix and close:** at most two review rounds; then 3–4 lines in the
   walkthrough (what changed, decisions, commands, numbers) and merge.

---

## 8. Out of scope for M9

- Any change to TimeFill's model, loss, training, or sampler (log findings
  for a later milestone).
- Gap-regime routing changes (M8 owns it; WP6 only supplies numbers).
- Hosted checkpoint and second domain (M9 tracks 1 and 2).
- Hyper-parameter tuning of baselines beyond the documented defaults in this
  plan and in the published protocol. A tuned-baseline comparison can be a
  follow-up; if done, both TimeFill and baselines get the same tuning budget.
- Irregular wall-clock time (still a documented limitation).
