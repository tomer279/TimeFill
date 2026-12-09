# Evaluation Contract (Phase 0 / Milestone 2)

This document freezes datasets, schema, splits, missingness protocols, metrics,
and the baseline list for TimeFill. M2 implements the real-data training path
against this contract; full baseline tables are deferred to **M3**.

The **M3 run contract** below freezes the report split, protocol grid, seeds,
and point-baseline metric policy. The feature list and mask rules in this
file stay as written for M2.

## Primary dataset (M2 exit criterion)

**Choice:** [Beijing Multi-Site Air-Quality Data Set](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
(UCI Machine Learning Repository; Zhang et al.).

**Rationale**
- Publicly downloadable CSV with no credential wall (PhysioNet ICU access is a
  friction risk for reproducible M2).
- Multivariate continuous features with **native missingness**, suitable for
  mask composition (`m_native * m_artificial`).
- Near-hourly sampling supports the M1/M2 contract: resample / bin to a
  **regular grid**, then fixed-length windows `(B, T, F)`.
- Aligns with plan.md "air-quality" option for M2 and with CSDI-style
  air-quality imputation setups in the literature.

**Secondary / deferred:** PhysioNet ICU-style series remain the healthcare story
dataset; not required for the M2 exit criterion.

**Local layout (WP1+; do not commit large dumps)**
- Raw cache: `data/raw/beijing_multisite/`
- Processed windows: `data/processed/m2/` (e.g. arrays + split indices)

### Fetch and prepare (WP1)

Do **not** commit the zip or full CSV dumps (see `.gitignore` for
`data/raw/` and `data/processed/`).

1. Download **PRSA2017_Data_20130301-20170228.zip** from the UCI page above
   (dataset id 501).
2. Unzip the per-site `PRSA_Data_*.csv` files into
   `data/raw/beijing_multisite/`.
3. From the repo root (after `pip install -e .`):

```bash
python scripts/prepare_m2_data.py --config configs/real_m2.yaml
```

This writes `data/processed/m2/windows.npz` with values / native masks /
entity ids and deterministic train/val/test indices
(`split_seed` / fractions from `configs/real_m2.yaml`). Unit tests use
tiny hermetic CSV fixtures and do **not** require network or the full
UCI download.

Loader contract: `src/data/real/` (hourly last-value-in-bin resample,
non-overlapping windows, `m_train = m_native * m_artificial`).

### Train and val impute (WP3–WP4)

After prepare (from the repo root):

```bash
python scripts/train_m2_real.py --config configs/real_m2.yaml
python scripts/run_m2_impute_val.py --config configs/real_m2.yaml \
    --ckpt artifacts/m2/checkpoints/best_score_net.eqx
```

- Checkpoint / scaler: `artifacts/m2/checkpoints/best_score_net.eqx`,
  `artifacts/m2/checkpoints/feature_scaler.npz`
- Val deliverables: `artifacts/m2/imputation_mean_bands.png`,
  `artifacts/m2/val_metrics.json` (and `.csv`)
- Full clone runbook + CPU smoke overrides: `README.md` (How to run (M2)).

## Schema

| Field | Required | Notes |
|---|---|---|
| `timestamp` | yes | Wall-clock datetime; after prep, windows live on a regular grid |
| `entity` / `id` | optional | Monitoring site id (e.g. station name); used for entity-aware splits |
| feature columns | yes | Frozen list below; continuous numeric |
| `mask` | yes | Same shape as values; `1` = observed, `0` = missing (`float32`) |

**Tensor contract (carried from M1):** values and masks `(B, T, F)`; missing cells
in `x` use sentinel `0.0`; never infer missingness from `nonzero(x)`.

### Frozen feature list (`F = 6`)

| Index | Name | Role |
|---|---|---|
| 0 | `PM2.5` | pollutant |
| 1 | `PM10` | pollutant |
| 2 | `SO2` | pollutant |
| 3 | `NO2` | pollutant |
| 4 | `CO` | pollutant |
| 5 | `O3` | pollutant |

Meteorology (`TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`, wind direction) is out of
the M2 primary feature set unless a later assumption explicitly expands `F`.

## Splits

- **Entity-aware preferred:** hold out entire station(s) and/or contiguous calendar
  blocks so the same physical window cannot appear in more than one split.
- Default M2 ratios (deterministic seed in config): train / val / test ≈
  **70% / 15% / 15%** of eligible windows after filtering.
- **No window leakage:** overlapping sliding windows that share timesteps must
  not cross the train–val or train–test cut; either non-overlapping windows or
  split **before** windowing on time/entity partitions.
- Artificial masks for metrics are drawn only on cells that are observed in the
  ground-truth window (`m_native == 1`).
- **M3 report split:** **test**. Validation is for M2 model selection and for
  M3 smoke/debug only (see M3 run contract).

## Missingness protocols

1. **Native missingness:** cells already missing in the source CSV
   (`m_native == 0`). Preserved through resampling (empty bins → missing).
2. **MCAR (artificial):** independently drop originally observed cells at rates
   **10% / 30% / 50%** (protocol rates for sensitivity / M3). Config default in
   `configs/real_m2.yaml` is `mask_rate: 0.2` for the main train / impute path.
3. **Contiguous block (artificial):** per `(window, feature)`, one contiguous
   gap of length `block_len` (M2 default `8`, same spirit as M1).
4. **Composition:** `m_train = m_native * m_artificial` (elementwise). Only
   originally observed cells can become imputation targets.
5. **Irregular wall-clock as SDE dynamics:** deferred; irregularity is handled by
   binning / resampling onto a regular grid before windowing (see `ASSUMPTIONS.md`).

## Metrics

Computed **only on artificially masked cells that had ground truth**
(`m_native == 1` and `m_artificial == 0`), unless noted.

| Metric | Role | M2 |
|---|---|---|
| MAE / RMSE | Point error of posterior mean | yes (lightweight on val) |
| CRPS | Probabilistic (ensemble from `K` samples) | yes (lightweight on val) |
| Coverage 50% / 90% | Calibration of central predictive intervals | yes (lightweight on val) |
| ACF / cross-corr error | Structure vs completed truth | optional; not required for M2 exit |

Reported MAE/RMSE / CRPS / coverage use **original (inverse-transformed) units**
via `FeatureScaler.inverse_transform` (`scripts/run_m2_impute_val.py`).

## Baselines (list only — run in M3)

Do **not** require baseline tables for M2 exit.

1. **LOCF** — last observation carried forward (per feature)
2. **Linear interpolation** — per feature along time
3. **Stronger baseline (time permitting)** — e.g. BRITS, a simple Transformer
   imputer, or a reimplementation-light CSDI-style discrete conditional diffusion

M3 required vs preferred status, and the point-baseline CRPS / coverage
policy, are locked under **M3 run contract**.

## M3 run contract

M3 reuses the M2 processed windows, checkpoint, and scaler. Training is not an
M3 exit criterion. Config: `configs/bench_m3.yaml`. Artifact root:
`artifacts/m3/`.

Tensor and mask conventions are unchanged: `x` and `m` shaped `(B, T, F)` with
`F = 6`; `m`: `1` = observed, `0` = missing; missing `x` cells are sentinel
`0.0`. Composition for scoring is `m_eval = m_native * m_artificial`. Metrics
run only on cells with `m_native == 1` and `m_artificial == 0`. DSM and the
reverse SDE stay in normalized space. Reported MAE / RMSE / CRPS / coverage
are in **original units** via `FeatureScaler.inverse_transform`.

### Report split

- **Final tables use the test partition** from M2 prepare
  (`data/processed/m2/`, `split_seed` and fractions from `configs/real_m2.yaml`).
- **Val is smoke / debug only** (CPU subset, checkpoint sanity). Val numbers
  are not the M3 comparison.
- Load `artifacts/m2/checkpoints/best_score_net.eqx` and
  `artifacts/m2/checkpoints/feature_scaler.npz`.

### Protocol grid

| Protocol | Settings | Required for M3 tables |
|---|---|---|
| MCAR | rates **0.10 / 0.30 / 0.50** on cells with `m_native == 1` | yes |
| Contiguous block | one gap per `(window, feature)`, `block_len` default **8** | optional |

The M2 train / impute default `mask_rate: 0.2` stays on the training path.
M3 sensitivity tables use the grid above. The same artificial masks are shared
across methods in one comparison.

### Seeds

Fixed in `configs/bench_m3.yaml` and logged on every artifact row:

| Field | Role |
|---|---|
| `seeds.mask` | Artificial-mask draw (MCAR and block) |
| `seeds.sample` | TimeFill reverse-SDE sampler |

### Point-baseline CRPS / coverage

LOCF and linear each emit one fill. **Locked policy:** treat that fill as a
degenerate ensemble with **`K = 1`**, so CRPS and coverage columns stay
populated next to TimeFill. Tables note that those methods are
non-probabilistic. With `K = 1`, CRPS reduces to absolute error of the point
fill, and a central interval has width 0 (coverage is the hit rate of that
point).

**Alternative (not used):** mark CRPS / coverage **N/A** for point methods and
compare those metrics for TimeFill only. Switching to N/A requires an edit to
this section and to the Milestone 3 section of `ASSUMPTIONS.md`.

TimeFill uses `sample.K_samples` (default 50) and `sample.solver_steps`
(default 100) from `configs/bench_m3.yaml`.

### Baselines (M3)

| Method | Status |
|---|---|
| LOCF | **required** |
| Linear interpolation | **required** |
| Stronger baseline (CSDI-style, BRITS, or a simple Transformer) | **deferred for v1** (absent from `methods`; compare vs LOCF / linear only) |

**Edge policy (LOCF / linear).** Fallback value is the **train-feature mean**
in original units: `FeatureScaler.mean[f]` from the saved M2 scaler (fit on
train cells with `m_native == 1`). The normalized mean is 0 and is not the
fallback. Baselines read the evaluation observation mask `m_eval`
(`1` = available context, `0` = to fill).

A **usable neighbor** depends on the method:

- **LOCF:** the latest earlier cell in the same window and feature with
  `m_eval == 1`. Carry that value forward. A leading run, and every cell of a
  feature with no observed cell in the window, has no usable neighbor and
  takes the train-feature mean. A trailing run after the last observation is
  LOCF (that observation is a usable neighbor).
- **Linear:** the nearest earlier and nearest later observed cells that
  bracket the gap. Interior gaps are linear interpolation on observed time
  indices. A leading gap, a trailing gap, and an all-missing feature have no
  bracketing pair and take the train-feature mean.

WP1 unit-tests this rule. Which array space the rest of the fill is computed
in (original units, or normalized then inverse-transformed) is chosen in the
benchmark runner (WP2). The reported edge value equals `FeatureScaler.mean[f]`.

### Still deferred

Irregular wall-clock time as first-class SDE dynamics stays deferred. M3 uses
the M2 regular grid plus masks. Streamlit product details are M4 (see below).
Portfolio polish (**M5**) is shipped in `README.md`. Stronger baseline
(CSDI / BRITS / Transformer) is deferred for v1.

## M4 demo note (product layer)

M4 is the Streamlit upload → impute → download path (`app/streamlit_app.py`).
It reuses this document’s frozen `F = 6` feature list and mask rules. Happy
path: pretrained M2 checkpoint + scaler
(`artifacts/m2/checkpoints/best_score_net.eqx`, `feature_scaler.npz`). Bundled
sample path and UI defaults live in `configs/app_m4.yaml` /
`ASSUMPTIONS.md` (Milestone 4). Upload columns must match the frozen names
exactly (no silent remaps). **On-the-fly fine-tune is deferred for v1**
(pretrained only). Full M3 tables stay in `scripts/run_m3_benchmark.py`; any
in-app “eval” is a small smoke slice only. Irregular wall-clock as first-class
SDE dynamics remains deferred (timestamps for resample / display only).

Post-v1 **M7** adds capped upload-adapt (scratch / fine-tune-when-compatible);
that is **not** the v1 M4 happy path and is **not** an M3 claim expansion
(see § M7 upload-adapt smoke).

## M6 flexible ingest (does not expand this contract)

Post-v1 **schema-flexible ingest** (`ASSUMPTIONS.md` Milestone 6;
`docs/milestone_6_walkthrough.md`) accepts non-Beijing multivariate CSVs for
**validate → window → schema / missingness preview** (Streamlit and/or
`scripts/preview_ingest_m6.py`). That path:

- Does **not** change the frozen Beijing `F = 6` feature list, splits,
  missingness protocols, or metrics above.
- Must **not** merge flexible-ingest demos into M3 Beijing claim tables
  (`artifacts/m3/`, `docs/m3_failure_notes.md`, or README Evidence).
- Does **not** claim that arbitrary CSVs can be imputed with the M2 Beijing
  checkpoint. Flexible-schema **impute** needs a compatible checkpoint /
  scaler or **M7** train-on-upload.

## M7 upload-adapt smoke (does not expand this contract)

Post-v1 **train-on-upload / adapt** (`ASSUMPTIONS.md` Milestone 7;
`docs/milestone_7_walkthrough.md`) may print optional MAE / RMSE / CRPS /
coverage on **artificial gaps** on a **held-out window split of that upload**
(default MCAR **0.30**, train fraction **0.80**, file-local only). That path:

- Does **not** change the frozen Beijing `F = 6` feature list, splits,
  missingness protocols, or metrics above.
- Must **not** merge upload-adapt smoke CSVs / numbers into M3 Beijing claim
  tables (`artifacts/m3/`, `docs/m3_failure_notes.md`, or README Evidence).
- Does **not** advertise a universal / cross-dataset imputer from one-file
  adapt. Session artifacts live under `artifacts/m7/<run_id>/` and must
  **not** overwrite `artifacts/m2/checkpoints/*`.
- Exact Beijing pretrained demo (M4 / M2 weights) remains a separate path.

## M7.5 re-benchmark (does not rewrite M3 tables)

Post-v1 **M7.5** trains `configs/real_m7_5.yaml` and reports under
`artifacts/m7_5/`. Claim write-up: `docs/m7_5_results.md`.

- **Does not** replace or edit `artifacts/m3/` or `docs/m3_failure_notes.md`.
- Same Beijing `F=6` schema, test split, and MCAR 10/30/50% + block 8 grid as
  M3; block 16 is an **extension** row only.
- Claim bench: `configs/bench_m7_5.yaml` → `artifacts/m7_5/bench_grid/`
  (3×3 seed pairs, `K_samples=50`, `solver_steps=100`,
  `point_estimate=median`). Source of truth for mean ± std:
  `metrics_summary.csv` (`n_seeds=9`).
- Thin single-seed smoke: `configs/bench_m7_5_thin.yaml` →
  `artifacts/m7_5/bench/` (historical; does not overwrite `bench_grid/`).
- **Exit criterion 3 met** (2026-11-27): ≥3 mask seeds with mean ± std
  (`docs/m7_5_results.md`).
- Ablation (`artifacts/m7_5/ablation.csv`): rows 1, 2, 3, 6 only; short-train
  MAE rows are not WP effect-size evidence; WP2 train-hygiene (clip/grad)
  on the matched short budget is the fair row-2→3 compare.
- README Evidence may cite M7.5 numbers only from `docs/m7_5_results.md`.

## M9 evidence expansion (does not rewrite M3 or M7.5 tables)

Post-v1 **M9** adds stronger baselines and paired summaries under
`artifacts/m9/`. Config: `configs/bench_m9.yaml` (thin smoke:
`configs/bench_m9_thin.yaml`). The Beijing schema, test split, and MCAR
10/30/50% + block 8 / 16 grid stay as in M7.5. `real_config` stays
`configs/real_m7_5.yaml`.

- Does **not** replace `artifacts/m3/`, `artifacts/m7_5/`, or the M3 / M7.5
  write-ups.
- New method names (`linear_resid`, `gbm`, `gbm_resid`) are opt-in on the
  M9 configs. `scripts/run_m3_benchmark.py` runs them from those files.
- Block-linear audit: `docs/milestone_9_walkthrough.md` (WP0). The repo
  linear fill matches the external reference on one shared mask.
- Claim numbers and the checklist wait for `docs/m9_results.md` (WP7).

### Literature protocol (WP5)

One published BeijingAir setting, scored in one harness. Source of the
loader: BenchPOTS `preprocess_beijing_air_quality` (PyPOTS 2.1 docs).
Source of the reference numbers: Du et al., arXiv:2406.12747v2, Table 2
and the BeijingAir detail table. 10% point missing only. Subsequence and
block are loader patterns (`point`, `subseq`, `block`) and are not trained.

- 12 stations × 11 numeric columns (`wd` dropped) = 132 features.
  Windows are length 24. The loader calls `sliding_window(X, n_steps)`
  with no stride argument, so the window step is the loader default
  (non-overlapping when that default equals `n_steps`).
- Month split: first 28 months train, next 10 validation, the rest test.
- Normalization is a train `StandardScaler` (z-score). No log1p.
  If that scaler rejects the dataset's own NaNs, prepare refits with
  `nanmean` / `nanstd` (`ddof=0`) and leaves those NaNs missing. The
  note is `docs/m9_literature_protocol.json`.
- Artificial missingness is applied after scaling. Scored cells are
  native-observed and hidden in `X` (NaN in `X`, finite in `X_ori`).
  An observed z-score of 0 stays a number. Mask `1` means observed.
  Missing stored values are the sentinel `0.0`.
- MAE / MSE / MRE match `pypots.nn.functional.calc_mae`, `calc_mse`, and
  `calc_mre` (masked sum, denominator `+ 1e-12`). For CSDI and TimeFill
  the point metrics use the mean of `K=50` samples. CRPS and
  `coverage_90` use those same cells.
- Reference, BeijingAir, 10% point, normalized MAE / MSE / MRE:
  linear 0.112 / 0.114 / 0.149; LOCF 0.188 / 0.243 / 0.250;
  CSDI 0.102 (0.010) / 0.507 (0.235) / 0.135 (0.014);
  BRITS 0.127 (0.001) / 0.101 (0.002) / 0.169 (0.001);
  SAITS 0.155 (0.004) / 0.124 (0.004) / 0.206 (0.005).
  Published parameter counts: CSDI 244,833, SAITS 7,153,808, BRITS 3,598,496.
- Our CSDI / SAITS / BRITS widths are the fallback in
  `scripts/run_m9_literature.py` (CSDI paper appendix and the PyPOTS
  quick-start). They are not the TSI-Bench HPO file. The spec allows
  one seed only for CSDI and TimeFill; SAITS and BRITS should be run
  at seeds 0, 1, and 2. The table is keyed by method and seed.
  Decisions are in `docs/milestone_9_walkthrough.md` (WP5 decisions).
- Repo `linear` / `locf` fill window-edge gaps with the train mean.
  PyPOTS `Lerp` / `LOCF` (`lerp`, `locf_pypots`) back-fill and
  forward-fill them. The published 0.112 check is `lerp`.
- TimeFill train windows store the protocol context mask as the native
  mask, with the sentinel on hidden cells. Val and test native masks
  stay the dataset's own missingness. Scoring uses the protocol masks,
  after the checkpoint scaler's forward and inverse. Each row records
  its device. The run note in `docs/m9_literature_run.json` describes
  the last process. No win is claimed from this section.

## Out of scope here

- Implementing the benchmark runner and baseline code (later M3 work packages;
  the report contract is **M3 run contract** above)
- Portfolio README rewrite (**M5**) — **shipped**; see `README.md`
- M4 Streamlit UI lives under `app/` (schema contract above); not redefined here

**Portfolio summary (after M5):** narrative metrics and demo pointers live in
`README.md`; this file remains the evaluation / schema contract.
