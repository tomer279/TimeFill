# Milestone 1 Assumptions

This document locks the data and modeling contracts for M1 (toy path).
Later milestones may relax these assumptions; they must not be changed silently
inside M1.

## Windowing

- Series are represented as **fixed-length windows** on a **regular time grid**.
- Default window length: `T = seq_len = 64`.
- Grid spacing is uniform (`Δt` constant). Irregular wall-clock timestamps are
  out of scope for M1; time may be treated as integer indices `0 … T-1`.
- Batch tensor layout is always `(B, T, F)` for values and masks.

## Features

- Number of channels `F = n_features` is small: `F ∈ {1, 2, 3}` for M1.
- Toy generators live in `src/data/synthetic.py`:
  - **Sine:** feature `f` has `f+1` cycles per window, phase `2π f / F`,
    plus small i.i.d. Gaussian noise (default std `0.05`).
  - **AR:** diagonal VAR(1) / AR(1) with `A = a I` (default `a = 0.8`) and
    Gaussian innovations (default std `0.1`).

## Mask convention

- Mask tensor `m` has the same shape as values `x`: `(B, T, F)`.
- `m[..., ] == 1` means **observed** (conditioning context).
- `m[..., ] == 0` means **missing** (imputation target).
- Mask dtype is floating (`float32`) so it can be concatenated with model inputs.

## Missing value sentinel

- Observed entries keep their true values inside `x`.
- Missing entries in `x` are stored as the sentinel **`0.0`**
  (`MISSING_VALUE_SENTINEL` in `src/data/schema.py`).
- Downstream code must use `m`, not “nonzero in `x`”, to detect missingness,
  because a true observed zero is allowed.

## Missingness protocols (M1)

- **MCAR random:** drop entries independently at rate `mask_rate`.
- **Contiguous block:** for each `(batch, feature)`, drop one contiguous
  time span of length `block_len` with a uniformly random start index
  (`src/data/masking.py`).
- Mask APIs return `(x_obs, m)` where observed cells are unchanged and
  missing cells are the sentinel `0.0`.
- WP1 mask comparison figure path:
  `artifacts/m1/mask_random_vs_block.png`
  (via `scripts/plot_m1_masks.py` / `save_mask_comparison`).
- Training / evaluation treat masked cells as targets; the score network still
  **sees observed context** via `(x * m, m)`-style conditioning (CSDI-style).

## Loss focus

- Denoising score matching (DSM) loss is computed **primarily on masked /
  target cells** (`m == 0`).
- **M1 / WP4 choice:** observed cells (`m == 1`) receive **zero** loss weight.
  Config key `train.obs_loss_weight` defaults to `0.0`. A positive value would
  add a light auxiliary DSM term on observed cells; that is disabled for M1.
- Training artifacts (WP4):
  - checkpoints: `artifacts/m1/checkpoints/` (best val loss)
  - loss CSV / plot: `artifacts/m1/loss_curves.csv`, `artifacts/m1/loss_curves.png`
  - val snapshot stub (until WP5 reverse impute): `artifacts/m1/val_snapshots/`

## Diffusion / training (config keys)

- VP-SDE uses linear `β(t)` between `beta_min` and `beta_max` over diffusion
  horizon `T_diff` (implemented in WP2: `src/sde/vp_sde.py`).
- Closed-form marginal: `x_t = mean(x0, t) + std(t) * eps` with
  `std^2 → 1` as `t → T_diff` (variance-preserving).
- WP2 forward-noising figure path:
  `artifacts/m1/forward_noising.png`
  (via `scripts/plot_m1_forward.py` / `save_forward_noising`).
- Training uses `lr`, `epochs`, AdamW `weight_decay`, `t_eps`, mask mode,
  logging / checkpoint knobs (WP4: `src/train/`).
- Sampling uses `K_samples` posterior draws and `solver_steps` reverse steps (WP5).

## Reverse SDE imputation (WP5)

- Implementation: `src/sample/reverse_sde.py` via Diffrax `diffeqsolve` +
  `Euler` (Euler–Maruyama) and `VirtualBrownianTree`.
- Time coordinate: integrate forward in `τ = T_diff - t` from `τ=0` to
  `τ = T_diff - t_eps`, with drift `dY/dτ = -VPSDE.reverse_drift(...)`.
- **Noise init (default `missing_only`):** at `t = T_diff`, missing cells
  (`m == 0`) are i.i.d. `N(0, 1)`; observed cells (`m == 1`) are set to the
  data values in `observations`. Alternative `full`: entire window is
  `N(0, 1)` (still ends with hard observation replacement).
- **Observation replacement (M1):** during the solve, drift and diffusion are
  multiplied by `(1 - m)` so observed coordinates stay fixed; after the solve,
  observed cells are hard-replaced with `observations` again. Continuous
  conditioning also uses the score net inputs `(mask, x_obs)`.
- Public API: `ReverseSDEImputer.impute(observations, mask, timestamps, key,
  k_samples) -> samples, mean, quantiles` with model/SDE/solver bundled in
  `ImputeContext`. `timestamps` may be grid indices `0 … T-1` and are not used
  in the M1 dynamics.
- Outputs: `samples` is `(B, K, T, F)` (or `(K, T, F)` if unbatched);
  `mean` matches the data layout; `quantiles` has trailing axis size 2
  (default 10% / 90%).

## Lightweight evaluation (WP6)

- Metrics are computed **only on masked / target cells** (`m == 0`) against
  known synthetic ground truth:
  - point: MAE / RMSE of the posterior mean
  - probabilistic: empirical ensemble CRPS from `K` samples
  - calibration (optional): empirical coverage of central 50% / 90% intervals
- End-to-end runner: `scripts/run_m1_toy.py` (config `configs/toy_m1.yaml`).
- WP6 figures under `artifacts/m1/`:
  - `forward_noising.png`
  - `mask_random_vs_block.png`
  - `imputation_mean_bands.png`
- LOCF / linear baseline tables remain **out of scope** until M3.

## Out of scope for M1

- PhysioNet / real CSV loaders
- Streamlit app
- LOCF / linear baseline comparison tables

---

# Milestone 2 Assumptions

This section extends M1 for real-data training. M1 contracts above remain in
force unless an item below explicitly overrides them for the M2 path.

## Primary dataset and features

- **Primary dataset:** UCI Beijing Multi-Site Air-Quality (see `docs/EVAL.md`).
- Feature count **`F = 6`**: `PM2.5`, `PM10`, `SO2`, `NO2`, `CO`, `O3`.
- Optional entity field: monitoring **site id** for entity-aware splits.
- PhysioNet ICU-style data is **not** required for the M2 exit criterion.

## Windowing after resample / binning

- Raw rows may be irregular or gappy in wall-clock time.
- **Resample / bin** onto a regular hourly (or config-chosen) grid before
  windowing: last-value-in-bin when present; empty bin → native missing
  (`m_native = 0`, value sentinel `0.0`).
- After resampling, series are **fixed-length windows** on that regular grid
  with default **`T = seq_len = 64`** (same default as M1 unless
  `configs/real_m2.yaml` overrides).
- Batch layout remains **`(B, T, F)`** for values and masks.
- Grid indices `0 … T-1` may be passed as `timestamps` to the imputer; they are
  not used as first-class irregular SDE dynamics in M2.

## Mask composition

- **`m_native`:** observed vs missing from the source after resampling.
- **`m_artificial`:** MCAR or contiguous-block masks from M1 APIs, applied only
  where `m_native == 1`.
- **Training / eval mask:** `m_train = m_native * m_artificial` (elementwise).
  Only originally observed cells can be held out as targets.
- Mask convention unchanged: `1` = observed, `0` = missing; `float32`.
- Missing cells in `x` remain sentinel **`0.0`**; never infer missingness from
  nonzero values in `x`.

## Normalization

- Per-feature standardization (or robust scaling) is fit on **train-split
  observed cells only** (`m_native == 1` within train windows).
- Val / test use train statistics; scaler stats are stored with checkpoints under
  `artifacts/m2/`.
- **WP2 path:** `artifacts/m2/checkpoints/feature_scaler.npz`
  (same directory as `best_score_net.eqx`; see `src/data/normalize.py`).
- DSM / SDE training runs in normalized space; reported MAE/RMSE prefer
  original units after inverse transform (`docs/EVAL.md`).
- Missing cells stay sentinel `0.0` under transform / inverse_transform and
  never enter fit statistics.

## Loss and model reuse

- DSM remains primarily on target cells (`m == 0`); `train.obs_loss_weight`
  default **`0.0`** unless deliberately enabled and documented.
- **M2 weighting detail:** DSM reduction uses
  `artificial_target_mask` (natively observed ∧ artificially missing).
  Natively missing cells are **not** scored even though `m_train == 0`
  there (no ground truth).
- Reuse M1 **VP-SDE** and Diffrax **reverse imputer** APIs; adapt `F` and
  normalization only.

## Artifacts

- M2 artifact root: **`artifacts/m2/`**
  - `checkpoints/`
  - `loss_curves.csv` / `loss_curves.png`
  - `val_snapshots/`
- WP4 val impute (from checkpoint alone):
  - `imputation_mean_bands.png` — mean ± bands in **original units**
  - `val_metrics.json` / `val_metrics.csv` — MAE / RMSE / CRPS /
    coverage_50 / coverage_90 on **artificial targets with GT** only
- Large raw / processed data live under `data/raw/` and `data/processed/` and
  are gitignored.

## Irregular time (status)

- **Deferred:** irregular wall-clock as first-class SDE dynamics is **not**
  promoted in M2.
- Irregularity is handled only via resample / bin → regular windows + masks.
- Do not advertise irregular-time dynamics as a completed M2 differentiator.

## Out of scope for M2

- LOCF / linear / CSDI baseline tables (**M3**)
- Streamlit app (**M4**)
- Portfolio polish / full README rewrite (**M5**) — **shipped**; see
  Milestone 5 below
- Breaking or regressing the M1 toy path (`configs/toy_m1.yaml`,
  `scripts/run_m1_toy.py`)

---

# Milestone 3 Assumptions

This section extends M1 and M2 for the benchmark. M1 and M2 contracts above
remain in force. M3 does not redefine training, tensor layout, or mask
conventions.

## Carry-forward (unchanged)

- **Dataset:** UCI Beijing Multi-Site Air-Quality. **`F = 6`:** `PM2.5`,
  `PM10`, `SO2`, `NO2`, `CO`, `O3` (same order as `docs/EVAL.md`).
- Values and masks `(B, T, F)`; `1` = observed, `0` = missing; missing `x`
  cells are sentinel `0.0`.
- `m_eval = m_native * m_artificial`. Metrics only where `m_native == 1` and
  `m_artificial == 0`.
- DSM / reverse SDE in normalized space. Reported MAE / RMSE / CRPS / coverage
  in original units via `FeatureScaler.inverse_transform`.
- Reuse M2 processed windows (`data/processed/m2/`), checkpoint, and scaler.
  Training is not an M3 exit criterion.

## Report split, protocol grid, seeds

- **Report split: test.** Val is smoke / debug only and is not the comparison
  table.
- **Protocol grid:** MCAR rates **0.10 / 0.30 / 0.50** (required). Optional
  contiguous block with **`block_len` default 8**.
- **Seeds** in `configs/bench_m3.yaml`, logged in artifacts:
  - `seeds.mask` — artificial mask (default `0`)
  - `seeds.sample` — TimeFill sampler (default `1`)
- One comparison shares the same artificial masks across methods.

## Point-baseline probabilistic metrics

- LOCF and linear are single fills. **Locked policy:** degenerate ensemble
  **`K = 1`** so CRPS and coverage stay in the table. Record in the table that
  those methods are non-probabilistic (`K = 1` CRPS is absolute error; interval
  width is 0).
- Alternative not selected: CRPS / coverage **N/A** for point methods.
- TimeFill keeps multi-sample `K` from `sample.K_samples`.

## LOCF / linear edge policy

- Fallback is the **train-feature mean in original units**,
  `FeatureScaler.mean[f]` on the saved M2 scaler. The normalized mean (0) is
  not the fallback.
- Context mask is `m_eval`.
- **LOCF usable neighbor:** latest earlier observed cell in that window and
  feature. Otherwise (leading gap, or feature all missing) use the
  train-feature mean. Trailing cells after the last observation are carried
  forward.
- **Linear usable neighbors:** an earlier observed cell and a later observed
  cell that bracket the gap. Interior gaps are interpolated. Leading gaps,
  trailing gaps, and all-missing features use the train-feature mean.
- The reported edge value equals that original-unit mean.
- **WP2 fill space (locked):** LOCF / linear run in **original units** on
  inverse-transformed context windows under `m_eval`. TimeFill remains
  normalized for reverse SDE; all reported metrics stay in original units.

## Artifacts

- M3 artifact root: **`artifacts/m3/`**
- Config skeleton: `configs/bench_m3.yaml` (paths to M2 `processed_dir`,
  checkpoint, and scaler).

## Stronger baseline

- CSDI-style, BRITS, or a simple Transformer imputer is **deferred for v1**
  (not in `methods` / `metrics_by_rate.*`). M3 compares TimeFill to LOCF and
  linear only; VP-SDE + Diffrax remains the primary method.
- Required methods: **TimeFill, LOCF, linear**.

## Irregular time (status)

- **Deferred:** irregular wall-clock as first-class SDE dynamics is not
  promoted in M3. Regular grid + masks only, same as M2.

## Out of scope for M3

- Streamlit app (**M4**)
- Portfolio polish beyond an M3 runbook (**M5**) — **shipped**; see
  Milestone 5 below
- Redefining M2 training as an exit criterion
- Changing `F`, the sentinel, or metric-cell composition

---

# Milestone 4 Assumptions

This section extends M1–M3 for the Streamlit product layer (Phase 5). M1–M3
contracts above remain in force. M4 does not redefine `F`, the sentinel, the
mask alphabet, or training.

## Carry-forward (unchanged)

- **Dataset / pretrained path:** UCI Beijing Multi-Site Air-Quality. **`F = 6`**
  in order `PM2.5`, `PM10`, `SO2`, `NO2`, `CO`, `O3` (same as `docs/EVAL.md`).
- Values and masks `(B, T, F)`; default **`T = seq_len = 64`**; `1` = observed,
  `0` = missing; missing `x` cells are sentinel `0.0`. Never infer missingness
  from nonzero values in `x`.
- DSM / reverse SDE in **normalized** space via saved `FeatureScaler`.
  Displayed and downloaded values are in **original units** after
  `inverse_transform`.
- Reuse M2 checkpoint + scaler:
  `artifacts/m2/checkpoints/best_score_net.eqx`,
  `artifacts/m2/checkpoints/feature_scaler.npz`.
- TimeFill imputer: existing `src/sample` reverse-SDE impute API (multi-sample
  mean ± bands). Observed cells stay conditioning context.

## Happy path (pretrained only)

- Default UX loads the M2 checkpoint + scaler and completes on the bundled
  sample without training.
- **On-the-fly fine-tune is deferred for v1** (not the happy path). Shipping it
  later requires an explicit ASSUMPTIONS unlock and an opt-in UI toggle; it
  must not block the pretrained demo.

## Bundled sample and upload schema

- Bundled demo CSV lives under **`app/sample_data/`** (config key
  `data.sample_csv`). The file may be a stub path until WP1 ships the slice.
- **Required columns:** frozen feature names in EVAL order
  (`PM2.5`, `PM10`, `SO2`, `NO2`, `CO`, `O3`). Exact names; **reject** missing
  required columns and **do not silently remap** aliases.
- **`timestamp`:** recommended (wall-clock for resample / display). If absent,
  treat rows as already ordered on a regular grid index `0 … N-1`.
- **`entity` / `site`:** optional; used for grouping / display only in M4.
- Native NaNs / empty cells → `m_native = 0`, value sentinel `0.0`.

## Window / length policy

- After optional hourly last-value-in-bin resample (same spirit as M2 prep),
  build **non-overlapping** windows of length `T = seq_len` (default 64).
- **Shorter than `T`:** single window, **right-pad** with sentinel `0.0` and
  `m = 0` on padded steps (padded cells are never imputation targets with GT).
- **Longer than `T`:** emit consecutive non-overlapping windows; a trailing
  remainder shorter than `T` is right-padded as above.
- Cap processed windows with `smoke.max_windows` (UI latency guard). Document
  the effective count in session / download metadata when practical.

## Demo corruption

- Sidebar may apply optional artificial **MCAR** or **contiguous block** masks
  on otherwise observed demo cells.
- Compose **`m = m_native * m_artificial`** (elementwise), same as M2/M3 eval.
  Only natively observed cells can become demo targets.

## UI defaults (latency-first)

Locked in `configs/app_m4.yaml` (smaller than the M3 report settings):

| Knob | M4 default | M3 report (`bench_m3.yaml`) |
|---|---|---|
| `sample.K_samples` | **8** | 50 |
| `sample.solver_steps` | **20** | 100 |
| `seeds.mask` | **0** | 0 |
| `seeds.sample` | **1** | 1 |

Raising `K` / steps toward M3 values is allowed in the sidebar for quality;
defaults stay latency-first so the pretrained demo finishes in a few minutes.

## Downloads

- **Required:** mean-fill CSV in **original units**. Observed cells
  (`m == 1` after composition used for the run) are preserved; targets filled
  with the posterior mean.
- **Optional:** multi-sample long format
  (`sample_id`, time, feature, value) in original units.

## Demo-eval button

- **Shipped (smoke only):** the Streamlit “Run evaluation on demo dataset”
  control runs a tiny MCAR slice via `app/demo_eval_smoke.py`, reusing
  `ImputationEvaluator` / `metric_observation_mask`. Caps live under
  `smoke.*` in `configs/app_m4.yaml`.
- The full M3 protocol grid stays in `scripts/run_m3_benchmark.py`. UI metrics
  must be labeled as a smoke / demo slice, not the report table.

## Artifacts

- App config: **`configs/app_m4.yaml`** (M2 checkpoint / scaler, sample CSV,
  UI defaults, seeds, smoke caps).
- Optional runtime outputs: **`artifacts/m4/`** (e.g. persisted demo-eval
  slice). Not required for the happy path.
- Launch (WP3+): `streamlit run app/streamlit_app.py`

## Irregular time (status)

- **Deferred:** irregular wall-clock as first-class SDE dynamics is **not**
  promoted in M4. Timestamps may be used for resample / display only; dynamics
  remain regular grid + masks.

## Out of scope for M4

- Portfolio polish / full README rewrite (**M5**) — **shipped**; see
  Milestone 5 below
- Full M3 benchmark grid inside the app
- Retraining / fine-tune as the happy path
- Redefining `F`, the sentinel, or the mask alphabet
- Breaking or regressing M1–M3 contracts
- Replacing the project with a CSDI port
- Advertising irregular-time SDE dynamics as completed

---

# Milestone 5 Assumptions (v1 portfolio)

This section locks the **v1 portfolio / README surface** for Milestone 5.
M1–M4 contracts above remain in force. M5 does **not** redefine `F`, the
sentinel, the mask alphabet, training, the M3 report protocol, or the M4
Streamlit happy path.

## Portfolio surface

- **README.md** is the portfolio front door: narrative problem → method →
  evidence → demo → reproduce → assumptions / limits → citations.
- **Contracts stay here and in `docs/EVAL.md`** (and walkthroughs). Do not
  move tensor / mask / metric-cell rules into README prose as the source of
  truth.
- Product name: **TimeFill**. License: **MIT** (`LICENSE.txt`).
- **North star vs v1:** README may state a universal train-on-upload +
  gap-regime routing product goal as **post-v1**. v1 claim scope stays
  Beijing `F=6` pretrained path + LOCF/linear evidence only — do not advertise
  train-on-arbitrary-CSV or gap specialists as shipped.

## Metrics source of truth

- Portfolio numbers must come from:
  - `docs/m3_failure_notes.md` (preferred narrative + claim checklist), and/or
  - `artifacts/m3/metrics_by_rate.csv` (and `.json`) produced by
    `scripts/run_m3_benchmark.py` on the **test** split.
- Do **not** invent metrics in README. If local `artifacts/m3/` is missing,
  point to `docs/m3_failure_notes.md` only.
- Large binary / panel dumps under `artifacts/m3/panels/` are **local only**
  (do not commit large artifacts).

## Claim discipline (v1)

- Compare and claim wins **vs LOCF and linear only** (M3 required methods).
- **No CSDI / BRITS / Transformer win claim** — stronger baseline remains
  **deferred for v1** (same as M3 / `docs/EVAL.md`).
- **Irregular-time as first-class SDE dynamics is deferred for v1.** State
  this next to the method wedge in README, not only in fine print. v1 uses
  resample / bin → regular grid + masks (M2–M4).
- PhysioNet ICU-style data is **motivation / future only** for v1 — do **not**
  claim PhysioNet was run for the shipped portfolio.
- Prefer the locked summary from `docs/m3_failure_notes.md`: TimeFill is the
  better **probabilistic** imputer vs LOCF / linear (CRPS + coverage); point
  MAE is competitive and wins on block gaps; it does not dominate linear on
  easy short-gap MCAR.

## Target README TOC (M5)

Hero → problem → method (short) → evidence → demo → reproduce →
assumptions / limits → citations.

Evidence presentation (later WPs; not a full rewrite in WP0):

- Inline: **summary claim** + a **compact highlight** (recommend block
  `block_len=8` and/or MCAR 50% CRPS / coverage rows) **or** a small table
  subset.
- Full grid + shortfalls: link to `docs/m3_failure_notes.md` (and optionally
  `artifacts/m3/metrics_by_rate.csv` for local repro).

## Asset inventory (portfolio)

| Asset | Role |
|---|---|
| `docs/m3_failure_notes.md` | Claim checklist, full results table, win/lose notes |
| `artifacts/m3/metrics_by_rate.csv` | Machine-readable metrics (local / gitignored) |
| `artifacts/m3/panels/` | Qualitative panels (local; do not commit large dumps) |
| `streamlit run app/streamlit_app.py` | M4 demo entrypoint |
| `docs/EVAL.md` | Frozen eval / schema / M3 run contract |
| `ASSUMPTIONS.md` | Tensor / mask / milestone contracts (this file) |

## Required Limitations themes (eventual README)

README Limitations (later WP) must cover at least:

1. Regular-grid windows after resample; irregular wall-clock SDE dynamics deferred.
2. Comparison scope: LOCF / linear only; no stronger baseline in v1.
3. MAE shortfalls vs linear on easy short-gap MCAR (honest M3 notes).
4. Compute / latency: sampler `K` and solver steps; M4 UI caps vs M3 report settings.
5. Domain: Beijing air-quality `F = 6` pretrained path; schema not silently remapped.
6. PhysioNet / healthcare irregular story not part of the v1 evidence run.

## Banned phrases / overclaims (v1 README and portfolio copy)

Do **not** use language that asserts or implies:

- “irregular-time SDE complete” / “first-class irregular-time dynamics shipped”
- “beats CSDI” / “outperforms CSDI” / “better than CSDI / BRITS / Transformer”
- “SOTA on PhysioNet” / “PhysioNet results” / “evaluated on PhysioNet” (v1)
- “first ever score-based / diffusion imputer”
- “calibrated uncertainty” without tying to reported coverage (and M3 notes)
- “production-ready” / “deployed at scale” (v1 is a research + demo portfolio)

Allowed framing examples: “CSDI-style conditional imputation objective”;
“continuous-time VP-SDE + Diffrax wedge”; “irregular-time **deferred for v1**”;
“vs LOCF / linear on the M3 test protocols.”

## Out of scope for M5

- Stretch goals from `plan.md` (true irregular-time Neural SDE encoder–decoder,
  block-gap curriculum, constrained imputation, privacy / memorization checks).
- Redefining `F`, the missing-value sentinel, or mask composition.
- New training runs or changing M2/M3 report defaults as an M5 exit criterion.
- Regressing the M4 Streamlit app or the M3 benchmark path.
- M5 closure is docs-only (citations, hygiene, exit checklist); no new `src/`.

---

# Milestone 6 Assumptions (schema-flexible ingest)

This section extends M1–M5 for **post-v1 schema-flexible ingest**. M1–M5
contracts above remain in force. M6 does **not** redefine the tensor / mask
alphabet, the missing-value sentinel, Beijing `F = 6` claim tables, M2/M3
training or report protocols, or the M4 exact-schema Streamlit happy path.

## Carry-forward (unchanged)

- Values and masks `(B, T, F)`; default **`T = seq_len = 64`**; `1` = observed,
  `0` = missing; missing `x` cells are sentinel **`0.0`**. Never infer
  missingness from nonzero values in `x`.
- **v1 pretrained / evidence path:** Beijing `F = 6` exact names
  (`PM2.5`, `PM10`, `SO2`, `NO2`, `CO`, `O3`); M2 checkpoint + scaler; M3 vs
  LOCF / linear only (`docs/EVAL.md`).
- **Regular grid after optional binning:** resample / last-value-in-bin → fixed
  `T` (same spirit as M2–M4). **Irregular wall-clock as first-class SDE
  dynamics remains deferred.** Timestamps may be used for bin / display only.
- **M4 pad / multi-window spirit:** non-overlapping windows of length `T`;
  right-pad short series and trailing remainders with sentinel `0.0` and
  `m = 0`; optional `max_windows` cap (UI / preview latency).

## Two ingest modes

| Mode | Schema | Allowed actions in M6 |
|---|---|---|
| **Exact Beijing (fallback)** | Required feature names match EVAL order exactly | Ingest + window + **pretrained impute** (current M4 path) |
| **Flexible schema** | User / inferred `features[]` with `F ≥ 1` (see max-`F` cap) | **Ingest + schema / missingness preview only** until M7 or a **matching** checkpoint / scaler |

- Exact mode is the default pretrained demo; flexible mode must not silently
  degrade into Exact by renaming columns.
- Mode selection (later WPs): auto-detect Exact when headers match
  `default_app_schema()`; otherwise Flexible (with optional user map override).

## Column roles

- **`features[]`:** continuous numeric columns used as the feature axis
  (order is user-confirmed or map-YAML / CLI map; no silent Beijing rename).
- **`timestamp` (optional):** wall-clock for optional hourly last-value-in-bin
  and display. If absent, row order is the grid index `0 … L-1`.
- **`entity` / `id` (optional):** grouping for multi-series when present;
  single series when absent. Display / grouping only in M6 (no new entity
  model).
- **Hard ban:** silent remap of unknown headers to `PM2.5`…`O3`.

## Native missingness

- Empty / NaN / documented NA tokens (`""`, `na`, `nan`, `null`, `none`,
  `n/a`, `-`, `--`, `?`, `missing`, case-insensitive / trimmed) →
  **`m_native = 0`**, value sentinel **`0.0`** (shared Exact + Flexible
  parse; see `MISSING_CELL_TOKENS`).
- Same mask alphabet as M1–M5; missingness is never inferred from nonzero `x`.

## Flexible column inference (M7.5 / WP-B5)

- **Exclude from feature inference** (unless an explicit role map picks them):
  `year`, `month`, `day`, `hour`, `minute`, `index`, `no`, `id`,
  `unnamed: 0` (case-insensitive).
- **Timestamp:** accept only when **every** cell is present (no empty / NA
  tokens) and the column converts to `datetime64[s]` (same rules as the
  upload parser). Digit-only / signed-integer cells and bare words
  `today` / `now` are not timestamps. A name-hinted column that fails this
  check is **not** used as a feature either; the preview lists the reason.
- Drop / exclude reasons appear on the ingest preview (and on the
  zero-feature error message when inference yields no features).

## Pad / truncate / window defaults

- After optional regular-grid binning (or row-order if no timestamps), cut
  **non-overlapping** windows of length **`T = seq_len`** (default **64**).
- Short series / trailing remainder: **right-pad** with sentinel `0.0` and
  `m = 0`. Padded cells are never GT imputation targets.
- Optional **`max_windows`** cap (preview / UI latency); document the effective
  count when practical.
- **Locked default:** multi-window + pad remainder (M4 spirit). A
  “truncate to first `T` only” toggle is **not** required for M6 exit and is
  not the default.

## Reject thresholds (locked defaults)

Reject with **user-facing errors** (not stack traces only). Never invent
Beijing columns to “fix” a reject. Keys below match
`configs/ingest_m6.yaml` when that skeleton is present.

| Rule | Locked default | Definition |
|---|---|---|
| **`min_rows`** | **`max(1, seq_len // 4)`** → **16** when `seq_len = 64` | After optional binning, reject if usable grid length `L < min_rows` |
| **`min_observed_rate_global`** | **0.10** | Reject if `mean(m_native) < 0.10` over all cells |
| **`min_observed_rate_per_feature`** | **0.05** | Reject if **any** feature has `mean(m_native[:, f]) < 0.05` |
| **`max_features`** | **32** | Soft cap on `F`; reject clearly if `F > 32` |

- **Schema-invalid** (zero features after map, duplicate maps, non-numeric
  feature cells after parse, empty file) → reject.
- Thresholds apply to the **native** frame / grid **before** artificial demo
  masks (same spirit as M4: reject on source quality, not on demo corruption).

## Impute gate

- **Exact Beijing:** pretrained impute allowed when features **exactly** match
  the loaded M2 scaler / checkpoint names and count (current M4 behavior).
- **Flexible schema:** may show schema + missingness + window preview, then
  **block impute** unless mapped `features[]` **exactly** match the loaded
  scaler / checkpoint feature names and `F`.
- Block message must point to **M7 train-on-upload / adapt** or “load a
  compatible checkpoint / scaler,” not imply silent success with Beijing
  weights on a mismatched schema.

## Fixture location plan

- Small non-Beijing CSV (git-friendly): **`tests/fixtures/toy_non_beijing.csv`**
  (shipped in a later WP; path locked here).
- Must **not** use the frozen Beijing pollutant name set as its schema.
- Optional preview sample path may also be referenced from
  `configs/ingest_m6.yaml` (`data.fixture_csv`).

## M4 extension points (inventory)

| Module | Current exact-schema role |
|---|---|
| `app/schema_validate.py` | `AppSchemaSpec`, `validate_upload_csv` / `validate_upload_rows`, `ValidatedFrame`, `summarize_missingness` |
| `app/window_adapter.py` | `WindowAdaptRequest`, `adapt_validated_frame` (pad / multi-window / `max_windows`) |
| `app/streamlit_app.py` | `_load_payload`, `_render_upload_guidance`, `_validate_uploaded_bytes` (upload → exact validate → adapt) |
| `configs/app_m4.yaml` | Beijing demo defaults; **keep** as Exact-mode config |

## Banned behaviors

- Silent remap of unknown columns to Beijing names (`PM2.5`…`O3`).
- Claiming arbitrary CSVs can be imputed with the M2 Beijing checkpoint.
- Merging flexible-ingest demos into M3 Beijing claim tables or rewriting
  `docs/EVAL.md` protocols as if flexible ingest expands v1 metrics.
- Advertising a universal imputer from M6 alone.
- Rewriting M1–M5 tensor / mask / sentinel contracts.

## Claim discipline (flexible ingest ≠ Beijing evidence)

- Flexible ingest validates windows and previews missingness; it does **not**
  expand the v1 Beijing M3 claim table or EVAL report protocols (see
  `docs/EVAL.md` § **M6 flexible ingest**).
- Portfolio / README numbers remain Beijing-only until a later milestone
  explicitly unlocks a new domain with measured evidence.
- M6 ships ingest flexibility, **not** a universal imputer. Impute on a
  Flexible schema requires a matching checkpoint / scaler or **M7**.

## Artifacts

- Optional config skeleton: **`configs/ingest_m6.yaml`** (thresholds, `max_F`,
  fixture path). Do **not** overwrite M2/M3 claim artifacts or
  `configs/app_m4.yaml` Beijing defaults.
- Do not wire Streamlit to `ingest_m6.yaml` in WP0.

## Irregular time (status)

- **Deferred:** irregular wall-clock as first-class SDE dynamics is **not**
  promoted in M6. Timestamps for bin / display only; dynamics remain regular
  grid + masks.

## Out of scope for M6

- **M7** train-on-upload / adapt
- **M8** gap-regime routing
- **M9** evidence expansion (hosted checkpoint, second domain, stronger
  baseline)
- Stretch irregular-time Neural SDE
- Claiming a universal imputer
- Rewriting M1–M5 tensor contracts or silently changing Beijing `EVAL.md`
  claim protocols

---

# Milestone 7 Assumptions (train-on-upload / adapt)

This section extends M1–M6 for **post-v1 train-on-upload / adapt**. M1–M6
contracts above remain in force. M7 does **not** redefine the tensor / mask
alphabet, the missing-value sentinel, Beijing `F = 6` claim tables, M2/M3
training or report protocols, or the Exact Beijing pretrained Streamlit path.

## Carry-forward (unchanged)

- Values and masks `(B, T, F)`; default **`T = seq_len = 64`**; `1` = observed,
  `0` = missing; missing `x` cells are sentinel **`0.0`**. Never infer
  missingness from nonzero values in `x`.
- **M6 ingest:** Exact Beijing vs Flexible; reject thresholds; pad /
  multi-window; no silent Beijing remaps.
- **Normalization:** DSM / reverse SDE in scaled space; display / download in
  original units via `FeatureScaler.inverse_transform`.
- **Train-only scaler (M2 spirit):** fit on **native-observed cells in the
  declared train split only**; never on held-out artificial-gap targets used
  for smoke quality check.
- **v1 evidence path:** Beijing `F = 6` M2 checkpoint + scaler; M3 vs LOCF /
  linear only — frozen (`docs/EVAL.md`).
- **Irregular wall-clock as first-class SDE dynamics remains deferred.**
  Timestamps for bin / display only.
- **Impute API:** VP-SDE + Diffrax reverse sampling, `K` samples, quantile
  bands, observed-context conditioning (same spirit as M1 / M4).
- **`ConditionalScoreNet.n_features` is static** (`eqx.field(static=True)`).
  Fine-tune from a Beijing (`F = 6`) base is allowed **only when** upload
  `F` matches base `F`.

## Two product paths after M7

| Path | Ingest | Model | Impute |
|---|---|---|---|
| **Exact Beijing pretrained (unchanged)** | Exact (or Flexible with exact name/`F` match) | Load M2 claim weights + scaler | M4 session impute; no adapt required |
| **Upload-adapt** | M6 Flexible (or Exact) → windows | Short adapt → **session** checkpoint + scaler | Reverse-SDE impute → download mean ± bands |

- Exact Beijing pretrained demo stays intact and independent of adapt.
- Upload-adapt **never** overwrites `artifacts/m2/checkpoints/*` as a
  “universal” model.

## Adapt modes

| Mode | When | Behavior |
|---|---|---|
| **Train-from-scratch** | Default when `F ≠` base `F`; always available | Init `ConditionalScoreNet(n_features=F)` for the upload’s `F`; train under smoke caps |
| **Fine-tune-from-base** | Opt-in only when `F` equals base `F` | Load base checkpoint (default: M2 Beijing) and continue DSM under smoke caps |

- **Refuse fine-tune** when `F ≠` base `F`. Surface a clear message and offer
  scratch. Do not pad / truncate the feature axis to force a load.
- **Fine-tune name policy (locked):** base `feature_names` must equal the
  upload’s mapped `features[]` in order; otherwise refuse and use scratch.
  There is no “confirm same semantics” override. **Silent remap of unknown
  columns to `PM2.5`…`O3` remains banned** (same as M6).
- Default product choice when both are legal: **scratch** unless the user
  opts into fine-tune.

## Train / smoke split and scaler leakage

- After M6 window adapt, declare a deterministic split of windows:
  - **Train fraction:** **`0.80`**
  - **Smoke fraction:** **`0.20`**
  - Split by **window index** in adapt order (no random permutation of
    windows for the scaler fit path; optional seeded shuffle of *train*
    window order for SGD only does **not** move smoke cells into fit).
- Fit `FeatureScaler` on **train-split native-observed** cells only
  (`m_native == 1` within train windows). Apply the same stats to smoke /
  impute windows.
- Artificial gaps for smoke eval (MCAR / block) are applied **after** scaler
  fit, only where `m_native == 1`, composing
  `m = m_native * m_artificial` (M2/M3 spirit).
- **Never** fold held-out artificial-gap smoke targets into scaler fit or into
  DSM labels incorrectly.
- DSM / reverse SDE stay in normalized space; downloads use
  `inverse_transform`.

## Locked smoke caps (Streamlit / CLI demo)

Suitable for a short CPU demo, **not** a full M2 train. Keys match
`configs/adapt_m7.yaml` when that skeleton is present.

| Knob | Locked default |
|---|---|
| `train.epochs` | **5** |
| `train.steps_per_epoch` | **20** |
| `train.batch_size` | **4** |
| `sample.K_samples` | **8** |
| `sample.solver_steps` | **50** |
| `adapt.timeout_seconds` | **600** (10 minutes wall-clock) |
| `adapt.min_windows` | **2** |
| `adapt.train_fraction` | **0.80** |
| `train.seed` | **0** |
| `seeds.mask` | **0** |
| `seeds.sample` | **1** |
| `train.obs_loss_weight` | **0.0** |
| `train.lr` | **0.0003** (same order as `configs/real_m2.yaml`) |

- Raising caps for longer CLI runs is allowed only via explicit config / CLI
  overrides; **defaults stay smoke-capped**.
- UI / CLI must surface the effective caps (epochs, timeout, `K`, steps).

## Min data and M6 rejects

- Upload must pass **M6 reject thresholds** first (`min_rows`, observed-rate
  floors, `max_features`, schema-invalid) — see Milestone 6.
- Additionally for adapt: require **`n_windows ≥ 2`** after M6 window adapt
  (and global observed rate still ≥ **0.10**).
- Too little data → **user-facing reject**; do not start training.

## Failure modes (abort without promoting best)

| Failure | Behavior |
|---|---|
| Too little data / M6 reject / `n_windows < 2` | Do not start adapt; clear message |
| Non-finite (NaN / Inf) train or val loss | **Abort**; do **not** save or promote a “best” checkpoint |
| Wall-clock **`timeout_seconds` exceeded** | **Abort**; do not promote partial best as the session default |
| OOM / resource error | **Abort**; clear message; no half-written global default |

- On abort: leave any incomplete run dir unmarked as successful; do not bind
  session impute to a failed run.
- Never silently fall back to writing into `artifacts/m2/checkpoints/`.

## Artifact layout

- M7 run root: **`artifacts/m7/<run_id>/`**
  - `best_score_net.eqx` — session score net (only after a **successful**
    capped run that completed without abort)
  - `feature_scaler.npz` — train-only scaler for this upload
  - `adapt_meta.json` — `feature_names`, `F`, `T`, seeds, mode
    (`scratch` / `fine_tune`), caps, run status
- Optional: `loss_curves.csv` / smoke metric side files under the **same**
  `run_id` dir.
- **`run_id`:** opaque unique id (e.g. UTC stamp + short random suffix);
  one adapt invocation → one directory.
- **Never** default-write adapt outputs into `artifacts/m2/` or overwrite
  M2 claim checkpoints / scaler as the sole universal model.
- Optional config skeleton: **`configs/adapt_m7.yaml`** (caps, timeout,
  `artifact_dir`, seeds). Do **not** wire Streamlit or the training loop to
  it in WP0.

## Smoke eval (file-local only)

- Optional MAE / RMSE (and light CRPS if cheap) on artificial gaps on the
  **held-out smoke** windows of **this upload**.
- Default smoke artificial protocol (when enabled): MCAR rate **0.30**
  (aligned with M4 demo-eval smoke), seed `seeds.mask = 0`.
- Documented and labeled as **file-local smoke**, **not** a new EVAL / M3
  claim and **not** cross-dataset SOTA.
- **Banned:** merge upload-adapt smoke metrics into `artifacts/m3/`; rewrite
  `docs/EVAL.md` Beijing protocols; advertise universal / cross-dataset SOTA
  from one-file adapt.

### Smoke protocol (locked defaults)

| Knob | Locked default | Notes |
|---|---|---|
| Train / smoke **window** split | **80% / 20%** by window index (adapt order) | Scaler fit uses **train** windows only |
| Artificial gaps | Applied **after** scaler fit on smoke windows | Only where `m_native == 1` |
| Default mask | MCAR **`smoke_mcar_rate = 0.30`** | `seeds.mask = 0`; optional block uses `block_len` default **8** |
| Metrics | MAE / RMSE / CRPS / coverage_50 / coverage_90 | Same metric cells as M3 spirit: artificial targets with GT only |
| Sampler for smoke | `sample.K_samples = 8`, `sample.solver_steps = 50` | Smoke caps, not M3 report (`50` / `100`) |
| Label | **“file-local smoke (this upload only)”** | CLI: `--smoke-eval`; UI: demo-check caption |
| Artifact home | Under `artifacts/m7/<run_id>/` only (optional side files) | **Never** `artifacts/m3/` or `artifacts/m2/` |

See also `docs/EVAL.md` § **M7 upload-adapt smoke** (does not expand the
Beijing claim table).

## Impute gate update (post-adapt)

- **Exact Beijing pretrained:** unchanged — load M2 weights → impute (M4).
- **Flexible (and Exact) after successful adapt:** session checkpoint +
  scaler for **this** schema may **unlock impute** for the current session /
  run (lift the M6 Flexible block that pointed at M7).
- Gate must bind to the **session** bundle under `artifacts/m7/<run_id>/`,
  not silently substitute Beijing weights on a mismatched schema.
- Failed / aborted adapt does **not** unlock Flexible impute.

## Downloads

- Same as M4: **required** mean-fill CSV in original units (observed cells
  preserved; targets = posterior mean); **optional** multi-sample long format.

## Extension points (reuse inventory)

| Module | Role for M7 (wrap / extend; do not fork blindly) |
|---|---|
| `src/train/real_loop.py` | `M2Trainer` / `RealConditionalDSMLoss` / train-step primitives — wrap with smoke caps + timeout; do not default `artifact_dir` to `artifacts/m2` |
| `src/train/artifacts.py` | `ArtifactPaths`, `save_checkpoint` — point root at `artifacts/m7/<run_id>/` |
| `src/data/normalize.py` | `FeatureScaler`, `fit_scaler_on_train_split` — train-native-observed only |
| `src/models/score_net.py` | `ConditionalScoreNet(n_features=F)`; refuse fine-tune on `F` mismatch |
| `app/preview_ingest.py` | `evaluate_impute_gate` — extend to allow session-bundle unlock after successful adapt |
| `app/session_impute.py` | Load session ckpt/scaler vs M2 paths |
| `app/flexible_ingest.py` / `app/window_adapter.py` | M6 ingest → `AdaptedWindows` input to adapt |
| `app/ui_session.py` / `app/streamlit_app.py` | Product wiring: Streamlit adapt panel + CLI (WP2–WP3) |
| `configs/real_m2.yaml` | Naming style for train / sample knobs; M2 claim paths stay read-only for fine-tune base |

## Banned behaviors

- Overwrite `artifacts/m2/checkpoints/*` as the “universal” model.
- Fold held-out artificial-gap smoke targets into scaler fit or claim tables.
- Merge upload-adapt smoke metrics into `artifacts/m3/` or rewrite EVAL
  Beijing protocols.
- Advertise universal / cross-dataset SOTA from one-file adapt.
- Silent remap of unknown columns to `PM2.5`…`O3`.
- Scope creep into **M8** gap routing or **M9** hosted checkpoint.
- Fine-tune when `F ≠` base `F`.
- Promote a checkpoint after NaN loss, timeout, or OOM abort.

## Claim discipline (adapt ≠ Beijing evidence)

- M7 is **file-local adapt**, not a new Beijing / M3 claim expansion.
- Portfolio / README numbers remain Beijing-only until a later milestone
  explicitly unlocks a new domain with measured evidence.
- One successful non-Beijing smoke run does **not** prove a universal
  imputer.

## Irregular time (status)

- **Deferred:** irregular wall-clock as first-class SDE dynamics is **not**
  promoted in M7. Timestamps for bin / display only; dynamics remain regular
  grid + masks.

## Out of scope for M7

- **M8** gap-regime routing (after adapt, single policy: always TimeFill)
- **M9** hosted checkpoint, second-domain SOTA claims, stronger baselines as
  product backends
- True irregular-time Neural SDE
- Full multi-hour UI train (smoke caps + timeout are the product default)
- Rewriting M1–M6 tensor / mask / sentinel contracts
- Silently changing Beijing `docs/EVAL.md` claim protocols

---

# Milestone 7.5 Assumptions (model-correctness scaffolding)

M7.5 adds config flags and pin artifacts. **Legacy configs keep legacy
defaults**; new behavior is opted into via `configs/real_m7_5.yaml` /
`configs/bench_m7_5.yaml`. Tensor / mask / sentinel contracts are unchanged.

## Flags (legacy default → M7.5 value)

| Flag | Legacy | M7.5 | Why |
|---|---|---|---|
| `train.parameterization` | `score` | `eps` | Stable DSM targets (WP2) |
| `train.observed_input` | `noised` | `clean` | Match sampler conditioning (WP1) |
| `train.t_eps` | `1e-5` | `1e-3` | Avoid huge score magnitudes |
| `train.obs_loss_weight` | `0.1` (real) / `0.0` (toy) | `0.0` | Sampler never uses obs score |
| `train.mixed_select` | `per_batch` | `per_window` | Richer mask mix (WP4) |
| `train.block_len_range` | `null` (fixed `block_len`) | `[4, 16]` | Vary block length (WP4) |
| `train.max_blocks_per_feature` | `1` | `2` | Harder blocks (WP4) |
| `train.ema_decay` | `null` | `0.999` | Stable selection (WP4) |
| `train.lr_schedule` | `constant` | `warmup_cosine` | Train hygiene (WP4) |
| `train.select_by` | `val_dsm_loss` | `val_impute_crps` | Select on imputation (WP4) |
| `data.batch_size` | `8` | `32` | Throughput (WP4) |
| `sample.t_eps` | `null` (= train) | `1e-3` | Separate sampler floor (WP2) |
| `sample.observed_mode` | `frozen_clean` | `frozen_clean` | Pair with clean input |
| `sample.diffusion_impl` | `dense` | `diagonal` | Cheap reverse SDE (WP6) |
| `sample.point_estimate` | `mean` | `median` | MAE-aligned (WP6) |
| `model.arch` | `tcn_v1` | `tcn_v2` | Capacity (WP3) |
| `data.transform.log1p_features` | `[]` | pollutants except O3 | Skew (WP5) |
| `data.transform.clip_nonnegative` | `false` | `true` | Clip restored originals at 0 (WP5) |
| `data.allow_empty_feature_fallback` | `true` | `false` | No silent identity scaler |
| `adapt.allow_empty_feature_fallback` | `true` | opt-in `false` | Same empty-feature policy on adapt train slice |
| `adapt.min_adapt_steps` | code default `null` (off); **shipped** `adapt_m7.yaml` sets `200` | `200` (`adapt_m7_5.yaml`) | Under-budget → `adapt_meta.status: smoke_only` + UI/CLI warning; still promotes (WP8). Deliberate exception to “legacy YAML byte-identical behavior”: label only, weights/schedule unchanged. |

Opt-in adapt flags: use `configs/adapt_m7_5.yaml` (`parameterization: eps`,
`observed_input: clean`, `sample.t_eps` / `diffusion_impl: diagonal`,
`allow_empty_feature_fallback: false`). Scratch-only for `eps`; fine-tune
stays `score`. Pre-WP8 `artifacts/m7/.../adapt_meta.json` may still say
`success` for short runs — leave those claim/session folders untouched.
Stitching / adapt `tcn_v2` deferred. Status uses configured
`epochs × steps_per_epoch`, not the best-val epoch’s step count.

### WP5 feature transform and metrics

- Status: **Done** (2026-11-23). `FeatureScaler` optional per-feature `log1p` before
  z-score; inverse = z-inverse → `expm1`; `clip_nonnegative` clips **all** features
  on restore. NPZ persists `log1p_mask` / `clip_nonnegative`; legacy files load as
  no transform.
- Observed cells under `m==0` are zeroed before moment sums so NaNs there cannot
  pollute fit (A8).
- Empty train feature: raise naming features + fit slice unless
  `allow_empty_feature_fallback=true` (identity mean 0 / std 1).
- Adapt: when fallback is `false`, also enforce
  `min_observed_rate_per_feature=0.05` on the **train** slice.
- `_weighted_mean` returns NaN when weight sum is 0 (A9); Streamlit quick-check
  shows ``no target cells``. `metrics_by_rate.*` keeps `n_target_cells` and adds
  `*_norm` columns; `per_feature.csv` is written beside them.
- `real_setup` still refuses non-legacy `model.*` / `sample.observed_mode` until
  pre-WP7 wiring; WP5 transform refuses are removed.

### WP1 observed pairing

- Consistent: `clean`+`frozen_clean` (M7.5) or `noised`+`replace_noised` (ablation).
- Legacy `noised`+`frozen_clean` stays silent (differs from the plan's "warn on both inconsistent pairs"); other non-legacy inconsistent pairs warn at context build.
- `replace_noised`: score sees `α(t) x_obs + σ(t) z` on `m==1`; SDE coords stay frozen; endpoint hard-replaced with clean `x_obs`.
- Train path still refuses `sample.observed_mode != frozen_clean` until WP7/WP-B4 wire val/bench/app.
- `observed_input=clean` requires `obs_loss_weight=0`.

### WP4 training hygiene

- Status: **Done** (2026-11-22). Hygiene smoke wrote
  `artifacts/m7_5/hygiene/train_meta.json` with
  `clipped_step_fraction=0.0` (< 0.5). Full `real_m7_5.yaml` still waits
  on WP3/WP5.
- EMA: evaluate/save EMA when `ema_decay` is set; raw model still trained.
  When EMA is on, logged `val_loss` is DSM on EMA weights (not raw).
- Selection: `val_dsm_loss` every epoch; `val_impute_*` only on `val_every` (mean CRPS/MAE over protocols). DSM still logged.
- Val-impute JIT runner takes **model as an argument** (EMA updates each epoch).
- Fixed val-impute windows are a **seeded permutation** of the val pool (not a prefix), so entity-split selection is not one station/season.
- `select_by=val_impute_*` skips PNG val snapshots (avoids a second reverse-SDE); `snapshot_*` knobs only apply under `val_dsm_loss`.
- If no selection epoch improved, fallback writes **final eval weights** (not init);
  `train_meta.selected_epoch` is `null` and `selection_fallback` is `true`.
- Multi-block masks: independent draws, missing = **union**; overlapping/adjacent
  gaps can form runs longer than `block_len_range` hi (bound is per draw).
  Constraint: `max_blocks * lo <= T`.
- `warmup_cosine` ends at `0.1 * peak_lr` (not zero); `warmup_steps` must be
  `< epochs * steps_per_epoch`.
- Hygiene config omits non-legacy `model.*` (legacy model). WP5 transform is
  wired; full `real_m7_5.yaml` still refuses non-legacy `model.*` until pre-WP7.

### WP6 sampler

- `diffusion_impl=diagonal` is matvec-equivalent to dense `jnp.diag`; legacy default remains `dense`. EM `scan` fallback omitted; `lineax` is required with Diffrax ≥ 0.5.
- Wired into `context_from_*_config`, train val snapshots (`M2ValHookBundle`), and the M3 bench runner (`ImputeContextRequest` / bench `sample.diffusion_impl`). Adapt CLI/Streamlit Fill uses WP-B4's shared factory (honours config flags; `adapt_m7.yaml` stays legacy). Exact pretrained `SessionImputer.from_app_config` still defaults to dense/`score`/`train.t_eps` until `app_m4` grows those keys.
- Each bare `impute()` rebuilds Diffrax closures (recompile). WP4 reuses one jitted runner (model arg) across val epochs; `scripts/wp6_timing.py` uses the same idea for timing.
- `masked_mae(..., point_estimate="median")` uses the sample median; RMSE / CRPS / coverage stay on mean / samples. `SampleConfig.point_estimate` → evaluator / bench MAE wire is deferred to WP7 (config key alone does not change bench MAE yet).
- `write_mean_median_csvs` dumps raw arrays to `mean.csv` / `median.csv` (not the app export format). Reproducible via `scripts/wp6_timing.py` → `artifacts/m7_5/wp6/`. Never write into frozen `m2|m3|m7` or default `artifacts/m1`.

## Split pinning (A5)

- At train time, write `split_manifest.json` beside the checkpoint: mode, seed,
  fractions, per-split entity lists, `index_sha256` (sorted train/val/test
  indices), `windows_sha256` (values + masks + entity_ids only).
- Training clears any existing `best_score_net.eqx` (and optional
  `model_config.json`) in the artifact checkpoint dir before writing a new
  manifest, so a pin never outlives its matching checkpoint.
- Benchmark load with `checkpoint_dir` set: verify hashes against the current
  `windows.npz`; mismatch raises naming the field.
- Missing manifest: warn and set `split_pinned=false` (legacy M2 path).
- Mode/seed/fractions are metadata; pin authority is the two hashes.
- Benchmark JSON rows include `split_pinned` via `RunMeta` (not a CSV column).

## Checkpoint sidecar

- Optional `model_config.json` next to `best_score_net.eqx`:
  `ScoreNetConfig.to_dict()` + `parameterization` + `arch_version`.
- Helper `load_checkpoint_with_config` exists; M3/adapt loaders still use plain
  `load_checkpoint` until WP3. Missing sidecar falls back to legacy
  `default_score_net_config`.
- **WP-B4 deferral:** M7 adapt promote still skips `model_config.json`;
  `adapt_meta.json` records `parameterization`, resolved `sample_t_eps`,
  `observed_mode`, and `diffusion_impl` instead (sidecar remains a WP8/B5
  candidate so reloaders can match train loaders).

## Out of scope for WP0

- Multi-seed bench runner (WP7; `bench_m7_5.yaml` lists seeds for later)
- WP1+ consume flags in loss/sampler/net (partially done: `observed_input` in loss; `replace_noised` in sampler drift, not yet on train-val/bench/app paths)

## WP-B2 ingest correctness

- **Multi-entity:** `entity` / `site` / `station` column scanned on all rows;
  more than one distinct non-blank label → reject (list entities; filter to
  one site). Blank cells ignored. No auto-merge / picker.
- **Non-finite:** `inf` / `-inf` / overflow (`1e999`) and values outside
  float32 range rejected at parse with column + data-row context. NaN / NA
  tokens stay native missing.
- **Hourly bin:** still **last observed** per feature in a bin (unchanged).
  Sub-hourly rows (e.g. 30-minute) bin normally. Preview warns when any
  hour has ≥2 raw rows (`"N hours had multiple rows; kept last value"`).
  Duplicate-hour **reject** share = (hours that contain an **exact
  same-second** repeated timestamp) / (dense grid hours from first→last
  stamp); reject if share `> 0.01` (fixed constant; promote to config if
  a dial is needed). Soft below-threshold exact duplicates still last-win
  (with the multi-row warning above).
- **Exact Beijing:** if `timestamp` is present → same hourly bin + duplicate
  reject as Flexible, then shared pad/cut; **no** Flexible `min_rows` /
  observed-rate floors. If timestamps are absent → CSV row order (UI must
  not claim hourly resampling).
- User-facing wording should stay consistent with WP5 empty-feature /
  observed-rate rejects (name the field; tell the user how to fix).

---

# Milestone 8 Assumptions (gap-regime routing)

M8 is a latency policy on the existing M7.5 checkpoint. The default is
always TimeFill. Write under `artifacts/m8/`. Leave the M7.5 claim table
and Beijing v1 unchanged. Policy names are `timefill` and `linear`
(`src/baselines/route.py`). `configs/bench_m8.yaml` copies the M7.5
protocol grid and train checkpoint. `long_gap` is absent.

## Locks

1. **Default.** Always TimeFill when the loaded checkpoint is the M7.5
   model (eps, clean observed input, diagonal diffusion).
2. **Fast path.** One cutoff, `long_gap`. If any feature in the window
   has a real gap longer than `long_gap`, TimeFill the whole window.
   Otherwise linear-fill that window. A real gap is a contiguous run of
   missing hours in the observation mask the imputer receives
   (`m_native * m_artificial` on the bench, `m_native` on an upload),
   with `row_index >= 0`. With no `row_index`,
   every time index is a real hour.
3. **Window grain.** One method per window. Linear has one draw and a
   zero-width interval; mixing it with diffusion samples breaks the band.
4. **Edges.** An edge run forces TimeFill for that window. Linear on an
   edge waits until the length table says it is cheap.
5. **Cutoff.** Unset (always TimeFill) until the length table exists.
   A number chosen before that table is a guess.
6. **Bands.** A linear window is a point fill. A zero-width 10–90% band
   is not a calibrated interval.
7. **Artifacts.** `artifacts/m8/` only.
8. **App.** The Exact demo stays on the M2 score net (legacy solve flags
   in `app/session_impute.py`). No fast-path switch on that path. M3 is
   not a source of thresholds.

## Banned behaviors

- Writing into `artifacts/m3/` or `artifacts/m7_5/bench_grid/`.
- Choosing the cutoff or the route from the single-seed M3 table.
- Counting a pad as a gap.
- Using linear and TimeFill inside one window.
- Calling the fast linear path more accurate than TimeFill.

---

# Milestone 9 Assumptions (evidence expansion)

M9 adds bench configs and baselines. It does not change the TimeFill model,
the sampler, or the M3 / M7.5 / M8 claim tables. Write under `artifacts/m9/`.
`configs/bench_m9.yaml` copies the M7.5 grid, checkpoint, scaler, and
`real_config: configs/real_m7_5.yaml`.

| Key | Value in `bench_m9.yaml` | Default | Why |
|---|---|---|---|
| `methods` | `timefill`, `locf`, `linear`, `linear_resid`, `gbm`, `gbm_resid` | No silent default. The M3 loader reads this key and raises if it is absent. Legacy files list `timefill`, `locf`, `linear`. | Opt-in names. `gbm` is `K = 1`. `linear_resid` and `gbm_resid` stay ensembles. |
| `artifact_dir` | `artifacts/m9/bench` | No silent default. The loader reads this key. | Not a frozen claim directory. The claim file must keep `smoke.max_windows` null, because the loader applies that key even without `--smoke`. |
| `real_config` | `configs/real_m7_5.yaml` | If the key is absent, `run_m3_benchmark.py` uses `configs/real_m2.yaml`. M9 `validate()` rejects that. | Pin the M7.5 train config. |
| `baselines.edge_policy` | `train_feature_mean` | Ignored by the M3 loader when the block is absent. | Same edge rule as M3. |
| `baselines.point_metrics` | `degenerate_k1` | Ignored by the M3 loader when the block is absent. | Point methods stay `K = 1`. |
| `baselines.point_k` | omitted | `bench_m7_5.yaml` sets `1`. The runner does not read it. M9 `validate()` rejects the key, because `baselines` must match the locked block. | Nothing in the bench path consumes it. |
| `baselines.resid_bank.*` | `k_samples: 50`, val seeds `[201, 202, 203, 204]`, bins as in the config | Ignored by the M3 loader when absent. | Val-only residual bank (WP2). Not fit in WP0. |
| `baselines.gbm.*` | train seeds `[101, 102, 103, 104]`, `absolute_error`, 300 iterations | Ignored by the M3 loader when absent. | Train-only GBM (WP1). Not fit in WP0. |
| `report.normalized_metrics` | `true` | Ignored by the M3 loader when absent. | Cell-weighted MAE / scaler std (WP4). |
| `report.paired` | reference `timefill`, window bootstrap `n_boot: 2000`, seed 0, 95% | Ignored by the M3 loader when absent. | Paired CIs (WP4). |
| `save_predictions` | `true` | Ignored by the M3 loader when absent. | Per-cell arrays for the paired test (WP3). |

`baselines.linear_impl` is omitted. On one shared block-8 mask the repo
linear fill matches the external reference (see
`docs/milestone_9_walkthrough.md`). Frozen M3 / M7.5 linear numbers stay
as they are.

WP5 writes `artifacts/m9/literature/` and `data/processed/m9_beijingair/`.
The protocol is a train `StandardScaler` on 132 features, so `log1p` stays
empty. Protocol masks are the BenchPOTS held-out masks, not `MaskComposer`
masks. Prepare stores the train native mask as the protocol context
mask, with the sentinel on hidden cells. Val and test native masks stay
the dataset's own missingness. TimeFill training still draws the
trainer's own mixed masks on top of that stored mask. The model and
the trainer are unchanged.

## Banned behaviors

- Writing into `artifacts/m2/`, `artifacts/m3/`, `artifacts/m7/`,
  `artifacts/m7_5/`, or `artifacts/m8/`.
- Changing `LinearImputer` while the legacy bench files still name `linear`.
- Importing `scripts/external_eval` from `src/`.
