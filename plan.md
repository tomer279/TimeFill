# Project Plan: Continuous-Time Score-SDE Imputation for Irregular Time Series

## Objective
Build a continuous-time, score-based diffusion model (SDE-based) that performs
**probabilistic imputation** on irregular / missing multivariate time series, and
optionally exports synthetic trajectories.

**Product north star (post-v1):** a **universal** data-science workflow —
upload an arbitrary messy multivariate CSV → **train / adapt a model on that
data** → fill gaps with dependence-aware uncertainty bands → download a
completed dataset. Optionally **route by gap regime** (small / medium / large
contiguous gaps): light policies for short holes; heavier score-SDE (or
specialist) imputers for long blocks.

**v1 scope (shipped DoD):** prove the SDE stack on one real path (Beijing
air-quality, `F=6`), pretrained demo + LOCF/linear evidence. Train-on-upload,
schema-agnostic CSV, and gap-size routing are **not** v1 exit criteria.

**Tech stack:** Python, JAX, Equinox, Diffrax, Optax, Streamlit, Matplotlib / Plotly.

**Core claim:** Unlike mean / LOCF / simple interpolators, a conditional reverse
SDE can exploit temporal and cross-feature structure and return a predictive
distribution over missing values—not only point estimates.

**Non-goals (v1):** Differentially private training, production-scale distributed
training, beating every SOTA paper on every dataset, causal treatment-effect
estimation, universal train-on-upload as a shipped product claim.

**Positioning:** CSDI-style conditional imputation objective, implemented and
extended as an explicit continuous-time score-SDE system with irregular-time
emphasis and a practical uncertainty UX — with CSDI treated as prior art and
an M3 baseline, not as unrelated work.

---

## Problem Framing (Why this project)
- Real datasets (ICU sensors, air quality, energy, product telemetry) are often
  irregularly sampled and partially observed.
- Point imputation hides uncertainty and can break autocorrelation / cross-correlation.
- Industry and research both treat this as a first-class problem (e.g. PhysioNet
  ICU data; CSDI-style score-based imputation; Neural SDEs for irregular series).

**Primary user:** Data scientist / ML engineer with a multivariate time-series CSV
containing timestamps, missing entries, and uneven sampling.

---

## Phase 0: Problem Spec, Data, and Evaluation Contract
- **Goal:** Lock the scientific claim and metrics before modeling.
- **Tasks:**
  1. Define data schema: `timestamp`, entity/id (optional), feature columns,
     explicit missingness mask.
  2. Select datasets:
     - **Healthcare / irregular:** PhysioNet ICU-style series (primary story).
     - **General DS:** one of air quality, electricity, or traffic (secondary).
  3. Define missingness protocols for experiments:
     - Random missing (MCAR-style) at rates e.g. 10% / 30% / 50%.
     - Block missing (contiguous gaps).
     - Timestamp irregularity (uneven Δt), if available in the raw data.
  4. Freeze metrics:
     - Point: MAE / RMSE on held-out observed entries.
     - Probabilistic: CRPS (and/or NLL) on imputed values.
     - Calibration: empirical coverage of 50% / 90% predictive intervals.
     - Structure (lightweight): autocorrelation / cross-correlation error vs ground truth
       on completed series.
  5. Freeze baselines for v1:
     - Last Observation Carried Forward (LOCF)
     - Linear interpolation (per feature)
     - One stronger baseline if time permits (e.g. BRITS, simple Transformer imputer,
       or a reimplementation-light CSDI-style discrete diffusion)

**Exit criteria:** A short `EVAL.md` (or README section) stating datasets, splits,
masks, metrics, and baselines.

---

## Phase 1: Forward Process, Masking, and Score Network
- **Goal:** Implement the continuous-time noising process and a conditional score
  network that sees observations + masks + time.
- **Tasks:**
  1. Implement a Variance Preserving SDE (VP-SDE) forward process on the series
     representation (start with fixed-length windows; document the assumption).
  2. Define the conditioning interface:
     - Noisy state `y_t`
     - Diffusion time scalar `t`
     - Observation mask `m`
     - Observed values (conditioned channels / values)
     - Optional wall-clock / irregular time encoding for timestamps
  3. Implement an Equinox score network with **temporal inductive bias**
     (prefer TCN / temporal Transformer / U-Net-along-time over a flat MLP).
  4. Self-supervised training view: randomly mask observed entries and train the
     model to denoise / impute them (CSDI-style masking), adapted to continuous time.
  5. Visualize:
     - Forward noising of a clean window into Gaussian noise.
     - Mask patterns (random vs block).

**Exit criteria:** Forward process + conditional score net run on a toy batch;
plots saved; shapes/masks unit-tested.

---

## Phase 2: Training (Conditional Denoising Score Matching)
- **Goal:** Train the score network with an efficient JAX loop.
- **Tasks:**
  1. Implement continuous-time denoising score matching loss conditioned on
     observed context (loss computed on masked / target positions as appropriate).
  2. Training loop with `jax.grad`, `jax.jit`, Optax (AdamW or similar).
  3. Logging: train/val loss curves; periodic imputation snapshots on a fixed val batch.
  4. Basic robustness checks: NaNs, exploding norms, sensitivity to mask rate.
  5. Checkpointing (best val CRPS or val loss).

**Exit criteria:** Stable loss curves on at least one real dataset; checkpoint that
can impute a validation batch.

---

## Phase 3: Reverse SDE Sampling for Imputation
- **Goal:** Generate posterior samples of missing values given observations.
- **Tasks:**
  1. Formulate the conditional reverse-time SDE (Anderson reverse + conditioning
     via the trained score / replacement of observed coordinates as needed).
  2. Implement sampling with `diffrax.diffeqsolve` (Euler–Maruyama or Heun).
  3. Draw `K` imputation samples per series (e.g. K = 20–100) to form:
     - Posterior mean imputation
     - Quantile bands (e.g. 10–90%)
  4. Optional v1.1: unconditional / partially conditional **synthetic trajectory**
     export using the same backbone (secondary feature, not the main claim).

**Exit criteria:** End-to-end impute function:
`observations, mask, timestamps -> samples, mean, quantiles`.

---

## Phase 4: Benchmarking Against Baselines (The Evidence Layer)
- **Goal:** Prove usefulness the way a data scientist would evaluate it.
- **Tasks:**
  1. Run the frozen missingness protocols from Phase 0.
  2. Compare against LOCF, linear interpolation, and the stronger baseline.
  3. Report tables for MAE/RMSE, CRPS, and interval coverage by missing rate.
  4. Qualitative panels: real vs imputed mean ± bands on held-out gaps.
  5. Failure analysis: long block gaps, sparse features, distribution shift between
     datasets.
  6. (Optional) Lightweight downstream check: train a simple forecaster on imputed
     data vs on ground truth / baseline imputations (utility test).

**Exit criteria:** A results figure + table you could put in a README or portfolio
post; honest limitations section.

---

## Phase 5: Streamlit Application (Product Layer)
- **Goal:** Make the method usable without reading the training code.
- **Tasks:**
  1. Sidebar controls: mask rate (for demo corruption), number of reverse samples `K`,
     learning rate / epochs (if on-the-fly fine-tune is supported), solver step settings.
  2. CSV uploader with schema validation and missingness summary.
  3. Interactive charts (Plotly or Streamlit charts):
     - Original series with gaps
     - Imputed mean + uncertainty bands
     - Optional overlay of multiple posterior samples
  4. Download buttons:
     - Imputed CSV (mean fill)
     - Optional multi-sample export (long format)
  5. “Run evaluation on demo dataset” button that reproduces a small benchmark slice.

**Exit criteria:** A demo path that works on a bundled sample CSV in under a few
minutes (pretrained weights) or with a short fine-tune on a small subset.

---

## Suggested Repository Layout
```text
plan.md
README.md
src/
  data/          # loaders, masking, splits
  sde/           # VP-SDE forward / reverse helpers
  models/        # Equinox score network
  train/         # loss, loop, checkpoints
  sample/        # Diffrax reverse sampling / imputation
  eval/          # MAE, CRPS, coverage, plots
app/
  streamlit_app.py
configs/
  default.yaml
tests/
notebooks/       # optional exploration only
```

---

## Milestones and Definition of Done

### v1 (shipped)
1. **M1 — Toy path:** forward SDE + conditional score net + reverse samples on synthetic sine/AR data with masks.
2. **M2 — Real data train:** stable training on PhysioNet-style or air-quality windows.
3. **M3 — Benchmark:** beat LOCF / linear interpolation on CRPS and coverage; competitive MAE.
4. **M4 — Product:** Streamlit upload → impute → download.
5. **M5 — Portfolio polish:** README with problem statement, citations, metrics, limitations.

**Definition of done (v1):**
- Reproducible training + imputation scripts
- Reported metrics vs at least two baselines
- Working Streamlit demo on a sample dataset
- Clear statement of assumptions (windowing, missingness types, compute limits)

### Post-v1 (scheduled)
Roadmap toward the **product north star** (universal CSV → train/adapt →
bands → download; optional gap-regime routing). Each milestone has its own
DoD; v1 Beijing pretrained claims stay frozen unless a milestone explicitly
extends the eval contract.

6. **M6 — Schema-flexible ingest** (done)
7. **M7 — Train-on-upload / adapt** (done)
8. **M7.5 — Correctness fixes**, in two tracks — **must land before M8**:
   - **A, model:** train/sample consistency, loss weighting, score net v2,
     EMA + selection by imputation, transforms, split pinning, multi-seed
     re-benchmark
   - **B, app/data:** session binding, ingest rejects, honest export, a single
     imputer factory
9. **M8 — Gap-regime routing** (latency only; M7.5 hand-off has no quality split)
10. **M9 — Evidence expansion**, primary track **3 — stronger baseline**
    (planned; spec `docs/milestone_9_plan.md`): GBM and residual-bank
    probabilistic baselines, paired CIs, normalized headline, a run in the
    published BeijingAir protocol (PyPOTS / TSI-Bench), cost curve

Detail, tasks, and exit criteria: **Post-v1 milestones (M6–M9, incl. M7.5)** below.
Stretch items (irregular-time Neural SDE, constrained sampling, privacy)
remain unscheduled until promoted.

---

## Post-v1 milestones (M6–M9, incl. M7.5)

Working plan for the next slices. README **Future work** stays a short
product-facing summary and points here for DoD.

### M6 — Schema-flexible ingest

- **Goal:** Accept messy multivariate CSVs beyond the frozen Beijing `F=6`
  column names, without training or claiming a universal imputer yet.
- **Tasks:**
  1. Infer or map feature columns, optional entity/id, and timestamps.
  2. Build native missingness masks; pad / truncate / window with documented
     rules (regular grid after binning remains the v1-compatible path).
  3. Fail clearly when the series is too short, too sparse, or schema-invalid
     (no silent remaps of unknown columns to Beijing names).
  4. Unit tests + a small fixture CSV that is *not* the Beijing schema.
  5. Wire Streamlit (or a CLI) to preview schema / missingness summary before
     impute; pretrained Beijing path remains available as the exact-schema
     fallback.
- **Exit criteria:** Upload (or load) a non-Beijing multivariate CSV → validated
  windows + masks → clear error messages on reject; docs note that imputation
  still requires a compatible checkpoint or M7 train-on-upload.
- **Walkthrough:** `docs/milestone_6_walkthrough.md` when work starts.

### M7 — Train-on-upload / adapt

- **Goal:** On a user CSV (via M6 ingest), **train or fine-tune** a score model
  on that file, then impute and download mean ± bands.
- **Tasks:**
  1. Short adaptation loop (fine-tune from a base checkpoint and/or train-from-
     scratch on small data) with smoke caps suitable for Streamlit / CPU.
  2. Fit scaler and masks **train-only** on the uploaded series (or its
     declared train split); no leakage from held-out artificial gaps used for
     a quick quality check.
  3. UI / CLI: run adapt → impute → download; surface compute limits and
     failure modes (too little data, NaN loss, timeout).
  4. Keep the v1 pretrained Beijing demo path intact; do not overwrite M2
     claim artifacts as the sole “universal” model.
  5. Minimal eval slice: smoke metrics on artificial gaps for the uploaded
     file (not a new cross-dataset SOTA claim).
- **Exit criteria:** End-to-end path on at least one non-Beijing fixture CSV:
  ingest → adapt → `K` posterior samples → downloadable mean-fill (+ optional
  multi-sample export). Documented assumptions and compute caps.
- **Walkthrough:** `docs/milestone_7_walkthrough.md` when work starts.
- **Depends on:** M6.

### M7.5 — Correctness fixes (pre-M8)

- **Goal:** Fix problems found in two code reviews (Nov 2026) before M8 sets
  routing thresholds from benchmark numbers and adds routing on top of the
  upload path. **Track A** covers model training/sampling and the evaluation
  plumbing behind the re-benchmark; **Track B** covers the app/data path
  (upload → ingest → adapt → fill → download). This is a correctness /
  quality milestone: no new product surface, datasets, or baselines. Full
  spec: **`docs/milestone_7_5_plan.md`**.
- **Why now:** M3 shows TimeFill behind linear on MAE/RMSE at MCAR 10% / 30%.
  Part of that gap is likely caused by fixable issues, and M8 would otherwise
  route around bugs instead of real method limits.
- **Track A tasks (work packages):**
  0. **WP0 Contract:** new config keys with **legacy defaults** (old configs
     reproduce old behavior); `configs/real_m7_5.yaml`,
     `configs/bench_m7_5.yaml`; `model_config.json` checkpoint sidecar;
     **split manifest** next to the checkpoint, and the benchmark refuses a
     re-prepared / mismatched split; ASSUMPTIONS Milestone 7.5 section.
  1. **WP1 Conditioning consistency:** training currently noises observed
     cells, while the sampler keeps them clean. Default fix: train with clean
     observed cells in `y_t` (`observed_input: clean`), matching the frozen
     sampler. Ablation alternative: noised training + per-step
     replacement sampling (`observed_mode: replace_noised`).
  2. **WP2 Loss parameterization:** ε-prediction (`‖ε̂−ε‖²`, score
     `= −ε̂/σ(t)`), training `t_eps = 1e-3` (separate from the sampler
     endpoint), `obs_loss_weight = 0`.
  3. **WP3 Score net v2:** residual blocks with GroupNorm and per-block time
     conditioning (FiLM), dilations up to 32 (receptive field ≥ T),
     hidden 64, time embedding scaled (`1000·t`); v1 kept for old checkpoints.
  4. **WP4 Training hygiene:** EMA weights; checkpoint selection by fixed-set
     val **imputation** CRPS/MAE (not DSM loss); per-window mixed masks;
     variable block lengths / multiple blocks; batch 32; warmup + cosine LR.
  5. **WP5 Transforms & eval:** optional per-feature `log1p` before z-score,
     nonnegative clip on restore; per-feature and normalized-unit metrics
     next to pooled original-unit metrics; error (not an identity scaler)
     for features with no train observations; metrics are NaN when there are
     no target cells; rewrite the scaler leakage tests so they can fail.
  6. **WP6 Sampler:** diagonal diffusion (no dense `(T·F)²` matrix); median
     point estimate for MAE (mean kept for RMSE).
  7. **WP7 Re-benchmark:** M3 protocols on test × ≥3 mask seeds (mean ± std),
     block-16 extension row, ablation table, `docs/m7_5_results.md`, and an
     **M8 hand-off table** (gap regime → best method).
  8. **WP8 Housekeeping:** remove `src/data/Untitled-1.py`; mark
     under-trained M7 adapt runs `smoke_only` with a UI warning; optional
     overlapping-window stitching in the app.
- **Track B tasks (work packages):**
  - **WP-B1 Session binding:** content-hash fingerprint for adapt/impute
    binds; clear the bind on upload change and on failed adapt; bind Fill
    results to the upload too, so stale charts and downloads never show
    under a new file (including the pretrained path).
  - **WP-B2 Ingest correctness:** reject multi-entity files and excess
    duplicate hours; sort/bin the Exact path by time (or drop the hourly
    claim); reject non-finite values.
  - **WP-B3 Honest export:** first make windows carry real length, source
    row and timestamps; then the download keeps the input's rows (no pad
    rows), never overwrites native observations (demo mask only for the
    chart), flags imputed cells, carries timestamp/entity, and is visibly
    marked partial when the window cap truncates a long upload.
  - **WP-B4 Adapt guarantees:** hermetic NaN/timeout no-promote test; one
    imputer factory shared by CLI and Streamlit (parity test).
  - **WP-B5 Cleanup:** wider NA tokens, exclude calendar/index columns, drop
    dead adapt knobs, flatten captions, move `pytest` to `dev` extras.
- **Ground rules:** write only under `artifacts/m7_5/`; v1/M3/M7 artifacts and
  `docs/EVAL.md` v1 tables stay byte-identical; one WP per PR with tests.
- **Exit criteria:** All Track A WPs merged behind flags with `pytest` green;
  the benchmark runs only against a split-pinned checkpoint; one full
  M7.5 training run with `train_meta.json` (clipped-step fraction, grad norm,
  selected epoch, EMA, params, receptive field); multi-seed M7.5 benchmark +
  ablation; honest claim checklist and M8 hand-off table. *Targets (reported
  either way, not gates):* MAE ≤ linear on MCAR 30% and block 8; CRPS better
  than M3 TimeFill everywhere; coverage_90 in 0.85–0.95. **Track B:** each
  must-fix audit repro has a test that fails before and passes after; Fill
  only runs against a content-matched bind, and charts/downloads only show
  for the current upload; the download keeps the input's rows and native
  observations (or is marked partial under the window cap).
- **Out of scope:** wall-clock / irregular-Δt modelling (stays a documented
  limitation), CSDI/BRITS baselines (M9), routing (M8), multi-user / hosted
  security hardening (load model stays one person on a laptop).
- **Walkthrough:** `docs/milestone_7_5_walkthrough.md` when work starts.
- **Depends on:** M2, M3, M7 (shared adapt path picks up the new flags opt-in).

### M8 — Gap-regime routing

- **Goal:** A window-level switch between TimeFill and linear, documented as
  a **latency** policy. The M7.5 hand-off
  (`docs/m7_5_results.md`) already closed the quality question: TimeFill has
  the lower MAE and the lower CRPS on MCAR 10/30/50% and on blocks of length
  8 and 16 (MAE ratio vs linear about 0.71 down to 0.59). There is no regime
  in that table where linear or LOCF wins. MCAR 10% is scattered hours, not
  a contiguous-gap bucket; blocks of length 1, 2, and 4 were never scored.
  Do not route from the single-seed M3 table.
- **Default:** always TimeFill when an M7.5 checkpoint is loaded. Linear is
  a fast fallback when the diffusion sampler is off, or when a measured
  cutoff says a short **interior** gap is cheap enough. Right-pad cells
  (`row_index < 0`) are not gaps.
- **Tasks:**
  1. Lock the contract in ASSUMPTIONS (always-TimeFill default; pads excluded;
     window-level only; artifacts under `artifacts/m8/`).
  2. Score TimeFill vs linear by contiguous gap length (1, 2, 4, 8, 16),
     split into interior gaps and edge gaps, on the existing M7.5 checkpoint.
     Lock a cutoff only from that slice.
  3. One router: if any feature in the window has a real gap longer than the
     cutoff, TimeFill the whole window; otherwise linear. No per-feature mix
     (linear has one draw and a zero-width band).
  4. A `routed` column on the M7.5 protocols plus the length slice. Expect
     the fast setting to lose MAE and CRPS to pure TimeFill; report that loss
     next to the wall-time saving.
  5. Optional Streamlit switch (“Always TimeFill” / “Fast short gaps”) only
     after the pretrained loader reads the checkpoint sidecar. Until then the
     demo is still the M2 score net, and M3 is the wrong evidence for it.
- **Out of scope:** a second specialist, block-gap curriculum, irregular Δt,
  overlapping-window stitching. Those stay stretch.
- **Exit criteria:** Routing contract plus a table that shows when the fast
  path helps or hurts; a runnable script that applies the router. The app
  switch is optional and must label windows that have no real band.
- **Walkthrough:** `docs/milestone_8_walkthrough.md`.
- **Depends on:** **M7.5** hand-off (not M3); M3 protocol code for the
  comparison; M4/M7 only for the optional switch. Pre-M8 audit fixes
  (benchmark sidecar check, pad-aware charts, split pin, original-unit
  selection, prepare stride/split, multi-station reject, CRPS memory) are
  prerequisites and are not redone here.
- **WP0 (done).** Contract only: Milestone 8 locks in `ASSUMPTIONS.md`, `configs/bench_m8.yaml` (`artifact_dir: artifacts/m8`, M7.5 train checkpoint and scaler, `long_gap` omitted), `timefill` / `linear` in `src/baselines/route.py`.
- **Decision.** A gap is a run of zeros in the mask the imputer receives (`m_native * m_artificial` on the bench, `m_native` on an upload). Pads (`row_index < 0`) are not gaps. No `row_index` means every time index is a real hour. Cutoff stays unset until the length table.
- **Command.** `py -3 -m pytest tests/test_m8_contract.py -q` → 3 passed in 1.04s.
- **Numbers.** None. The bench file was not run.
- **WP1 (done).** Length slice on the existing M7.5 checkpoint. `label_real_runs` and `place_gap` in `src/baselines/route.py`. `scripts/run_m8_gap_slice.py` writes `artifacts/m8/gap_length.csv` for lengths 1, 2, 4, 8, 16 × interior/edge. `long_gap` stays omitted.
- **Decision.** Interior means both neighboring real hours are observed. Edge means the run includes the first or last real hour. A native gap joins the run. A pad is not a hour. Cutoff stays unset: TimeFill has the lower MAE on every row, so a finite cutoff would be a latency choice.
- **Command.** `py -3 -m pytest tests/test_m8_gap_slice.py tests/test_m8_contract.py -q` → 9 passed in 2.91s. `py -3 scripts/run_m8_gap_slice.py --config configs/bench_m8.yaml` → exit 0 in 7h 46m.
- **Numbers.** Test split, mask seed 0, sample seed 1, median MAE. Interior TimeFill/linear: length 1 is 20.8/25.8 (6526 gaps), length 16 is 50.3/78.4 (6480 gaps). Edge linear stays about 140–150. Edge length 16 has 6192 gaps.
- **WP2 (done).** `choose_window` in `src/baselines/route.py`, with `tests/test_m8_route.py`. It returns one label per `(T, F)` window: `timefill` when `long_gap` is omitted, when there is any edge run, or when there is any interior run longer than `long_gap`. Every other window is linear. Pads come from `row_index`, or from a right pad built from `valid_len` when `row_index` is omitted. A batch, a bad cutoff and an out-of-range `valid_len` all raise. `long_gap` stays omitted.
- **Decision.** A long excluded run (pad-bounded, real) stays linear. This is narrower than lock 2, which covers every real gap. It can only happen with an internal pad, and the app only right-pads. The WP1 labelling of a run that includes the first or last real hour and sits next to an internal pad as excluded is also left as is. Both are marked `shortcut:`.
- **Command.** `py -3 -m pytest tests/test_m8_route.py tests/test_m8_gap_slice.py tests/test_m8_contract.py -q` → 20 passed in 1.60s.
- **Numbers.** None.
- **WP3 (done).** Routed column for MCAR 10/30/50 and blocks 8 and 16, one seed pair, in `scripts/run_m8_routed.py`. It writes `artifacts/m8/routed.csv`. `docs/m8_results.md` records the column. `long_gap` stays omitted, so the routed numbers are the TimeFill numbers.
- **Decision.** The fast path is unused. A finite cutoff still needs a per-window stitch. Protocol 0's wall time includes compilation, and the routed row copies it.
- **Command.** `py -3 -m pytest tests/test_m8_routed.py tests/test_m8_route.py tests/test_m8_gap_slice.py tests/test_m8_contract.py -q` → 22 passed in 2.09s. `py -3 -u scripts/run_m8_routed.py --config configs/bench_m8.yaml` → exit 0 in 4h 8m. SHA-256 of `artifacts/m7_5/bench_grid/` and `artifacts/m3/` matched before and after.
- **Numbers.** n_seeds=1, mask 0, sample 1, median. Routed MAE equals TimeFill on every row: MCAR 10% 23.0 against linear 32.5, block 16 51.8 against linear 89.0. TimeFill wall time is about 49–50 min. Linear is about 0.1 s. Sampler saving is zero.

### M9 — Evidence expansion

- **Goal:** Strengthen credibility or demo friction **without** expanding the
  v1 Beijing claim by accident. One **primary** track carries the milestone
  DoD; the others are optional follow-ons.
- **Primary track (chosen): 3 — Stronger baseline / external evidence.**
  Full spec: **`docs/milestone_9_plan.md`**.
- **Why this track:** an external evaluation (Dec 2026) re-implemented the
  M3 protocol outside the repo (`scripts/external_eval/`). Against a
  gradient-boosting (GBM) imputer with a val-calibrated residual bank, M7.5
  TimeFill won on every protocol and every feature (MAE −8 to −14%, CRPS −11
  to −18%; unpaired, numpy masks). The repo still claims only vs LOCF /
  linear, compares CRPS with `K = 1` point methods, has no paired CIs, puts
  CO-dominated pooled units in the headline, and has no run in a published
  protocol. The audit also found that linear block-8 MAE does not reproduce
  (reference 63.7 vs repo 66.54 / 68.46).
- **Tasks (work packages):**
  0. **WP0 Contract + block-linear audit:** `configs/bench_m9*.yaml`,
     ASSUMPTIONS / EVAL Milestone 9 sections; repo vs reference linear on the
     same masks; any fix behind a legacy-default flag.
  1. **WP1 GBM baseline:** `src/baselines/gbm.py`, per-feature
     HistGradientBoosting on context-only features, fit on train windows,
     saved with the split-manifest hash; leakage tests.
  2. **WP2 Residual-bank wrapper:** `ResidualBankEnsemble` for any point
     imputer (`linear_resid`, `gbm_resid`), fit on val only; same CRPS /
     coverage code as TimeFill.
  3. **WP3 Benchmark run:** all methods on the same `MaskComposer` masks;
     per-cell predictions saved; TimeFill on 3 seed pairs (≈ 12 h CPU), must
     match `bench_grid/` on shared pairs.
  4. **WP4 Paired statistics:** window-bootstrap CIs and win rates vs
     TimeFill, overall and per feature; normalized (M2-std) headline table.
  5. **WP5 Literature protocol:** BeijingAir (132 features, 24 steps) via
     PyPOTS / BenchPOTS; TimeFill, CSDI, SAITS, BRITS, linear, LOCF in one
     harness on the same cells. Protocol verified from current docs first.
     GPU recommended; can run in parallel after WP0.
  6. **WP6 Cost curve:** quality vs seconds per window across `K` ×
     solver steps, next to GBM / linear, hardware recorded.
  7. **WP7 Claims and docs:** `docs/m9_results.md` claim checklist, README
     Evidence with normalized + paired headline, EVAL § M9.
  8. **WP8 (stretch) Station robustness:** extra leave-two-stations-out folds.
- **Exit criteria:** WP0–WP4, WP6, WP7 done; paired CIs for TimeFill vs every
  baseline; claim checklist filled honestly (losses included); earlier claim
  artifacts (`artifacts/m2|m3|m7|m7_5|m8`) byte-identical; WP5 either shipped
  or listed as not run, with the reason. No CSDI / SAITS / BRITS claim until
  WP5 measures it.
- **Out of scope:** model, loss, training, or sampler changes; routing
  changes; baseline tuning beyond documented defaults.
- **Other tracks (optional, later):** 1 — hosted checkpoint (downloadable
  M7.5 weights + scaler + sidecar); 2 — second domain (PhysioNet-style
  series, claims kept separate from Beijing).
- **Walkthrough:** `docs/milestone_9_walkthrough.md` when work starts.
- **Depends on:** M7.5 (claim checkpoint, split pinning, per-feature metrics),
  M8 (routing contract; WP6 only supplies numbers to it).
- **WP0 (done).** Contract and block-linear audit: `configs/bench_m9.yaml` and `configs/bench_m9_thin.yaml`, `src/eval/m9_config.py`, Milestone 9 sections in `ASSUMPTIONS.md` and `docs/EVAL.md`, `scripts/m9_audit_block_linear.py`, `tests/test_m9_contract.py`. The audit table and conclusion are in `docs/milestone_9_walkthrough.md`. `src/baselines/linear.py` is unchanged.
- **Decision.** Fills match, so there is no `linear_impl` flag. Truth is the inverse transform under `m_native`. An edge target includes a native gap that reaches time 0 or the last time. `real_config` must be `configs/real_m7_5.yaml`. `baselines.point_k` stays omitted because the runner never reads it.
- **Command.** `py -3 -m pytest tests/test_m9_contract.py -q` → 20 passed in 8.66s. `py -3 scripts/m9_audit_block_linear.py --config configs/bench_m9.yaml --mask-seeds 0-19 --reference-seeds 40` → exit 0.
- **Numbers.** Seed 0, block 8, both fills MAE 68.390 (max abs diff 4.9e-4). Same mask with the M2 mean is 68.461. JAX seeds 0–19: mean 64.71, sd 2.07, range 60.29–68.39. Numpy seeds 0–39: mean 64.03, sd 1.28, range 61.02–66.95. M7.5's 66.54 is JAX seeds 0, 1, and 2, all inside that range.
- **WP1 (done).** `src/baselines/gbm.py` adds `GbmImputer`; `src/baselines/__init__.py` does not export it. `pyproject.toml` gains an optional `baselines` extra, `tests/test_m9_gbm.py` covers it, and the seed-0 result is in `docs/milestone_9_walkthrough.md`.
- **Decision.** The cell cap is split evenly across the four families with no refill, subsample seed 123, and a native gap that is also hidden is still predicted. `early_stopping` stays sklearn `"auto"`; `impute` takes rank-3 float32 and rounds float64 inputs.
- **Command.** `py -3 -m pytest -q` → 351 passed in 153.47s.
- **Numbers.** Train fit took 31.7 s. MCAR 10% on MaskComposer mask seed 0 scored MAE 26.75 on 40,737 test cells, against reference seed 0 at 26.28, the three-seed mean 26.68, and linear 32.46 on the same mask.
- **WP2 (done).** `src/baselines/residual_bank.py` adds `ResidualBankEnsemble`; `src/baselines/__init__.py` does not export it. `tests/test_m9_residual_bank.py` covers it, `scripts/m9_residual_smoke.py` scores the thin file, and `GbmImputer.fit_meta_path` records the GBM meta file. The close note is in `docs/milestone_9_walkthrough.md`.
- **Decision.** Residuals are in scaler units, fit on val only, and MAE uses the wrapped point fill. `save(directory, overwrite=False)` stores the resid config plus the imputer class, and for GBM the sha256 of `fit_meta.json`. Duplicate `row_index` values are rejected. `--split` changes only the score split.
- **Command.** `py -3 -m pytest -q` → 357 passed in 195.19s. `py -3 scripts/m9_residual_smoke.py` and `py -3 scripts/m9_residual_smoke.py --split test --overwrite` both exited 0.
- **Numbers.** Both runs use `k_samples` 50, mask seed 0, and the first 64 windows. MCAR 10% on val: linear_resid MAE 24.47, CRPS 19.23, coverage_90 0.893; gbm_resid MAE 21.23, CRPS 16.66, coverage_90 0.881. On test: linear_resid MAE 22.88, CRPS 18.29, coverage_90 0.895; gbm_resid MAE 19.25, CRPS 14.87, coverage_90 0.877. Reference CRPS is 26.14 and 20.91; 64 windows are not that table.
- **WP3 (done).** `src/eval/m9_benchmark.py` scores GBM and both residual banks from `scripts/run_m3_benchmark.py` when `methods` is not only timefill, locf, and linear. `src/eval/m3_benchmark.py` skips TimeFill unless it is listed, `src/eval/m3_table.py` records GBM as `K = 1`, and `tests/test_m9_benchmark.py` covers the session. The close note is in `docs/milestone_9_walkthrough.md`.
- **Decision.** TimeFill's stored point and normalized MAE are the median of the float32 samples; baselines use the point fill. Thin and smoke skip the frozen-grid numeric check. A sample that does not fit in float16 stays float32. `aggregate_seed_metric_rows` is unchanged, so baseline summary std shrinks by about `sqrt(3/4)`.
- **Command.** `py -3 -m pytest tests/test_m9_benchmark.py tests/test_m3_benchmark_helpers.py tests/test_m9_contract.py -q` → 40 passed in 13.67s. `py -3 scripts/run_m3_benchmark.py --config configs/bench_m9_thin.yaml --overwrite` and `py -3 scripts/run_m3_benchmark.py --config configs/bench_m9.yaml` both exited 0.
- **Numbers.** The claim run took 11 h 35 min. Consistency is `ok: true`, `n_matched` 15, and the largest TimeFill gap is 1.9e-6. GBM MAE is 26.77 / 30.50 / 36.10 against 26.68 / 30.11 / 35.75. Block 8 GBM is 50.10 against 47.22; normalized block-8 GBM MAE is 0.2088 against 0.208. `preds/mcar50_m2_s1.npz` keeps one CO draw of 120,341 as float32.
- **WP4 (done).** `src/eval/paired.py` and `scripts/m9_paired.py` write `paired.csv`, `headline.csv`, and `headline_meta.json` from the WP3 prediction files. `tests/test_m9_paired.py` covers them, and the close note is in `docs/milestone_9_walkthrough.md`.
- **Decision.** Pairing uses the sample-seed-1 mask seeds, a strict per-metric win rate, the filename slug, and a percentile interval; a window with no targets is dropped, and `feature = all` stays the original-unit window mean. A `K = 1` method uses its stored float32 point, residual and TimeFill coverage stays on the saved samples (about 0.003 from `metrics_summary.csv`), and the M2 std goes to `headline_meta.json` while `normalized_std.json` stays unchanged.
- **Command.** `py -3 -m pytest tests/test_m9_paired.py -q` → 6 passed in 3.64s. `py -3 scripts/m9_paired.py --config configs/bench_m9.yaml --overwrite` exited 0 in 128.48s, and `py -3 -m pytest -q` → 376 passed in 206.87s.
- **Numbers.** `paired.csv` has 350 rows and `headline.csv` has 30, and every `gbm_resid − timefill` interval excludes zero. Overall MAE gaps are 3.82, 3.79, 3.00, 8.81, and 14.51 on mcar10, mcar30, mcar50, block 8, and block 16; block-8 `gbm_resid` normalized MAE is 0.2088.
- **WP6 (done).** `src/eval/m9_cost.py`, `scripts/m9_cost_curve.py`, and `tests/test_m9_cost.py` write `artifacts/m9/cost/cost_curve.csv` and `cost_curve.png`. `src/eval/metrics.py` adds `empirical_crps_fair`, `scripts/m9_fair_crps.py` writes `artifacts/m9/cost/fair_crps.csv`, and the close note is in `docs/milestone_9_walkthrough.md`.
- **Decision.** The named winner uses distinct-draw CRPS for TimeFill and the stored score for `gbm_resid`, because those 50 values are fixed quantiles `(k + 0.5) / 50`. The cost CSV keeps the self-pair CRPS, one mask seed and one sample seed, original units, compile time off the per-window clock, and a bank fit time equal to the saved GBM fit plus an unsaved val-split fit.
- **Command.** `py -3 -m pytest -q` → 400 passed in 168.49s. `py -3 scripts/m9_cost_curve.py --config configs/bench_m9.yaml --overwrite` exited 0 in 3 h 22 min, and `py -3 scripts/m9_fair_crps.py --config configs/bench_m9.yaml` exited 0 in about 16 min.
- **Numbers.** On an AMD Ryzen 9 8945HS, CPU only, K=8, 20 steps beats `gbm_resid` on both protocols (MCAR 22.45 vs 23.06, block 8 32.11 vs 37.82) at 0.065-0.070 s per window. The table score instead names K=8, 50 steps (MCAR 22.21 vs 23.06, 0.169 s); K=50, 100 steps took 2319 s and 2265 s.

---

## Key References (anchor the problem and method)
1. Tashiro et al., *CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation*, NeurIPS 2021.
2. Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations*, ICLR 2021.
3. Oh et al., *Stable Neural Stochastic Differential Equations in Analyzing Irregular Time Series Data*, ICLR 2024.
4. Silva et al., PhysioNet ICU multiparameter time-series resources (irregular clinical data).
5. Kidger et al., Neural CDEs / Diffrax ecosystem (continuous-time numerics in JAX).

---

## Risks and Mitigations
| Risk | Mitigation |
|------|------------|
| Flat MLP ignores temporal structure | Use temporal score architecture from Phase 1 |
| Irregular time is hard | Start with windowed regular grids + masks; add time encodings next (still deferred after M7.5: timestamps are validated but unused by the model) |
| Sampling too slow for Streamlit | Pretrained checkpoints; fewer steps / smaller `K` in the UI |
| Overclaiming vs CSDI | Position as continuous-time / irregular-time JAX implementation with uncertainty UX, not “first ever imputer”; M9 WP5 measures CSDI in one harness before any claim |
| Metric gaming | Pre-register protocols in Phase 0; report failures |
| Project collapses into “CSDI in JAX” | Keep SDE+Diffrax primary; ship irregular-time or label it deferred; benchmark vs CSDI in M3 |
| Universal path overclaims v1 Beijing results | Keep M6–M9 claims scoped; do not silently remap schemas or merge eval tables |
| Train-on-upload too slow / unstable on CPU | Smoke caps, fine-tune-from-base, clear timeouts; hosted checkpoint (M9) for pretrained demo |
| Train/sample conditioning mismatch or high-variance DSM loss degrades imputations | M7.5 WP1–WP2: consistent observed-cell handling, ε-prediction, `t_eps=1e-3` |
| Noisy checkpoint selection picks a lucky epoch | M7.5 WP4: EMA + selection by fixed-set val imputation metrics |
| Single-seed benchmark overstates small MAE gaps | M7.5 WP7: ≥3 mask seeds, mean ± std |
| M8 routes short gaps to linear because M3 MAE said so | M7.5 hand-off: TimeFill wins every listed protocol; routing is latency only, and only after a gap-length slice |
| App returns fills for the wrong upload, or the download mixes invented / overwritten cells | M7.5 Track B: content-hash binds, clear on failure, native-preserving export without pad rows |
| Re-preparing data silently leaks train windows into "test" | M7.5 WP0: split manifest next to the checkpoint; benchmark refuses a mismatch |
| M7.5 refactor silently changes v1 numbers | Legacy-default flags, checkpoint sidecar + fallback, frozen-artifact rule |
| Claims only vs weak baselines; CRPS "wins" vs `K = 1` point fills | M9 WP1–WP3: GBM and residual-bank probabilistic baselines on the same masks |
| Small gaps read as wins without paired evidence; CO dominates pooled metrics | M9 WP4: paired window-bootstrap CIs, per-feature and normalized headline |
| Baseline implementation differs from its spec (block-8 linear does not reproduce) | M9 WP0: audit vs the external reference on identical masks; fix behind a flag |
| Quality gains hide a large compute cost | M9 WP6: cost curve (K × steps) next to GBM / linear, hardware recorded |

---

## Stretch Goals (unscheduled; promote before implementing)
- True irregular-time latent Neural SDE encoder–decoder
- Block-gap curriculum and longer horizons (partially overlapping M8; full
  curriculum stays stretch unless pulled into M8 DoD)
- Constrained imputation (business / physical bounds) during reverse sampling
- Simple privacy risk discussion (memorization checks) if synthetic export is
  emphasized
- Synthetic trajectory export as a first-class product feature (optional v1.1
  idea from Phase 3; still secondary to imputation)

## Relation to Prior Art (CSDI)

This project is **not** a from-scratch invention of diffusion imputation.
It is intentionally positioned relative to CSDI (Tashiro et al., NeurIPS 2021).

**Shared with CSDI**
- Probabilistic multivariate time-series imputation
- Self-supervised masking of observed values during training
- Conditioning the generative process on observations + masks
- Multi-sample inference for means and uncertainty bands

**Deliberate differences (project wedge)**
1. **Continuous-time formulation:** VP-SDE forward process and reverse-time SDE
   (Song et al.), not a discrete DDPM-style denoising chain as the primary object.
2. **Numerics:** sampling via Diffrax SDE solvers (e.g. Euler–Maruyama / Heun),
   with an explicit continuous-time score network \(s_\theta\).
3. **Irregular time (emphasized goal):** treat timestamps / uneven \(\Delta t\) as
   first-class inputs (time encodings; avoid silently assuming a dense regular grid
   without documenting it).
4. **Product layer:** Streamlit workflow for data scientists (CSV → calibrated
   bands → download), with a frozen evaluation contract (`docs/EVAL.md`).
5. **Baselines:** LOCF and linear interpolation required; **CSDI (or a faithful
   discrete conditional diffusion baseline) strongly preferred in M3** so gains
   are measured, not assumed.

**Non-claims**
- We do not claim to be the first conditional score-based imputer.
- A JAX port of CSDI alone is **out of scope** as the project definition of done.
- If irregular-time support is deferred, the README/plan must say so and must not
  advertise it as a completed differentiator.
