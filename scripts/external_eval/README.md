# External evaluation — reference code (December 2026)

Independent numpy / scikit-learn reimplementation of the M3 protocol, written
outside the repo's evaluation code. Read-only reference for
`docs/milestone_9_plan.md` (M9 ports these baselines into `src/baselines/`).

- `common.py` — data loading, numpy MCAR / block masks, LOCF, linear, metrics
  (CRPS uses the same ensemble estimator as `src/eval/metrics.py`).
- `reference_linear_locf.py` — LOCF / linear / mean over 5 mask seeds.
- `reference_gbm_residual.py` — per-feature HistGradientBoosting imputer
  (fit on train stations) and residual-bank ensembles for GBM and linear
  (calibrated on val stations), scored on test over 3 mask seeds.
- `*_results.json` — the outputs quoted in the plan.

Run from the repo root (needs numpy, scikit-learn):

    python scripts/external_eval/reference_linear_locf.py
    python scripts/external_eval/reference_gbm_residual.py

`TIMEFILL_ROOT` overrides the repo root. Masks are drawn with numpy, so they
match the repo's mask distribution, not its exact cells.
