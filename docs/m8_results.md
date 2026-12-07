# M8 results — routed column

One seed pair on the M7.5 protocols. `long_gap` is omitted, so every window
is TimeFill. The fast path was unused. Routed MAE, CRPS, and wall time match
TimeFill on every row. The accuracy loss is zero. The sampler saving is zero.

This file does not replace `docs/m7_5_results.md`. The claim files under
`artifacts/m7_5/bench_grid/` and `artifacts/m3/` were byte-identical before
and after the run.

**Run:** `configs/bench_m8.yaml`, checkpoint and scaler from
`artifacts/m7_5/train/checkpoints/`, test split, `point_estimate=median`,
mask seed 0, sample seed 1, `n_seeds=1`. Source:
`artifacts/m8/routed.csv`.

The recorded commands did not pass `--real-config`. At the results commit
`015c46d`, `scripts/run_m8_routed.py` already defaulted to
`configs/real_m7_5.yaml`. The gap-length script did the same at `6084b49`.
Commit `7d34f7b` only wrote that path into `configs/bench_m8.yaml`. These
numbers were not re-run.

The cutoff stays unset because `artifacts/m8/gap_length.csv` already shows
TimeFill with the lower MAE at every length. Interior length 1 is 20.8
versus linear 25.8. Edge linear stays about 140–150.

## Protocols

Routed is omitted from the table because it copies the TimeFill row,
including wall time. Linear CRPS equals linear MAE because the fill is one
draw.

| Protocol | TimeFill MAE | Linear MAE | TimeFill CRPS | Linear CRPS | TimeFill s | Linear s |
|---|---:|---:|---:|---:|---:|---:|
| MCAR 10% | 23.0 | 32.5 | 17.1 | 32.5 | 3023.4 | 0.1 |
| MCAR 30% | 26.0 | 36.8 | 19.4 | 36.8 | 2985.5 | 0.1 |
| MCAR 50% | 32.4 | 44.7 | 24.1 | 44.7 | 2935.7 | 0.1 |
| Block 8 | 41.8 | 68.4 | 30.6 | 68.4 | 2938.8 | 0.1 |
| Block 16 | 51.8 | 89.0 | 38.2 | 89.0 | 2942.5 | 0.1 |

MCAR 10% is the first protocol, so its TimeFill and routed wall times
include compilation. That row is 38 s above MCAR 30%. The later four rows
are the steady sampler times, about 49 minutes. Linear is about 0.1 s and
is the worse fill on every protocol.

TimeFill's clock includes restoring the `K = 50` samples to original units.
Linear's clock is the fill itself.
