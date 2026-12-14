# M9 literature protocol (BeijingAir)

This file records the protocol, the measured table, and the published
reference. It does not claim that TimeFill beats CSDI, BRITS, SAITS,
or linear interpolation.

## Protocol

Loader: `benchpots.datasets.preprocess_beijing_air_quality` as documented
for PyPOTS 2.1. The setting we run is the TSI-Bench Table 2 cell: rate
0.1, pattern `point`, 24 steps, 132 features (12 stations × 11 numeric
columns, `wd` dropped). `subseq` and `block` are loader patterns and are
not trained.

Month split: first 28 months train, next 10 validation, the rest test.
Train `StandardScaler`, no log1p. If that scaler cannot fit the dataset's
own NaNs, prepare refits with `nanmean` / `nanstd` (`ddof=0`) and leaves
those NaNs missing. The sentence that actually happened is
`docs/m9_literature_protocol.json` (`scaler_note`, `seed_note`,
`versions`).

Stored windows use sentinel `0.0` on native NaNs and mask `1` on finite
cells. An observed 0 stays 0. Every method reads a context with the
sentinel on hidden cells. Scored cells are native-observed and hidden.

`linear` and `locf` are the repo imputers. They fill a gap at the start
or end of a window with the train mean. `lerp` and `locf_pypots` are
PyPOTS `Lerp` and `LOCF`, which back-fill and forward-fill those edges.
The published 0.112 check is `lerp`, not repo `linear`.

PyPOTS neural models fit on the masked train array and a val set
`{"X", "X_ori"}`, so the best checkpoint uses the protocol's held-out
cells. Train `X` does not include `X_ori`. TimeFill is a new train of
the M7.5 architecture (`configs/real_m9_beijingair.yaml`). Prepare
stores the train native mask as the protocol context mask, with the
sentinel on hidden cells, so TimeFill and PyPOTS train on the same
cells. Val and test native masks stay the dataset's own missingness.
The trainer then draws its own mixed masks on top. Scoring uses the
protocol indicating mask, saved before that train alignment. Before
sampling, the test context is passed through the checkpoint scaler;
the inverse puts the samples back in the stored z-scores.

Point MAE / MSE / MRE for CSDI and TimeFill are the mean of `K=50`
samples. CRPS and `coverage_90` use those same cells. The spec allows
one seed only for CSDI and TimeFill, and asks for 3 seeds for the
other methods when compute allows. The results table is keyed by
method and seed. SAITS and BRITS should be run at seeds 0, 1, and 2.
A row also records `protocol_sha`, `device`, and, for TimeFill,
`checkpoint_sha`. A merge into a file scored on a different mask hash
is refused.

CSDI width is the CSDI paper appendix (4 layers, 64 channels, 8 heads,
embeddings 128 / 16 / 128) plus the PyPOTS constructor defaults
(`n_diffusion_steps=50`, `quad`, `beta` 0.0001 to 0.5, `epochs=100`,
`batch_size=32`). SAITS uses the PyPOTS quick-start widths at
`epochs=100`. BRITS uses `rnn_hidden_size=64`. These are not the
TSI-Bench hyperparameter search. The run note records the parameter
count next to the published counts below.

## Measured table

Test set, 95,418 scored cells, one mask file. SAITS and BRITS are the
mean over seeds 0, 1, and 2. The ± value is the sample standard
deviation of MAE. CSDI and TimeFill are one seed, and their point
metrics are the mean of 50 samples.

| Method | MAE | MSE | MRE | CRPS | coverage_90 | Paper MAE / MSE / MRE |
| --- | --- | --- | --- | --- | --- | --- |
| lerp | 0.114 | 0.146 | 0.151 | | | 0.112 / 0.114 / 0.149 |
| locf_pypots | 0.191 | 0.286 | 0.254 | | | 0.188 / 0.243 / 0.250 |
| csdi | 0.102 | 0.376 | 0.136 | 0.068 | 0.830 | 0.102 / 0.507 / 0.135 |
| brits | 0.124 ± 0.001 | 0.102 | 0.165 | | | 0.127 / 0.101 / 0.169 |
| saits | 0.146 ± 0.001 | 0.136 | 0.194 | | | 0.155 / 0.124 / 0.206 |
| timefill | 0.154 | 0.119 | 0.204 | 0.116 | 0.766 | |
| linear | 0.170 | 0.232 | 0.227 | | | edge fill, not the paper row |
| locf | 0.191 | 0.286 | 0.254 | | | edge fill, not the paper row |

On this benchmark TimeFill is behind CSDI on MAE, CRPS, and coverage,
and behind PyPOTS linear on MAE. No win is claimed.

- TimeFill and CSDI each have one seed. Their point metrics are the
  mean of 50 samples, not the paper's single draw.
- TimeFill's width was raised from 64 to 256. The width-64 result
  (MAE 1.373) stays on record and is not this row. Same network design
  and trainer.
- TimeFill trains with its own random masks on the same visible train
  cells PyPOTS sees. Scoring uses the protocol masks.
- CSDI, SAITS, and BRITS widths are the CSDI paper appendix and the
  PyPOTS quick-start, not the TSI-Bench search.

## Reference column

Du et al., arXiv:2406.12747v2, BeijingAir, 10% point missing. MAE / MSE /
MRE, normalized. Parentheses are the paper's standard deviation.

| Method | MAE | MSE | MRE | Parameters |
| --- | --- | --- | --- | --- |
| linear | 0.112 | 0.114 | 0.149 | |
| LOCF | 0.188 | 0.243 | 0.25 | |
| CSDI | 0.102 (0.010) | 0.507 (0.235) | 0.135 (0.014) | 244,833 |
| BRITS | 0.127 (0.001) | 0.101 (0.002) | 0.169 (0.001) | 3,598,496 |
| SAITS | 0.155 (0.004) | 0.124 (0.004) | 0.206 (0.005) | 7,153,808 |

A gap against these numbers is reported. It is not tuned away. Linear
near 0.112 is the check that the data protocol matches this table.

## Commands

```text
py -3 -m pip install -e ".[literature]"
py -3 scripts/prepare_m9_beijingair.py
py -3 scripts/run_m9_literature.py --methods lerp,locf_pypots,linear,locf
py -3 scripts/run_m9_literature.py --methods saits
py -3 scripts/train_m2_real.py --config configs/real_m9_beijingair.yaml
py -3 scripts/run_m9_literature.py --methods saits --seed 1
py -3 scripts/run_m9_literature.py --methods saits --seed 2
py -3 scripts/run_m9_literature.py --methods brits
py -3 scripts/run_m9_literature.py --methods brits --seed 1
py -3 scripts/run_m9_literature.py --methods brits --seed 2
py -3 scripts/run_m9_literature.py --methods csdi,timefill
```

The first `saits` call is the check that a val set with native NaNs is
accepted. Repeat a finished seed with `--overwrite`. A new prepare
changes the mask-file hash, and `--overwrite` will not merge into the
old table: delete `artifacts/m9/literature/results.csv` and
`docs/m9_literature_results.csv` first. `train_m2_real.py`
is 200 epochs and 400 steps per epoch at F=132. If that is too slow,
record the cost. Do not change the architecture.
