# Milestone 8 Walkthrough — Gap-regime routing

## What M8 is

From `plan.md`:

> **M8 — Gap-regime routing:** a window-level switch between TimeFill and
> linear, documented as a **latency** policy. The M7.5 hand-off already
> closed the quality question.

M8 is the next post-v1 milestone after M7.5. It does **not** pick a better
imputer per gap. On the seed-averaged M7.5 grid, TimeFill has the lower MAE
and the lower CRPS on every row (MCAR 10/30/50%, block 8, block 16). The MAE
ratio versus linear runs from about **0.71** (MCAR 10%) to about **0.59**
(block 16). LOCF is worse than linear on every row. Coverage of the 90% band
stays near 0.88–0.91.

Source of truth: [`docs/m7_5_results.md`](m7_5_results.md), section
**M8 hand-off**. Do not retune those sentences from the single-seed M3 table.
M3 had TimeFill behind linear on MAE at MCAR 10% and 30%. M7.5 closed that.

**Success look:**  
A documented rule, one function that applies it, and a table that shows the
fast path losing accuracy and saving time (or the reverse, if the length
slice surprises us). Default behavior stays **always TimeFill**.

**Explicitly out of scope for M8:**

| Deferred | What |
|---|---|
| Stretch | Second specialist network, block-gap curriculum, irregular Δt, overlapping-window stitching |
| **M9** | Hosted checkpoint, second domain, CSDI / BRITS / Transformer |
| Pre-M8 audit | In the code: bench sidecar check (missing keys skipped), nonempty artifact dir needs `--overwrite`, `--smoke` refuses `artifacts/m3` and `artifacts/m7_5/bench_grid`, pad-aware charts, split pin, original-unit selection on the next train (current checkpoint unchanged), `stride < seq_len` refused unless the split is by entity, multi-station reject, CRPS via the sorted pairwise formula (no K×K block). |

M8 must **not** write into `artifacts/m3/` or `artifacts/m7_5/bench_grid/`,
and must **not** describe a fast linear fill as a quality win.

---

## Why this is not "short gaps → linear"

The hand-off labels "Short MCAR (10%)" are **random missing cells**, mostly
isolated hours. They are not a contiguous run of length 1 or 2. Blocks of
length **1, 2, and 4 were never scored**. Block 16 is an extension row, not
part of the frozen M3 protocol.

A router that keys off contiguous run length cannot copy the MCAR 10% row
into a "small" bucket. Until the length slice in WP1 exists, the only honest
cutoff is **no cutoff**: every real gap uses TimeFill.

Linear on an edge (a run that touches the start or end of the window) falls
back to the train-feature mean. That is a weak fill. The fast path, if WP1
justifies one, is **interior** gaps only.

---

## Scope map (plan → M8)

| Plan piece | In M8? | What you actually build |
|---|---|---|
| M7.5 hand-off | **Read only** | Who wins where. Do not re-bench the claim grid to invent a quality split. |
| M3 protocol code | **Reuse** | Same MCAR rates and block lengths, plus a length slice. New artifacts under `artifacts/m8/`. |
| `LinearImputer` | **Reuse** | Fast path. LOCF stays a reported baseline, not a third route. |
| Reverse SDE | **Reuse** | Whole window or not at all. |
| M4 / M7 app | **Optional, last** | Toggle only after the pretrained loader reads the sidecar. |
| New model / curriculum | **No** | |

---

## Assumptions: carry forward vs lock

`ASSUMPTIONS.md` locks M1–M7.5. Add a Milestone 8 section. Do not rewrite
Beijing v1 or the M7.5 claim table.

### Carry forward

1. **Tensor / mask contract:** `(B, T, F)`; `1` = observed, `0` = missing;
   missing `x` = sentinel `0.0`.
2. **Scored cells:** `m_native == 1` and artificially missing. Native gaps
   have no ground truth.
3. **Pads:** `row_index < 0` (or `t >= valid_len`) are not hours. Charts
   already hide them. The router must ignore them too.
4. **Units:** metrics in original units. Median for MAE, mean for RMSE,
   ensemble CRPS. Linear / LOCF stay degenerate `K = 1`.
5. **Evidence scope:** TimeFill vs LOCF / linear only. No CSDI claim.
6. **Windows:** non-overlapping length 64 unless prepare is re-run on purpose.
   Overlap and stitching stay out of this milestone.

### Lock for M8

1. **Default policy:** always TimeFill when the loaded checkpoint is the
   M7.5 (eps, clean-observed, diagonal) model.
2. **Fast policy (optional):** one cutoff `long_gap`. If any feature in the
   window has a real gap longer than `long_gap`, TimeFill the **whole**
   window. Otherwise linear-fill that window. A real gap is a contiguous
   run of missing hours in the observation mask the imputer receives
   (`m_native * m_artificial` on the bench, `m_native` on an upload),
   with `row_index >= 0`.
3. **No per-feature mix** inside one window. Linear has one draw and a
   zero-width interval; mixing it with diffusion samples breaks the band.
4. **Edge gaps** do not take the fast path unless WP1 shows they are cheap.
   Until then, an edge run forces TimeFill for that window.
5. **Cutoff:** unset (always TimeFill) until WP1 writes the length table.
   A number chosen before that table is a guess.
6. **Bands on a linear window:** label them as point fills (no real
   uncertainty). Do not draw a pretend 10–90% band of width 0 as if it were
   calibrated.
7. **Artifacts:** `artifacts/m8/` only.
8. **App:** the Exact demo still loads the M2 score net
   (`app/session_impute.py` shortcut: legacy solve flags). Do not put the
   fast-path switch on that path. M3 is the matching evidence for M2, and
   this milestone is forbidden to use it for thresholds.

---

## Decisions locked

| Decision | Choice |
|---|---|
| Quality routing | No. TimeFill wins every hand-off row. |
| Default | Always TimeFill |
| Grain | Whole window |
| Fast method | Linear. LOCF is reported, not routed to. |
| Which gaps may be fast | Interior only, and only after WP1 |
| Pads | Never a gap |
| Checkpoint for the table | Existing M7.5 train artifacts, not a new train |
| Where numbers go | `artifacts/m8/` and `docs/m8_results.md` |
| App switch | Optional, after sidecar wiring, and labeled |
| Specialist / curriculum | Not in this DoD |

---

## Suggested repo layout

Keep M1–M7.5. Add a router beside the baselines; do not fork the sampler.

```text
ASSUMPTIONS.md                     # EDIT: Milestone 8 section
docs/
  milestone_8_walkthrough.md       # this file
  m8_results.md                    # NEW when WP3 finishes
  EVAL.md                          # EDIT: one note, routed column ≠ M3/M7.5 claim tables
plan.md                            # M8 section (this decision)
README.md                          # Future work when M8 ships
src/baselines/
  linear.py                        # REUSE
  route.py                         # NEW: gap runs + window choice
scripts/
  run_m8_gap_slice.py              # NEW: length × interior/edge on the M7.5 ckpt
  run_m3_benchmark.py              # REUSE as a library; do not point it at bench_grid
configs/
  bench_m8.yaml                    # NEW: artifact_dir artifacts/m8, same protocols
app/
  session_impute.py                # EDIT only in WP4: read sidecar before any toggle
  streamlit_app.py                 # EDIT only in WP4
tests/
  test_m8_route.py                 # NEW: pads ignored, edge forces TimeFill, window grain
artifacts/
  m8/                              # NEW outputs (gitignored like other benches)
```

---

## Work packages (do in this order)

### WP0 — Contract (short)

- Add **Milestone 8** to `ASSUMPTIONS.md` with the locks above.
- `configs/bench_m8.yaml`: same protocols as `configs/bench_m7_5.yaml`,
  `artifact_dir: artifacts/m8`, checkpoint and scaler pointing at the M7.5
  train dir. `long_gap` omitted means always TimeFill.
- State the banned behaviors: overwrite `artifacts/m3/` or
  `artifacts/m7_5/bench_grid/`; route from M3; count pads as gaps; mix
  linear and TimeFill inside one window; call the fast path more accurate.

**Done when:** assumptions and the bench YAML exist, and a test file can
import the policy names.

---

### WP1 — Gap-length slice (before any cutoff)

On the **existing** M7.5 checkpoint (do not retrain), score TimeFill and
linear in original units for contiguous gaps of length **1, 2, 4, 8, 16**.

Split each length into:

- **Interior:** the run has an observed hour on both sides, in that feature.
- **Edge:** the run touches time 0 or time `T-1`, or has no neighbor on one
  side because of a native gap. Pads do not count as either.

Reuse `LinearImputer` and the benchmark imputer. One mask seed is enough to
**choose** a cutoff; if the MAE gap is small, say so and keep always-TimeFill.
Write `artifacts/m8/gap_length.csv`.

**Done when:** the CSV exists and the cutoff in config is either still unset
or copied from a row in that CSV. No cutoff without a row.

---

### WP2 — Router

One function, used by the script and (later) the app:

- Input: values, the observation mask, `row_index` (or `valid_len`), `long_gap`.
- A gap is a run of zeros in that mask on hours with `row_index >= 0`, per
  feature. On the bench the mask is `m_native * m_artificial`. On an upload
  it is `m_native`.
- Output: `"timefill"` or `"linear"` for the **window**.
- `long_gap is None` → `"timefill"`.
- Any edge run, or any interior run longer than `long_gap` → `"timefill"`.
- Otherwise `"linear"`.

Tests (hermetic, no checkpoint):

- All-observed window → linear when a cutoff is set (nothing to spend the
  sampler on).
- One interior run of length `long_gap` → linear; length `long_gap + 1` →
  TimeFill.
- A pad tail (`row_index` −1) does not flip the window to TimeFill.
- An edge run flips the window to TimeFill even if the run is short.
- Two features: a long gap on one feature sends the whole window to TimeFill.

**Done when:** `tests/test_m8_route.py` fails if pads count or if two
methods are chosen inside one window.

---

### WP3 — Routed column

Run the M7.5 protocols (MCAR 10/30/50, block 8, block 16) with three methods:
TimeFill, linear, and **routed** (the WP2 rule). Same seeds as the claim
grid if the machine can take it; a single seed pair is allowed if the note
says `n_seeds=1` and does not replace `docs/m7_5_results.md`.

Record MAE, CRPS, and wall time. Expect routed-to-linear to **lose** MAE and
CRPS to pure TimeFill whenever the cutoff is finite. Publish the loss beside
the time saving in `docs/m8_results.md`.

If WP1 left the cutoff unset, the routed column equals TimeFill and the note
says the fast path is unused. That still meets the exit criterion.

**Done when:** `docs/m8_results.md` states when routing helps or hurts, and
the claim CSVs under `artifacts/m7_5/bench_grid/` are untouched.

---

### WP4 — App switch (optional; skip if time is gone)

Do this only after `SessionImputer.from_app_config` reads
`parameterization` (and the sample end time) from the checkpoint sidecar.
Until that lands, the demo is the M2 score net and must stay always-TimeFill
with no switch.

Then:

- Toggle: **Always TimeFill** (default) / **Fast short gaps**.
- A linear window’s chart says the band is a point fill.
- Download path unchanged: native observations kept, pads omitted.

**Done when:** the switch is absent, or it is present and refuses to run
on a score-net checkpoint that the sidecar marks as eps (or the reverse).

---

## Exit checklist

- [ ] `ASSUMPTIONS.md` Milestone 8 (default, pads, window grain, artifacts)
- [ ] `artifacts/m8/gap_length.csv` (lengths 1, 2, 4, 8, 16 × interior/edge)
- [ ] Cutoff unset, or set from that CSV
- [ ] `src/baselines/route.py` (or the same logic in one place) + `tests/test_m8_route.py`
- [ ] Routed column vs pure TimeFill and linear; losses and timing written down
- [ ] `docs/m8_results.md`; M3 and M7.5 claim files byte-identical
- [ ] App switch omitted, or sidecar-checked and labeled
- [ ] `pytest tests/test_m8_route.py -q` green

---

## Order

| Step | Focus |
|---|---|
| 1 | WP0 contract + `bench_m8.yaml` |
| 2 | WP1 length slice. Stop and read the CSV before choosing `long_gap`. |
| 3 | WP2 router + tests |
| 4 | WP3 routed column + `docs/m8_results.md` |
| 5 | WP4 only if the sidecar loader is in |

---

## Risks

| Risk | What to do |
|---|---|
| Someone routes from M3 MAE (linear ahead on easy MCAR) | Hand-off table is the only input. M3 stays a historical footnote. |
| Fast path sold as more accurate | Results note leads with the MAE/CRPS loss. |
| Pad tail looks like a long gap | Router uses `row_index >= 0`, same as the download. |
| Per-feature mix breaks the band | One method per window. |
| App toggle on the M2 checkpoint | WP4 blocked until the sidecar is read. |
| New bench overwrites `bench_grid/` | `artifact_dir` is `artifacts/m8` only. |
