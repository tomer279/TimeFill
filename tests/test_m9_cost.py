"""WP6 tests: the cost-curve grid, the winner rule, and the output files.

Tests
-----
test_grid_is_mcar30_block8_and_nine_timefill_settings
    MCAR 30% and block 8, nine TimeFill pairs, and the three baselines.
test_seconds_per_window_excludes_compile
    Per-window time divides impute seconds only.
test_cheapest_beating_picks_fastest_strict_win
    Fastest strict CRPS win; a sweep of losses is none; equal time
    prefers the smaller ``K * steps``.
test_beating_on_both_requires_the_same_pair
    Lowest total seconds among pairs that beat both protocols.
test_bench_claim_rows_must_match
    Full-precision bench rows pass, including one float step of noise.
test_fair_crps_drops_self_pairs
    Distinct-draw CRPS removes the zero pairs a stored CRPS keeps.
test_timefill_mae_uses_median
    TimeFill MAE is the sample median. A ``K=1`` mean score is the point.
test_csv_and_figure_round_trip
    Locked CSV columns, a log-x figure, and a hardware check.
test_nonempty_cost_dir_needs_overwrite
    A directory that already holds a CSV needs ``overwrite=True``.
test_refuses_frozen_and_bench_dirs
    Frozen claim directories and ``artifacts/m9/bench`` are refused.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.eval.m3_table import ProtocolKey

REPO_ROOT = Path(__file__).resolve().parents[1]
_BENCH_M9_PATH = REPO_ROOT / "configs" / "bench_m9.yaml"

_MCAR_NAME = "mcar"
_BLOCK_NAME = "block"
_MCAR_RATE = 0.30
_MCAR_LOW = 0.10
_MCAR_HIGH = 0.50
_BLOCK_LEN = 8
_BLOCK_EXTRA = 16
_N_COST_PROTOCOLS = 2

_TIMEFILL = "timefill"
_LINEAR = "linear"
_GBM = "gbm"
_GBM_RESID = "gbm_resid"
_K_VALUES = (8, 20, 50)
_STEP_VALUES = (20, 50, 100)
_N_TIMEFILL = len(_K_VALUES) * len(_STEP_VALUES)
_BASELINE_K = 1
_RESID_K = 50

_IMPUTE_SECONDS = 20.0
_COMPILE_SECONDS = 10.0
_N_WINDOWS = 4
_PER_WINDOW = _IMPUTE_SECONDS / _N_WINDOWS

_RESID_CRPS = 10.0
_WORSE_CRPS = 11.0
_MID_CRPS = 9.0
_BEST_CRPS = 8.0
_FAST_SECONDS = 0.1
_MID_SECONDS = 0.4
_SLOW_SECONDS = 2.0
_TIE_SECONDS = 1.0
_FAST_K = 8
_FAST_STEPS = 20
_MID_K = 20
_MID_STEPS = 50
_SLOW_K = 50
_SLOW_STEPS = 100
_HEAVY_K = 50
_HEAVY_STEPS = 20
_LIGHT_K = 20
_LIGHT_STEPS = 20
_LIGHTEST_K = 8
_LIGHTEST_STEPS = 20
_NOISE_FAST_MCAR = 0.2
_NOISE_MID_MCAR = 0.9
_NOISE_FAST_BLOCK = 0.9
_NOISE_MID_BLOCK = 0.1
_CLAIM_K = 50
_CLAIM_STEPS = 100
_MCAR_CELLS = 122172
_BLOCK_CELLS = 50909
_MCAR_TF = (26.039127349853516, 19.420501708984375, 0.8991422057151794)
_MCAR_RESID = (29.869094848632812, 23.05790138244629, 0.0)
_BLOCK_TF = (41.78599166870117, 30.618745803833008, 0.8781355023384094)
_BLOCK_RESID = (50.360477447509766, 37.82014083862305, 0.0)
_BENCH_NOISE = 2e-6
_BENCH_MISS = 2e-3
_DASHED = "--"

_BATCH = 1
_TIME = 1
_FEATURES = 1
_TIMEFILL_K = 3
_POINT_K = 1
_TARGET_MASK = 0.0
_TRUTH = 4.0
_TIMEFILL_DRAWS = (0.0, 0.0, 6.0)
_SAMPLE_MEDIAN = 0.0
_SAMPLE_MEAN = 2.0
_BASELINE_POINT = 1.0
_TIMEFILL_MAE = abs(_SAMPLE_MEDIAN - _TRUTH)
_BASELINE_MAE = abs(_BASELINE_POINT - _TRUTH)
_POINT_MEDIAN = "median"
_POINT_MEAN = "mean"
_SCORE_ATOL = 1e-5
_SCORE_RTOL = 1e-5

_CSV_NAME = "cost_curve.csv"
_FIG_NAME = "cost_curve.png"
_LOG_SCALE = "log"
_N_PANELS = 2
_ROW_MAE = 1.5
_ROW_CRPS = 2.5
_ROW_COVERAGE = 0.9
_ROW_TARGETS = 3
_ROW_FIT = 0.0
_MASK_SEED = 0
_SAMPLE_SEED = 1
_FULL_TEST = True
_JAX_BACKEND = "cpu"
_CPU_MODEL = "TestCPU"
_EMPTY_CPU = ""
_GPU_NONE = "none"
_FLOAT_ATOL = 1e-6
_FLOAT_RTOL = 1e-6

_COST_COLUMNS = (
    "protocol",
    "mask_rate",
    "block_len",
    "method",
    "k_samples",
    "solver_steps",
    "mae",
    "crps",
    "coverage_90",
    "n_windows",
    "n_target_cells",
    "impute_seconds",
    "seconds_per_window",
    "compile_seconds",
    "fit_seconds",
    "mask_seed",
    "sample_seed",
    "full_test",
    "jax_backend",
    "cpu_model",
    "gpu",
)

_MCAR = ProtocolKey(name=_MCAR_NAME, mask_rate=_MCAR_RATE, block_len=None)
_BLOCK = ProtocolKey(name=_BLOCK_NAME, mask_rate=None, block_len=_BLOCK_LEN)

_FROZEN_DIRS = (
    REPO_ROOT / "artifacts" / "m3",
    REPO_ROOT / "artifacts" / "m7_5" / "bench_grid",
    REPO_ROOT / "artifacts" / "m8",
    REPO_ROOT / "artifacts" / "m9" / "bench",
)
_COST_DIR = REPO_ROOT / "artifacts" / "m9" / "cost"


def _load_bench(path: Path) -> dict:
    """Return a bench YAML root mapping.

    Parameters
    ----------
    path : pathlib.Path
        Repo-relative bench file.

    Returns
    -------
    dict
        Parsed root mapping.
    """
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise AssertionError("bench YAML root must be a mapping")
    return raw


def _rank_row(protocol, method, knobs, crps, seconds) -> dict:
    """One ranking row for ``cheapest_beating``.

    Parameters
    ----------
    protocol : ProtocolKey
        Protocol this row belongs to.
    method : str
        ``timefill`` or ``gbm_resid``.
    knobs : tuple of int and int or None
        ``(k_samples, solver_steps)``.
    crps : float
        Original-unit CRPS used by the naming rule.
    seconds : float
        Impute seconds per window, compile excluded.

    Returns
    -------
    dict
        Columns the winner rule reads.
    """
    k_samples, steps = knobs
    return {
        "protocol": protocol.name,
        "mask_rate": protocol.mask_rate,
        "block_len": protocol.block_len,
        "method": method,
        "k_samples": k_samples,
        "solver_steps": steps,
        "crps": crps,
        "seconds_per_window": seconds,
    }


def _scenario_rows(protocol, mid_crps, slow_crps) -> tuple:
    """Fast loss, a mid win, a slow win, and ``gbm_resid``.

    Parameters
    ----------
    protocol : ProtocolKey
        Protocol stamped on every row.
    mid_crps : float
        CRPS of the ``(20, 50)`` row.
    slow_crps : float
        CRPS of the ``(50, 100)`` row.

    Returns
    -------
    tuple of dict
        Four rows. The fast row is always a loss.
    """
    resid = _rank_row(
        protocol,
        _GBM_RESID,
        (_RESID_K, None),
        _RESID_CRPS,
        _SLOW_SECONDS,
    )
    fast = _rank_row(
        protocol,
        _TIMEFILL,
        (_FAST_K, _FAST_STEPS),
        _WORSE_CRPS,
        _FAST_SECONDS,
    )
    mid = _rank_row(
        protocol,
        _TIMEFILL,
        (_MID_K, _MID_STEPS),
        mid_crps,
        _MID_SECONDS,
    )
    slow = _rank_row(
        protocol,
        _TIMEFILL,
        (_SLOW_K, _SLOW_STEPS),
        slow_crps,
        _SLOW_SECONDS,
    )
    return (resid, fast, mid, slow)


def _tied_rows(protocol) -> tuple:
    """Equal seconds. The smaller ``K * steps`` among winners should win.

    Parameters
    ----------
    protocol : ProtocolKey
        Protocol stamped on every row.

    Returns
    -------
    tuple of dict
        A non-winning light row, a light winner, a heavy winner, and
        ``gbm_resid``.
    """
    resid = _rank_row(
        protocol,
        _GBM_RESID,
        (_RESID_K, None),
        _RESID_CRPS,
        _TIE_SECONDS,
    )
    lightest = _rank_row(
        protocol,
        _TIMEFILL,
        (_LIGHTEST_K, _LIGHTEST_STEPS),
        _WORSE_CRPS,
        _TIE_SECONDS,
    )
    light = _rank_row(
        protocol,
        _TIMEFILL,
        (_LIGHT_K, _LIGHT_STEPS),
        _MID_CRPS,
        _TIE_SECONDS,
    )
    heavy = _rank_row(
        protocol,
        _TIMEFILL,
        (_HEAVY_K, _HEAVY_STEPS),
        _MID_CRPS,
        _TIE_SECONDS,
    )
    return (resid, lightest, light, heavy)


def _noise_rows(protocol, fast_seconds, mid_seconds) -> tuple:
    """Two winning pairs whose per-protocol fastest knobs differ.

    Parameters
    ----------
    protocol : ProtocolKey
        Protocol stamped on every row.
    fast_seconds : float
        Seconds of ``(8, 20)``.
    mid_seconds : float
        Seconds of ``(20, 50)``.

    Returns
    -------
    tuple of dict
        ``gbm_resid`` plus the two winners.
    """
    resid = _rank_row(
        protocol,
        _GBM_RESID,
        (_RESID_K, None),
        _RESID_CRPS,
        _SLOW_SECONDS,
    )
    fast = _rank_row(
        protocol,
        _TIMEFILL,
        (_FAST_K, _FAST_STEPS),
        _BEST_CRPS,
        fast_seconds,
    )
    mid = _rank_row(
        protocol,
        _TIMEFILL,
        (_MID_K, _MID_STEPS),
        _BEST_CRPS,
        mid_seconds,
    )
    return (resid, fast, mid)


def _full_row(protocol, knobs, method: str = _TIMEFILL) -> dict:
    """One CSV row with every locked column filled.

    Parameters
    ----------
    protocol : ProtocolKey
        Protocol stamped on the row.
    knobs : tuple of int and int or None
        ``(k_samples, solver_steps)``.
    method : str, optional
        Method name. Defaults to TimeFill.

    Returns
    -------
    dict
        A row ``write_cost_csv`` can round-trip.
    """
    k_samples, steps = knobs
    return {
        "protocol": protocol.name,
        "mask_rate": protocol.mask_rate,
        "block_len": protocol.block_len,
        "method": method,
        "k_samples": k_samples,
        "solver_steps": steps,
        "mae": _ROW_MAE,
        "crps": _ROW_CRPS,
        "coverage_90": _ROW_COVERAGE,
        "n_windows": _N_WINDOWS,
        "n_target_cells": _ROW_TARGETS,
        "impute_seconds": _IMPUTE_SECONDS,
        "seconds_per_window": _PER_WINDOW,
        "compile_seconds": _COMPILE_SECONDS,
        "fit_seconds": _ROW_FIT,
        "mask_seed": _MASK_SEED,
        "sample_seed": _SAMPLE_SEED,
        "full_test": _FULL_TEST,
        "jax_backend": _JAX_BACKEND,
        "cpu_model": _CPU_MODEL,
        "gpu": _GPU_NONE,
    }


def _cell_text(value) -> str:
    """Return the CSV text for ``None`` and booleans.

    Parameters
    ----------
    value : object
        Cell value stored in a row dict.

    Returns
    -------
    str
        Empty string for ``None``, otherwise ``str(value)`` for
        booleans. Floats and ints are compared numerically by the caller.
    """
    if value is None:
        return ""
    return str(value)


def _assert_cell(written, read: str) -> None:
    """Assert one CSV cell matches the value that was written.

    Parameters
    ----------
    written : object
        Value placed in the row dict.
    read : str
        Cell text from ``csv.DictReader``.
    """
    if isinstance(written, float):
        assert math.isclose(
            float(read),
            written,
            rel_tol=_FLOAT_RTOL,
            abs_tol=_FLOAT_ATOL,
        )
        return
    if isinstance(written, bool) or written is None or isinstance(written, str):
        assert read == _cell_text(written)
        return
    assert int(read) == int(written)


def _one_cell(value: float, draws: int) -> tuple:
    """Truth, mean, samples, and mask for a single target cell.

    Parameters
    ----------
    value : float
        Fill written into ``mean`` and broadcast across ``K``.
    draws : int
        Sample count ``K``.

    Returns
    -------
    tuple
        ``(truth, mean, samples, mask)`` with a target mask of 0.
    """
    shape = (_BATCH, _TIME, _FEATURES)
    truth = np.full(shape, _TRUTH, dtype=np.float32)
    mean = np.full(shape, value, dtype=np.float32)
    samples = np.full((_BATCH, draws, _TIME, _FEATURES), value, dtype=np.float32)
    mask = np.full(shape, _TARGET_MASK, dtype=np.float32)
    return truth, mean, samples, mask


def test_grid_is_mcar30_block8_and_nine_timefill_settings() -> None:
    """Keep MCAR 30% and block 8, plus the nine TimeFill pairs.

    Linear and GBM stay ``K=1`` with no step count. ``gbm_resid`` stays
    ``K=50``. MCAR 10%, MCAR 50%, and block 16 stay out.
    """
    from src.eval.m3_data import build_protocol_grid
    from src.eval.m9_cost import cost_settings, select_cost_protocols

    raw = _load_bench(_BENCH_M9_PATH)
    full = build_protocol_grid(raw["protocols"])
    chosen = tuple(select_cost_protocols(full))
    assert len(chosen) == _N_COST_PROTOCOLS
    chosen_ids = {(item.name, item.mask_rate, item.block_len) for item in chosen}
    assert chosen_ids == {
        (_MCAR_NAME, _MCAR_RATE, None),
        (_BLOCK_NAME, None, _BLOCK_LEN),
    }
    absent_rates = {
        item.mask_rate
        for item in full
        if item.name == _MCAR_NAME and item not in tuple(chosen)
    }
    absent_blocks = {
        item.block_len
        for item in full
        if item.is_block() and item not in tuple(chosen)
    }
    assert absent_rates == {_MCAR_LOW, _MCAR_HIGH}
    assert absent_blocks == {_BLOCK_EXTRA}

    settings = cost_settings()
    grouped: dict[str, list] = {}
    for setting in settings:
        grouped.setdefault(setting.method, []).append(setting)
    assert set(grouped) == {_TIMEFILL, _LINEAR, _GBM, _GBM_RESID}
    timefill = grouped[_TIMEFILL]
    assert len(timefill) == _N_TIMEFILL
    assert all(setting.is_timefill() for setting in timefill)
    pairs = {(setting.k_samples, setting.solver_steps) for setting in timefill}
    assert pairs == {
        (k_samples, steps)
        for k_samples in _K_VALUES
        for steps in _STEP_VALUES
    }
    linear = grouped[_LINEAR][0]
    gbm = grouped[_GBM][0]
    resid = grouped[_GBM_RESID][0]
    assert len(grouped[_LINEAR]) == 1
    assert len(grouped[_GBM]) == 1
    assert len(grouped[_GBM_RESID]) == 1
    assert linear.k_samples == _BASELINE_K
    assert gbm.k_samples == _BASELINE_K
    assert linear.solver_steps is None
    assert gbm.solver_steps is None
    assert not linear.is_timefill()
    assert resid.k_samples == _RESID_K
    assert resid.solver_steps is None


def test_seconds_per_window_excludes_compile() -> None:
    """Divide impute seconds by the window count and leave compile aside."""
    from src.eval.m9_cost import CostClock

    clock = CostClock(
        impute_seconds=_IMPUTE_SECONDS,
        compile_seconds=_COMPILE_SECONDS,
        n_windows=_N_WINDOWS,
    )
    assert clock.per_window() == _PER_WINDOW
    assert clock.compile_seconds == _COMPILE_SECONDS


def test_cheapest_beating_picks_fastest_strict_win() -> None:
    """Pick the fastest strict CRPS win, else none.

    Equal seconds go to the smaller ``K * steps``, and a still-smaller
    product that loses on CRPS stays out.
    """
    from src.eval.m9_cost import cheapest_beating

    winner = cheapest_beating(
        _scenario_rows(_MCAR, _MID_CRPS, _BEST_CRPS),
        _MCAR,
    )
    assert winner["k_samples"] == _MID_K
    assert winner["solver_steps"] == _MID_STEPS
    assert winner["seconds_per_window"] == _MID_SECONDS

    assert cheapest_beating(
        _scenario_rows(_MCAR, _WORSE_CRPS, _WORSE_CRPS),
        _MCAR,
    ) is None

    tied = cheapest_beating(_tied_rows(_MCAR), _MCAR)
    assert tied["k_samples"] == _LIGHT_K
    assert tied["solver_steps"] == _LIGHT_STEPS


def test_beating_on_both_requires_the_same_pair() -> None:
    """Pick the lowest total seconds among pairs that beat both protocols."""
    from src.eval.m9_cost import beating_on_both

    shared = _scenario_rows(_MCAR, _MID_CRPS, _BEST_CRPS)
    shared += _scenario_rows(_BLOCK, _MID_CRPS, _BEST_CRPS)
    same = beating_on_both(shared)
    assert same["k_samples"] == _MID_K
    assert same["solver_steps"] == _MID_STEPS

    split = _scenario_rows(_MCAR, _MID_CRPS, _BEST_CRPS)
    split += _scenario_rows(_BLOCK, _WORSE_CRPS, _BEST_CRPS)
    only = beating_on_both(split)
    assert only["k_samples"] == _SLOW_K
    assert only["solver_steps"] == _SLOW_STEPS

    missing = _scenario_rows(_MCAR, _MID_CRPS, _BEST_CRPS)
    missing += _scenario_rows(_BLOCK, _WORSE_CRPS, _WORSE_CRPS)
    assert beating_on_both(missing) is None

    noise = _noise_rows(_MCAR, _NOISE_FAST_MCAR, _NOISE_MID_MCAR)
    noise += _noise_rows(_BLOCK, _NOISE_FAST_BLOCK, _NOISE_MID_BLOCK)
    summed = beating_on_both(noise)
    assert summed["k_samples"] == _MID_K
    assert summed["solver_steps"] == _MID_STEPS


def test_timefill_mae_uses_median() -> None:
    """TimeFill MAE follows the sample median. A point baseline uses mean.

    CRPS and coverage_90 stay finite on the one target cell.
    """
    from src.eval.m9_cost import score_fill

    draws = np.asarray(_TIMEFILL_DRAWS, dtype=np.float32)
    truth, mean, samples, mask = _one_cell(_SAMPLE_MEAN, _TIMEFILL_K)
    samples[0, :, 0, 0] = draws
    timefill = score_fill(truth, mean, samples, mask, _POINT_MEDIAN)
    assert math.isclose(
        timefill.mae,
        _TIMEFILL_MAE,
        rel_tol=_SCORE_RTOL,
        abs_tol=_SCORE_ATOL,
    )
    assert math.isfinite(timefill.crps)
    assert math.isfinite(timefill.coverage_90)

    point_truth, point_mean, point_samples, point_mask = _one_cell(
        _BASELINE_POINT,
        _POINT_K,
    )
    baseline = score_fill(
        point_truth,
        point_mean,
        point_samples,
        point_mask,
        _POINT_MEAN,
    )
    assert math.isclose(
        baseline.mae,
        _BASELINE_MAE,
        rel_tol=_SCORE_RTOL,
        abs_tol=_SCORE_ATOL,
    )
    assert math.isfinite(baseline.crps)
    assert math.isfinite(baseline.coverage_90)


def test_csv_and_figure_round_trip(tmp_path: Path, monkeypatch) -> None:
    """Write the locked columns and a log-x figure. Empty CPU raises.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest directory for the CSV and the PNG.
    monkeypatch : pytest.MonkeyPatch
        Captures the figure passed to ``save_figure``.
    """
    import src.eval.m9_cost as cost
    import src.plot_io as plot_io

    captured: list = []
    real_save = plot_io.save_figure

    def _capture(fig, path, *args, **kwargs):
        captured.append(fig)
        return real_save(fig, path, *args, **kwargs)

    monkeypatch.setattr(plot_io, "save_figure", _capture)
    if hasattr(cost, "save_figure"):
        monkeypatch.setattr(cost, "save_figure", _capture)

    rows = (
        _full_row(_MCAR, (_MID_K, _MID_STEPS)),
        _full_row(_BLOCK, (_SLOW_K, _SLOW_STEPS)),
        _full_row(_MCAR, (_RESID_K, None), _GBM_RESID),
        _full_row(_BLOCK, (_RESID_K, None), _GBM_RESID),
    )
    csv_path = cost.write_cost_csv(rows, tmp_path / _CSV_NAME)
    assert csv_path.is_file()
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == _COST_COLUMNS
        found = list(reader)
    assert len(found) == len(rows)
    for written, read in zip(rows, found):
        for column in _COST_COLUMNS:
            _assert_cell(written[column], read[column])

    fig_path = cost.write_cost_figure(rows, tmp_path / _FIG_NAME)
    assert fig_path.is_file()
    assert len(captured) == 1
    assert len(captured[0].axes) == _N_PANELS
    assert all(axis.get_xscale() == _LOG_SCALE for axis in captured[0].axes)
    dashed = [
        line
        for axis in captured[0].axes
        for line in axis.get_lines()
        if line.get_linestyle() == _DASHED
    ]
    assert len(dashed) == _N_PANELS

    blank = dict(rows[0])
    blank["cpu_model"] = _EMPTY_CPU
    with pytest.raises(ValueError):
        cost.require_hardware(blank)


def test_nonempty_cost_dir_needs_overwrite(tmp_path: Path) -> None:
    """A cost directory that already holds a CSV needs ``overwrite=True``.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory that already contains ``cost_curve.csv``.
    """
    from src.eval.m9_cost import refuse_nonempty_artifact_dir

    (tmp_path / _CSV_NAME).write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        refuse_nonempty_artifact_dir(tmp_path, overwrite=False)
    refuse_nonempty_artifact_dir(tmp_path, overwrite=True)


def test_refuses_frozen_and_bench_dirs() -> None:
    """Refuse frozen claim dirs and the M9 bench. Accept the cost dir."""
    from src.eval.m9_cost import refuse_cost_output

    for path in _FROZEN_DIRS:
        with pytest.raises(ValueError):
            refuse_cost_output(path)
    refuse_cost_output(_COST_DIR)


def _bench_row(protocol, method, knobs, scores, cells: int) -> dict:
    """One row carrying the published bench metrics.

    Parameters
    ----------
    protocol : ProtocolKey
        Protocol stamped on the row.
    method : str
        ``timefill`` or ``gbm_resid``.
    knobs : tuple
        ``(k_samples, solver_steps)``.
    scores : tuple of float
        ``(mae, crps, coverage_90)``.
    cells : int
        Target-cell count.

    Returns
    -------
    dict
        A row ``assert_matches_bench`` can check.
    """
    mae, crps, coverage = scores
    row = _full_row(protocol, knobs, method)
    row["mae"] = mae
    row["crps"] = crps
    row["coverage_90"] = coverage
    row["n_target_cells"] = cells
    return row


def test_bench_claim_rows_must_match() -> None:
    """Full-precision bench rows pass. Float noise passes. 2e-3 does not."""
    from src.eval.m9_cost import assert_matches_bench, assert_row_matches_bench

    rows = (
        _bench_row(
            _MCAR, _TIMEFILL, (_CLAIM_K, _CLAIM_STEPS), _MCAR_TF, _MCAR_CELLS,
        ),
        _bench_row(
            _MCAR, _GBM_RESID, (_CLAIM_K, None), _MCAR_RESID, _MCAR_CELLS,
        ),
        _bench_row(
            _BLOCK, _TIMEFILL, (_CLAIM_K, _CLAIM_STEPS), _BLOCK_TF, _BLOCK_CELLS,
        ),
        _bench_row(
            _BLOCK, _GBM_RESID, (_CLAIM_K, None), _BLOCK_RESID, _BLOCK_CELLS,
        ),
    )
    assert_matches_bench(rows)
    near = dict(rows[0])
    near["crps"] = float(rows[0]["crps"]) - _BENCH_NOISE
    assert_matches_bench((near,) + rows[1:])
    assert_row_matches_bench(near)
    assert_row_matches_bench(_full_row(_MCAR, (_FAST_K, _FAST_STEPS)))
    miss = dict(rows[0])
    miss["crps"] = float(rows[0]["crps"]) + _BENCH_MISS
    with pytest.raises(ValueError):
        assert_matches_bench((miss,) + rows[1:])


def test_fair_crps_drops_self_pairs() -> None:
    """Two draws, one cell: stored CRPS is 0.5 and the fair score is 0.

    One draw cannot drop the self-pair, so it raises.
    """
    from src.eval.metrics import EvalTensors, empirical_crps, empirical_crps_fair

    low = 0.0
    high = 2.0
    stored = 0.5
    fair = 0.0
    pair_shape = (1, 2, 1, 1)
    cell_shape = (1, 1, 1)
    samples = np.asarray([low, high], dtype=np.float32).reshape(pair_shape)
    zeros = np.zeros(cell_shape, dtype=np.float32)
    tensors = EvalTensors(
        truth=zeros,
        mean=zeros,
        samples=samples,
        mask=zeros,
    )
    assert math.isclose(
        float(empirical_crps(tensors)),
        stored,
        abs_tol=_SCORE_ATOL,
    )
    assert math.isclose(
        float(empirical_crps_fair(tensors)),
        fair,
        abs_tol=_SCORE_ATOL,
    )
    single = EvalTensors(
        truth=zeros,
        mean=zeros,
        samples=np.zeros((1, 1, 1, 1), dtype=np.float32),
        mask=zeros,
    )
    with pytest.raises(ValueError):
        empirical_crps_fair(single)
