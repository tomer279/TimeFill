"""WP4 tests: window-bootstrap intervals and the normalized headline.

Tests
-----
test_bootstrap_ci_covers_known_shift
    A 95% percentile interval covers a known mean on at least 93 of 100 draws.
test_per_feature_cell_weight_matches_pooled
    Cell-weighted per-feature scores match the pooled MAE and CRPS.
test_headline_std_equals_m2_scaler
    ``headline_meta.json`` stores the std read from the M2 scaler path.
test_paired_csv_known_gap_and_float32_load
    A fixed gap of 2 excludes zero, and loaded samples are float32.
test_headline_k1_coverage_uses_stored_point
    A float16 single draw does not change coverage when the point matches.
test_seed_one_files_must_share_truth
    Two sample-seed-1 files with different truth arrays are rejected.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

_N_REPEATS = 100
_N_WINDOWS = 400
_SHIFT = 1.5
_NOISE_SCALE = 1.0
_N_BOOT = 2000
_BOOT_SEED = 0
_CI = 0.95
_MIN_COVERS = 93
_REFERENCE = "timefill"
_CHALLENGER = "gbm_resid"
_PROTOCOL = "mcar10"
_BOOT_UNIT = "window"
_PAIRED_CSV = "paired.csv"
_HEADLINE_CSV = "headline.csv"
_HEADLINE_META = "headline_meta.json"
_STD_KEY = "std"
_SCALER_RELATIVE = Path("artifacts/m2/checkpoints/feature_scaler.npz")
_PAIRED_COLUMNS = (
    "protocol",
    "feature",
    "metric",
    "method",
    "mean_diff",
    "ci_lo",
    "ci_hi",
    "win_rate",
    "n_windows",
)
_METRIC_NAMES = ("mae", "crps")
_SCORE_RTOL = 1e-5
_SCORE_ATOL = 1e-5
_MASK_TARGET_TOL = 0.5
_TARGET_CELL = 0.0
_CONTEXT_CELL = 1.0
_TIME_AXIS = 1
_DRAW_AXIS = 1
_WEIGHT_BATCH = 4
_WEIGHT_TIME = 5
_WEIGHT_FEATURES = 3
_TARGET_COUNTS = (3, 8, 5)
_FEATURE_STD = (1.0, 2.0, 4.0)
_TRUTH_LEVEL = 0.0
_POINT_LEVEL = 4.0
_SAMPLE_LEVELS = (0.0, 2.0, 5.0)
_M2_STD = (2.0, 5.0)
_GAP_FEATURE_NAMES = ("f0", "f1")
_ALL_FEATURES = "all"
_N_GAP_WINDOWS = 8
_GAP_TIME = 2
_GAP_DRAWS = 2
_MASK_SEEDS = (0, 1)
_SAMPLE_SEED = 1
_IGNORED_SAMPLE_SEED = 2
_IGNORED_MASK_SEED = 0
_TIMEFILL_LEVEL = 0.0
_KNOWN_DIFF = 2.0
_GBM_LEVEL = _TIMEFILL_LEVEL + _KNOWN_DIFF
_S2_LEVEL = 9.0
_WIN_ALL = 1.0
_K1_LEVEL = 2049.0
_K1_METHOD = "locf"
_K1_BATCH = 1
_K1_TIME = 1
_K1_FEATURES = 1
_K1_DRAWS = 1
_K1_NAMES = ("f0",)
_K1_STD = (1.0,)
_OTHER_TRUTH = 1.0
_COVERAGE_MATCH = 1.0
_LOCKED_REPORT = {
    "normalized_metrics": True,
    "paired": {
        "reference_method": _REFERENCE,
        "bootstrap": {
            "unit": _BOOT_UNIT,
            "n_boot": _N_BOOT,
            "seed": _BOOT_SEED,
            "ci": _CI,
        },
    },
}


def _shifted_windows(seed: int) -> np.ndarray:
    """Return ``1.5 + Normal(0, 1)`` draws, one per window.

    Parameters
    ----------
    seed : int
        Seed for this repeat. Also the bootstrap seed in the coverage test.

    Returns
    -------
    numpy.ndarray
        Shape ``(_N_WINDOWS,)``.
    """
    generator = np.random.default_rng(seed)
    noise = generator.normal(0.0, _NOISE_SCALE, size=_N_WINDOWS)
    return _SHIFT + noise


def _weight_mask() -> np.ndarray:
    """Return a mask whose three features have different target counts.

    Returns
    -------
    numpy.ndarray
        Float mask shaped ``(B, T, F)``. ``0`` is a target cell.
    """
    shape = (_WEIGHT_BATCH, _WEIGHT_TIME, _WEIGHT_FEATURES)
    mask = np.full(shape, _CONTEXT_CELL, dtype=np.float64)
    for feature, n_targets in enumerate(_TARGET_COUNTS):
        flat = mask[:, :, feature].reshape(-1)
        flat[:n_targets] = _TARGET_CELL
        mask[:, :, feature] = flat.reshape(_WEIGHT_BATCH, _WEIGHT_TIME)
    return mask


def _weight_fixture() -> dict:
    """Build a batch whose stored point is not the sample mean.

    Returns
    -------
    dict
        ``truth``, ``point``, ``samples``, ``metric_mask``, ``target``,
        and ``std``.
    """
    shape = (_WEIGHT_BATCH, _WEIGHT_TIME, _WEIGHT_FEATURES)
    truth = np.full(shape, _TRUTH_LEVEL, dtype=np.float64)
    point = np.full(shape, _POINT_LEVEL, dtype=np.float64)
    levels = [
        np.full(shape, level, dtype=np.float64) for level in _SAMPLE_LEVELS
    ]
    samples = np.stack(levels, axis=_DRAW_AXIS)
    mask = _weight_mask()
    if float(np.mean(samples)) == _POINT_LEVEL:
        raise RuntimeError("fixture point matches the sample mean")
    return {
        "truth": truth,
        "point": point,
        "samples": samples,
        "metric_mask": mask,
        "target": np.abs(mask) < _MASK_TARGET_TOL,
        "std": np.asarray(_FEATURE_STD, dtype=np.float64),
    }


def _window_target_counts(mask: np.ndarray) -> np.ndarray:
    """Count target cells in each window and feature.

    Parameters
    ----------
    mask : numpy.ndarray
        Observation-style mask shaped ``(B, T, F)``.

    Returns
    -------
    numpy.ndarray
        Counts shaped ``(B, F)``.
    """
    target = np.abs(mask) < _MASK_TARGET_TOL
    return target.sum(axis=_TIME_AXIS)


def _cell_weighted_windows(scores, counts) -> float:
    """Average window scores with weights equal to target counts.

    Parameters
    ----------
    scores : array-like
        One value per window.
    counts : array-like
        Target counts for those windows. Zeros are dropped.

    Returns
    -------
    float
        Cell-weighted mean.
    """
    values = np.asarray(scores, dtype=np.float64)
    weights = np.asarray(counts, dtype=np.float64)
    keep = weights > 0.0
    total = float(np.sum(weights[keep]))
    return float(np.sum(values[keep] * weights[keep]) / total)


def _per_feature_pools(score_fn, fixture: dict) -> tuple:
    """Pool per-window scores into one MAE and CRPS per feature.

    Parameters
    ----------
    score_fn : callable
        ``per_window_scores``.
    fixture : dict
        Arrays from ``_weight_fixture``.

    Returns
    -------
    tuple of numpy.ndarray
        Per-feature MAE, per-feature CRPS, and target counts, each ``(F,)``.
    """
    counts = _window_target_counts(fixture["metric_mask"])
    maes = []
    crps_values = []
    totals = []
    for feature in range(_WEIGHT_FEATURES):
        window_mae, window_crps = score_fn(
            fixture["truth"],
            fixture["point"],
            fixture["samples"],
            fixture["metric_mask"],
            feature,
        )
        feature_counts = counts[:, feature]
        maes.append(_cell_weighted_windows(window_mae, feature_counts))
        crps_values.append(
            _cell_weighted_windows(window_crps, feature_counts)
        )
        totals.append(float(np.sum(feature_counts)))
    return (
        np.asarray(maes, dtype=np.float64),
        np.asarray(crps_values, dtype=np.float64),
        np.asarray(totals, dtype=np.float64),
    )


def _pooled_batch(score_fn, fixture: dict) -> tuple:
    """Pool every feature into one MAE and one CRPS.

    Parameters
    ----------
    score_fn : callable
        ``per_window_scores``.
    fixture : dict
        Arrays from ``_weight_fixture``.

    Returns
    -------
    tuple of float
        Cell-weighted batch MAE and CRPS.
    """
    counts = _window_target_counts(fixture["metric_mask"]).sum(axis=1)
    window_mae, window_crps = score_fn(
        fixture["truth"],
        fixture["point"],
        fixture["samples"],
        fixture["metric_mask"],
        None,
    )
    return (
        _cell_weighted_windows(window_mae, counts),
        _cell_weighted_windows(window_crps, counts),
    )


def _assert_close(actual, expected) -> None:
    """Raise when ``actual`` misses ``expected`` by more than the score tol.

    Parameters
    ----------
    actual, expected : float or array-like
        Values to compare.
    """
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=_SCORE_RTOL,
        atol=_SCORE_ATOL,
    )


def _assert_weights(score_fn, weighted, metric_fns) -> None:
    """Check the cell-weighted headline and the stored-point batch scores.

    Parameters
    ----------
    score_fn, weighted : callable
        ``per_window_scores`` and ``weighted_feature_mean``.
    metric_fns : tuple
        ``cell_weighted_normalized``, ``EvalTensors``, ``masked_mae``,
        and ``empirical_crps``.
    """
    normalize, tensors_type, mae_fn, crps_fn = metric_fns
    fixture = _weight_fixture()
    per_mae, per_crps, totals = _per_feature_pools(score_fn, fixture)
    normalized = normalize(
        fixture["truth"],
        fixture["point"],
        fixture["samples"],
        fixture["target"],
        fixture["std"],
    )
    _assert_close(weighted(per_mae, totals, fixture["std"]), normalized[0])
    _assert_close(weighted(per_crps, totals, fixture["std"]), normalized[1])
    pooled_mae, pooled_crps = _pooled_batch(score_fn, fixture)
    tensors = tensors_type(
        truth=fixture["truth"],
        mean=fixture["point"],
        samples=fixture["samples"],
        mask=fixture["metric_mask"],
    )
    _assert_close(pooled_mae, float(mae_fn(tensors)))
    _assert_close(pooled_crps, float(crps_fn(tensors)))


def _prediction_name(mask_seed: int, sample_seed: int) -> str:
    """Return ``{slug}_m{mask}_s{sample}.npz``.

    Parameters
    ----------
    mask_seed, sample_seed : int
        Seeds encoded in the filename.

    Returns
    -------
    str
        Prediction filename.
    """
    return f"{_PROTOCOL}_m{mask_seed}_s{sample_seed}.npz"


def _constant_arrays(level: float, batch: int, features: int) -> dict:
    """Return truth, a constant point, matching samples, and an all-target mask.

    Parameters
    ----------
    level : float
        Fill stored in the point and in every draw.
    batch, features : int
        Leading and feature sizes. Time and draws use the gap constants.

    Returns
    -------
    dict
        ``truth``, ``point``, ``samples``, and ``metric_mask``.
    """
    truth_shape = (batch, _GAP_TIME, features)
    truth = np.full(truth_shape, _TRUTH_LEVEL, dtype=np.float32)
    point = np.full(truth_shape, level, dtype=np.float32)
    samples_shape = (batch, _GAP_DRAWS, _GAP_TIME, features)
    samples = np.full(samples_shape, level, dtype=np.float32)
    mask = np.full(truth_shape, _TARGET_CELL, dtype=np.float32)
    return {
        "truth": truth,
        "point": point,
        "samples": samples,
        "metric_mask": mask,
    }


def _write_method_file(path, write_npz, *, include_timefill, level) -> None:
    """Write one prediction npz, with TimeFill only when requested.

    Parameters
    ----------
    path : path-like
        Destination file.
    write_npz : callable
        ``write_prediction_npz``.
    include_timefill : bool
        When False, the file has no TimeFill arrays.
    level : float
        Challenger point and sample value.
    """
    batch = _N_GAP_WINDOWS
    features = len(_GAP_FEATURE_NAMES)
    arrays = _constant_arrays(level, batch, features)
    payload = {
        "metric_mask": arrays["metric_mask"],
        "truth": arrays["truth"],
        f"{_CHALLENGER}_point": arrays["point"],
        f"{_CHALLENGER}_samples": arrays["samples"],
    }
    if include_timefill:
        reference = _constant_arrays(_TIMEFILL_LEVEL, batch, features)
        payload[f"{_REFERENCE}_point"] = reference["point"]
        payload[f"{_REFERENCE}_samples"] = reference["samples"]
    write_npz(path, payload)


def _write_gap_files(pred_dir: Path, write_npz) -> None:
    """Write two sample-seed-1 files and one sample-seed-2 file.

    Parameters
    ----------
    pred_dir : pathlib.Path
        Directory created if needed.
    write_npz : callable
        ``write_prediction_npz``.
    """
    pred_dir.mkdir(parents=True, exist_ok=True)
    for mask_seed in _MASK_SEEDS:
        path = pred_dir / _prediction_name(mask_seed, _SAMPLE_SEED)
        _write_method_file(
            path,
            write_npz,
            include_timefill=True,
            level=_GBM_LEVEL,
        )
    ignored = pred_dir / _prediction_name(
        _IGNORED_MASK_SEED,
        _IGNORED_SAMPLE_SEED,
    )
    _write_method_file(
        ignored,
        write_npz,
        include_timefill=False,
        level=_S2_LEVEL,
    )


def _write_tiny_prediction(pred_dir: Path, write_npz) -> None:
    """Write one sample-seed-1 file small enough for the std test.

    Parameters
    ----------
    pred_dir : pathlib.Path
        Directory created if needed.
    write_npz : callable
        ``write_prediction_npz``.
    """
    pred_dir.mkdir(parents=True, exist_ok=True)
    path = pred_dir / _prediction_name(_MASK_SEEDS[0], _SAMPLE_SEED)
    batch = 1
    features = len(_M2_STD)
    arrays = _constant_arrays(_GBM_LEVEL, batch, features)
    reference = _constant_arrays(_TIMEFILL_LEVEL, batch, features)
    write_npz(
        path,
        {
            "metric_mask": arrays["metric_mask"],
            "truth": arrays["truth"],
            f"{_REFERENCE}_point": reference["point"],
            f"{_REFERENCE}_samples": reference["samples"],
            f"{_CHALLENGER}_point": arrays["point"],
            f"{_CHALLENGER}_samples": arrays["samples"],
        },
    )


def _write_m2_std(repo: Path, values) -> None:
    """Save ``std`` at the M2 scaler path under ``repo``.

    Parameters
    ----------
    repo : pathlib.Path
        Temporary repository root.
    values : array-like
        Standard deviations, one per feature.
    """
    path = repo / _SCALER_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {_STD_KEY: np.asarray(values, dtype=np.float64)}
    np.savez_compressed(path, **payload)


def _gap_std() -> np.ndarray:
    """Return a positive std vector aligned with the gap feature names.

    Returns
    -------
    numpy.ndarray
        Shape ``(F,)``.
    """
    return np.asarray(_FEATURE_STD[:len(_GAP_FEATURE_NAMES)], dtype=np.float64)


def _read_paired(path: Path) -> tuple:
    """Load a paired CSV.

    Parameters
    ----------
    path : pathlib.Path
        ``paired.csv``.

    Returns
    -------
    tuple
        Field names, then data rows.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        return fieldnames, list(reader)


def _assert_float32_samples(loaded: dict) -> None:
    """Raise when a loaded sample array is not float32.

    Parameters
    ----------
    loaded : dict
        Arrays from ``load_prediction``.
    """
    for method in (_REFERENCE, _CHALLENGER):
        samples = loaded[f"{method}_samples"]
        assert samples.dtype == np.float32


def _assert_gap_rows(fieldnames, rows) -> None:
    """Raise when the known gap of 2 is missing or the header is wrong.

    Parameters
    ----------
    fieldnames : tuple of str
        CSV header.
    rows : list of dict
        Data rows.
    """
    assert fieldnames == _PAIRED_COLUMNS
    methods = {row["method"] for row in rows}
    assert _REFERENCE not in methods
    features = (_ALL_FEATURES,) + _GAP_FEATURE_NAMES
    for feature in features:
        for metric in _METRIC_NAMES:
            matched = [
                row for row in rows
                if row["protocol"] == _PROTOCOL
                and row["feature"] == feature
                and row["metric"] == metric
                and row["method"] == _CHALLENGER
            ]
            assert len(matched) == 1
            row = matched[0]
            assert float(row["mean_diff"]) == _KNOWN_DIFF
            assert float(row["ci_lo"]) > _TRUTH_LEVEL
            assert float(row["win_rate"]) == _WIN_ALL
            assert int(float(row["n_windows"])) == _N_GAP_WINDOWS


def test_bootstrap_ci_covers_known_shift() -> None:
    """At least 93 of 100 intervals contain the known shift 1.5."""
    from src.eval.paired import bootstrap_mean_ci

    covers = 0
    for seed in range(_N_REPEATS):
        _mean, low, high = bootstrap_mean_ci(
            _shifted_windows(seed),
            _N_BOOT,
            _BOOT_SEED,
            _CI,
        )
        if low <= _SHIFT <= high:
            covers += 1
    assert covers >= _MIN_COVERS


def test_per_feature_cell_weight_matches_pooled() -> None:
    """Per-feature cell weights match the pooled MAE, CRPS, and normalized scores."""
    from src.eval.paired import per_window_scores, weighted_feature_mean
    from src.eval.m9_benchmark import cell_weighted_normalized
    from src.eval.metrics import EvalTensors, empirical_crps, masked_mae

    _assert_weights(
        per_window_scores,
        weighted_feature_mean,
        (cell_weighted_normalized, EvalTensors, masked_mae, empirical_crps),
    )


def test_headline_std_equals_m2_scaler(tmp_path: Path) -> None:
    """The std written in ``headline_meta.json`` is the M2 scaler std.

    The scaler file is created under ``tmp_path`` at
    ``artifacts/m2/checkpoints/feature_scaler.npz``. The real checkpoint
    is not opened.
    """
    from src.eval.paired import PairedSettings, load_m2_std, write_paired_tables
    from src.eval.m9_benchmark import write_prediction_npz

    repo = tmp_path / "repo"
    _write_m2_std(repo, _M2_STD)
    pred_dir = repo / "preds"
    out_dir = repo / "out"
    _write_tiny_prediction(pred_dir, write_prediction_npz)
    std = load_m2_std(repo)
    _assert_close(std, np.asarray(_M2_STD, dtype=np.float64))
    write_paired_tables(
        pred_dir,
        out_dir,
        std,
        _GAP_FEATURE_NAMES,
        PairedSettings.from_report(_LOCKED_REPORT),
    )
    meta_path = out_dir / _HEADLINE_META
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    _assert_close(np.asarray(meta[_STD_KEY], dtype=np.float64), std)


def test_paired_csv_known_gap_and_float32_load(tmp_path: Path) -> None:
    """Sample-seed-1 rows show a gap of 2, and loaded samples are float32."""
    from src.eval.paired import (
        PairedSettings,
        load_prediction,
        write_paired_tables,
    )
    from src.eval.m9_benchmark import write_prediction_npz

    pred_dir = tmp_path / "preds"
    out_dir = tmp_path / "out"
    _write_gap_files(pred_dir, write_prediction_npz)
    loaded = load_prediction(pred_dir / _prediction_name(
        _MASK_SEEDS[0],
        _SAMPLE_SEED,
    ))
    _assert_float32_samples(loaded)
    write_paired_tables(
        pred_dir,
        out_dir,
        _gap_std(),
        _GAP_FEATURE_NAMES,
        PairedSettings.from_report(_LOCKED_REPORT),
    )
    fieldnames, rows = _read_paired(out_dir / _PAIRED_CSV)
    _assert_gap_rows(fieldnames, rows)


def _write_k1_file(path, write_npz) -> None:
    """Write one file whose single draw is not exact in float16.

    Parameters
    ----------
    path : path-like
        Destination npz.
    write_npz : callable
        ``write_prediction_npz``.
    """
    truth_shape = (_K1_BATCH, _K1_TIME, _K1_FEATURES)
    truth = np.full(truth_shape, _K1_LEVEL, dtype=np.float32)
    samples_shape = (_K1_BATCH, _K1_DRAWS, _K1_TIME, _K1_FEATURES)
    samples = np.full(samples_shape, _K1_LEVEL, dtype=np.float32)
    mask = np.full(truth_shape, _TARGET_CELL, dtype=np.float32)
    reference = np.zeros(truth_shape, dtype=np.float32)
    reference_draws = np.zeros(samples_shape, dtype=np.float32)
    write_npz(
        path,
        {
            "metric_mask": mask,
            "truth": truth,
            f"{_REFERENCE}_point": reference,
            f"{_REFERENCE}_samples": reference_draws,
            f"{_K1_METHOD}_point": truth.copy(),
            f"{_K1_METHOD}_samples": samples,
        },
    )


def test_headline_k1_coverage_uses_stored_point(tmp_path: Path) -> None:
    """Coverage stays 1 when the point matches truth and the draw does not."""
    from src.eval.paired import (
        PairedSettings,
        load_prediction,
        per_window_scores,
        write_paired_tables,
    )
    from src.eval.m9_benchmark import write_prediction_npz

    pred_dir = tmp_path / "preds"
    out_dir = tmp_path / "out"
    pred_dir.mkdir(parents=True)
    path = pred_dir / _prediction_name(_MASK_SEEDS[0], _SAMPLE_SEED)
    _write_k1_file(path, write_prediction_npz)
    loaded = load_prediction(path)
    point = loaded[f"{_K1_METHOD}_point"]
    samples = loaded[f"{_K1_METHOD}_samples"]
    assert not np.array_equal(samples, point)
    _mae, crps = per_window_scores(
        loaded["truth"],
        point,
        samples,
        loaded["metric_mask"],
        None,
    )
    _assert_close(crps, 0.0)
    write_paired_tables(
        pred_dir,
        out_dir,
        np.asarray(_K1_STD, dtype=np.float64),
        _K1_NAMES,
        PairedSettings.from_report(_LOCKED_REPORT),
    )
    _fieldnames, rows = _read_paired(out_dir / _HEADLINE_CSV)
    matched = [row for row in rows if row["method"] == _K1_METHOD]
    assert len(matched) == 1
    assert float(matched[0]["coverage_90"]) == _COVERAGE_MATCH


def _write_truth_file(path, write_npz, truth_level: float) -> None:
    """Write a sample-seed-1 file with a constant truth value.

    Parameters
    ----------
    path : path-like
        Destination npz.
    write_npz : callable
        ``write_prediction_npz``.
    truth_level : float
        Value stored in ``truth``.
    """
    batch = _N_GAP_WINDOWS
    features = len(_GAP_FEATURE_NAMES)
    arrays = _constant_arrays(_GBM_LEVEL, batch, features)
    arrays["truth"] = np.full_like(arrays["truth"], truth_level)
    reference = _constant_arrays(_TIMEFILL_LEVEL, batch, features)
    write_npz(
        path,
        {
            "metric_mask": arrays["metric_mask"],
            "truth": arrays["truth"],
            f"{_REFERENCE}_point": reference["point"],
            f"{_REFERENCE}_samples": reference["samples"],
            f"{_CHALLENGER}_point": arrays["point"],
            f"{_CHALLENGER}_samples": arrays["samples"],
        },
    )


def test_seed_one_files_must_share_truth(tmp_path: Path) -> None:
    """Different truth arrays across mask seeds are rejected."""
    import pytest

    from src.eval.paired import PairedSettings, write_paired_tables
    from src.eval.m9_benchmark import write_prediction_npz

    pred_dir = tmp_path / "preds"
    pred_dir.mkdir(parents=True)
    _write_truth_file(
        pred_dir / _prediction_name(_MASK_SEEDS[0], _SAMPLE_SEED),
        write_prediction_npz,
        _TRUTH_LEVEL,
    )
    _write_truth_file(
        pred_dir / _prediction_name(_MASK_SEEDS[1], _SAMPLE_SEED),
        write_prediction_npz,
        _OTHER_TRUTH,
    )
    with pytest.raises(ValueError, match="disagree on truth"):
        write_paired_tables(
            pred_dir,
            tmp_path / "out",
            _gap_std(),
            _GAP_FEATURE_NAMES,
            PairedSettings.from_report(_LOCKED_REPORT),
        )
