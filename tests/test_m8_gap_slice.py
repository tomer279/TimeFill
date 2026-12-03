"""WP1 tests: gap labels and placement. No checkpoint.

Imports sit inside each test so a missing ``route`` name fails that test.

Tests
-----
test_interior_run_has_observed_neighbors
    A hole with an observed hour on both sides is interior.
test_edge_run_touches_first_real_hour
    A leading hole is edge.
test_pad_is_excluded
    A pad is not a hour and not a regime.
test_placed_run_matches_label_and_edge_uses_feature_mean
    Placement keeps the requested label. Edge cells equal the train mean.
test_placed_run_does_not_include_native_hole
    A native hole is not part of the placed length.
test_place_gap_rejects_bad_inputs
    Unknown regime and non-positive length raise.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from src.baselines.linear import LinearImputer
from src.data.schema import MASK_MISSING, MASK_OBSERVED, MISSING_VALUE_SENTINEL

_SEQ_LEN = 8
_GAP_LEN = 2
_SEED = 0
_BATCH = 1
_FEATURES = 1
_FEATURE_MEAN = 100.0
_INTERIOR_START = 3
_PAD_ROW = -1
_PAD_HOLE_START = 1
_PAD_HOLE_LEN = 1
_MASK_TOL = 1e-6
_REGIME_INTERIOR = "interior"
_REGIME_EDGE = "edge"
_REGIME_EXCLUDED = "excluded"
_FIRST_WINDOW = 0
_FIRST_FEATURE = 0
_ONLY_RUN = 0
_FIRST_HOUR = 0
_SERIES_WITH_HOLE = 12
_NATIVE_HOLE = 5
_HOLE_GAP_LEN = 2
_BAD_LENGTH = 0


def test_interior_run_has_observed_neighbors() -> None:
    """A bracketed hole is one interior run of the punched length."""
    from src.baselines.route import label_real_runs

    observed = np.full(_SEQ_LEN, MASK_OBSERVED, dtype=np.float32)
    start = _INTERIOR_START
    observed[start:start + _GAP_LEN] = MASK_MISSING
    runs = label_real_runs(observed)
    assert len(runs) == 1
    assert runs[_ONLY_RUN].start == start
    assert runs[_ONLY_RUN].length == _GAP_LEN
    assert runs[_ONLY_RUN].label == _REGIME_INTERIOR


def test_edge_run_touches_first_real_hour() -> None:
    """A hole on the first real hours is edge."""
    from src.baselines.route import label_real_runs

    observed = np.full(_SEQ_LEN, MASK_OBSERVED, dtype=np.float32)
    observed[:_GAP_LEN] = MASK_MISSING
    runs = label_real_runs(observed)
    assert len(runs) == 1
    assert runs[_ONLY_RUN].start == _FIRST_HOUR
    assert runs[_ONLY_RUN].length == _GAP_LEN
    assert runs[_ONLY_RUN].label == _REGIME_EDGE


def test_pad_is_excluded() -> None:
    """A pad splits the series. The hole beside it is not interior or edge."""
    from src.baselines.route import label_real_runs

    observed = np.array(
        [MASK_OBSERVED, MASK_MISSING, MASK_MISSING, MASK_OBSERVED, MASK_OBSERVED],
        dtype=np.float32,
    )
    row_index = np.array([0, 1, _PAD_ROW, 2, 3])
    runs = label_real_runs(observed, row_index)
    assert len(runs) == 1
    assert runs[_ONLY_RUN].start == _PAD_HOLE_START
    assert runs[_ONLY_RUN].length == _PAD_HOLE_LEN
    assert runs[_ONLY_RUN].label == _REGIME_EXCLUDED


def test_placed_run_matches_label_and_edge_uses_feature_mean() -> None:
    """Placement keeps length and label. An edge fill is the train mean."""
    from src.baselines.route import label_real_runs, place_gap

    native = np.full(
        (_BATCH, _SEQ_LEN, _FEATURES),
        MASK_OBSERVED,
        dtype=np.float32,
    )
    for regime in (_REGIME_INTERIOR, _REGIME_EDGE):
        artificial = np.asarray(
            place_gap(native, _GAP_LEN, regime, _SEED),
            dtype=np.float32,
        )
        runs = label_real_runs(_first_series(native, artificial))
        assert len(runs) == 1
        assert runs[_ONLY_RUN].length == _GAP_LEN
        assert runs[_ONLY_RUN].label == regime
    _assert_edge_cells_are_mean(native, place_gap)


def test_placed_run_does_not_include_native_hole() -> None:
    """A placed run keeps length L and does not swallow a native hole."""
    from src.baselines.route import label_real_runs, place_gap

    native = np.full(
        (_BATCH, _SERIES_WITH_HOLE, _FEATURES),
        MASK_OBSERVED,
        dtype=np.float32,
    )
    native[_FIRST_WINDOW, _NATIVE_HOLE, _FIRST_FEATURE] = MASK_MISSING
    artificial = np.asarray(
        place_gap(native, _HOLE_GAP_LEN, _REGIME_INTERIOR, _SEED),
        dtype=np.float32,
    )
    placed = [
        run
        for run in label_real_runs(_first_series(native, artificial))
        if run.length == _HOLE_GAP_LEN
    ]
    assert len(placed) == 1
    assert placed[_ONLY_RUN].label == _REGIME_INTERIOR
    assert not placed[_ONLY_RUN].contains(_NATIVE_HOLE)


def test_place_gap_rejects_bad_inputs() -> None:
    """Unknown regime and a non-positive length raise."""
    from src.baselines.route import place_gap

    native = np.full(
        (_BATCH, _SEQ_LEN, _FEATURES),
        MASK_OBSERVED,
        dtype=np.float32,
    )
    with pytest.raises(ValueError):
        place_gap(native, _GAP_LEN, "nope", _SEED)
    with pytest.raises(ValueError):
        place_gap(native, _BAD_LENGTH, _REGIME_INTERIOR, _SEED)


def _first_series(native: np.ndarray, artificial: np.ndarray) -> np.ndarray:
    """Return the composed observation mask for the first feature.

    Parameters
    ----------
    native : numpy.ndarray
        Native mask shaped ``(B, T, F)``.
    artificial : numpy.ndarray
        Artificial mask shaped ``(B, T, F)``.

    Returns
    -------
    numpy.ndarray
        Observation mask shaped ``(T,)``.
    """
    return native[_FIRST_WINDOW, :, _FIRST_FEATURE] * artificial[
        _FIRST_WINDOW, :, _FIRST_FEATURE
    ]


def _assert_edge_cells_are_mean(native: np.ndarray, place_gap) -> None:
    """Fill one placed edge gap and require the train-feature mean.

    Parameters
    ----------
    native : numpy.ndarray
        All-observed native mask shaped ``(1, T, 1)``.
    place_gap : callable
        ``place_gap(native, length, regime, seed)``.
    """
    artificial = np.asarray(
        place_gap(native, _GAP_LEN, _REGIME_EDGE, _SEED),
        dtype=np.float32,
    )
    truth = np.arange(_SEQ_LEN, dtype=np.float32).reshape(
        _BATCH,
        _SEQ_LEN,
        _FEATURES,
    )
    mask = native * artificial
    values = np.array(truth, copy=True)
    missing = np.abs(mask - MASK_MISSING) < _MASK_TOL
    values[missing] = MISSING_VALUE_SENTINEL
    filled = LinearImputer(
        jnp.asarray([_FEATURE_MEAN], dtype=jnp.float32),
    ).impute(jnp.asarray(values), jnp.asarray(mask))
    targets = missing[_FIRST_WINDOW, :, _FIRST_FEATURE]
    assert int(targets.sum()) == _GAP_LEN
    assert np.allclose(
        np.asarray(filled)[_FIRST_WINDOW, targets, _FIRST_FEATURE],
        _FEATURE_MEAN,
    )
