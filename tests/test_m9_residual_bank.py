"""WP2 tests for the val-only residual bank. Hermetic: no checkpoint, no network.

The new symbols are imported inside each test, so a missing module fails that
test rather than collection. The oracle redraws ``MaskComposer`` with
``fit_mask_seeds`` in family order: MCAR 0.1, 0.3, 0.5, then block length 8.
Residuals are ``scaler.transform(truth) - scaler.transform(point)`` on
artificial targets. Quantile levels are ``(k + 0.5) / K``. A bucket with
fewer than ``min_cell_count`` cells uses the feature's global quantiles.
``np.digitize`` keeps its default ``right=False`` edge rule.

Tests
-----
test_resid_bucket_assignment_hand_built
    Redrawn masks, a native gap at time 0, and two distinct buckets.
test_resid_empty_bucket_uses_global_bank
    A bucket under the cutoff uses the global quantiles.
test_resid_gaussian_coverage_90
    Global-bank coverage of ``N(0, 1)`` is within 0.02 of 0.9.
test_resid_observed_cells_constant
    ``K`` comes from the config, and observed cells equal the input.
test_resid_fit_refuses_train_and_test
    Train rows, test rows, swapped values, and a duplicated val index raise.
test_resid_save_load_and_log1p_restore
    Log1p restore, point-fill MAE, save/load, a bad hash, the wrong
    imputer, and a second save without ``overwrite``.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.data.normalize import FeatureScaler, FeatureScalerOptions
from src.data.real.io import save_processed_dataset
from src.data.real.masks import MaskComposer, artificial_target_mask
from src.data.real.specs import RealDataPaths
from src.data.real.splits import SplitIndices
from src.data.real.windows import RealWindowDataset
from src.data.schema import (
    FEATURE_AXIS,
    MASK_MISSING,
    MASK_OBSERVED,
    MISSING_VALUE_SENTINEL,
    TIME_AXIS,
)
from src.eval.split_pin import build_split_manifest, write_split_manifest

_RANK_BATCH = 3
_SAMPLE_AXIS = 1
_BATCH = 0
_FEATURE = FEATURE_AXIS
_TIME = TIME_AXIS

_F_ONE = 1
_F_SIX = 6
_SEQ_LEN = 16
_SHORT_LEN = 8
_N_BUCKET_WINDOWS = 8
_N_OBSERVED_WINDOWS = 4
_N_LOG_WINDOWS = 4
_N_SPLIT_ROWS = 3
_GAP_TIME = 0
_CHECK_FROM_END = 1
_PROBE_TIME = 1

_BLOCK_LEN = 8
_MCAR_STUB = 1
_RATE_10 = 0.1
_RATE_30 = 0.3
_RATE_50 = 0.5
_BLOCK_RATE = 0.0
_FAMILY_MCAR = "mcar"
_FAMILY_BLOCK = "block"
_FIT_FAMILIES = (
    (_FAMILY_MCAR, _RATE_10, _MCAR_STUB),
    (_FAMILY_MCAR, _RATE_30, _MCAR_STUB),
    (_FAMILY_MCAR, _RATE_50, _MCAR_STUB),
    (_FAMILY_BLOCK, _BLOCK_RATE, _BLOCK_LEN),
)
_FIT_SEEDS = (201, 202, 203, 204)
_DISTANCE_BINS = (1.5, 2.5, 4.5, 8.5, 50.0)
_LEVEL_BINS = 5
_FIT_SPLIT = "val"
_NO_NEIGHBOR = 99.0
_NO_PREVIOUS = -1
_MASK_TOL = 1.0e-6

_BUCKET_K = 5
_OBSERVED_K = 7
_COVERAGE_K = 50
_MIN_CELL_ONE = 1
_MIN_COUNT_STEP = 1
_FORCE_GLOBAL = 1_000_000_000
_QUANTILE_OFFSET = 0.5
_QUANTILE_METHOD = "linear"

_POINT_SCALE = 1.0
_GRID_ORIGIN = 0.0
_LOG_ORIGIN = 1.0
_RESIDUAL_STEP = 10.0
_RESIDUAL_ORIGIN = 1.0
_LOG_RESIDUAL = 0.5
_LOG_FEATURE = "f0"
_OBS_LEVEL = 3.0
_TRAIN_LEVEL = 10.0
_VAL_LEVEL = 40.0
_TEST_LEVEL = 70.0
_BUCKET_GAP = 1.0
_MAE_GAP = 1.0
_RESTORE_GAP = 1.0
_ATOL = 1.0e-4
_RTOL = 1.0e-5
_RESTORE_ATOL = 1.0e-3
_POINT_MEAN = "mean"

# K=50 puts the evaluator's 5% sample-quantile between stored levels 0.05
# and 0.07, so honest N(0, 1) coverage is about 0.883. These counts keep
# a draw above the 0.88 floor of the ±0.02 band.
_COVERAGE_FIT_WINDOWS = 2000
_COVERAGE_EVAL_WINDOWS = 10000
_NOISE_SEED = 0
_COVERAGE_TARGET = 0.9
_COVERAGE_TOL = 0.02
_FIRST_HIDDEN = 1
_HIDE_STRIDE = 2

_TRAIN_ROW = 0
_VAL_ROW = 1
_TEST_ROW = 2
_TRAIN_FRACTION = 0.70
_VAL_FRACTION = 0.15
_TEST_FRACTION = 0.15
_SPLIT_MODE = "index"
_SPLIT_SEED = 0
_DUMMY_WINDOWS = 1
_DUMMY_LEN = 2
_BAD_HASH = "0" * 64
_INDEX_HASH = "index_sha256"
_WINDOWS_HASH = "windows_sha256"
_FEATURE_CASES = (_F_ONE, _F_SIX)


class _ToySplit(NamedTuple):
    """Temp windows NPZ and the split manifest written beside it.

    Fields
    ------
    values : numpy.ndarray
        Original-unit windows ``(N, T, F)``.
    native : numpy.ndarray
        Native observation mask, same shape as ``values``.
    train_idx, val_idx, test_idx : numpy.ndarray
        Indices into that NPZ.
    processed_dir, checkpoint_dir : pathlib.Path
        NPZ directory and the directory that holds the manifest.
    manifest : dict
        Payload passed to ``write_split_manifest``.
    """

    values: np.ndarray
    native: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    processed_dir: Path
    checkpoint_dir: Path
    manifest: dict


class _Oracle(NamedTuple):
    """Quantiles the spec stores for one fitted bank.

    Fields
    ------
    bucket_q : list of dict
        Per feature, ``(distance bin, level bin)`` to ``(K,)`` quantiles.
    global_q : list of numpy.ndarray
        Per feature, quantiles of every residual.
    counts : list of dict
        Per feature, cell count of each bucket.
    edges : list of numpy.ndarray
        Per feature, level edges of length ``level_bins - 1``.
    """

    bucket_q: list
    global_q: list
    counts: list
    edges: list


class _PointGrid:
    """Point fill that ignores context and returns a time grid.

    Public methods
    --------------
    impute
        Broadcast ``origin + scale * t`` to the context shape.
    axes
        Return ``(scale, origin)``.
    """

    def __init__(self, scale: float, origin: float) -> None:
        """Store the grid slope and intercept.

        Parameters
        ----------
        scale : float
            Multiplier on the time index.
        origin : float
            Value at time 0.
        """
        self._scale = float(scale)
        self._origin = float(origin)

    def axes(self) -> tuple[float, float]:
        """Return the slope and the value at time 0.

        Returns
        -------
        tuple of float
            ``(scale, origin)``.
        """
        return (self._scale, self._origin)

    def impute(self, x_obs: np.ndarray, m_eval: np.ndarray) -> np.ndarray:
        """Return the time grid, shaped like ``x_obs``.

        Parameters
        ----------
        x_obs : numpy.ndarray
            Context, rank 3. Values are ignored.
        m_eval : numpy.ndarray
            Evaluation mask. Only the shape is used.

        Returns
        -------
        numpy.ndarray
            Float32 grid, same shape as ``x_obs``.

        Raises
        ------
        ValueError
            If ``x_obs`` is not rank 3 or the mask shape differs.
        """
        values = np.asarray(x_obs, dtype=np.float32)
        mask = np.asarray(m_eval, dtype=np.float32)
        if values.ndim != _RANK_BATCH:
            raise ValueError(
                f"x_obs must have rank {_RANK_BATCH}; got {values.ndim}"
            )
        if mask.shape != values.shape:
            raise ValueError("m_eval shape must match x_obs")
        return _grid_array(values.shape, self)


def _feature_names(n_features: int) -> tuple[str, ...]:
    """Return ``f0 .. f{n-1}``.

    Parameters
    ----------
    n_features : int
        Width of the feature axis.

    Returns
    -------
    tuple of str
        Names aligned with axis ``F``.
    """
    return tuple("f" + str(index) for index in range(n_features))


def _entity_ids(n_windows: int) -> np.ndarray:
    """Return one string id per window.

    Parameters
    ----------
    n_windows : int
        Leading axis of the toy values.

    Returns
    -------
    numpy.ndarray
        Ids ``"0"`` .. ``"n-1"``.
    """
    return np.asarray([str(index) for index in range(n_windows)])


def _grid_array(shape: tuple[int, int, int], grid: _PointGrid) -> np.ndarray:
    """Broadcast a point grid to ``shape``.

    Parameters
    ----------
    shape : tuple of int
        ``(N, T, F)``.
    grid : _PointGrid
        Slope and origin.

    Returns
    -------
    numpy.ndarray
        Float32 array of that shape.
    """
    n_windows, time_len, n_features = shape
    scale, origin = grid.axes()
    time = np.arange(time_len, dtype=np.float32) * np.float32(scale)
    line = time + np.float32(origin)
    tiled = np.broadcast_to(line[None, :, None], (n_windows, time_len, n_features))
    return np.array(tiled, dtype=np.float32, copy=True)


def _write_split(
        root: Path,
        values: np.ndarray,
        native: np.ndarray,
        indices: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> _ToySplit:
    """Write a toy ``windows.npz`` and a matching split manifest.

    Parameters
    ----------
    root : pathlib.Path
        Temp directory. Processed data and the checkpoint dir sit under it.
    values : numpy.ndarray
        Original-unit windows ``(N, T, F)``.
    native : numpy.ndarray
        Native mask, same shape as ``values``.
    indices : tuple of numpy.ndarray
        ``(train_idx, val_idx, test_idx)``.

    Returns
    -------
    _ToySplit
        Arrays, paths, and the manifest dict.
    """
    train_idx, val_idx, test_idx = indices
    n_windows = int(values.shape[_BATCH])
    dataset = RealWindowDataset(
        values=np.asarray(values, dtype=np.float32),
        native_masks=np.asarray(native, dtype=np.float32),
        entity_ids=_entity_ids(n_windows),
    )
    split = SplitIndices(
        train_idx=np.asarray(train_idx, dtype=np.int64),
        val_idx=np.asarray(val_idx, dtype=np.int64),
        test_idx=np.asarray(test_idx, dtype=np.int64),
    )
    processed = root / "processed"
    paths = RealDataPaths(raw_dir=root / "raw", processed_dir=processed)
    save_processed_dataset(dataset, split, paths)
    manifest = build_split_manifest(
        processed,
        _SPLIT_MODE,
        _SPLIT_SEED,
        {
            "train": _TRAIN_FRACTION,
            "val": _VAL_FRACTION,
            "test": _TEST_FRACTION,
        },
        split,
    )
    checkpoint = root / "checkpoints"
    write_split_manifest(checkpoint, manifest)
    return _ToySplit(
        values=np.asarray(values, dtype=np.float32),
        native=np.asarray(native, dtype=np.float32),
        train_idx=np.asarray(split.train_idx, dtype=np.int64),
        val_idx=np.asarray(split.val_idx, dtype=np.int64),
        test_idx=np.asarray(split.test_idx, dtype=np.int64),
        processed_dir=processed,
        checkpoint_dir=checkpoint,
        manifest=manifest,
    )


def _val_only(n_windows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return an empty train, every row as val, and an empty test.

    Parameters
    ----------
    n_windows : int
        How many val rows to name.

    Returns
    -------
    tuple of numpy.ndarray
        ``(train_idx, val_idx, test_idx)``.
    """
    empty = np.zeros(0, dtype=np.int64)
    val_idx = np.arange(n_windows, dtype=np.int64)
    return empty, val_idx, empty


def _zero_one_scaler(n_features: int, log1p_features: tuple[str, ...]) -> FeatureScaler:
    """Return a fitted scaler whose mean is 0 and whose std is 1.

    Parameters
    ----------
    n_features : int
        Feature count.
    log1p_features : tuple of str
        Names that take ``log1p`` before the z-score. Empty leaves the
        transform as the identity.

    Returns
    -------
    FeatureScaler
        Mean 0, std 1, clip off.
    """
    names = _feature_names(n_features)
    dummy = np.ones((_DUMMY_WINDOWS, _DUMMY_LEN, n_features), dtype=np.float32)
    mask = np.ones_like(dummy)
    options = FeatureScalerOptions(
        log1p_features=log1p_features,
        clip_nonnegative=False,
        feature_names=names,
    )
    scaler = FeatureScaler(options=options).fit(dummy, mask)
    scaler.mean = jnp.zeros((n_features,), dtype=jnp.float32)
    scaler.std = jnp.ones((n_features,), dtype=jnp.float32)
    return scaler


def _windows(windows_cls, toy: _ToySplit, claimed: np.ndarray, source: np.ndarray):
    """Build the fit-window object for ``claimed`` from ``source`` rows.

    Parameters
    ----------
    windows_cls : type
        ``ResidualWindows``.
    toy : _ToySplit
        NPZ the indices point into.
    claimed : numpy.ndarray
        ``row_index`` the fitter checks against the manifest.
    source : numpy.ndarray
        Rows whose values and native mask are copied in. Equals
        ``claimed`` unless the test is swapping them.

    Returns
    -------
    ResidualWindows
        Original-unit windows.
    """
    row_index = np.asarray(claimed, dtype=np.int64)
    taken = np.asarray(source, dtype=np.int64)
    return windows_cls(
        values=toy.values[taken],
        m_native=toy.native[taken],
        row_index=row_index,
        processed_dir=toy.processed_dir,
        checkpoint_dir=toy.checkpoint_dir,
    )


def _config(cfg_cls, k_samples: int, min_cell_count: int):
    """Build the residual-bank config the tests lock.

    Parameters
    ----------
    cfg_cls : type
        ``ResidualBankConfig``.
    k_samples : int
        Quantile count. Not always 50, so a hardcoded 50 fails.
    min_cell_count : int
        Buckets with fewer cells use the global bank.

    Returns
    -------
    ResidualBankConfig
        Seeds, bins, and ``fit_split`` from the WP2 contract.
    """
    return cfg_cls(
        k_samples=int(k_samples),
        fit_mask_seeds=_FIT_SEEDS,
        distance_bins=_DISTANCE_BINS,
        level_bins=_LEVEL_BINS,
        min_cell_count=int(min_cell_count),
        fit_split=_FIT_SPLIT,
    )


def _fit_bank(classes, toy: _ToySplit, fitted, setup: tuple):
    """Fit on ``setup``'s row index.

    Parameters
    ----------
    classes : tuple
        ``(ResidualBankEnsemble, ResidualWindows, ResidualBankConfig)``.
    toy : _ToySplit
        Manifest and windows.
    fitted : tuple
        ``(scaler, point imputer)``.
    setup : tuple
        ``(k_samples, min_cell_count, row_index)``.

    Returns
    -------
    ResidualBankEnsemble
        Whatever ``fit`` returns.
    """
    ensemble_cls, windows_cls, cfg_cls = classes
    scaler, imputer = fitted
    k_samples, min_cell_count, row_index = setup
    return ensemble_cls(imputer).fit(
        _windows(windows_cls, toy, row_index, row_index),
        scaler,
        _config(cfg_cls, k_samples, min_cell_count),
    )


def _gap_distance(mask: np.ndarray) -> np.ndarray:
    """Minimum steps to an observed neighbor, else 99.

    Parameters
    ----------
    mask : numpy.ndarray
        Evaluation mask ``(B, T, F)``. ``1`` is observed.

    Returns
    -------
    numpy.ndarray
        Float32 distances, same shape as ``mask``.
    """
    observed = np.abs(mask - np.float32(MASK_OBSERVED)) < _MASK_TOL
    time_len = int(mask.shape[_TIME])
    steps = np.arange(time_len, dtype=np.int32)
    time = np.broadcast_to(steps[None, :, None], observed.shape).copy()
    prev = np.maximum.accumulate(
        np.where(observed, time, np.int32(_NO_PREVIOUS)),
        axis=_TIME,
    )
    nxt = np.where(observed, time, np.int32(time_len))
    flipped = np.flip(nxt, axis=_TIME)
    nxt = np.flip(np.minimum.accumulate(flipped, axis=_TIME), axis=_TIME)
    dist_prev = np.where(prev >= 0, time - prev, np.float32(_NO_NEIGHBOR))
    dist_next = np.where(nxt < time_len, nxt - time, np.float32(_NO_NEIGHBOR))
    return np.minimum(dist_prev, dist_next).astype(np.float32)


def _draw_families(values: np.ndarray, native: np.ndarray) -> list:
    """Redraw the four fit masks with ``_FIT_SEEDS``.

    Parameters
    ----------
    values, native : numpy.ndarray
        Windows the composer sees. The mask depends on the shape and
        ``native``.

    Returns
    -------
    list of tuple
        ``(m_eval, m_artificial)`` in family order.
    """
    values_j = jnp.asarray(values, dtype=jnp.float32)
    native_j = jnp.asarray(native, dtype=jnp.float32)
    draws = []
    paired = zip(_FIT_FAMILIES, _FIT_SEEDS, strict=True)
    for (kind, rate, block_len), seed in paired:
        composer = MaskComposer(float(rate), int(block_len))
        key = jax.random.PRNGKey(int(seed))
        if kind == _FAMILY_BLOCK:
            _ignored, m_eval, m_art = composer.compose_block(key, values_j, native_j)
        else:
            _ignored, m_eval, m_art = composer.compose_random(key, values_j, native_j)
        draws.append((
            np.asarray(m_eval, dtype=np.float32),
            np.asarray(m_art, dtype=np.float32),
        ))
    return draws


def _quantile_levels(k_samples: int) -> np.ndarray:
    """Return ``(k + 0.5) / K`` for ``k = 0 .. K-1``.

    Parameters
    ----------
    k_samples : int
        ``K``.

    Returns
    -------
    numpy.ndarray
        Float64 levels, shape ``(K,)``.
    """
    index = np.arange(k_samples, dtype=np.float64)
    return (index + _QUANTILE_OFFSET) / np.float64(k_samples)


def _quantiles(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Linear quantiles of ``values`` at ``levels``.

    Parameters
    ----------
    values : numpy.ndarray
        Residual sample, one axis.
    levels : numpy.ndarray
        Probabilities in ``(0, 1)``.

    Returns
    -------
    numpy.ndarray
        Float32 quantiles, shape ``(K,)``.
    """
    drawn = np.quantile(
        np.asarray(values, dtype=np.float64),
        levels,
        method=_QUANTILE_METHOD,
    )
    return np.asarray(drawn, dtype=np.float32)


def _target_mask(native: np.ndarray, m_art: np.ndarray) -> np.ndarray:
    """Return True on artificial targets.

    Parameters
    ----------
    native : numpy.ndarray
        Native observation mask.
    m_art : numpy.ndarray
        Restricted artificial mask.

    Returns
    -------
    numpy.ndarray
        Boolean array, same shape.
    """
    marks = np.asarray(artificial_target_mask(native, m_art), dtype=np.float32)
    return np.abs(marks - np.float32(MASK_OBSERVED)) < _MASK_TOL


def _feature_rows(scaler: FeatureScaler, frames: tuple, draws: list, feature: int):
    """Stack one feature's fit residuals, distance bins, and point values.

    Parameters
    ----------
    scaler : FeatureScaler
        Same scaler the bank fits with.
    frames : tuple
        ``(values, native, point)``.
    draws : list
        ``(m_eval, m_artificial)`` from ``_draw_families``.
    feature : int
        Feature index.

    Returns
    -------
    residuals, distances, points : numpy.ndarray
        One entry per artificial target of this feature.
    """
    values, native, point = frames
    ones = np.ones_like(point, dtype=np.float32)
    point_n = np.asarray(scaler.transform(point, ones), dtype=np.float32)
    truth_n = np.asarray(scaler.transform(values, native), dtype=np.float32)
    residuals = []
    distances = []
    points = []
    for m_eval, m_art in draws:
        target = _target_mask(native, m_art)
        chosen = target[:, :, feature]
        distance = _gap_distance(m_eval)
        bins = np.digitize(distance[:, :, feature], _DISTANCE_BINS)
        residuals.append((truth_n[:, :, feature] - point_n[:, :, feature])[chosen])
        distances.append(bins[chosen])
        points.append(point_n[:, :, feature][chosen])
    return (
        np.concatenate(residuals),
        np.concatenate(distances),
        np.concatenate(points),
    )


def _one_feature_bank(rows: tuple, levels: np.ndarray) -> tuple:
    """Quantize one feature's stacked residuals.

    Parameters
    ----------
    rows : tuple
        ``(residuals, distance bins, normalized points)``.
    levels : numpy.ndarray
        ``(k + 0.5) / K``.

    Returns
    -------
    buckets, tallies, global_q, edges : dict, dict, numpy.ndarray, numpy.ndarray
        Bucket quantiles, counts, the global quantiles, and the level edges.
    """
    residuals, distances, points = rows
    probs = np.arange(1, _LEVEL_BINS) / np.float64(_LEVEL_BINS)
    edges = np.quantile(
        np.asarray(points, dtype=np.float64),
        probs,
        method=_QUANTILE_METHOD,
    )
    level = np.digitize(points, edges)
    buckets = {}
    tallies = {}
    pairs = zip(distances.tolist(), level.tolist())
    for d_bin, l_bin in set(pairs):
        key = (int(d_bin), int(l_bin))
        chosen = (distances == key[0]) & (level == key[1])
        tallies[key] = int(np.count_nonzero(chosen))
        buckets[key] = _quantiles(residuals[chosen], levels)
    global_q = _quantiles(residuals, levels)
    return buckets, tallies, global_q, edges


def _oracle(scaler: FeatureScaler, frames: tuple, draws: list, k_samples: int) -> _Oracle:
    """Build the spec's banks from the redrawn masks.

    Parameters
    ----------
    scaler : FeatureScaler
        Mean 0 / std 1 scaler used for the fit.
    frames : tuple
        ``(values, native, point)``.
    draws : list
        Family masks.
    k_samples : int
        ``K``.

    Returns
    -------
    _Oracle
        Quantiles, counts, and level edges.
    """
    levels = _quantile_levels(k_samples)
    n_features = int(frames[0].shape[_FEATURE])
    bucket_q = []
    global_q = []
    counts = []
    edges = []
    for feature in range(n_features):
        rows = _feature_rows(scaler, frames, draws, feature)
        banks = _one_feature_bank(rows, levels)
        bucket_q.append(banks[0])
        counts.append(banks[1])
        global_q.append(banks[2])
        edges.append(banks[3])
    return _Oracle(bucket_q, global_q, counts, edges)


def _lookup(oracle: _Oracle, feature: int, d_bin: int, l_bin: int, min_count: int):
    """Return the quantiles the spec uses for one cell.

    Parameters
    ----------
    oracle : _Oracle
        Banks from ``_oracle``.
    feature : int
        Feature index.
    d_bin, l_bin : int
        Distance bin and level bin.
    min_count : int
        Cutoff. A smaller bucket uses the global quantiles.

    Returns
    -------
    numpy.ndarray
        Float32 quantiles, shape ``(K,)``.
    """
    key = (int(d_bin), int(l_bin))
    if oracle.counts[feature][key] < int(min_count):
        return oracle.global_q[feature]
    return oracle.bucket_q[feature][key]


def _context(values: np.ndarray, m_eval: np.ndarray) -> np.ndarray:
    """Copy ``values`` and write the sentinel on hidden cells.

    Parameters
    ----------
    values : numpy.ndarray
        Original-unit windows.
    m_eval : numpy.ndarray
        Evaluation mask.

    Returns
    -------
    numpy.ndarray
        Float32 context.
    """
    context = np.array(values, dtype=np.float32, copy=True)
    hidden = np.abs(m_eval - np.float32(MASK_MISSING)) < _MASK_TOL
    context[hidden] = np.float32(MISSING_VALUE_SENTINEL)
    return context


def _normalized_samples(point_n, target, d_bin, level, oracle, min_count):
    """Add the looked-up quantile to the normalized point on targets.

    Parameters
    ----------
    point_n : numpy.ndarray
        Normalized point fill ``(B, T, F)``.
    target : numpy.ndarray
        Boolean artificial-target mask.
    d_bin, level : numpy.ndarray
        Integer bins, same shape as ``point_n``.
    oracle : _Oracle
        Spec banks.
    min_count : int
        Fallback cutoff.

    Returns
    -------
    numpy.ndarray
        Float32 ``(B, K, T, F)``. Non-targets stay at ``point_n``.
    """
    batch, time_len, n_features = point_n.shape
    k_samples = int(oracle.global_q[0].shape[0])
    shifted = np.broadcast_to(
        point_n[:, None, :, :],
        (batch, k_samples, time_len, n_features),
    ).copy()
    for feature in range(n_features):
        cells = np.argwhere(target[:, :, feature])
        for row, col in cells:
            quantiles = _lookup(
                oracle,
                feature,
                d_bin[row, col, feature],
                level[row, col, feature],
                min_count,
            )
            base = np.float32(point_n[row, col, feature])
            shifted[row, :, col, feature] = base + quantiles
    return shifted


def _restore_samples(scaler: FeatureScaler, shifted: np.ndarray) -> np.ndarray:
    """Inverse-transform a ``(B, K, T, F)`` normalized sample tensor.

    Parameters
    ----------
    scaler : FeatureScaler
        Scaler the bank restores with.
    shifted : numpy.ndarray
        Normalized samples.

    Returns
    -------
    numpy.ndarray
        Float32 original-unit samples, same shape.
    """
    batch, k_samples, time_len, n_features = shifted.shape
    flat = np.reshape(shifted, (batch * k_samples, time_len, n_features))
    restored = scaler.inverse_transform(flat, np.ones_like(flat))
    return np.asarray(restored, dtype=np.float32).reshape(shifted.shape)


def _level_bins(point_n: np.ndarray, edges: list) -> np.ndarray:
    """Digitize each feature with its own level edges.

    Parameters
    ----------
    point_n : numpy.ndarray
        Normalized point ``(B, T, F)``.
    edges : list of numpy.ndarray
        One increasing edge vector per feature.

    Returns
    -------
    numpy.ndarray
        Integer bins, same shape as ``point_n``.
    """
    level = np.empty(point_n.shape, dtype=np.int64)
    for feature, edge in enumerate(edges):
        level[:, :, feature] = np.digitize(point_n[:, :, feature], edge)
    return level


def _assert_one_draw(samples, bundle, draw, oracle, min_count) -> tuple[int, int]:
    """Match one family's samples to the spec and count fallback cells.

    Parameters
    ----------
    samples : numpy.ndarray
        ``(B, K, T, F)`` from ``sample``.
    bundle : tuple
        ``(native, point, scaler)``.
    draw : tuple
        ``(m_eval, m_artificial)``.
    oracle : _Oracle
        Spec banks.
    min_count : int
        Fallback cutoff.

    Returns
    -------
    n_kept, n_fallback : int
        Target cells that used a bucket, and target cells that used the
        global bank.
    """
    native, point, scaler = bundle
    m_eval, m_art = draw
    ones = np.ones_like(point, dtype=np.float32)
    point_n = np.asarray(scaler.transform(point, ones), dtype=np.float32)
    target = _target_mask(native, m_art)
    distance = _gap_distance(m_eval)
    d_bin = np.digitize(distance, _DISTANCE_BINS)
    level = _level_bins(point_n, oracle.edges)
    shifted = _normalized_samples(point_n, target, d_bin, level, oracle, min_count)
    expected = _restore_samples(scaler, shifted)
    got = np.moveaxis(samples, _SAMPLE_AXIS, 0)[:, target]
    exp = np.moveaxis(expected, _SAMPLE_AXIS, 0)[:, target]
    np.testing.assert_allclose(got, exp, rtol=_RTOL, atol=_ATOL)
    return _tally(target, d_bin, level, oracle, min_count)


def _tally(target, d_bin, level, oracle, min_count) -> tuple[int, int]:
    """Count kept buckets and fallbacks on ``target``.

    Parameters
    ----------
    target : numpy.ndarray
        Boolean target mask.
    d_bin, level : numpy.ndarray
        Bins.
    oracle : _Oracle
        Counts.
    min_count : int
        Cutoff.

    Returns
    -------
    n_kept, n_fallback : int
        Cells on either side of the cutoff.
    """
    n_kept = 0
    n_fallback = 0
    n_features = int(target.shape[_FEATURE])
    for feature in range(n_features):
        cells = np.argwhere(target[:, :, feature])
        for row, col in cells:
            key = (int(d_bin[row, col, feature]), int(level[row, col, feature]))
            if oracle.counts[feature][key] < int(min_count):
                n_fallback += 1
            else:
                n_kept += 1
    return n_kept, n_fallback


def _assert_observed(samples: np.ndarray, context: np.ndarray, m_eval: np.ndarray) -> None:
    """Every ``K`` slice equals ``context`` on observed cells.

    Parameters
    ----------
    samples : numpy.ndarray
        ``(B, K, T, F)``.
    context : numpy.ndarray
        Input the sampler saw.
    m_eval : numpy.ndarray
        Evaluation mask.
    """
    observed = np.abs(m_eval - np.float32(MASK_OBSERVED)) < _MASK_TOL
    for draw_k in range(int(samples.shape[_SAMPLE_AXIS])):
        np.testing.assert_array_equal(samples[:, draw_k][observed], context[observed])


def _assert_draws(bank, frames, draws, oracle, min_count) -> tuple[int, int]:
    """Score every family mask and sum the bucket tallies.

    Parameters
    ----------
    bank : ResidualBankEnsemble
        Fitted bank.
    frames : tuple
        ``(values, native, point, scaler)``.
    draws : list
        Family masks.
    oracle : _Oracle
        Spec banks.
    min_count : int
        Fallback cutoff.

    Returns
    -------
    n_kept, n_fallback : int
        Totals across families.
    """
    values, native, point, scaler = frames
    n_kept = 0
    n_fallback = 0
    for m_eval, m_art in draws:
        context = _context(values, m_eval)
        samples = np.asarray(bank.sample(context, m_eval))
        assert samples.dtype == np.dtype(np.float32)
        assert samples.shape == (
            values.shape[_BATCH],
            oracle.global_q[0].shape[0],
            values.shape[_TIME],
            values.shape[_FEATURE],
        )
        _assert_observed(samples, context, m_eval)
        kept, fallen = _assert_one_draw(
            samples,
            (native, point, scaler),
            (m_eval, m_art),
            oracle,
            min_count,
        )
        n_kept += kept
        n_fallback += fallen
    return n_kept, n_fallback


def _assert_edges_strict(oracle: _Oracle) -> None:
    """Raise if a feature's level edges are not strictly increasing.

    Parameters
    ----------
    oracle : _Oracle
        Banks whose edges should separate the point grid.
    """
    for edge in oracle.edges:
        assert np.all(np.diff(np.asarray(edge, dtype=np.float64)) > 0.0)


def _assert_buckets_differ(oracle: _Oracle) -> None:
    """Raise if every bucket of feature 0 stores the same quantiles.

    Parameters
    ----------
    oracle : _Oracle
        Banks from the hand-built windows.
    """
    vectors = list(oracle.bucket_q[0].values())
    best = 0.0
    for index, left in enumerate(vectors):
        for right in vectors[index + 1:]:
            best = max(best, float(np.max(np.abs(left - right))))
    assert best > _BUCKET_GAP


def _fallback_cutoff(oracle: _Oracle) -> int:
    """Return a cutoff that drops the smallest bucket and keeps a larger one.

    Parameters
    ----------
    oracle : _Oracle
        Counts from ``min_cell_count`` 1, before the real fit.

    Returns
    -------
    int
        One more than the smallest bucket. A larger bucket still clears
        this cutoff by at least one cell, and the smallest bucket's
        quantiles are not the global ones.
    """
    tallies = oracle.counts[0]
    smallest = min(tallies.values())
    largest = max(tallies.values())
    cutoff = int(smallest) + _MIN_COUNT_STEP
    assert largest >= cutoff + _MIN_COUNT_STEP
    for key, count in tallies.items():
        if count != smallest:
            continue
        gap = np.max(np.abs(oracle.bucket_q[0][key] - oracle.global_q[0]))
        assert float(gap) > _BUCKET_GAP
        break
    return cutoff


def _bucket_frames(root: Path):
    """Windows with a native gap at time 0 and a time-sized residual.

    Parameters
    ----------
    root : pathlib.Path
        Temp directory for the NPZ.

    Returns
    -------
    toy : _ToySplit
        All rows are val.
    scaler : FeatureScaler
        Identity scaler.
    point : numpy.ndarray
        The grid the stub returns.
    grid : _PointGrid
        That stub.
    """
    grid = _PointGrid(_POINT_SCALE, _GRID_ORIGIN)
    point = _grid_array((_N_BUCKET_WINDOWS, _SEQ_LEN, _F_ONE), grid)
    time = np.arange(_SEQ_LEN, dtype=np.float32)
    residual = (time + np.float32(_RESIDUAL_ORIGIN)) * np.float32(_RESIDUAL_STEP)
    values = point + residual[None, :, None]
    native = np.ones_like(values, dtype=np.float32)
    native[:, _GAP_TIME, :] = np.float32(MASK_MISSING)
    values = np.array(values, dtype=np.float32, copy=True)
    values[:, _GAP_TIME, :] = np.float32(MISSING_VALUE_SENTINEL)
    toy = _write_split(root, values, native, _val_only(_N_BUCKET_WINDOWS))
    scaler = _zero_one_scaler(_F_ONE, ())
    return toy, scaler, point, grid


def _hide_stride(shape: tuple[int, int, int]) -> np.ndarray:
    """Observe every even time and hide every odd time.

    Parameters
    ----------
    shape : tuple of int
        ``(N, T, F)``.

    Returns
    -------
    numpy.ndarray
        Float32 evaluation mask.
    """
    mask = np.full(shape, np.float32(MASK_OBSERVED), dtype=np.float32)
    mask[:, _FIRST_HIDDEN::_HIDE_STRIDE, :] = np.float32(MASK_MISSING)
    return mask


def _replaced_hash(manifest: dict, key: str) -> dict:
    """Copy ``manifest`` with one hash replaced.

    Parameters
    ----------
    manifest : dict
        Split manifest.
    key : str
        ``index_sha256`` or ``windows_sha256``.

    Returns
    -------
    dict
        Shallow copy with that key set to a blank hash.
    """
    copied = dict(manifest)
    copied[key] = _BAD_HASH
    return copied


def _log_windows(grid: _PointGrid, scaler: FeatureScaler):
    """Build a positive point grid and the log1p residual truth.

    Parameters
    ----------
    grid : _PointGrid
        Origin 1 so every cell is positive.
    scaler : FeatureScaler
        Log1p scaler with mean 0 and std 1.

    Returns
    -------
    point, truth : numpy.ndarray
        Grid and ``inverse(log1p(grid) + residual)``.
    """
    shape = (_N_LOG_WINDOWS, _SEQ_LEN, _F_ONE)
    point = _grid_array(shape, grid)
    ones = np.ones(shape, dtype=np.float32)
    point_n = np.asarray(scaler.transform(point, ones), dtype=np.float32)
    shifted = point_n + np.float32(_LOG_RESIDUAL)
    truth = np.asarray(scaler.inverse_transform(shifted, ones), dtype=np.float32)
    numpy_truth = np.expm1(np.log1p(point) + np.float32(_LOG_RESIDUAL))
    np.testing.assert_allclose(truth, numpy_truth, atol=_RESTORE_ATOL)
    return point, truth


def _hide_check(shape: tuple[int, int, int]) -> np.ndarray:
    """Hide the last time and observe the rest.

    Parameters
    ----------
    shape : tuple of int
        ``(N, T, F)``.

    Returns
    -------
    numpy.ndarray
        Float32 evaluation mask.
    """
    mask = np.ones(shape, dtype=np.float32)
    mask[:, shape[_TIME] - _CHECK_FROM_END, :] = np.float32(MASK_MISSING)
    return mask


def _coverage_of(bank, grid: _PointGrid, rng: np.random.Generator) -> float:
    """Score fresh ``N(0, 1)`` noise around ``grid``.

    ``K`` is 50. The evaluator's central 90% of those stored quantiles
    sits near coverage 0.883, inside the ±0.02 band only at this size.

    Parameters
    ----------
    bank : ResidualBankEnsemble
        Bank fit with the global-only cutoff.
    grid : _PointGrid
        Same point the noise was added to.
    rng : numpy.random.Generator
        Stream that continues after the fit noise.

    Returns
    -------
    float
        ``coverage_90`` from ``ImputationEvaluator``.
    """
    from src.eval.metrics import EvalTensors, ImputationEvaluator

    eval_shape = (_COVERAGE_EVAL_WINDOWS, _SEQ_LEN, _F_ONE)
    noise = rng.normal(size=eval_shape).astype(np.float32)
    truth = _grid_array(eval_shape, grid) + noise
    mask = _hide_stride(eval_shape)
    context = _context(truth, mask)
    samples = np.asarray(bank.sample(context, mask))
    point_fill = np.asarray(bank.point(context, mask))
    hidden = np.abs(mask - np.float32(MASK_MISSING)) < _MASK_TOL
    assert samples.dtype == np.dtype(np.float32)
    assert samples.shape == (
        _COVERAGE_EVAL_WINDOWS,
        _COVERAGE_K,
        _SEQ_LEN,
        _F_ONE,
    )
    assert int(np.count_nonzero(hidden)) == (
        _COVERAGE_EVAL_WINDOWS * (_SEQ_LEN // _HIDE_STRIDE)
    )
    table = ImputationEvaluator(point_estimate=_POINT_MEAN).compute(
        EvalTensors(
            truth=jnp.asarray(truth),
            mean=jnp.asarray(point_fill),
            samples=jnp.asarray(samples),
            mask=jnp.asarray(mask),
        )
    )
    return float(table.coverage_90)


def _assert_log_scores(bank, truth, point, mask) -> tuple:
    """Check log1p restore and that MAE uses the point fill.

    Parameters
    ----------
    bank : ResidualBankEnsemble
        Fitted bank.
    truth, point : numpy.ndarray
        Original-unit truth and the known point grid.
    mask : numpy.ndarray
        Evaluation mask. The last time is hidden.

    Returns
    -------
    samples, context : numpy.ndarray
        Samples and the context passed to ``sample``.
    """
    from src.eval.metrics import EvalTensors, ImputationEvaluator

    context = _context(truth, mask)
    samples = np.asarray(bank.sample(context, mask))
    point_fill = np.asarray(bank.point(context, mask))
    hidden = np.abs(mask - np.float32(MASK_MISSING)) < _MASK_TOL
    np.testing.assert_allclose(point_fill[hidden], point[hidden], atol=_ATOL)
    for draw_k in range(int(samples.shape[_SAMPLE_AXIS])):
        np.testing.assert_allclose(
            samples[:, draw_k][hidden],
            truth[hidden],
            atol=_RESTORE_ATOL,
        )
    check_time = int(point.shape[_TIME]) - _CHECK_FROM_END
    added = point[_BATCH, check_time, :] + np.float32(_LOG_RESIDUAL)
    restore_gap = float(
        np.max(np.abs(samples[_BATCH, :, check_time, :] - added))
    )
    assert restore_gap > _RESTORE_GAP
    table = ImputationEvaluator(point_estimate=_POINT_MEAN).compute(
        EvalTensors(
            truth=jnp.asarray(truth),
            mean=jnp.asarray(point_fill),
            samples=jnp.asarray(samples),
            mask=jnp.asarray(mask),
        )
    )
    manual = float(np.mean(np.abs(point - truth)[hidden]))
    median = np.median(samples, axis=_SAMPLE_AXIS)
    median_mae = float(np.mean(np.abs(median - truth)[hidden]))
    assert abs(float(table.mae) - manual) < _RESTORE_ATOL
    assert float(table.mae) > median_mae + _MAE_GAP
    return samples, context


def _assert_load(ensemble_cls, bank, grid, manifest, packed, directory: Path) -> None:
    """Round-trip ``sample`` and reject a bad hash, imputer, or second save.

    Parameters
    ----------
    ensemble_cls : type
        ``ResidualBankEnsemble``.
    bank : ResidualBankEnsemble
        Fitted bank to save.
    grid : _PointGrid
        Point imputer ``load`` receives back.
    manifest : dict
        Split manifest the bank was fit against.
    packed : tuple
        ``(context, mask, samples)``.
    directory : pathlib.Path
        Save directory.
    """
    context, mask, samples = packed
    saved = bank.save(directory)
    loaded = ensemble_cls.load(saved, manifest, grid)
    reloaded = np.asarray(loaded.sample(context, mask))
    np.testing.assert_allclose(reloaded, samples, atol=_ATOL)
    with pytest.raises(ValueError):
        ensemble_cls.load(saved, _replaced_hash(manifest, _INDEX_HASH), grid)
    with pytest.raises(ValueError):
        ensemble_cls.load(saved, _replaced_hash(manifest, _WINDOWS_HASH), grid)
    _assert_saved_tag(saved)
    _assert_rejects_other_imputer(ensemble_cls, saved, manifest)
    with pytest.raises(ValueError):
        bank.save(saved)
    bank.save(saved, overwrite=True)
    replaced = np.asarray(ensemble_cls.load(saved, manifest, grid).sample(context, mask))
    np.testing.assert_allclose(replaced, samples, atol=_ATOL)


def _assert_saved_tag(directory: Path) -> None:
    """The meta records the fit seeds and the point-imputer class.

    Parameters
    ----------
    directory : pathlib.Path
        Directory written by ``save``.
    """
    import json

    meta = json.loads((directory / "fit_meta.json").read_text(encoding="utf-8"))
    assert meta["config"]["fit_mask_seeds"] == list(_FIT_SEEDS)
    assert meta["config"]["k_samples"] == _BUCKET_K
    assert meta["point_imputer"] == {"class_name": "_PointGrid"}


def _assert_rejects_other_imputer(ensemble_cls, directory: Path, manifest: dict) -> None:
    """``load`` raises when the point imputer is ``LinearImputer``.

    Parameters
    ----------
    ensemble_cls : type
        ``ResidualBankEnsemble``.
    directory : pathlib.Path
        Saved bank fit around ``_PointGrid``.
    manifest : dict
        Matching split manifest.
    """
    from src.baselines.linear import LinearImputer

    means = np.zeros((_F_ONE,), dtype=np.float32)
    with pytest.raises(ValueError):
        ensemble_cls.load(directory, manifest, LinearImputer(means))


def test_resid_bucket_assignment_hand_built(tmp_path: Path) -> None:
    """Redrawn targets match per-bucket quantiles, and time 0 is not one."""
    from src.baselines.residual_bank import (
        ResidualBankConfig,
        ResidualBankEnsemble,
        ResidualWindows,
    )

    toy, scaler, point, grid = _bucket_frames(tmp_path)
    draws = _draw_families(toy.values, toy.native)
    for _m_eval, m_art in draws:
        assert not np.any(_target_mask(toy.native, m_art)[:, _GAP_TIME, :])
    frames = (toy.values, toy.native, point)
    oracle = _oracle(scaler, frames, draws, _BUCKET_K)
    _assert_edges_strict(oracle)
    _assert_buckets_differ(oracle)
    classes = (ResidualBankEnsemble, ResidualWindows, ResidualBankConfig)
    bank = _fit_bank(
        classes,
        toy,
        (scaler, grid),
        (_BUCKET_K, _MIN_CELL_ONE, toy.val_idx),
    )
    kept, fallen = _assert_draws(
        bank,
        (toy.values, toy.native, point, scaler),
        draws,
        oracle,
        _MIN_CELL_ONE,
    )
    assert kept > 0
    assert fallen == 0


def test_resid_empty_bucket_uses_global_bank(tmp_path: Path) -> None:
    """The smallest bucket falls back, and a larger bucket does not."""
    from src.baselines.residual_bank import (
        ResidualBankConfig,
        ResidualBankEnsemble,
        ResidualWindows,
    )

    toy, scaler, point, grid = _bucket_frames(tmp_path)
    draws = _draw_families(toy.values, toy.native)
    preview = _oracle(scaler, (toy.values, toy.native, point), draws, _BUCKET_K)
    cutoff = _fallback_cutoff(preview)
    classes = (ResidualBankEnsemble, ResidualWindows, ResidualBankConfig)
    bank = _fit_bank(
        classes,
        toy,
        (scaler, grid),
        (_BUCKET_K, cutoff, toy.val_idx),
    )
    kept, fallen = _assert_draws(
        bank,
        (toy.values, toy.native, point, scaler),
        draws,
        preview,
        cutoff,
    )
    assert kept > 0
    assert fallen > 0


def test_resid_gaussian_coverage_90(tmp_path: Path) -> None:
    """A global bank of ``N(0, 1)`` residuals covers 90% within 0.02."""
    from src.baselines.residual_bank import (
        ResidualBankConfig,
        ResidualBankEnsemble,
        ResidualWindows,
    )

    rng = np.random.default_rng(_NOISE_SEED)
    grid = _PointGrid(_POINT_SCALE, _GRID_ORIGIN)
    fit_shape = (_COVERAGE_FIT_WINDOWS, _SEQ_LEN, _F_ONE)
    point = _grid_array(fit_shape, grid)
    values = point + rng.normal(size=fit_shape).astype(np.float32)
    native = np.ones(fit_shape, dtype=np.float32)
    toy = _write_split(tmp_path, values, native, _val_only(_COVERAGE_FIT_WINDOWS))
    scaler = _zero_one_scaler(_F_ONE, ())
    classes = (ResidualBankEnsemble, ResidualWindows, ResidualBankConfig)
    bank = _fit_bank(
        classes,
        toy,
        (scaler, grid),
        (_COVERAGE_K, _FORCE_GLOBAL, toy.val_idx),
    )
    coverage = _coverage_of(bank, grid, rng)
    assert abs(coverage - _COVERAGE_TARGET) <= _COVERAGE_TOL


def test_resid_observed_cells_constant(tmp_path: Path) -> None:
    """Observed cells stay put for ``F`` of 1 and 6, and rank 2 raises."""
    from src.baselines.residual_bank import (
        ResidualBankConfig,
        ResidualBankEnsemble,
        ResidualWindows,
    )

    grid = _PointGrid(_POINT_SCALE, _GRID_ORIGIN)
    classes = (ResidualBankEnsemble, ResidualWindows, ResidualBankConfig)
    for n_features in _FEATURE_CASES:
        shape = (_N_OBSERVED_WINDOWS, _SEQ_LEN, n_features)
        values = np.full(shape, np.float32(_OBS_LEVEL), dtype=np.float32)
        native = np.ones(shape, dtype=np.float32)
        toy = _write_split(
            tmp_path / str(n_features),
            values,
            native,
            _val_only(_N_OBSERVED_WINDOWS),
        )
        scaler = _zero_one_scaler(n_features, ())
        bank = _fit_bank(
            classes,
            toy,
            (scaler, grid),
            (_OBSERVED_K, _MIN_CELL_ONE, toy.val_idx),
        )
        mask = np.ones(shape, dtype=np.float32)
        mask[:, -_CHECK_FROM_END, :] = np.float32(MASK_MISSING)
        context = _context(values, mask)
        samples = np.asarray(bank.sample(context, mask))
        assert samples.dtype == np.dtype(np.float32)
        assert samples.shape[_SAMPLE_AXIS] == _OBSERVED_K
        _assert_observed(samples, context, mask)
        filled = np.asarray(grid.impute(context, mask))
        assert not np.allclose(
            samples[_BATCH, :, _PROBE_TIME, :],
            filled[_BATCH, _PROBE_TIME, :],
        )
        with pytest.raises(ValueError):
            bank.sample(context[_BATCH], mask[_BATCH])


def test_resid_fit_refuses_train_and_test(tmp_path: Path) -> None:
    """Train, test, and a val index with another row's values raise."""
    from src.baselines.residual_bank import (
        ResidualBankConfig,
        ResidualBankEnsemble,
        ResidualWindows,
    )

    levels = (_TRAIN_LEVEL, _VAL_LEVEL, _TEST_LEVEL)
    rows = [
        np.full((_SHORT_LEN, _F_ONE), np.float32(level), dtype=np.float32)
        for level in levels
    ]
    values = np.stack(rows)
    native = np.ones_like(values, dtype=np.float32)
    train_idx = np.asarray([_TRAIN_ROW], dtype=np.int64)
    val_idx = np.asarray([_VAL_ROW], dtype=np.int64)
    test_idx = np.asarray([_TEST_ROW], dtype=np.int64)
    toy = _write_split(tmp_path, values, native, (train_idx, val_idx, test_idx))
    scaler = _zero_one_scaler(_F_ONE, ())
    grid = _PointGrid(_POINT_SCALE, _LOG_ORIGIN)
    classes = (ResidualBankEnsemble, ResidualWindows, ResidualBankConfig)
    fitted = _fit_bank(
        classes,
        toy,
        (scaler, grid),
        (_BUCKET_K, _MIN_CELL_ONE, val_idx),
    )
    assert fitted.is_fitted()
    with pytest.raises(ValueError):
        _fit_bank(
            classes,
            toy,
            (scaler, grid),
            (_BUCKET_K, _MIN_CELL_ONE, train_idx),
        )
    with pytest.raises(ValueError):
        _fit_bank(
            classes,
            toy,
            (scaler, grid),
            (_BUCKET_K, _MIN_CELL_ONE, test_idx),
        )
    swapped = _windows(ResidualWindows, toy, val_idx, test_idx)
    with pytest.raises(ValueError):
        ResidualBankEnsemble(grid).fit(
            swapped,
            scaler,
            _config(ResidualBankConfig, _BUCKET_K, _MIN_CELL_ONE),
        )
    duplicated = np.asarray([_VAL_ROW, _VAL_ROW], dtype=np.int64)
    with pytest.raises(ValueError):
        ResidualBankEnsemble(grid).fit(
            _windows(ResidualWindows, toy, duplicated, duplicated),
            scaler,
            _config(ResidualBankConfig, _BUCKET_K, _MIN_CELL_ONE),
        )


def test_resid_save_load_and_log1p_restore(tmp_path: Path) -> None:
    """Restore adds the residual in log1p space, then save/load round-trips."""
    from src.baselines.residual_bank import (
        ResidualBankConfig,
        ResidualBankEnsemble,
        ResidualWindows,
    )

    grid = _PointGrid(_POINT_SCALE, _LOG_ORIGIN)
    scaler = _zero_one_scaler(_F_ONE, (_LOG_FEATURE,))
    point, truth = _log_windows(grid, scaler)
    native = np.ones_like(truth, dtype=np.float32)
    toy = _write_split(tmp_path, truth, native, _val_only(_N_LOG_WINDOWS))
    classes = (ResidualBankEnsemble, ResidualWindows, ResidualBankConfig)
    bank = _fit_bank(
        classes,
        toy,
        (scaler, grid),
        (_BUCKET_K, _MIN_CELL_ONE, toy.val_idx),
    )
    mask = _hide_check(truth.shape)
    samples, context = _assert_log_scores(bank, truth, point, mask)
    _assert_load(
        ResidualBankEnsemble,
        bank,
        grid,
        toy.manifest,
        (context, mask, samples),
        tmp_path / "bank",
    )
