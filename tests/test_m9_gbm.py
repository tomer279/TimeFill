"""WP1 tests for the GBM point imputer. Hermetic: no checkpoint and no network.

``context_design(values, mask, scaler)`` is the matrix ``impute`` builds.
Shape ``(B, T, 7F + 1)``, float32, normalized with ``scaler``. Column order:
linear, LOCF, NOCB, distance to the previous observation, distance to the
next, window mean, observed value (``-99`` if hidden), then ``t / T``.

Tests
-----
test_gbm_impute_shape_f1_and_f6
    F = 1 and F = 6 fills match the input shape and a hidden cell is the level.
test_gbm_observed_cells_pass_through
    An observed 0 and an observed 1/3 stay equal to the input.
test_gbm_features_ignore_hidden_cells
    Poisoning hidden cells with 1e9 or NaN leaves the design and the fill.
test_gbm_hand_built_nocb_and_distances
    Interior and leading gaps match NOCB, distances, and linear-with-mean-0.
test_gbm_restore_uses_scaler_inverse
    ``impute`` restores log1p with expm1 and clips a negative feature at 0.
test_gbm_impute_uses_the_trees
    A low window hidden cell stays near its level, not the train mean.
test_gbm_fit_rows_match_maskcomposer
    On 4 windows of length 16, row counts equal the four families.
test_gbm_fit_refuses_val_and_test_rows
    Val rows, test rows, and a tampered manifest hash raise ``ValueError``.
test_gbm_fit_refuses_train_index_with_other_values
    Train indices whose values or native mask are not those rows raise.
test_gbm_save_load_predictions_match
    A model loaded from disk predicts the same fill, including a hidden cell.
test_gbm_load_rejects_manifest_mismatch
    A different index hash or windows hash on load raises ``ValueError``.
"""

from __future__ import annotations

import json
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
    BATCH_AXIS,
    FEATURE_AXIS,
    MASK_MISSING,
    MASK_OBSERVED,
    MISSING_VALUE_SENTINEL,
    TIME_AXIS,
)
from src.eval.split_pin import build_split_manifest, write_split_manifest

# Fit draws one block of this length, so a toy series cannot be shorter.
_SEQ_LEN = 8
_T_HAND = 4
_N_WINDOWS = 1
_COUNT_WINDOWS = 4
_COUNT_LEN = 16
_COUNT_FEATURES = 2
_N_SPLIT_ROWS = 3
_F_SMALL = 1
_F_BEIJING = 6
_F_HAND = 2
_BATCH = 0
_FEAT_INTERIOR = 0
_FEAT_LEADING = 1
_TRAIN_ROW = 0
_VAL_ROW = 1
_TEST_ROW = 2
_HIDDEN_TIME = 3
_OBS_ZERO_TIME = 0
_OBS_ODD_TIME = 1
_INTERIOR_LEFT = 0
_GAP_NEAR_LEFT = 1
_GAP_NEAR_RIGHT = 2
_LAST_TIME = 3
_FIRST_LEADING_OBS = _GAP_NEAR_RIGHT

_LEVEL = 10.0
_HIGH_LEVEL = 40.0
_THIRD_LEVEL = 70.0
_LEVEL_MIDPOINT = 25.0
_NEG_LEVEL = -4.0
_CLIPPED_LEVEL = 0.0
_CLIP_GAP = 1.0
_ZERO_OBS = 0.0
_ODD_OBS = 1.0 / 3.0
_INTERIOR_LEFT_VALUE = 10.0
_INTERIOR_RIGHT_VALUE = 40.0
_LEADING_FIRST_VALUE = 8.0
_LEADING_SECOND_VALUE = 16.0
_HIDDEN_POISON = 1.0e9
_MISSING_FEATURE = -99.0
_NO_NEIGHBOR = 99.0
_SELF_DISTANCE = 0.0
_ATOL = 1.0e-3
_RTOL = 1.0e-5

_LINEAR_CHANNEL = 0
_LOCF_CHANNEL = 1
_NOCB_CHANNEL = 2
_DIST_PREV_CHANNEL = 3
_DIST_NEXT_CHANNEL = 4
_WINDOW_MEAN_CHANNEL = 5
_OBSERVED_CHANNEL = 6
_CHANNEL_COUNT = 7
_POSITION_COLUMNS = 1

_FIT_SEEDS = (101, 102, 103, 104)
_MCAR_STUB = 1
_BLOCK_LEN = 8
_FIT_DRAWS = (
    (0.1, _MCAR_STUB, False),
    (0.3, _MCAR_STUB, False),
    (0.5, _MCAR_STUB, False),
    (0.0, _BLOCK_LEN, True),
)
_MAX_CELLS = 10000
_LOSS = "absolute_error"
_MAX_ITER = 5
_LEARNING_RATE = 0.1
_MAX_LEAVES = 3
_RANDOM_STATE = 0
_TRAIN_FRACTION = 0.70
_VAL_FRACTION = 0.15
_TEST_FRACTION = 0.15
_SPLIT_MODE = "index"
_SPLIT_SEED = 0
_MANIFEST_NAME = "split_manifest.json"
_BAD_HASH = "0" * 64
_LOG_FEATURE = "f0"
_FEATURE_CASES = ((_F_SMALL, "one"), (_F_BEIJING, "beijing"))


class _ToySplit(NamedTuple):
    """Temp windows NPZ and the split manifest written beside it.

    Fields
    ------
    values : numpy.ndarray
        Original-unit windows ``(N, T, F)``.
    native : numpy.ndarray
        All-observed native mask, same shape as ``values``.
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


def _feature_names(n_features: int) -> tuple[str, ...]:
    """Return ``f0 .. f{n-1}`` for a toy scaler.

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
        Ids ``"0"`` .. ``"n-1"``, shape ``(n_windows,)``.
    """
    return np.asarray([str(index) for index in range(n_windows)])


def _write_split(
        root: Path,
        values: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        test_idx: np.ndarray,
) -> _ToySplit:
    """Write a toy ``windows.npz`` and a matching split manifest.

    Parameters
    ----------
    root : pathlib.Path
        Temp directory. Processed data and the checkpoint dir are created
        underneath it.
    values : numpy.ndarray
        Original-unit windows ``(N, T, F)``.
    train_idx, val_idx, test_idx : numpy.ndarray
        Disjoint indices into ``values``.

    Returns
    -------
    _ToySplit
        Arrays, paths, and the manifest dict.
    """
    native = np.full(values.shape, MASK_OBSERVED, dtype=np.float32)
    n_windows = int(values.shape[0])
    dataset = RealWindowDataset(
        values=np.asarray(values, dtype=np.float32),
        native_masks=native,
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
        native=native,
        train_idx=np.asarray(split.train_idx, dtype=np.int64),
        val_idx=np.asarray(split.val_idx, dtype=np.int64),
        test_idx=np.asarray(split.test_idx, dtype=np.int64),
        processed_dir=processed,
        checkpoint_dir=checkpoint,
        manifest=manifest,
    )


def _fit_scaler(
        values: np.ndarray,
        native: np.ndarray,
        feature_names: tuple[str, ...],
        log1p_features: tuple[str, ...],
        clip: bool,
) -> FeatureScaler:
    """Fit a toy scaler on ``values`` under ``native``.

    Parameters
    ----------
    values : numpy.ndarray
        Original-unit windows.
    native : numpy.ndarray
        Observation mask for the fit.
    feature_names : tuple of str
        Names aligned with axis ``F``.
    log1p_features : tuple of str
        Subset of ``feature_names`` that take ``log1p``.
    clip : bool
        Whether restore clips at 0.

    Returns
    -------
    FeatureScaler
        Fitted scaler.
    """
    options = FeatureScalerOptions(
        log1p_features=log1p_features,
        clip_nonnegative=clip,
        feature_names=feature_names,
    )
    return FeatureScaler(options=options).fit(values, native)


def _constant_toy(
        root: Path,
        n_features: int,
        level: float,
        clip: bool,
        log1p_features: tuple[str, ...],
):
    """Write one all-train window filled with ``level``.

    Parameters
    ----------
    root : pathlib.Path
        Temp directory for the NPZ and the manifest.
    n_features : int
        Feature count.
    level : float
        Constant original-unit value.
    clip : bool
        Passed through to the scaler.
    log1p_features : tuple of str
        Passed through to the scaler.

    Returns
    -------
    toy : _ToySplit
        One train row and empty val / test.
    scaler : FeatureScaler
        Fit on that window.
    """
    values = np.full(
        (_N_WINDOWS, _SEQ_LEN, n_features),
        np.float32(level),
        dtype=np.float32,
    )
    train_idx = np.arange(_N_WINDOWS, dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    toy = _write_split(root, values, train_idx, empty, empty)
    scaler = _fit_scaler(
        values,
        toy.native,
        _feature_names(n_features),
        log1p_features,
        clip,
    )
    return toy, scaler


def _windows(windows_cls, toy: _ToySplit, row_index: np.ndarray):
    """Build the train-window object for ``row_index``.

    Parameters
    ----------
    windows_cls : type
        ``GbmTrainWindows``.
    toy : _ToySplit
        NPZ the indices point into.
    row_index : numpy.ndarray
        Rows passed to ``fit``, in NPZ order.

    Returns
    -------
    GbmTrainWindows
        Original-unit windows for those rows.
    """
    index = np.asarray(row_index, dtype=np.int64)
    return windows_cls(
        values=toy.values[index],
        m_native=toy.native[index],
        row_index=index,
        processed_dir=toy.processed_dir,
        checkpoint_dir=toy.checkpoint_dir,
    )


def _make_config(cfg_cls, artifact_dir: Path):
    """Build a tiny GBM fit config.

    Parameters
    ----------
    cfg_cls : type
        ``GbmFitConfig``.
    artifact_dir : pathlib.Path
        Stored on the config. ``fit`` does not have to write it.

    Returns
    -------
    GbmFitConfig
        Short trees so a toy fit stays small.
    """
    return cfg_cls(
        fit_mask_seeds=_FIT_SEEDS,
        max_cells_per_feature=_MAX_CELLS,
        loss=_LOSS,
        max_iter=_MAX_ITER,
        learning_rate=_LEARNING_RATE,
        max_leaf_nodes=_MAX_LEAVES,
        random_state=_RANDOM_STATE,
        artifact_dir=str(artifact_dir),
    )


def _fit_model(classes, toy: _ToySplit, scaler: FeatureScaler, artifact_dir: Path):
    """Fit on ``toy.train_idx``.

    Parameters
    ----------
    classes : tuple
        ``(GbmImputer, GbmTrainWindows, GbmFitConfig)``.
    toy : _ToySplit
        Train rows and the manifest those rows were pinned with.
    scaler : FeatureScaler
        Fitted on the train values.
    artifact_dir : pathlib.Path
        Config field. Not required to exist yet.

    Returns
    -------
    GbmImputer
        Whatever ``fit`` returns.
    """
    imputer_cls, windows_cls, cfg_cls = classes
    return imputer_cls().fit(
        _windows(windows_cls, toy, toy.train_idx),
        scaler,
        _make_config(cfg_cls, artifact_dir),
    )


def _hide_time(values: np.ndarray, hidden_time: int):
    """Copy ``values`` and mark one time as missing.

    Parameters
    ----------
    values : numpy.ndarray
        Original-unit windows ``(B, T, F)``.
    hidden_time : int
        Time index set to the sentinel on every feature.

    Returns
    -------
    context : numpy.ndarray
        Copy with that time replaced by the sentinel.
    mask : numpy.ndarray
        ``1`` everywhere except ``hidden_time``.
    """
    mask = np.full(values.shape, MASK_OBSERVED, dtype=np.float32)
    mask[:, hidden_time, :] = MASK_MISSING
    context = np.array(values, dtype=np.float32, copy=True)
    context[:, hidden_time, :] = MISSING_VALUE_SENTINEL
    return context, mask


def _tamper_index_hash(checkpoint_dir: Path) -> None:
    """Replace ``index_sha256`` in the written manifest.

    Parameters
    ----------
    checkpoint_dir : pathlib.Path
        Directory that contains ``split_manifest.json``.
    """
    path = checkpoint_dir / _MANIFEST_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["index_sha256"] = _BAD_HASH
    path.write_text(json.dumps(payload), encoding="utf-8")


def _channel_slice(channel: int, n_features: int) -> slice:
    """Return the design-matrix slice for one channel.

    Parameters
    ----------
    channel : int
        Channel index in ``0 .. 6``.
    n_features : int
        Feature count. Each channel is this wide.

    Returns
    -------
    slice
        Columns ``[channel * F, (channel + 1) * F)``.
    """
    start = channel * n_features
    return slice(start, start + n_features)


def _assert_channel(design: np.ndarray, channel: int, expected: np.ndarray) -> None:
    """Compare one channel of ``design`` to ``expected``.

    Parameters
    ----------
    design : numpy.ndarray
        ``(B, T, 7F + 1)`` feature matrix.
    channel : int
        Which group of ``F`` columns to read.
    expected : numpy.ndarray
        ``(B, T, F)`` values for that channel.
    """
    cols = _channel_slice(channel, int(expected.shape[-1]))
    np.testing.assert_allclose(
        design[:, :, cols],
        expected,
        rtol=_RTOL,
        atol=_ATOL,
    )


def _hand_window():
    """Return one window with an interior gap and a leading gap.

    Feature 0 is observed at the first and last times. Feature 1 is
    observed at the last two times. Hidden cells hold the sentinel.

    Returns
    -------
    values, mask : numpy.ndarray
        Both shaped ``(1, 4, 2)``.
    """
    values = np.full(
        (_N_WINDOWS, _T_HAND, _F_HAND),
        MISSING_VALUE_SENTINEL,
        dtype=np.float32,
    )
    mask = np.full(
        (_N_WINDOWS, _T_HAND, _F_HAND),
        MASK_MISSING,
        dtype=np.float32,
    )
    values[_BATCH, _INTERIOR_LEFT, _FEAT_INTERIOR] = np.float32(
        _INTERIOR_LEFT_VALUE
    )
    values[_BATCH, _LAST_TIME, _FEAT_INTERIOR] = np.float32(
        _INTERIOR_RIGHT_VALUE
    )
    mask[_BATCH, _INTERIOR_LEFT, _FEAT_INTERIOR] = MASK_OBSERVED
    mask[_BATCH, _LAST_TIME, _FEAT_INTERIOR] = MASK_OBSERVED
    values[_BATCH, _FIRST_LEADING_OBS, _FEAT_LEADING] = np.float32(
        _LEADING_FIRST_VALUE
    )
    values[_BATCH, _LAST_TIME, _FEAT_LEADING] = np.float32(
        _LEADING_SECOND_VALUE
    )
    mask[_BATCH, _FIRST_LEADING_OBS, _FEAT_LEADING] = MASK_OBSERVED
    mask[_BATCH, _LAST_TIME, _FEAT_LEADING] = MASK_OBSERVED
    return values, mask


def _linear_fill(norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Linear fill of a normalized window with edge mean 0.

    Parameters
    ----------
    norm : numpy.ndarray
        Normalized context, sentinel on hidden cells.
    mask : numpy.ndarray
        Evaluation mask.

    Returns
    -------
    numpy.ndarray
        Float32 fill, same shape as ``norm``.
    """
    from src.baselines.linear import LinearImputer

    means = np.zeros(int(norm.shape[-1]), dtype=np.float32)
    filled = LinearImputer(means).impute(norm, mask)
    return np.asarray(filled, dtype=np.float32)


def _locf_fill(norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """LOCF fill of a normalized window with edge mean 0.

    Parameters
    ----------
    norm : numpy.ndarray
        Normalized context, sentinel on hidden cells.
    mask : numpy.ndarray
        Evaluation mask.

    Returns
    -------
    numpy.ndarray
        Float32 fill, same shape as ``norm``.
    """
    from src.baselines.locf import LocfImputer

    means = np.zeros(int(norm.shape[-1]), dtype=np.float32)
    filled = LocfImputer(means).impute(norm, mask)
    return np.asarray(filled, dtype=np.float32)


def _hand_distances():
    """Step distances for the hand window.

    An observed cell has distance 0. A side with no observation is
    ``_NO_NEIGHBOR``.

    Returns
    -------
    prev, nxt : numpy.ndarray
        Both shaped ``(1, 4, 2)``.
    """
    prev = np.full(
        (_N_WINDOWS, _T_HAND, _F_HAND),
        _NO_NEIGHBOR,
        dtype=np.float32,
    )
    nxt = np.full(
        (_N_WINDOWS, _T_HAND, _F_HAND),
        _NO_NEIGHBOR,
        dtype=np.float32,
    )
    prev[_BATCH, _INTERIOR_LEFT, _FEAT_INTERIOR] = _SELF_DISTANCE
    prev[_BATCH, _GAP_NEAR_LEFT, _FEAT_INTERIOR] = np.float32(
        _GAP_NEAR_LEFT - _INTERIOR_LEFT
    )
    prev[_BATCH, _GAP_NEAR_RIGHT, _FEAT_INTERIOR] = np.float32(
        _GAP_NEAR_RIGHT - _INTERIOR_LEFT
    )
    prev[_BATCH, _LAST_TIME, _FEAT_INTERIOR] = _SELF_DISTANCE
    nxt[_BATCH, _INTERIOR_LEFT, _FEAT_INTERIOR] = _SELF_DISTANCE
    nxt[_BATCH, _GAP_NEAR_LEFT, _FEAT_INTERIOR] = np.float32(
        _LAST_TIME - _GAP_NEAR_LEFT
    )
    nxt[_BATCH, _GAP_NEAR_RIGHT, _FEAT_INTERIOR] = np.float32(
        _LAST_TIME - _GAP_NEAR_RIGHT
    )
    nxt[_BATCH, _LAST_TIME, _FEAT_INTERIOR] = _SELF_DISTANCE
    prev[_BATCH, _FIRST_LEADING_OBS, _FEAT_LEADING] = _SELF_DISTANCE
    prev[_BATCH, _LAST_TIME, _FEAT_LEADING] = _SELF_DISTANCE
    nxt[_BATCH, _INTERIOR_LEFT, _FEAT_LEADING] = np.float32(
        _FIRST_LEADING_OBS - _INTERIOR_LEFT
    )
    nxt[_BATCH, _GAP_NEAR_LEFT, _FEAT_LEADING] = np.float32(
        _FIRST_LEADING_OBS - _GAP_NEAR_LEFT
    )
    nxt[_BATCH, _FIRST_LEADING_OBS, _FEAT_LEADING] = _SELF_DISTANCE
    nxt[_BATCH, _LAST_TIME, _FEAT_LEADING] = _SELF_DISTANCE
    return prev, nxt


def _hand_nocb(norm: np.ndarray) -> np.ndarray:
    """Next-observation values for the hand window.

    An observed cell keeps its own normalized value. A hidden cell takes
    the next observed value of that feature.

    Parameters
    ----------
    norm : numpy.ndarray
        Normalized hand window, shape ``(1, 4, 2)``.

    Returns
    -------
    numpy.ndarray
        NOCB channel, same shape as ``norm``.
    """
    out = np.empty((_N_WINDOWS, _T_HAND, _F_HAND), dtype=np.float32)
    own = norm[_BATCH, _INTERIOR_LEFT, _FEAT_INTERIOR]
    right = norm[_BATCH, _LAST_TIME, _FEAT_INTERIOR]
    out[_BATCH, _INTERIOR_LEFT, _FEAT_INTERIOR] = own
    out[_BATCH, _GAP_NEAR_LEFT, _FEAT_INTERIOR] = right
    out[_BATCH, _GAP_NEAR_RIGHT, _FEAT_INTERIOR] = right
    out[_BATCH, _LAST_TIME, _FEAT_INTERIOR] = right
    first = norm[_BATCH, _FIRST_LEADING_OBS, _FEAT_LEADING]
    last = norm[_BATCH, _LAST_TIME, _FEAT_LEADING]
    out[_BATCH, _INTERIOR_LEFT, _FEAT_LEADING] = first
    out[_BATCH, _GAP_NEAR_LEFT, _FEAT_LEADING] = first
    out[_BATCH, _FIRST_LEADING_OBS, _FEAT_LEADING] = first
    out[_BATCH, _LAST_TIME, _FEAT_LEADING] = last
    return out


def _hand_observed(norm: np.ndarray) -> np.ndarray:
    """Observed-value channel: normalized value, else ``-99``.

    Parameters
    ----------
    norm : numpy.ndarray
        Normalized hand window.

    Returns
    -------
    numpy.ndarray
        Same shape as ``norm``.
    """
    out = np.full(
        (_N_WINDOWS, _T_HAND, _F_HAND),
        np.float32(_MISSING_FEATURE),
        dtype=np.float32,
    )
    out[_BATCH, _INTERIOR_LEFT, _FEAT_INTERIOR] = norm[
        _BATCH, _INTERIOR_LEFT, _FEAT_INTERIOR
    ]
    out[_BATCH, _LAST_TIME, _FEAT_INTERIOR] = norm[
        _BATCH, _LAST_TIME, _FEAT_INTERIOR
    ]
    out[_BATCH, _FIRST_LEADING_OBS, _FEAT_LEADING] = norm[
        _BATCH, _FIRST_LEADING_OBS, _FEAT_LEADING
    ]
    out[_BATCH, _LAST_TIME, _FEAT_LEADING] = norm[
        _BATCH, _LAST_TIME, _FEAT_LEADING
    ]
    return out


def _assert_hand_design(design: np.ndarray, norm: np.ndarray, mask: np.ndarray) -> None:
    """Check width, linear, LOCF, NOCB, distances, and the ``-99`` column.

    The scaler was fit on this window's observed cells, so each feature's
    normalized window mean is 0.

    Parameters
    ----------
    design : numpy.ndarray
        Output of ``context_design``.
    norm : numpy.ndarray
        ``scaler.transform`` of the same window.
    mask : numpy.ndarray
        Evaluation mask passed to ``context_design``.
    """
    width = _CHANNEL_COUNT * _F_HAND + _POSITION_COLUMNS
    assert design.shape == (_N_WINDOWS, _T_HAND, width)
    assert design.dtype == np.dtype(np.float32)
    _assert_channel(design, _LINEAR_CHANNEL, _linear_fill(norm, mask))
    _assert_channel(design, _LOCF_CHANNEL, _locf_fill(norm, mask))
    _assert_channel(design, _NOCB_CHANNEL, _hand_nocb(norm))
    prev, nxt = _hand_distances()
    _assert_channel(design, _DIST_PREV_CHANNEL, prev)
    _assert_channel(design, _DIST_NEXT_CHANNEL, nxt)
    zeros = np.zeros((_N_WINDOWS, _T_HAND, _F_HAND), dtype=np.float32)
    _assert_channel(design, _WINDOW_MEAN_CHANNEL, zeros)
    _assert_channel(design, _OBSERVED_CHANNEL, _hand_observed(norm))
    position = np.arange(_T_HAND, dtype=np.float32) / np.float32(_T_HAND)
    np.testing.assert_allclose(
        design[_BATCH, :, width - _POSITION_COLUMNS],
        position,
        rtol=_RTOL,
        atol=_ATOL,
    )


def test_gbm_impute_shape_f1_and_f6(tmp_path: Path) -> None:
    """F = 1 and F = 6 keep shape, dtype, and a non-sentinel hidden cell."""
    pytest.importorskip("sklearn")
    from src.baselines.gbm import GbmFitConfig, GbmImputer, GbmTrainWindows

    classes = (GbmImputer, GbmTrainWindows, GbmFitConfig)
    for n_features, name in _FEATURE_CASES:
        toy, scaler = _constant_toy(
            tmp_path / name,
            n_features,
            _LEVEL,
            False,
            (),
        )
        model = _fit_model(
            classes,
            toy,
            scaler,
            tmp_path / name / "models",
        )
        context, mask = _hide_time(toy.values, _HIDDEN_TIME)
        filled = model.impute(context, mask)
        assert isinstance(filled, np.ndarray)
        assert filled.dtype == np.dtype(np.float32)
        assert filled.shape == context.shape
        np.testing.assert_allclose(
            filled[_BATCH, _HIDDEN_TIME, :],
            np.float32(_LEVEL),
            atol=_ATOL,
        )


def test_gbm_observed_cells_pass_through(tmp_path: Path) -> None:
    """Observed 0 and observed 1/3 are copied, not run through the scaler."""
    pytest.importorskip("sklearn")
    from src.baselines.gbm import GbmFitConfig, GbmImputer, GbmTrainWindows

    toy, scaler = _constant_toy(
        tmp_path,
        _F_SMALL,
        _LEVEL,
        False,
        (),
    )
    model = _fit_model(
        (GbmImputer, GbmTrainWindows, GbmFitConfig),
        toy,
        scaler,
        tmp_path / "models",
    )
    truth = np.array(toy.values, dtype=np.float32, copy=True)
    truth[_BATCH, _OBS_ZERO_TIME, :] = np.float32(_ZERO_OBS)
    truth[_BATCH, _OBS_ODD_TIME, :] = np.float32(_ODD_OBS)
    context, mask = _hide_time(truth, _HIDDEN_TIME)
    filled = model.impute(context, mask)
    observed = mask == np.float32(MASK_OBSERVED)
    np.testing.assert_array_equal(filled[observed], context[observed])


def test_gbm_features_ignore_hidden_cells(tmp_path: Path) -> None:
    """1e9 and NaN on hidden cells do not change the design or the fill."""
    pytest.importorskip("sklearn")
    from src.baselines.gbm import (
        GbmFitConfig,
        GbmImputer,
        GbmTrainWindows,
        context_design,
    )

    toy, scaler = _constant_toy(
        tmp_path,
        _F_SMALL,
        _LEVEL,
        False,
        (),
    )
    model = _fit_model(
        (GbmImputer, GbmTrainWindows, GbmFitConfig),
        toy,
        scaler,
        tmp_path / "models",
    )
    clean, mask = _hide_time(toy.values, _HIDDEN_TIME)
    poisoned = np.array(clean, dtype=np.float32, copy=True)
    poisoned[mask == np.float32(MASK_MISSING)] = np.float32(_HIDDEN_POISON)
    with_nan = np.array(clean, dtype=np.float32, copy=True)
    with_nan[mask == np.float32(MASK_MISSING)] = np.float32(np.nan)
    clean_design = context_design(clean, mask, scaler)
    width = _CHANNEL_COUNT * _F_SMALL + _POSITION_COLUMNS
    assert clean_design.shape[-1] == width
    np.testing.assert_allclose(
        context_design(poisoned, mask, scaler),
        clean_design,
        rtol=_RTOL,
        atol=_ATOL,
    )
    np.testing.assert_allclose(
        context_design(with_nan, mask, scaler),
        clean_design,
        rtol=_RTOL,
        atol=_ATOL,
    )
    assert np.all(np.isfinite(clean_design))
    clean_fill = model.impute(clean, mask)
    np.testing.assert_allclose(
        model.impute(poisoned, mask),
        clean_fill,
        rtol=_RTOL,
        atol=_ATOL,
    )
    np.testing.assert_allclose(
        model.impute(with_nan, mask),
        clean_fill,
        rtol=_RTOL,
        atol=_ATOL,
    )


def test_gbm_hand_built_nocb_and_distances() -> None:
    """Interior and leading gaps match the hand NOCB, distances, and linear."""
    pytest.importorskip("sklearn")
    from src.baselines.gbm import context_design

    values, mask = _hand_window()
    scaler = _fit_scaler(
        values,
        mask,
        _feature_names(_F_HAND),
        (),
        False,
    )
    design = context_design(values, mask, scaler)
    assert isinstance(design, np.ndarray)
    norm = np.asarray(scaler.transform(values, mask), dtype=np.float32)
    _assert_hand_design(design, norm, mask)


def test_gbm_restore_uses_scaler_inverse(tmp_path: Path) -> None:
    """Hidden log1p cell returns 10; a negative feature is clipped to 0."""
    pytest.importorskip("sklearn")
    from src.baselines.gbm import GbmFitConfig, GbmImputer, GbmTrainWindows

    values = np.empty((_N_WINDOWS, _SEQ_LEN, _F_HAND), dtype=np.float32)
    values[..., _FEAT_INTERIOR] = np.float32(_LEVEL)
    values[..., _FEAT_LEADING] = np.float32(_NEG_LEVEL)
    train_idx = np.arange(_N_WINDOWS, dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    toy = _write_split(tmp_path, values, train_idx, empty, empty)
    scaler = _fit_scaler(
        values,
        toy.native,
        _feature_names(_F_HAND),
        (_LOG_FEATURE,),
        True,
    )
    model = _fit_model(
        (GbmImputer, GbmTrainWindows, GbmFitConfig),
        toy,
        scaler,
        tmp_path / "models",
    )
    context, mask = _hide_time(values, _HIDDEN_TIME)
    filled = model.impute(context, mask)
    hidden = filled[_BATCH, _HIDDEN_TIME]
    raw_negative = float(np.asarray(scaler.mean)[_FEAT_LEADING])
    assert abs(float(hidden[_FEAT_INTERIOR]) - _LEVEL) < _ATOL
    assert raw_negative < _CLIPPED_LEVEL
    assert abs(float(hidden[_FEAT_LEADING]) - _CLIPPED_LEVEL) < _ATOL
    assert abs(float(hidden[_FEAT_LEADING]) - raw_negative) > _CLIP_GAP
    observed = mask == np.float32(MASK_OBSERVED)
    np.testing.assert_array_equal(filled[observed], context[observed])


def _expected_target_rows(values: np.ndarray, native: np.ndarray) -> list[int]:
    """Count MaskComposer targets for the four fit families.

    Parameters
    ----------
    values, native : numpy.ndarray
        All-observed windows. The cap is assumed not to bind.

    Returns
    -------
    list of int
        Target cells per feature, summed over the four seeds.
    """
    counts = np.zeros(int(values.shape[FEATURE_AXIS]), dtype=np.int64)
    values_j = jnp.asarray(values, dtype=jnp.float32)
    native_j = jnp.asarray(native, dtype=jnp.float32)
    paired = zip(_FIT_DRAWS, _FIT_SEEDS, strict=True)
    for (rate, block_len, use_block), seed in paired:
        counts += _family_targets(
            values_j,
            native_j,
            (float(rate), int(block_len), bool(use_block), int(seed)),
        )
    return [int(count) for count in counts]


def _family_targets(values_j, native_j, draw: tuple) -> np.ndarray:
    """Count one family's target cells per feature.

    Parameters
    ----------
    values_j, native_j : jax.Array
        Windows the composer masks.
    draw : tuple
        ``(rate, block_len, use_block, seed)``.

    Returns
    -------
    numpy.ndarray
        Target counts, shape ``(F,)``.
    """
    rate, block_len, use_block, seed = draw
    composer = MaskComposer(rate, block_len)
    key = jax.random.PRNGKey(seed)
    if use_block:
        _ignored, _mask, m_art = composer.compose_block(key, values_j, native_j)
    else:
        _ignored, _mask, m_art = composer.compose_random(key, values_j, native_j)
    target = np.asarray(artificial_target_mask(native_j, m_art)).astype(bool)
    return np.sum(target, axis=(BATCH_AXIS, TIME_AXIS))


def test_gbm_impute_uses_the_trees(tmp_path: Path) -> None:
    """A hidden cell in a low window stays low, not the train mean."""
    pytest.importorskip("sklearn")
    from src.baselines.gbm import GbmFitConfig, GbmImputer, GbmTrainWindows

    values = np.full((_VAL_ROW + 1, _SEQ_LEN, _F_SMALL), np.float32(_LEVEL))
    values[_VAL_ROW] = np.float32(_HIGH_LEVEL)
    train_idx = np.arange(_VAL_ROW + 1, dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    toy = _write_split(tmp_path, values, train_idx, empty, empty)
    scaler = _fit_scaler(values, toy.native, _feature_names(_F_SMALL), (), False)
    model = _fit_model(
        (GbmImputer, GbmTrainWindows, GbmFitConfig),
        toy,
        scaler,
        tmp_path / "models",
    )
    low = values[_TRAIN_ROW:_VAL_ROW]
    context, mask = _hide_time(low, _HIDDEN_TIME)
    filled = model.impute(context, mask)
    hidden = float(filled[_BATCH, _HIDDEN_TIME, _FEAT_INTERIOR])
    assert abs(hidden - _LEVEL) < _CLIP_GAP
    assert abs(hidden - _LEVEL) < abs(hidden - _LEVEL_MIDPOINT)


def test_gbm_fit_rows_match_maskcomposer(tmp_path: Path) -> None:
    """Row counts match the four families on a toy the cap does not trim."""
    pytest.importorskip("sklearn")
    from src.baselines.gbm import GbmFitConfig, GbmImputer, GbmTrainWindows

    values = np.full(
        (_COUNT_WINDOWS, _COUNT_LEN, _COUNT_FEATURES),
        np.float32(_LEVEL),
        dtype=np.float32,
    )
    train_idx = np.arange(_COUNT_WINDOWS, dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    toy = _write_split(tmp_path, values, train_idx, empty, empty)
    scaler = _fit_scaler(
        values,
        toy.native,
        _feature_names(_COUNT_FEATURES),
        (),
        False,
    )
    model = _fit_model(
        (GbmImputer, GbmTrainWindows, GbmFitConfig),
        toy,
        scaler,
        tmp_path / "models",
    )
    saved = model.save(tmp_path / "gbm")
    meta = json.loads((saved / "fit_meta.json").read_text(encoding="utf-8"))
    expected = _expected_target_rows(toy.values, toy.native)
    assert meta["rows_per_feature"] == expected


def test_gbm_fit_refuses_val_and_test_rows(tmp_path: Path) -> None:
    """Val rows, test rows, and a bad manifest hash raise ``ValueError``."""
    pytest.importorskip("sklearn")
    from src.baselines.gbm import GbmFitConfig, GbmImputer, GbmTrainWindows

    values = np.full(
        (_N_SPLIT_ROWS, _SEQ_LEN, _F_SMALL),
        np.float32(_LEVEL),
        dtype=np.float32,
    )
    train_idx = np.asarray([_TRAIN_ROW], dtype=np.int64)
    val_idx = np.asarray([_VAL_ROW], dtype=np.int64)
    test_idx = np.asarray([_TEST_ROW], dtype=np.int64)
    toy = _write_split(tmp_path, values, train_idx, val_idx, test_idx)
    scaler = _fit_scaler(
        values,
        toy.native,
        _feature_names(_F_SMALL),
        (),
        False,
    )
    cfg = _make_config(GbmFitConfig, tmp_path / "models")
    with pytest.raises(ValueError):
        GbmImputer().fit(_windows(GbmTrainWindows, toy, val_idx), scaler, cfg)
    with pytest.raises(ValueError):
        GbmImputer().fit(_windows(GbmTrainWindows, toy, test_idx), scaler, cfg)
    _tamper_index_hash(toy.checkpoint_dir)
    with pytest.raises(ValueError):
        GbmImputer().fit(
            _windows(GbmTrainWindows, toy, train_idx),
            scaler,
            cfg,
        )


def test_gbm_fit_refuses_train_index_with_other_values(tmp_path: Path) -> None:
    """A train index with another row's values or mask raises."""
    pytest.importorskip("sklearn")
    from src.baselines.gbm import GbmFitConfig, GbmImputer, GbmTrainWindows

    levels = (_LEVEL, _HIGH_LEVEL, _THIRD_LEVEL)
    rows = [
        np.full((_SEQ_LEN, _F_SMALL), np.float32(level), dtype=np.float32)
        for level in levels
    ]
    values = np.stack(rows)
    train_idx = np.asarray([_TRAIN_ROW], dtype=np.int64)
    val_idx = np.asarray([_VAL_ROW], dtype=np.int64)
    test_idx = np.asarray([_TEST_ROW], dtype=np.int64)
    toy = _write_split(tmp_path, values, train_idx, val_idx, test_idx)
    scaler = _fit_scaler(values, toy.native, _feature_names(_F_SMALL), (), False)
    cfg = _make_config(GbmFitConfig, tmp_path / "models")
    swapped = GbmTrainWindows(
        values=toy.values[test_idx],
        m_native=toy.native[test_idx],
        row_index=train_idx,
        processed_dir=toy.processed_dir,
        checkpoint_dir=toy.checkpoint_dir,
    )
    with pytest.raises(ValueError):
        GbmImputer().fit(swapped, scaler, cfg)
    broken_native = np.array(toy.native[train_idx], copy=True)
    broken_native[_BATCH, _HIDDEN_TIME, _FEAT_INTERIOR] = MASK_MISSING
    relabelled = GbmTrainWindows(
        values=toy.values[train_idx],
        m_native=broken_native,
        row_index=train_idx,
        processed_dir=toy.processed_dir,
        checkpoint_dir=toy.checkpoint_dir,
    )
    with pytest.raises(ValueError):
        GbmImputer().fit(relabelled, scaler, cfg)


def test_gbm_save_load_predictions_match(tmp_path: Path) -> None:
    """Loading the saved model repeats the fill, including the hidden cell."""
    pytest.importorskip("sklearn")
    from src.baselines.gbm import GbmFitConfig, GbmImputer, GbmTrainWindows

    toy, scaler = _constant_toy(
        tmp_path,
        _F_SMALL,
        _LEVEL,
        False,
        (),
    )
    model = _fit_model(
        (GbmImputer, GbmTrainWindows, GbmFitConfig),
        toy,
        scaler,
        tmp_path / "models",
    )
    context, mask = _hide_time(toy.values, _HIDDEN_TIME)
    fresh = model.impute(context, mask)
    saved = model.save(tmp_path / "gbm")
    loaded = GbmImputer.load(saved, toy.manifest)
    restored = loaded.impute(context, mask)
    np.testing.assert_allclose(restored, fresh, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(
        restored[_BATCH, _HIDDEN_TIME, :],
        np.float32(_LEVEL),
        atol=_ATOL,
    )


def test_gbm_load_rejects_manifest_mismatch(tmp_path: Path) -> None:
    """A changed index hash or windows hash raises on load."""
    pytest.importorskip("sklearn")
    from src.baselines.gbm import GbmFitConfig, GbmImputer, GbmTrainWindows

    toy, scaler = _constant_toy(
        tmp_path,
        _F_SMALL,
        _LEVEL,
        False,
        (),
    )
    model = _fit_model(
        (GbmImputer, GbmTrainWindows, GbmFitConfig),
        toy,
        scaler,
        tmp_path / "models",
    )
    saved = model.save(tmp_path / "gbm")
    bad_index = dict(toy.manifest)
    bad_index["index_sha256"] = _BAD_HASH
    with pytest.raises(ValueError):
        GbmImputer.load(saved, bad_index)
    bad_windows = dict(toy.manifest)
    bad_windows["windows_sha256"] = _BAD_HASH
    with pytest.raises(ValueError):
        GbmImputer.load(saved, bad_windows)
