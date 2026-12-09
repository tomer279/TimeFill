"""Train-only gradient-boosting point imputer for Milestone 9.

One ``HistGradientBoostingRegressor`` per feature. Features come from the
evaluation mask only. Fits on train windows and restores with the caller's
``FeatureScaler``, including log1p.

Classes
-------
GbmFitConfig
    Tree and subsample settings from ``baselines.gbm``.
GbmTrainWindows
    Original-unit train windows plus the split pin.
GbmImputer
    Fit, impute, and save or load the per-feature models.

Functions
---------
context_design
    Normalized context matrix, shape ``(B, T, 7F + 1)``.
"""

# pylint: disable=too-many-lines,import-outside-toplevel

from __future__ import annotations

import json
import time as time_mod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict, cast

import jax
import jax.numpy as jnp
import numpy as np

from src.baselines.linear import LinearImputer
from src.baselines.locf import LocfImputer
from src.data.normalize import FeatureScaler
from src.data.real.io import load_processed_dataset
from src.data.real.masks import MaskComposer, artificial_target_mask
from src.data.schema import (
    BATCH_AXIS,
    FEATURE_AXIS,
    MASK_OBSERVED,
    MISSING_VALUE_SENTINEL,
    N_AXES,
    TIME_AXIS,
)
from src.eval.split_pin import read_split_manifest, verify_split_manifest

_LossName = Literal["squared_error", "absolute_error", "poisson", "quantile"]


class _RegressorKwargs(TypedDict):
    """Constructor arguments passed to ``HistGradientBoostingRegressor``."""

    loss: _LossName
    max_iter: int
    learning_rate: float
    max_leaf_nodes: int
    random_state: int


_MASK_TOL = 1e-6
_MISSING_FEATURE = -99.0
_NO_NEIGHBOR = 99.0
_NORMALIZED_EDGE = 0.0
_N_CHANNELS = 7
_ARG_BATCH = 0
_ARG_TIME = 1
_NO_PREVIOUS = -1

_FAMILY_MCAR = "mcar"
_FAMILY_BLOCK = "block"
_MCAR_STUB = 1
_BLOCK_LEN = 8
_RATE_MCAR_10 = 0.1
_RATE_MCAR_30 = 0.3
_RATE_MCAR_50 = 0.5
_FIT_FAMILIES = (
    (_FAMILY_MCAR, _RATE_MCAR_10, _MCAR_STUB),
    (_FAMILY_MCAR, _RATE_MCAR_30, _MCAR_STUB),
    (_FAMILY_MCAR, _RATE_MCAR_50, _MCAR_STUB),
    (_FAMILY_BLOCK, 0.0, _BLOCK_LEN),
)
# Even split of the cell budget. A short family is not refilled.
_N_FAMILIES = len(_FIT_FAMILIES)
_SUBSAMPLE_SEED = 123

_META_NAME = "fit_meta.json"
_SCALER_NAME = "feature_scaler.npz"
_INDEX_HASH = "index_sha256"
_WINDOWS_HASH = "windows_sha256"
_HASH_KEYS = (_INDEX_HASH, _WINDOWS_HASH)


def context_design(
        values: np.ndarray,
        mask: np.ndarray,
        scaler: FeatureScaler,
) -> np.ndarray:
    """Build the normalized context matrix from ``mask`` only.

    Column order is linear, LOCF, NOCB, distance to the previous
    observation, distance to the next, window mean, observed value
    (``-99`` when hidden), then ``t / T``.

    Parameters
    ----------
    values : numpy.ndarray
        Original-unit windows ``(B, T, F)``. Hidden cells are ignored.
    mask : numpy.ndarray
        Evaluation mask, same shape. ``1`` is context.
    scaler : FeatureScaler
        Fitted scaler. Supplies log1p and z-score.

    Returns
    -------
    numpy.ndarray
        Float32 array shaped ``(B, T, 7F + 1)``.

    Raises
    ------
    RuntimeError
        If ``scaler`` is not fitted.
    ValueError
        If the arrays are not rank 3 or ``F`` disagrees with the scaler.
    """
    values, mask = _as_batch(values, mask)
    _check_scaler(scaler, int(values.shape[FEATURE_AXIS]))
    norm = _normalized(values, mask, scaler)
    parts = _channel_blocks(norm, mask)
    position = _position(
        int(values.shape[BATCH_AXIS]),
        int(values.shape[TIME_AXIS]),
    )
    stacked = np.concatenate(parts + (position,), axis=FEATURE_AXIS)
    return np.asarray(stacked, dtype=np.float32)


@dataclass(frozen=True)
class GbmFitConfig:  # pylint: disable=too-many-instance-attributes
    """Tree hyperparameters and the train-mask seeds.

    Public methods
    --------------
    per_protocol_cap
        Row cap for one fit family and one feature.
    regressor_kwargs
        Keyword arguments for ``HistGradientBoostingRegressor``.

    Instance variables
    ------------------
    fit_mask_seeds : tuple of int
        One seed per family: MCAR 0.1, 0.3, 0.5, block 8.
    max_cells_per_feature : int
        Total target-cell budget per feature, split across families.
    loss, max_iter, learning_rate, max_leaf_nodes, random_state
        Passed through to the sklearn regressor.
    artifact_dir : str
        Recorded in ``fit_meta.json``. ``save`` takes its own directory.
    """

    fit_mask_seeds: tuple[int, ...]
    max_cells_per_feature: int
    loss: str
    max_iter: int
    learning_rate: float
    max_leaf_nodes: int
    random_state: int
    artifact_dir: str

    def per_protocol_cap(self) -> int:
        """Return the per-family row cap.

        Returns
        -------
        int
            ``max_cells_per_feature`` divided by the four fit families.
        """
        return int(self.max_cells_per_feature) // _N_FAMILIES

    def regressor_kwargs(self) -> _RegressorKwargs:
        """Return the sklearn constructor arguments.

        Returns
        -------
        dict
            ``loss``, ``max_iter``, ``learning_rate``, ``max_leaf_nodes``,
            and ``random_state``. Early stopping stays at the sklearn default.
        """
        return {
            "loss": cast(_LossName, str(self.loss)),
            "max_iter": int(self.max_iter),
            "learning_rate": float(self.learning_rate),
            "max_leaf_nodes": int(self.max_leaf_nodes),
            "random_state": int(self.random_state),
        }


@dataclass(frozen=True)
class GbmTrainWindows:
    """Original-unit windows and the split manifest they were cut from.

    Public methods
    --------------
    n_windows
        Leading-axis length.
    feature_count
        Feature-axis length.

    Instance variables
    ------------------
    values : numpy.ndarray
        Original units, shape ``(N, T, F)``.
    m_native : numpy.ndarray
        Native observation mask, same shape.
    row_index : numpy.ndarray
        Indices of these windows in ``windows.npz``.
    processed_dir : pathlib.Path
        Directory that contains ``windows.npz``.
    checkpoint_dir : pathlib.Path
        Directory that contains ``split_manifest.json``.
    """

    values: np.ndarray
    m_native: np.ndarray
    row_index: np.ndarray
    processed_dir: Path
    checkpoint_dir: Path

    def n_windows(self) -> int:
        """Return the number of windows.

        Returns
        -------
        int
            Size of axis 0.
        """
        return int(np.asarray(self.values).shape[BATCH_AXIS])

    def feature_count(self) -> int:
        """Return ``F``.

        Returns
        -------
        int
            Size of the feature axis.
        """
        return int(np.asarray(self.values).shape[FEATURE_AXIS])


class GbmImputer:
    """Per-feature gradient-boosting fill in original units.

    Public methods
    --------------
    fit
        Train on manifest-pinned train windows.
    impute
        Fill ``m_eval == 0`` and copy observed cells.
    save
        Write models, the scaler, and ``fit_meta.json``.
    load
        Read them back and reject a manifest hash mismatch.
    fit_meta_path
        Path of the ``fit_meta.json`` from ``save`` or ``load``.
    is_fitted
        Whether ``fit`` or ``load`` has populated the models.

    Instance variables
    ------------------
    _models : list or None
        One fitted regressor per feature.
    _scaler : FeatureScaler or None
        Scaler used for features and restore.
    _rows_per_feature : list of int or None
        Training rows after the cap.
    _fit_seconds : float or None
        Wall time of ``fit``.
    _index_hash, _windows_hash : str or None
        Split-manifest hashes from the fit.
    _config : dict or None
        JSON-ready copy of the fit config.
    _fit_meta_path : pathlib.Path or None
        ``fit_meta.json`` written by ``save`` or read by ``load``.
    """

    def __init__(self) -> None:
        """Create an unfitted imputer."""
        self._models = None
        self._scaler = None
        self._rows_per_feature = None
        self._fit_seconds = None
        self._index_hash = None
        self._windows_hash = None
        self._config = None
        self._fit_meta_path = None

    def is_fitted(self) -> bool:
        """Return whether models and a scaler are loaded.

        Returns
        -------
        bool
            True after a successful ``fit`` or ``load``.
        """
        return self._models is not None and self._scaler is not None

    def fit(
            self,
            windows: GbmTrainWindows,
            scaler: FeatureScaler,
            cfg: GbmFitConfig,
    ) -> "GbmImputer":
        """Fit one regressor per feature on train windows only.

        Parameters
        ----------
        windows : GbmTrainWindows
            Original-unit train rows and the manifest paths.
        scaler : FeatureScaler
            Fitted M7.5 scaler. Not re-fit here.
        cfg : GbmFitConfig
            Seeds, tree size, and the cell cap.

        Returns
        -------
        GbmImputer
            ``self``.

        Raises
        ------
        ValueError
            If the manifest does not match, a row is not in train, the
            arrays are not those train rows, or a feature has no targets.
        """
        started = time_mod.perf_counter()
        index_hash, windows_hash = _require_train_rows(windows)
        values, m_native = _check_windows(windows, scaler)
        buckets = _empty_buckets(windows.feature_count())
        _fill_buckets(buckets, values, m_native, scaler, cfg)
        models, counts = _train(buckets, cfg)
        self._models = models
        self._scaler = scaler
        self._rows_per_feature = counts
        self._fit_seconds = float(time_mod.perf_counter() - started)
        self._index_hash = index_hash
        self._windows_hash = windows_hash
        self._config = _config_dict(cfg)
        return self

    def impute(self, x_obs: np.ndarray, m_eval: np.ndarray) -> np.ndarray:
        """Fill hidden cells and leave observed cells unchanged.

        Parameters
        ----------
        x_obs : numpy.ndarray
            Original-unit context, rank 3 ``(B, T, F)``. A single ``(T, F)``
            window is rejected. Values are cast to float32, so a float64
            observed cell is rounded on the way back.
        m_eval : numpy.ndarray
            Evaluation mask, same shape.

        Returns
        -------
        numpy.ndarray
            Float32 fill, same shape as ``x_obs``.

        Raises
        ------
        RuntimeError
            If ``fit`` or ``load`` has not been called.
        ValueError
            If the rank is not 3 or ``F`` does not match the fitted models.
        """
        models, scaler = self._require_fitted()
        values, mask = _as_batch(x_obs, m_eval)
        n_models = len(models)
        if int(values.shape[FEATURE_AXIS]) != n_models:
            raise ValueError(
                "feature count must match the fitted models; "
                f"got {int(values.shape[FEATURE_AXIS])}, models={n_models}"
            )
        return _fill_hidden(models, scaler, values, mask)

    def save(self, directory: Path, overwrite: bool = False) -> Path:
        """Write ``fit_meta.json``, the scaler, and one model per feature.

        Parameters
        ----------
        directory : pathlib.Path
            Destination directory. Created if needed.
        overwrite : bool, optional
            Replace an existing ``fit_meta.json``. Default is to refuse.

        Returns
        -------
        pathlib.Path
            ``directory``.

        Raises
        ------
        RuntimeError
            If the imputer is not fitted.
        ValueError
            If ``fit_meta.json`` already exists and ``overwrite`` is false.
        """
        models, scaler = self._require_fitted()
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path = out_dir / _META_NAME
        if meta_path.is_file() and not overwrite:
            raise ValueError(
                "gbm artifact already exists; pass overwrite=True"
            )
        _dump_models(models, out_dir)
        scaler.save(out_dir / _SCALER_NAME)
        meta = {
            "sklearn_version": _sklearn_version(),
            "config": self._config,
            _INDEX_HASH: self._index_hash,
            _WINDOWS_HASH: self._windows_hash,
            "fit_seconds": self._fit_seconds,
            "rows_per_feature": self._rows_per_feature,
        }
        meta_path.write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self._fit_meta_path = meta_path
        return out_dir

    @classmethod
    def load(cls, directory: Path, manifest: dict) -> "GbmImputer":
        """Load a saved imputer and check the split-manifest hashes.

        Parameters
        ----------
        directory : pathlib.Path
            Directory written by ``save``.
        manifest : dict
            Manifest that contains ``index_sha256`` and ``windows_sha256``.

        Returns
        -------
        GbmImputer
            Fitted imputer.

        Raises
        ------
        ValueError
            If either stored hash differs from ``manifest``.
        """
        out_dir = Path(directory)
        meta = json.loads((out_dir / _META_NAME).read_text(encoding="utf-8"))
        _check_manifest(meta, manifest)
        imputer = cls()
        rows = [int(count) for count in meta["rows_per_feature"]]
        imputer._models = _load_models(out_dir, len(rows))
        imputer._scaler = FeatureScaler.load(out_dir / _SCALER_NAME)
        imputer._rows_per_feature = rows
        imputer._fit_seconds = float(meta["fit_seconds"])
        imputer._index_hash = str(meta[_INDEX_HASH])
        imputer._windows_hash = str(meta[_WINDOWS_HASH])
        imputer._config = dict(meta["config"])
        imputer._fit_meta_path = out_dir / _META_NAME
        return imputer

    def fit_meta_path(self) -> Path:
        """Return the ``fit_meta.json`` from ``save`` or ``load``.

        Returns
        -------
        pathlib.Path
            The meta file this imputer was written to or read from.

        Raises
        ------
        RuntimeError
            If neither ``save`` nor ``load`` has recorded a path.
        """
        path = self._fit_meta_path
        if path is None:
            raise RuntimeError("GbmImputer has no fit_meta.json path")
        return Path(path)

    def _require_fitted(self) -> tuple[list, FeatureScaler]:
        """Return the fitted models and scaler.

        Returns
        -------
        models : list
            One regressor per feature.
        scaler : FeatureScaler
            Scaler stored by ``fit`` or ``load``.

        Raises
        ------
        RuntimeError
            If ``fit`` or ``load`` has not been called.
        """
        models = self._models
        scaler = self._scaler
        if models is None or scaler is None:
            raise RuntimeError("GbmImputer must be fit or loaded first")
        return models, scaler


def _as_batch(
        values: np.ndarray,
        mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 ``(B, T, F)`` values and mask.

    Parameters
    ----------
    values, mask : array-like
        Pair that must share a rank-3 shape.

    Returns
    -------
    tuple of numpy.ndarray
        Float32 copies.

    Raises
    ------
    ValueError
        If the rank is not 3 or the shapes differ.
    """
    values_np = np.asarray(values, dtype=np.float32)
    mask_np = np.asarray(mask, dtype=np.float32)
    if values_np.ndim != N_AXES or values_np.shape != mask_np.shape:
        raise ValueError(
            "values and mask must share shape (B, T, F); "
            f"got values={values_np.shape}, mask={mask_np.shape}"
        )
    return values_np, mask_np


def _observed(mask: np.ndarray) -> np.ndarray:
    """Return a boolean mask of cells near 1.

    Parameters
    ----------
    mask : numpy.ndarray
        Float evaluation or native mask.

    Returns
    -------
    numpy.ndarray
        Boolean array, same shape as ``mask``.
    """
    return np.abs(mask - np.float32(MASK_OBSERVED)) < _MASK_TOL


def _context_values(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace hidden cells with the sentinel before any read of them.

    Parameters
    ----------
    values : numpy.ndarray
        Original-unit windows.
    mask : numpy.ndarray
        Evaluation mask.

    Returns
    -------
    numpy.ndarray
        Float32 copy. Hidden cells are the sentinel.
    """
    return np.where(
        _observed(mask),
        values,
        np.float32(MISSING_VALUE_SENTINEL),
    ).astype(np.float32)


def _check_scaler(scaler: FeatureScaler, n_features: int) -> None:
    """Raise if ``scaler`` cannot transform ``n_features`` columns.

    Parameters
    ----------
    scaler : FeatureScaler
        Candidate scaler.
    n_features : int
        Feature count of the window.

    Raises
    ------
    RuntimeError
        If the scaler is not fitted.
    ValueError
        If ``F`` disagrees.
    """
    if not scaler.is_fitted():
        raise RuntimeError("scaler must be fitted or loaded")
    fitted = int(scaler.n_features())
    if fitted != int(n_features):
        raise ValueError(
            "scaler feature count must match values; "
            f"got scaler={fitted}, values={int(n_features)}"
        )


def _normalized(
        values: np.ndarray,
        mask: np.ndarray,
        scaler: FeatureScaler,
) -> np.ndarray:
    """Transform context cells. Hidden cells stay the sentinel.

    Parameters
    ----------
    values : numpy.ndarray
        Original-unit windows.
    mask : numpy.ndarray
        Observation mask passed to the scaler.
    scaler : FeatureScaler
        Fitted scaler.

    Returns
    -------
    numpy.ndarray
        Float32 normalized windows.
    """
    clean = _context_values(values, mask)
    scaled = scaler.transform(clean, mask)
    return np.array(np.asarray(scaled), dtype=np.float32, copy=True)


def _channel_blocks(
        norm: np.ndarray,
        mask: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Return the seven ``(B, T, F)`` feature channels.

    Parameters
    ----------
    norm : numpy.ndarray
        Normalized context.
    mask : numpy.ndarray
        Evaluation mask.

    Returns
    -------
    tuple of numpy.ndarray
        Linear, LOCF, NOCB, previous distance, next distance, window
        mean, observed value.
    """
    observed = _observed(mask)
    means = jnp.zeros(int(norm.shape[FEATURE_AXIS]), dtype=jnp.float32)
    norm_j = jnp.asarray(norm)
    mask_j = jnp.asarray(mask)
    linear = np.asarray(LinearImputer(means).impute(norm_j, mask_j), dtype=np.float32)
    locf = np.asarray(LocfImputer(means).impute(norm_j, mask_j), dtype=np.float32)
    nocb, dist_prev, dist_next = _nocb_and_distances(norm, observed)
    return (
        linear,
        locf,
        nocb,
        dist_prev,
        dist_next,
        _window_mean(norm, observed),
        np.where(observed, norm, np.float32(_MISSING_FEATURE)).astype(np.float32),
    )


def _neighbor_index(
        observed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return previous and next observed time indexes.

    Parameters
    ----------
    observed : numpy.ndarray
        Boolean mask ``(B, T, F)``.

    Returns
    -------
    prev_idx, next_idx, time : numpy.ndarray
        Indexes are int32. A missing previous index is ``-1``. A missing
        next index is ``T``. ``time`` broadcasts ``0 .. T-1``.
    """
    time_len = int(observed.shape[TIME_AXIS])
    steps = np.arange(time_len, dtype=np.int32)
    time = np.broadcast_to(steps[None, :, None], observed.shape)
    time = np.array(time, dtype=np.int32, copy=True)
    prev_idx = np.maximum.accumulate(
        np.where(observed, time, np.int32(_NO_PREVIOUS)),
        axis=TIME_AXIS,
    )
    nxt = np.where(observed, time, np.int32(time_len))
    flipped = np.flip(nxt, axis=TIME_AXIS)
    next_idx = np.flip(
        np.minimum.accumulate(flipped, axis=TIME_AXIS),
        axis=TIME_AXIS,
    )
    return prev_idx, next_idx, time


def _gather(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Gather ``values`` at integer time ``index``.

    Parameters
    ----------
    values : numpy.ndarray
        Array shaped ``(B, T, F)``.
    index : numpy.ndarray
        Integer indexes, same shape. Out-of-range indexes are clipped.

    Returns
    -------
    numpy.ndarray
        Gathered values, same shape as ``index``.
    """
    time_len = int(values.shape[TIME_AXIS])
    batch = np.arange(int(values.shape[BATCH_AXIS]))[:, None, None]
    features = np.arange(int(values.shape[FEATURE_AXIS]))[None, None, :]
    clipped = np.clip(index, 0, time_len - 1)
    return values[batch, clipped, features]


def _nocb_and_distances(
        norm: np.ndarray,
        observed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return NOCB and step distances in normalized space.

    Parameters
    ----------
    norm : numpy.ndarray
        Normalized context ``(B, T, F)``.
    observed : numpy.ndarray
        Boolean evaluation mask.

    Returns
    -------
    nocb, dist_prev, dist_next : numpy.ndarray
        Float32 arrays shaped like ``norm``. A missing neighbor has
        distance ``99``. NOCB is 0 when there is no next observation.
    """
    prev_idx, next_idx, time = _neighbor_index(observed)
    time_len = int(norm.shape[TIME_AXIS])
    dist_prev = np.where(
        prev_idx >= 0,
        time - prev_idx,
        np.float32(_NO_NEIGHBOR),
    ).astype(np.float32)
    has_next = next_idx < time_len
    dist_next = np.where(
        has_next,
        next_idx - time,
        np.float32(_NO_NEIGHBOR),
    ).astype(np.float32)
    nocb = np.where(has_next, _gather(norm, next_idx), np.float32(_NORMALIZED_EDGE))
    return nocb.astype(np.float32), dist_prev, dist_next


def _window_mean(norm: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Broadcast each feature's observed mean across time.

    Parameters
    ----------
    norm : numpy.ndarray
        Normalized context.
    observed : numpy.ndarray
        Boolean evaluation mask.

    Returns
    -------
    numpy.ndarray
        Float32 array shaped like ``norm``. An empty feature is 0.
    """
    weights = observed.astype(np.float32)
    counts = weights.sum(axis=TIME_AXIS, keepdims=True)
    sums = np.where(observed, norm, np.float32(0.0)).sum(axis=TIME_AXIS, keepdims=True)
    mean = sums / np.maximum(counts, np.float32(1.0))
    tiled = np.broadcast_to(mean, norm.shape)
    return np.array(tiled, dtype=np.float32, copy=True)


def _position(batch: int, time_len: int) -> np.ndarray:
    """Return ``t / T`` as a ``(B, T, 1)`` column.

    Parameters
    ----------
    batch : int
        Batch size.
    time_len : int
        Window length ``T``.

    Returns
    -------
    numpy.ndarray
        Float32 position column.
    """
    steps = np.arange(time_len, dtype=np.float32) / np.float32(time_len)
    column = np.broadcast_to(steps[None, :, None], (batch, time_len, 1))
    return np.array(column, dtype=np.float32, copy=True)


def _require_train_rows(windows: GbmTrainWindows) -> tuple[str, str]:
    """Verify the manifest and require every row to be a train index.

    Parameters
    ----------
    windows : GbmTrainWindows
        Candidate fit rows.

    Returns
    -------
    tuple of str
        ``index_sha256`` and ``windows_sha256`` from the manifest.

    Raises
    ------
    ValueError
        If the manifest is missing, the pin does not match, a row is
        not in the train split, or the arrays are not those rows.
    """
    manifest = read_split_manifest(Path(windows.checkpoint_dir))
    if manifest is None:
        raise ValueError(
            "split manifest missing under "
            f"{windows.checkpoint_dir}"
        )
    for key in _HASH_KEYS:
        if key not in manifest:
            raise ValueError(f"split manifest missing {key}")
    verify_split_manifest(manifest, Path(windows.processed_dir))
    dataset, split = load_processed_dataset(Path(windows.processed_dir))
    rows = np.asarray(windows.row_index, dtype=np.int64)
    train = set(np.asarray(split.train_idx, dtype=np.int64).tolist())
    if rows.size == 0 or not set(rows.tolist()) <= train:
        raise ValueError(
            "fit rows must be train windows from the split manifest"
        )
    _reject_unmatched_rows(dataset, windows, rows)
    return str(manifest[_INDEX_HASH]), str(manifest[_WINDOWS_HASH])


def _reject_unmatched_rows(dataset, windows: GbmTrainWindows, rows: np.ndarray) -> None:
    """Raise when ``windows`` is not the dataset rows named by ``rows``.

    Parameters
    ----------
    dataset : RealWindowDataset
        Dataset loaded from ``windows.processed_dir``.
    windows : GbmTrainWindows
        Arrays the caller asked to fit.
    rows : numpy.ndarray
        Train indices, already checked against the split.

    Raises
    ------
    ValueError
        If the native mask differs, or an observed cell's value differs.
    """
    stored_values = np.asarray(dataset.values[rows], dtype=np.float32)
    stored_native = np.asarray(dataset.native_masks[rows], dtype=np.float32)
    passed_values = np.asarray(windows.values, dtype=np.float32)
    passed_native = np.asarray(windows.m_native, dtype=np.float32)
    shape_ok = stored_values.shape == passed_values.shape
    mask_ok = np.array_equal(stored_native, passed_native)
    if not (shape_ok and mask_ok):
        raise ValueError(
            "fit windows must match the train rows named by row_index"
        )
    observed = np.abs(stored_native - np.float32(MASK_OBSERVED)) < _MASK_TOL
    if not np.array_equal(passed_values[observed], stored_values[observed]):
        raise ValueError(
            "fit windows must match the train rows named by row_index"
        )


def _check_windows(
        windows: GbmTrainWindows,
        scaler: FeatureScaler,
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 values and native mask, or raise.

    Parameters
    ----------
    windows : GbmTrainWindows
        Fit input.
    scaler : FeatureScaler
        Must match ``F``.

    Returns
    -------
    values, m_native : numpy.ndarray
        Float32 arrays shaped ``(N, T, F)``.

    Raises
    ------
    ValueError
        If ranks, shapes, or the row count disagree.
    """
    values, m_native = _as_batch(windows.values, windows.m_native)
    _check_scaler(scaler, int(values.shape[FEATURE_AXIS]))
    n_rows = int(np.asarray(windows.row_index).shape[0])
    if n_rows != int(values.shape[BATCH_AXIS]):
        raise ValueError(
            "row_index length must match the window count; "
            f"got rows={n_rows}, windows={int(values.shape[BATCH_AXIS])}"
        )
    return values, m_native


def _empty_buckets(n_features: int) -> list[tuple[list, list]]:
    """Return an empty ``(xs, ys)`` pair per feature.

    Parameters
    ----------
    n_features : int
        Feature count.

    Returns
    -------
    list of tuple
        Mutable lists the fit loop appends to.
    """
    return [([], []) for _feature in range(n_features)]


def _fill_buckets(
        buckets: list,
        values: np.ndarray,
        m_native: np.ndarray,
        scaler: FeatureScaler,
        cfg: GbmFitConfig,
) -> None:
    """Append subsampled target rows for each fit family.

    Parameters
    ----------
    buckets : list
        Per-feature ``(xs, ys)`` lists.
    values, m_native : numpy.ndarray
        Original-unit train windows.
    scaler : FeatureScaler
        Used for labels and the design matrix.
    cfg : GbmFitConfig
        Seeds and the cell cap.

    Raises
    ------
    ValueError
        If the seed count is not four or the cap is not positive.
    """
    seeds = tuple(int(seed) for seed in cfg.fit_mask_seeds)
    if len(seeds) != _N_FAMILIES:
        raise ValueError(
            f"fit_mask_seeds must have length {_N_FAMILIES}; got {len(seeds)}"
        )
    cap = cfg.per_protocol_cap()
    if cap <= 0:
        raise ValueError(
            "max_cells_per_feature must cover every fit family; "
            f"got {int(cfg.max_cells_per_feature)}"
        )
    rng = np.random.default_rng(_SUBSAMPLE_SEED)
    for family, seed in zip(_FIT_FAMILIES, seeds):
        _accumulate(buckets, values, m_native, scaler, (family, seed, cap, rng))


def _draw_eval_mask(
        values: np.ndarray,
        m_native: np.ndarray,
        family: tuple,
        seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one ``MaskComposer`` evaluation mask.

    Parameters
    ----------
    values, m_native : numpy.ndarray
        Train windows. The mask depends on the shape and ``m_native``.
    family : tuple
        ``(kind, rate, block_len)``.
    seed : int
        ``PRNGKey`` seed.

    Returns
    -------
    m_eval, m_art : numpy.ndarray
        Float32 masks.
    """
    kind, rate, block_len = family
    composer = MaskComposer(float(rate), int(block_len))
    key = jax.random.PRNGKey(int(seed))
    values_j = jnp.asarray(values, dtype=jnp.float32)
    native_j = jnp.asarray(m_native, dtype=jnp.float32)
    if kind == _FAMILY_BLOCK:
        _ignored, m_eval, m_art = composer.compose_block(key, values_j, native_j)
    else:
        _ignored, m_eval, m_art = composer.compose_random(key, values_j, native_j)
    return (
        np.asarray(m_eval, dtype=np.float32),
        np.asarray(m_art, dtype=np.float32),
    )


def _accumulate(
        buckets: list,
        values: np.ndarray,
        m_native: np.ndarray,
        scaler: FeatureScaler,
        draw: tuple,
) -> None:
    """Append one family's target rows into ``buckets``.

    Parameters
    ----------
    buckets : list
        Per-feature ``(xs, ys)`` lists.
    values, m_native : numpy.ndarray
        Original-unit windows.
    scaler : FeatureScaler
        Label and feature scaler.
    draw : tuple
        ``(family, seed, cap, rng)``.
    """
    family, seed, cap, rng = draw
    m_eval, m_art = _draw_eval_mask(values, m_native, family, seed)
    design = context_design(values, m_eval, scaler)
    labels = np.asarray(scaler.transform(values, m_native), dtype=np.float32)
    target = _observed(np.asarray(artificial_target_mask(
        jnp.asarray(m_native),
        jnp.asarray(m_art),
    )))
    _append_targets(buckets, design, labels, target, (int(cap), rng))


def _append_targets(
        buckets: list,
        design: np.ndarray,
        labels: np.ndarray,
        target: np.ndarray,
        subsample: tuple,
) -> None:
    """Subsample target cells and append their design rows.

    Parameters
    ----------
    buckets : list
        Per-feature ``(xs, ys)`` lists.
    design : numpy.ndarray
        Context matrix ``(B, T, width)``.
    labels : numpy.ndarray
        Normalized truth ``(B, T, F)``.
    target : numpy.ndarray
        Boolean target mask.
    subsample : tuple
        ``(cap, rng)``. ``cap`` is the row limit for this family.
    """
    cap, rng = subsample
    n_features = int(labels.shape[FEATURE_AXIS])
    for feature in range(n_features):
        cells = np.argwhere(target[:, :, feature])
        if int(cells.shape[0]) > cap:
            pick = rng.choice(int(cells.shape[0]), cap, replace=False)
            cells = cells[pick]
        if int(cells.shape[0]) == 0:
            continue
        batch = cells[:, _ARG_BATCH]
        time = cells[:, _ARG_TIME]
        xs, ys = buckets[feature]
        xs.append(design[batch, time])
        ys.append(labels[batch, time, feature])


def _train(buckets: list, cfg: GbmFitConfig) -> tuple[list, list[int]]:
    """Fit one absolute-error tree model per feature.

    Parameters
    ----------
    buckets : list
        Per-feature design rows and labels.
    cfg : GbmFitConfig
        Regressor settings.

    Returns
    -------
    models : list
        Fitted regressors.
    counts : list of int
        Rows used per feature.

    Raises
    ------
    ValueError
        If a feature has no rows.
    """
    from sklearn.ensemble import (  # type: ignore  # pylint: disable=import-error
        HistGradientBoostingRegressor,
    )

    kwargs = cfg.regressor_kwargs()
    models = []
    counts = []
    for feature, (xs, ys) in enumerate(buckets):
        if not xs:
            raise ValueError(f"feature {feature} has no target cells")
        features = np.concatenate(xs, axis=0)
        target = np.concatenate(ys, axis=0)
        # shortcut: early_stopping stays "auto" (10% holdout above 10k
        # rows), same as the reference; set False for a full-data fit.
        model = HistGradientBoostingRegressor(**kwargs)
        model.fit(features, target)
        models.append(model)
        counts.append(int(target.shape[0]))
    return models, counts


def _config_dict(cfg: GbmFitConfig) -> dict[str, object]:
    """Return a JSON-ready copy of the fit settings.

    Parameters
    ----------
    cfg : GbmFitConfig
        Fit configuration.

    Returns
    -------
    dict
        Seeds, tree settings, the cell cap, and the subsample seed.
    """
    return {
        "fit_mask_seeds": [int(seed) for seed in cfg.fit_mask_seeds],
        "max_cells_per_feature": int(cfg.max_cells_per_feature),
        "loss": str(cfg.loss),
        "max_iter": int(cfg.max_iter),
        "learning_rate": float(cfg.learning_rate),
        "max_leaf_nodes": int(cfg.max_leaf_nodes),
        "random_state": int(cfg.random_state),
        "artifact_dir": str(cfg.artifact_dir),
        "subsample_seed": _SUBSAMPLE_SEED,
    }


def _fill_hidden(
        models: list,
        scaler: FeatureScaler,
        values: np.ndarray,
        mask: np.ndarray,
) -> np.ndarray:
    """Predict hidden cells and copy observed cells from ``values``.

    Parameters
    ----------
    models : list
        One regressor per feature.
    scaler : FeatureScaler
        Restore path, including log1p and clip.
    values, mask : numpy.ndarray
        Original-unit context and evaluation mask.

    Returns
    -------
    numpy.ndarray
        Float32 fill.
    """
    design = context_design(values, mask, scaler)
    norm = _normalized(values, mask, scaler)
    missing = ~_observed(mask)
    _write_predictions(models, design, norm, missing)
    restore = np.ones(mask.shape, dtype=np.float32)
    restored = np.asarray(scaler.inverse_transform(norm, restore), dtype=np.float32)
    filled = np.array(restored, dtype=np.float32, copy=True)
    observed = _observed(mask)
    filled[observed] = values[observed]
    return filled


def _write_predictions(
        models: list,
        design: np.ndarray,
        norm: np.ndarray,
        missing: np.ndarray,
) -> None:
    """Write each feature's prediction into hidden cells of ``norm``.

    Parameters
    ----------
    models : list
        Fitted regressors.
    design : numpy.ndarray
        Context matrix.
    norm : numpy.ndarray
        Normalized window, updated in place.
    missing : numpy.ndarray
        Boolean mask of cells to fill.
    """
    for feature, model in enumerate(models):
        cells = np.argwhere(missing[:, :, feature])
        if int(cells.shape[0]) == 0:
            continue
        batch = cells[:, _ARG_BATCH]
        time = cells[:, _ARG_TIME]
        predicted = model.predict(design[batch, time])
        norm[batch, time, feature] = np.asarray(predicted, dtype=np.float32)


def _dump_models(models: list, directory: Path) -> None:
    """Pickle each regressor as ``model_{f}.joblib``.

    Parameters
    ----------
    models : list
        Fitted regressors.
    directory : pathlib.Path
        Existing directory.
    """
    import joblib  # type: ignore  # pylint: disable=import-error

    for feature, model in enumerate(models):
        joblib.dump(model, directory / f"model_{feature}.joblib")


def _load_models(directory: Path, n_features: int) -> list:
    """Load ``n_features`` regressors from ``directory``.

    Parameters
    ----------
    directory : pathlib.Path
        Directory written by ``save``.
    n_features : int
        Expected model count.

    Returns
    -------
    list
        Regressors in feature order.

    Raises
    ------
    ValueError
        If a file is not a ``HistGradientBoostingRegressor``.
    """
    import joblib  # type: ignore  # pylint: disable=import-error
    from sklearn.ensemble import (  # type: ignore  # pylint: disable=import-error
        HistGradientBoostingRegressor,
    )

    models = []
    for feature in range(n_features):
        model = joblib.load(directory / f"model_{feature}.joblib")
        if not isinstance(model, HistGradientBoostingRegressor):
            raise ValueError(
                f"model_{feature}.joblib is not a HistGradientBoostingRegressor"
            )
        models.append(model)
    return models


def _sklearn_version() -> str:
    """Return the installed scikit-learn version string.

    Returns
    -------
    str
        ``sklearn.__version__``.
    """
    import sklearn  # type: ignore  # pylint: disable=import-error

    return str(sklearn.__version__)


def _check_manifest(meta: dict, manifest: dict) -> None:
    """Raise if either stored split hash differs.

    Parameters
    ----------
    meta : dict
        Payload from ``fit_meta.json``.
    manifest : dict
        Manifest supplied to ``load``.

    Raises
    ------
    ValueError
        If ``index_sha256`` or ``windows_sha256`` disagrees.
    """
    for key in _HASH_KEYS:
        if manifest.get(key) != meta.get(key):
            raise ValueError(f"split manifest mismatch on {key}")


__all__ = [
    "GbmFitConfig",
    "GbmImputer",
    "GbmTrainWindows",
    "context_design",
]
