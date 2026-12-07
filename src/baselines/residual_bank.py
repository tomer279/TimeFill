"""Val-only residual bank around a point imputer.

Buckets are ``(feature, gap distance, level of the normalized point)``.
Each bucket stores ``K`` quantiles of ``truth - point`` in scaler units.
A bucket with fewer than ``min_cell_count`` cells uses that feature's
global quantiles. Samples add those quantiles and inverse-transform.

Repeated level edges stay empty. ``fit`` and ``sample`` both digitize the
stored edges, so those bins keep the global quantiles from the initial fill.

Classes
-------
ResidualBankConfig
    Quantile count, val-mask seeds, and bin edges.
ResidualWindows
    Val windows plus the split pin.
ResidualBankEnsemble
    Fit the bank, draw ``K`` samples, save and load it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.data.normalize import FeatureScaler
from src.data.real.io import load_processed_dataset
from src.data.real.masks import MaskComposer, artificial_target_mask
from src.data.schema import (
    BATCH_AXIS,
    FEATURE_AXIS,
    MASK_OBSERVED,
    MISSING_VALUE_SENTINEL,
    TIME_AXIS,
)
from src.eval.split_pin import read_split_manifest, verify_split_manifest

_MASK_TOL = 1.0e-6
_NO_NEIGHBOR = 99.0
_NO_PREVIOUS = -1
_QUANTILE_OFFSET = 0.5
_QUANTILE_METHOD = "linear"
_VAL_SPLIT = "val"
_RANK_BATCH = 3
_K_AXIS = -1
_K_DEST = 1

_FAMILY_MCAR = "mcar"
_FAMILY_BLOCK = "block"
_MCAR_STUB = 1
_BLOCK_LEN = 8
_RATE_10 = 0.1
_RATE_30 = 0.3
_RATE_50 = 0.5
_BLOCK_RATE = 0.0
_FIT_FAMILIES = (
    (_FAMILY_MCAR, _RATE_10, _MCAR_STUB),
    (_FAMILY_MCAR, _RATE_30, _MCAR_STUB),
    (_FAMILY_MCAR, _RATE_50, _MCAR_STUB),
    (_FAMILY_BLOCK, _BLOCK_RATE, _BLOCK_LEN),
)
_N_FAMILIES = len(_FIT_FAMILIES)

_META_NAME = "fit_meta.json"
_BANK_NAME = "bank.npz"
_SCALER_NAME = "feature_scaler.npz"
_INDEX_HASH = "index_sha256"
_WINDOWS_HASH = "windows_sha256"
_HASH_KEYS = (_INDEX_HASH, _WINDOWS_HASH)
_CONFIG_KEY = "config"
_IMPUTER_KEY = "point_imputer"
_CLASS_NAME = "class_name"
_GBM_CLASS = "GbmImputer"
_FIT_META_SHA = "fit_meta_sha256"


@dataclass(frozen=True)
class ResidualBankConfig:
    """Quantile count and the val-mask contract.

    Public methods
    --------------
    quantile_levels
        Probabilities ``(k + 0.5) / K``.
    level_probs
        Interior edges ``1/B .. (B-1)/B`` for ``level_bins``.
    from_mapping
        Build a config from the ``resid_bank`` YAML block.

    Instance variables
    ------------------
    k_samples : int
        Quantiles stored in every bucket.
    fit_mask_seeds : tuple of int
        One seed per family, in MCAR 0.1, 0.3, 0.5, block-8 order.
    distance_bins : tuple of float
        ``np.digitize`` edges for the gap distance.
    level_bins : int
        Number of point-level bins.
    min_cell_count : int
        Smaller buckets use the feature's global quantiles.
    fit_split : str
        Must be ``val``.
    """

    k_samples: int
    fit_mask_seeds: tuple[int, ...]
    distance_bins: tuple[float, ...]
    level_bins: int
    min_cell_count: int
    fit_split: str

    def quantile_levels(self) -> np.ndarray:
        """Return ``(k + 0.5) / K``.

        Returns
        -------
        numpy.ndarray
            Float64 probabilities, shape ``(K,)``.
        """
        index = np.arange(int(self.k_samples), dtype=np.float64)
        return (index + _QUANTILE_OFFSET) / np.float64(self.k_samples)

    def level_probs(self) -> np.ndarray:
        """Return the interior level-bin probabilities.

        Returns
        -------
        numpy.ndarray
            Float64 probabilities, length ``level_bins - 1``.
        """
        count = int(self.level_bins)
        return np.arange(1, count) / np.float64(count)

    @classmethod
    def from_mapping(cls, raw: dict) -> "ResidualBankConfig":
        """Build a config from the ``resid_bank`` mapping.

        Parameters
        ----------
        raw : dict
            The ``baselines.resid_bank`` block. ``smoke.K_samples`` is a
            different key and is not read here.

        Returns
        -------
        ResidualBankConfig
            One field per YAML key.

        Raises
        ------
        ValueError
            If ``raw`` is not a mapping.
        """
        if not isinstance(raw, dict):
            raise ValueError("resid_bank must be a mapping")
        return cls(
            k_samples=int(raw["k_samples"]),
            fit_mask_seeds=tuple(int(seed) for seed in raw["fit_mask_seeds"]),
            distance_bins=tuple(float(edge) for edge in raw["distance_bins"]),
            level_bins=int(raw["level_bins"]),
            min_cell_count=int(raw["min_cell_count"]),
            fit_split=str(raw["fit_split"]),
        )


@dataclass(frozen=True)
class ResidualWindows:
    """Original-unit val windows and the split manifest they came from.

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


class ResidualBankEnsemble:
    """Point fill plus a val-calibrated residual quantile bank.

    Public methods
    --------------
    fit
        Build banks on val windows only.
    point
        Return the wrapped imputer's fill.
    sample
        Return ``(B, K, T, F)`` original-unit draws.
    save
        Write the bank, the scaler, the fit config, and the imputer tag.
    load
        Read them back and reject a manifest or imputer mismatch.
    is_fitted
        Whether ``fit`` or ``load`` has stored a bank.

    Instance variables
    ------------------
    _imputer : object
        Anything with ``impute(x_obs, m_eval) -> (B, T, F)``.
    _scaler : FeatureScaler or None
        Scaler used for residuals and restore.
    _table : numpy.ndarray or None
        Quantiles shaped ``(F, n_distance, n_level, K)``.
    _edges : numpy.ndarray or None
        Level edges shaped ``(F, level_bins - 1)``.
    _bins : numpy.ndarray or None
        Distance edges passed to ``np.digitize``.
    _index_hash, _windows_hash : str or None
        Split-manifest hashes from the fit.
    _config : dict or None
        JSON-ready copy of ``ResidualBankConfig``.
    """

    def __init__(self, point_imputer: object) -> None:
        """Store the point imputer. The bank is empty until ``fit``.

        Parameters
        ----------
        point_imputer : object
            Must provide ``impute(x_obs, m_eval)``.
        """
        self._imputer = point_imputer
        self._scaler = None
        self._table = None
        self._edges = None
        self._bins = None
        self._index_hash = None
        self._windows_hash = None
        self._config = None

    def is_fitted(self) -> bool:
        """Return whether a bank and a scaler are stored.

        Returns
        -------
        bool
            True after a successful ``fit`` or ``load``.
        """
        return self._table is not None and self._scaler is not None

    def fit(
            self,
            windows: ResidualWindows,
            scaler: FeatureScaler,
            cfg: ResidualBankConfig,
    ) -> "ResidualBankEnsemble":
        """Fit quantile banks on val windows only.

        Parameters
        ----------
        windows : ResidualWindows
            Original-unit val rows and the manifest paths.
        scaler : FeatureScaler
            Fitted scaler. Not re-fit here.
        cfg : ResidualBankConfig
            Seeds, bin edges, and ``K``.

        Returns
        -------
        ResidualBankEnsemble
            ``self``.

        Raises
        ------
        ValueError
            If ``fit_split`` is not ``val``, the rows are not val, or a
            feature has no target cells.
        """
        if str(cfg.fit_split) != _VAL_SPLIT:
            raise ValueError(f"fit_split must be {_VAL_SPLIT}")
        index_hash, windows_hash = _require_val_rows(windows)
        values, native = _check_windows(windows, scaler)
        draws = _draw_families(values, native, cfg.fit_mask_seeds)
        frame = (values, native, scaler, draws)
        table, edges = _build_banks(self, frame, cfg)
        self._scaler = scaler
        self._table = table
        self._edges = edges
        self._bins = np.asarray(cfg.distance_bins, dtype=np.float64)
        self._index_hash = index_hash
        self._windows_hash = windows_hash
        self._config = _config_dict(cfg)
        return self

    def point(self, x_obs: np.ndarray, m_eval: np.ndarray) -> np.ndarray:
        """Return the wrapped imputer's fill.

        Parameters
        ----------
        x_obs : numpy.ndarray
            Original-unit context, rank 3.
        m_eval : numpy.ndarray
            Evaluation mask, same shape.

        Returns
        -------
        numpy.ndarray
            Float32 fill, same shape as ``x_obs``.

        Raises
        ------
        ValueError
            If the arrays are not rank 3 or their shapes differ.
        """
        values, mask = _as_batch(x_obs, m_eval)
        return _impute_point(self._imputer, values, mask)

    def sample(self, x_obs: np.ndarray, m_eval: np.ndarray) -> np.ndarray:
        """Draw ``K`` fills and keep observed cells fixed.

        Parameters
        ----------
        x_obs : numpy.ndarray
            Original-unit context, rank 3.
        m_eval : numpy.ndarray
            Evaluation mask, same shape.

        Returns
        -------
        numpy.ndarray
            Float32 samples shaped ``(B, K, T, F)``.

        Raises
        ------
        RuntimeError
            If ``fit`` or ``load`` has not been called.
        ValueError
            If the arrays are not rank 3.
        """
        self._require_fitted()
        values, mask = _as_batch(x_obs, m_eval)
        point = _impute_point(self._imputer, values, mask)
        shifted = self._add_quantiles(point, mask)
        restored = _restore(self._scaler, shifted)
        return _keep_observed(values, mask, restored)

    def save(self, directory: Path, overwrite: bool = False) -> Path:
        """Write ``fit_meta.json``, ``bank.npz``, and the scaler.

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
            If the bank is not fitted.
        ValueError
            If ``fit_meta.json`` already exists and ``overwrite`` is false.
        """
        self._require_fitted()
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path = out_dir / _META_NAME
        if meta_path.is_file() and not overwrite:
            raise ValueError(
                "residual bank artifact already exists; pass overwrite=True"
            )
        np.savez_compressed(
            out_dir / _BANK_NAME,
            quantiles=self._table,
            edges=self._edges,
            distance_bins=self._bins,
        )
        self._scaler.save(out_dir / _SCALER_NAME)
        meta = {
            _INDEX_HASH: self._index_hash,
            _WINDOWS_HASH: self._windows_hash,
            _CONFIG_KEY: self._config,
            _IMPUTER_KEY: _imputer_identity(self._imputer),
        }
        meta_path.write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return out_dir

    @classmethod
    def load(
            cls,
            directory: Path,
            manifest: dict,
            point_imputer: object,
    ) -> "ResidualBankEnsemble":
        """Load a bank and reject a split-manifest hash mismatch.

        Parameters
        ----------
        directory : pathlib.Path
            Directory written by ``save``.
        manifest : dict
            Manifest with ``index_sha256`` and ``windows_sha256``.
        point_imputer : object
            Must match the class recorded at ``save``. A GBM must also
            match the hashed ``fit_meta.json``.

        Returns
        -------
        ResidualBankEnsemble
            Fitted ensemble.

        Raises
        ------
        ValueError
            If a split hash or the point imputer does not match.
        """
        out_dir = Path(directory)
        meta = json.loads((out_dir / _META_NAME).read_text(encoding="utf-8"))
        _check_manifest(meta, manifest)
        _check_imputer(meta, point_imputer)
        if _CONFIG_KEY not in meta:
            raise ValueError("saved bank is missing config")
        with np.load(out_dir / _BANK_NAME) as handle:
            table = np.asarray(handle["quantiles"], dtype=np.float32)
            edges = np.asarray(handle["edges"], dtype=np.float64)
            bins = np.asarray(handle["distance_bins"], dtype=np.float64)
        ensemble = cls(point_imputer)
        ensemble._scaler = FeatureScaler.load(out_dir / _SCALER_NAME)
        ensemble._table = table
        ensemble._edges = edges
        ensemble._bins = bins
        ensemble._index_hash = str(meta[_INDEX_HASH])
        ensemble._windows_hash = str(meta[_WINDOWS_HASH])
        ensemble._config = dict(meta[_CONFIG_KEY])
        return ensemble

    def _require_fitted(self) -> None:
        """Raise if ``fit`` or ``load`` has not been called."""
        if not self.is_fitted():
            raise RuntimeError("ResidualBankEnsemble must be fit or loaded first")

    def _add_quantiles(self, point: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Add the bucket quantile to the normalized point.

        Parameters
        ----------
        point : numpy.ndarray
            Original-unit fill ``(B, T, F)``.
        mask : numpy.ndarray
            Evaluation mask, same shape.

        Returns
        -------
        numpy.ndarray
            Float32 normalized samples ``(B, K, T, F)``.
        """
        ones = np.ones_like(point, dtype=np.float32)
        point_n = np.asarray(self._scaler.transform(point, ones), dtype=np.float32)
        d_bin = np.digitize(_gap_distance(mask), self._bins)
        return _shift_by_bucket(point_n, d_bin, self._edges, self._table)


def _as_batch(x_obs: np.ndarray, m_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a float32 rank-3 pair.

    Parameters
    ----------
    x_obs, m_eval : array-like
        Context and evaluation mask.

    Returns
    -------
    values, mask : numpy.ndarray
        Float32 arrays shaped ``(B, T, F)``.

    Raises
    ------
    ValueError
        If the rank is not 3 or the shapes differ.
    """
    values = np.asarray(x_obs, dtype=np.float32)
    mask = np.asarray(m_eval, dtype=np.float32)
    if values.ndim != _RANK_BATCH:
        raise ValueError(
            f"x_obs must have rank {_RANK_BATCH}; got ndim={int(values.ndim)}"
        )
    if values.shape != mask.shape:
        raise ValueError(
            "x_obs and m_eval shapes must match; "
            f"got {values.shape} and {mask.shape}"
        )
    return values, mask


def _observed(mask: np.ndarray) -> np.ndarray:
    """Return True where ``mask`` is observed.

    Parameters
    ----------
    mask : numpy.ndarray
        Evaluation mask.

    Returns
    -------
    numpy.ndarray
        Boolean array, same shape as ``mask``.
    """
    return np.abs(mask - np.float32(MASK_OBSERVED)) < _MASK_TOL


def _with_sentinel(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Copy ``values`` and write the sentinel on hidden cells.

    Parameters
    ----------
    values : numpy.ndarray
        Original-unit windows.
    mask : numpy.ndarray
        Evaluation mask.

    Returns
    -------
    numpy.ndarray
        Float32 context.
    """
    return np.where(
        _observed(mask),
        values,
        np.float32(MISSING_VALUE_SENTINEL),
    ).astype(np.float32)


def _impute_point(imputer: object, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Ask the point imputer for a rank-3 fill.

    Parameters
    ----------
    imputer : object
        Has ``impute``.
    values, mask : numpy.ndarray
        Original-unit batch. Hidden cells are sentinelled first.

    Returns
    -------
    numpy.ndarray
        Float32 fill, same shape as ``values``.

    Raises
    ------
    ValueError
        If the fill shape differs from ``values``.
    """
    filled = np.asarray(
        imputer.impute(_with_sentinel(values, mask), mask),
        dtype=np.float32,
    )
    if filled.shape != values.shape:
        raise ValueError(
            "point fill shape must match x_obs; "
            f"got {filled.shape}, expected {values.shape}"
        )
    return filled


def _require_val_rows(windows: ResidualWindows) -> tuple[str, str]:
    """Verify the manifest and require every row to be a val index.

    Parameters
    ----------
    windows : ResidualWindows
        Candidate fit rows.

    Returns
    -------
    tuple of str
        ``index_sha256`` and ``windows_sha256``.

    Raises
    ------
    ValueError
        If the manifest is missing, a row is not val, or the arrays are
        not those rows.
    """
    manifest = read_split_manifest(Path(windows.checkpoint_dir))
    if manifest is None:
        raise ValueError(
            f"split manifest missing under {windows.checkpoint_dir}"
        )
    for key in _HASH_KEYS:
        if key not in manifest:
            raise ValueError(f"split manifest missing {key}")
    verify_split_manifest(manifest, Path(windows.processed_dir))
    dataset, split = load_processed_dataset(Path(windows.processed_dir))
    rows = np.asarray(windows.row_index, dtype=np.int64)
    val = set(np.asarray(split.val_idx, dtype=np.int64).tolist())
    if rows.size == 0 or not set(rows.tolist()) <= val:
        raise ValueError(
            "fit rows must be val windows from the split manifest"
        )
    if int(np.unique(rows).size) != int(rows.shape[0]):
        raise ValueError("row_index has duplicate entries")
    _reject_unmatched_rows(dataset, windows, rows)
    return str(manifest[_INDEX_HASH]), str(manifest[_WINDOWS_HASH])


def _reject_unmatched_rows(dataset, windows: ResidualWindows, rows: np.ndarray) -> None:
    """Raise when ``windows`` is not the dataset rows named by ``rows``.

    Parameters
    ----------
    dataset : RealWindowDataset
        Dataset loaded from ``windows.processed_dir``.
    windows : ResidualWindows
        Arrays the caller asked to fit.
    rows : numpy.ndarray
        Val indices, already checked against the split.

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
            "fit windows must match the val rows named by row_index"
        )
    if windows.n_windows() != int(rows.shape[0]):
        raise ValueError(
            "row_index length must match the window count"
        )
    observed = np.abs(stored_native - np.float32(MASK_OBSERVED)) < _MASK_TOL
    if not np.array_equal(passed_values[observed], stored_values[observed]):
        raise ValueError(
            "fit windows must match the val rows named by row_index"
        )


def _check_windows(
        windows: ResidualWindows,
        scaler: FeatureScaler,
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 values and the native mask.

    Parameters
    ----------
    windows : ResidualWindows
        Fit input.
    scaler : FeatureScaler
        Must match ``F``.

    Returns
    -------
    values, native : numpy.ndarray
        Float32 arrays shaped ``(N, T, F)``.

    Raises
    ------
    RuntimeError
        If the scaler is not fitted.
    ValueError
        If ``F`` disagrees with the scaler.
    """
    if not scaler.is_fitted():
        raise RuntimeError("FeatureScaler must be fit before the residual bank")
    values = np.asarray(windows.values, dtype=np.float32)
    native = np.asarray(windows.m_native, dtype=np.float32)
    if values.shape != native.shape or values.ndim != _RANK_BATCH:
        raise ValueError("values and m_native must share shape (N, T, F)")
    if scaler.n_features() != windows.feature_count():
        raise ValueError(
            "scaler feature count must match values; "
            f"got scaler={scaler.n_features()}, values={windows.feature_count()}"
        )
    return values, native


def _gap_distance(mask: np.ndarray) -> np.ndarray:
    """Minimum steps to an observed neighbor, else 99.

    Parameters
    ----------
    mask : numpy.ndarray
        Evaluation mask ``(B, T, F)``.

    Returns
    -------
    numpy.ndarray
        Float32 distances, same shape as ``mask``.
    """
    observed = _observed(mask)
    time_len = int(mask.shape[TIME_AXIS])
    steps = np.arange(time_len, dtype=np.int32)
    time = np.broadcast_to(steps[None, :, None], observed.shape).copy()
    prev = np.maximum.accumulate(
        np.where(observed, time, np.int32(_NO_PREVIOUS)),
        axis=TIME_AXIS,
    )
    nxt = np.where(observed, time, np.int32(time_len))
    flipped = np.flip(nxt, axis=TIME_AXIS)
    nxt = np.flip(np.minimum.accumulate(flipped, axis=TIME_AXIS), axis=TIME_AXIS)
    dist_prev = np.where(prev >= 0, time - prev, np.float32(_NO_NEIGHBOR))
    dist_next = np.where(nxt < time_len, nxt - time, np.float32(_NO_NEIGHBOR))
    return np.minimum(dist_prev, dist_next).astype(np.float32)


def _draw_families(values: np.ndarray, native: np.ndarray, seeds: tuple) -> list:
    """Draw the four fit masks.

    Parameters
    ----------
    values, native : numpy.ndarray
        Val windows.
    seeds : tuple of int
        One seed per family.

    Returns
    -------
    list of tuple
        ``(m_eval, m_artificial)`` in family order.

    Raises
    ------
    ValueError
        If ``seeds`` does not have one entry per family.
    """
    seed_list = tuple(int(seed) for seed in seeds)
    if len(seed_list) != _N_FAMILIES:
        raise ValueError(
            f"fit_mask_seeds must have length {_N_FAMILIES}; got {len(seed_list)}"
        )
    values_j = jnp.asarray(values, dtype=jnp.float32)
    native_j = jnp.asarray(native, dtype=jnp.float32)
    draws = []
    paired = zip(_FIT_FAMILIES, seed_list, strict=True)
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


def _quantiles(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Linear quantiles of ``values`` at ``levels``.

    Parameters
    ----------
    values : numpy.ndarray
        Residual sample.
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
        Boolean array.
    """
    marks = np.asarray(artificial_target_mask(native, m_art), dtype=np.float32)
    return np.abs(marks - np.float32(MASK_OBSERVED)) < _MASK_TOL


def _fill_table(rows: tuple, levels: np.ndarray, probs: np.ndarray, min_count: int, shape: tuple):
    """Build one feature's quantile table, with the global bank as default.

    Parameters
    ----------
    rows : tuple
        ``(residuals, distance bins, normalized points)``.
    levels : numpy.ndarray
        ``(k + 0.5) / K``.
    probs : numpy.ndarray
        Level-edge probabilities.
    min_count : int
        Minimum cells for a bucket of its own.
    shape : tuple of int
        ``(n_distance, n_level, K)``.

    Returns
    -------
    table, edges : numpy.ndarray
        Quantiles, and the level edges.
    """
    residuals, distances, points = rows
    edges = np.quantile(
        np.asarray(points, dtype=np.float64),
        probs,
        method=_QUANTILE_METHOD,
    )
    level = np.digitize(points, edges)
    global_q = _quantiles(residuals, levels)
    table = np.empty(shape, dtype=np.float32)
    table[:] = global_q
    pairs = np.stack([np.asarray(distances), np.asarray(level)], axis=1)
    for d_bin, l_bin in np.unique(pairs, axis=0):
        chosen = (distances == d_bin) & (level == l_bin)
        if int(np.count_nonzero(chosen)) >= int(min_count):
            table[int(d_bin), int(l_bin)] = _quantiles(residuals[chosen], levels)
    return table, edges


def _residual_frame(values, native, scaler: FeatureScaler):
    """Normalize truth once. The point changes per mask.

    Parameters
    ----------
    values, native : numpy.ndarray
        Original-unit windows and the native mask.
    scaler : FeatureScaler
        Fitted scaler.

    Returns
    -------
    truth_n : numpy.ndarray
        Normalized truth. Native gaps stay the sentinel.
    """
    return np.asarray(scaler.transform(values, native), dtype=np.float32)


def _build_banks(ensemble, frame: tuple, cfg: ResidualBankConfig):
    """Stack per-feature tables from the four masks.

    Parameters
    ----------
    ensemble : ResidualBankEnsemble
        Supplies the point imputer.
    frame : tuple
        ``(values, native, scaler, draws)``.
    cfg : ResidualBankConfig
        ``K``, bins, and the cell cutoff.

    Returns
    -------
    table, edges : numpy.ndarray
        ``(F, n_distance, n_level, K)`` and ``(F, level_bins - 1)``.
    """
    levels = cfg.quantile_levels()
    bins = np.asarray(cfg.distance_bins, dtype=np.float64)
    packed = _gather_rows(ensemble, frame + (bins,))
    return _stack_tables(packed, levels, cfg)


def _gather_rows(ensemble, frame: tuple):
    """Collect per-feature residual rows across the fit masks.

    Parameters
    ----------
    ensemble : ResidualBankEnsemble
        Point imputer.
    frame : tuple
        ``(values, native, scaler, draws, bins)``.

    Returns
    -------
    list of tuple
        One ``(residuals, distances, points)`` per feature.
    """
    values, native, scaler, draws, bins = frame
    truth_n = _residual_frame(values, native, scaler)
    width = int(values.shape[FEATURE_AXIS])
    buckets = [([], [], []) for _feature in range(width)]
    fixed = (values, native, truth_n, scaler, bins)
    for draw in draws:
        _append_draw(ensemble, fixed, draw, buckets)
    return [_concat_feature(parts) for parts in buckets]


def _stack_tables(packed: list, levels: np.ndarray, cfg: ResidualBankConfig):
    """Turn per-feature rows into one quantile table.

    Parameters
    ----------
    packed : list of tuple
        Residual rows per feature.
    levels : numpy.ndarray
        ``(k + 0.5) / K``.
    cfg : ResidualBankConfig
        Bin counts and the cell cutoff.

    Returns
    -------
    table, edges : numpy.ndarray
        ``(F, n_distance, n_level, K)`` and ``(F, level_bins - 1)``.
    """
    n_distance = len(tuple(cfg.distance_bins)) + 1
    bank_shape = (n_distance, int(cfg.level_bins), int(levels.shape[0]))
    tables = []
    edges = []
    for rows in packed:
        table, edge = _fill_table(
            rows,
            levels,
            cfg.level_probs(),
            cfg.min_cell_count,
            bank_shape,
        )
        tables.append(table)
        edges.append(edge)
    return np.stack(tables), np.stack(edges)


def _append_draw(ensemble, fixed: tuple, draw: tuple, buckets: list) -> None:
    """Append one mask's target residuals to ``buckets``.

    Parameters
    ----------
    ensemble : ResidualBankEnsemble
        Point imputer.
    fixed : tuple
        ``(values, native, truth_n, scaler, bins)``.
    draw : tuple
        ``(m_eval, m_artificial)``.
    buckets : list
        Per-feature lists, mutated in place.
    """
    values, native, truth_n, scaler, bins = fixed
    m_eval, m_art = draw
    point = _impute_point(ensemble._imputer, values, m_eval)
    point_n = np.asarray(
        scaler.transform(point, np.ones_like(values, dtype=np.float32)),
        dtype=np.float32,
    )
    _append_targets(
        buckets,
        truth_n - point_n,
        point_n,
        _target_mask(native, m_art),
        np.digitize(_gap_distance(m_eval), bins),
    )


def _append_targets(buckets, residual, point_n, target, distance) -> None:
    """Slice one draw onto each feature's bucket lists.

    Parameters
    ----------
    buckets : list
        Per-feature lists, mutated in place.
    residual, point_n : numpy.ndarray
        Normalized residual and point.
    target : numpy.ndarray
        Boolean artificial-target mask.
    distance : numpy.ndarray
        Digitized gap distance.
    """
    for feature, parts in enumerate(buckets):
        chosen = target[:, :, feature]
        parts[0].append(residual[:, :, feature][chosen])
        parts[1].append(distance[:, :, feature][chosen])
        parts[2].append(point_n[:, :, feature][chosen])


def _concat_feature(parts: tuple) -> tuple:
    """Concatenate one feature's lists, or raise if it saw no targets.

    Parameters
    ----------
    parts : tuple of list
        Residual, distance, and point lists.

    Returns
    -------
    tuple of numpy.ndarray
        Concatenated columns.

    Raises
    ------
    ValueError
        If every list is empty.
    """
    residuals, distances, points = parts
    if not residuals:
        raise ValueError("feature has no val target cells")
    stacked = np.concatenate(residuals)
    if stacked.size == 0:
        raise ValueError("feature has no val target cells")
    return stacked, np.concatenate(distances), np.concatenate(points)


def _shift_by_bucket(point_n, d_bin, edges, table) -> np.ndarray:
    """Look up ``table`` and add it to ``point_n``.

    Parameters
    ----------
    point_n : numpy.ndarray
        Normalized point ``(B, T, F)``.
    d_bin : numpy.ndarray
        Distance bins, same shape.
    edges : numpy.ndarray
        Per-feature level edges.
    table : numpy.ndarray
        Quantiles ``(F, n_distance, n_level, K)``.

    Returns
    -------
    numpy.ndarray
        Float32 ``(B, K, T, F)``.
    """
    batch, time_len, n_features = point_n.shape
    k_samples = int(table.shape[-1])
    shifted = np.empty((batch, k_samples, time_len, n_features), dtype=np.float32)
    for feature in range(n_features):
        level = np.digitize(point_n[:, :, feature], edges[feature])
        quantiles = table[feature][d_bin[:, :, feature], level]
        added = np.moveaxis(quantiles, _K_AXIS, _K_DEST)
        shifted[:, :, :, feature] = point_n[:, None, :, feature] + added
    return shifted


def _restore(scaler: FeatureScaler, shifted: np.ndarray) -> np.ndarray:
    """Inverse-transform ``(B, K, T, F)`` normalized samples.

    Parameters
    ----------
    scaler : FeatureScaler
        Restore scaler.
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


def _keep_observed(values: np.ndarray, mask: np.ndarray, restored: np.ndarray) -> np.ndarray:
    """Write the original observation into every ``K`` slice.

    Parameters
    ----------
    values : numpy.ndarray
        Caller context ``(B, T, F)``.
    mask : numpy.ndarray
        Evaluation mask.
    restored : numpy.ndarray
        Inverse-transformed samples ``(B, K, T, F)``.

    Returns
    -------
    numpy.ndarray
        Float32 samples with observed cells fixed.
    """
    keep = _observed(mask)[:, None, :, :]
    filled = np.where(keep, values[:, None, :, :], restored)
    return np.asarray(filled, dtype=np.float32)


def _config_dict(cfg: ResidualBankConfig) -> dict:
    """Return a JSON-ready copy of the residual-bank settings.

    Parameters
    ----------
    cfg : ResidualBankConfig
        Fit configuration.

    Returns
    -------
    dict
        Seeds, bins, ``K``, and the cell cutoff.
    """
    return {
        "k_samples": int(cfg.k_samples),
        "fit_mask_seeds": [int(seed) for seed in cfg.fit_mask_seeds],
        "distance_bins": [float(edge) for edge in cfg.distance_bins],
        "level_bins": int(cfg.level_bins),
        "min_cell_count": int(cfg.min_cell_count),
        "fit_split": str(cfg.fit_split),
    }


def _sha256_file(path: Path) -> str:
    """Hash the bytes of ``path``.

    Parameters
    ----------
    path : pathlib.Path
        File to read.

    Returns
    -------
    str
        Hex digest.

    Raises
    ------
    ValueError
        If ``path`` is not a file.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"fit_meta.json is missing: {file_path}")
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def _imputer_identity(imputer: object) -> dict:
    """Name the point imputer, and hash a GBM's ``fit_meta.json``.

    Parameters
    ----------
    imputer : object
        The wrapped point imputer.

    Returns
    -------
    dict
        ``class_name``, plus ``fit_meta_sha256`` for ``GbmImputer``.

    Raises
    ------
    ValueError
        If a GBM has no recorded ``fit_meta.json``.
    """
    name = type(imputer).__name__
    identity = {_CLASS_NAME: name}
    if name != _GBM_CLASS:
        return identity
    reader = getattr(imputer, "fit_meta_path", None)
    if not callable(reader):
        raise ValueError("GbmImputer must expose fit_meta_path")
    identity[_FIT_META_SHA] = _sha256_file(Path(reader()))
    return identity


def _check_imputer(meta: dict, imputer: object) -> None:
    """Raise when ``imputer`` is not the one the bank was fit around.

    Parameters
    ----------
    meta : dict
        Payload from ``fit_meta.json``.
    imputer : object
        Imputer passed to ``load``.

    Raises
    ------
    ValueError
        If the class, or a GBM file hash, differs.
    """
    saved = meta.get(_IMPUTER_KEY)
    if saved != _imputer_identity(imputer):
        raise ValueError("point imputer does not match the saved bank")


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
    "ResidualBankConfig",
    "ResidualBankEnsemble",
    "ResidualWindows",
]
