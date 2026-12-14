"""BeijingAir literature-protocol windows and PyPOTS error metrics.

The stored values use the repo sentinel on native NaNs. An observed zero
stays a number. Scoring masks follow the context mask, not the value.

Classes
-------
ProtocolWindows
    Stacked train/val/test windows, native masks, and context masks.

Functions
---------
windows_from_pypots
    Convert a PyPOTS split dict into ``ProtocolWindows``.
context_from_truth
    Sentinel-fill every cell the context mask hides.
array_with_hidden_nan
    NaN-fill hidden cells for a PyPOTS ``X`` array.
hide_train_protocol_cells
    Store protocol-hidden train cells as native missing.
masked_mae
    PyPOTS mean absolute error, with the ``1e-12`` mask denominator.
masked_mse
    PyPOTS mean squared error, with the ``1e-12`` mask denominator.
masked_mre
    PyPOTS mean relative error, with the ``1e-12`` mask denominator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.real.splits import SplitIndices

_SENTINEL = 0.0
_MASK_OBSERVED = 1.0
_MASK_MISSING = 0.0
_DENOM_EPS = 1.0e-12
_WINDOW_AXIS = 0
_TRAIN_X = "train_X"
_TRAIN_ORI = "train_X_ori"
_VAL_X = "val_X"
_VAL_ORI = "val_X_ori"
_TEST_X = "test_X"
_TEST_ORI = "test_X_ori"
_SPLIT_PAIRS = (
    (_TRAIN_X, _TRAIN_ORI),
    (_VAL_X, _VAL_ORI),
    (_TEST_X, _TEST_ORI),
)
_TRAIN_SLOT = 0
_VAL_SLOT = 1
_TEST_SLOT = 2
_VISIBLE = 0


@dataclass(frozen=True)
class ProtocolWindows:
    """One literature split stacked as ``(N, T, F)``.

    Public methods
    --------------
    indicating_mask
        Cells that are natively observed and hidden from every method.
    split_indices
        The three index arrays as ``SplitIndices``.

    Instance variables
    ------------------
    values : numpy.ndarray
        Ground truth. Native NaNs are the sentinel ``0.0``.
    native_masks : numpy.ndarray
        ``1`` where ``X_ori`` was finite.
    context_masks : numpy.ndarray
        ``1`` where the model input ``X`` was finite.
    entity_ids : numpy.ndarray
        One id per window. The literature loader has no site id, so these
        are zeros.
    train_idx, val_idx, test_idx : numpy.ndarray
        Indices into the stacked windows, train then val then test.
    """

    values: np.ndarray
    native_masks: np.ndarray
    context_masks: np.ndarray
    entity_ids: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray

    def indicating_mask(self) -> np.ndarray:
        """Return ``1`` on cells that are scored and hidden from methods.

        Returns
        -------
        numpy.ndarray
            Float mask, same shape as ``values``. ``1`` means natively
            observed and absent from the context.
        """
        native_observed = self.native_masks == _MASK_OBSERVED
        context_hidden = self.context_masks == _MASK_MISSING
        return (native_observed & context_hidden).astype(np.float64)

    def split_indices(self) -> SplitIndices:
        """Return the stacked train / val / test indices.

        Returns
        -------
        SplitIndices
            Indices into this window stack.
        """
        return SplitIndices(
            train_idx=np.asarray(self.train_idx, dtype=np.int64),
            val_idx=np.asarray(self.val_idx, dtype=np.int64),
            test_idx=np.asarray(self.test_idx, dtype=np.int64),
        )


def windows_from_pypots(splits: dict) -> ProtocolWindows:
    """Stack a PyPOTS imputation dict into the repo window contract.

    Parameters
    ----------
    splits : dict
        Keys ``train_X``, ``train_X_ori``, and the same pair for val and
        test. NaN in ``X_ori`` is native missing. NaN in ``X`` is hidden.

    Returns
    -------
    ProtocolWindows
        Train, val, then test on axis 0. Observed zeros stay zero.
    """
    visible, truth, counts = _stack_splits(splits)
    native_missing = np.isnan(truth)
    values = np.where(native_missing, _SENTINEL, truth)
    native_masks = np.where(
        native_missing,
        _MASK_MISSING,
        _MASK_OBSERVED,
    )
    context_masks = np.where(
        np.isnan(visible),
        _MASK_MISSING,
        _MASK_OBSERVED,
    )
    n_train, n_val, _n_test = counts
    n_windows = int(values.shape[_WINDOW_AXIS])
    return ProtocolWindows(
        values=values,
        native_masks=np.asarray(native_masks, dtype=np.float64),
        context_masks=np.asarray(context_masks, dtype=np.float64),
        entity_ids=np.zeros(n_windows, dtype=np.int64),
        train_idx=np.arange(n_train, dtype=np.int64),
        val_idx=np.arange(n_train, n_train + n_val, dtype=np.int64),
        test_idx=np.arange(n_train + n_val, n_windows, dtype=np.int64),
    )


def context_from_truth(
        values: np.ndarray,
        context_mask: np.ndarray,
) -> np.ndarray:
    """Copy ``values`` and write the sentinel on every hidden cell.

    Parameters
    ----------
    values : numpy.ndarray
        Ground truth, sentinel already applied on native NaNs.
    context_mask : numpy.ndarray
        ``1`` observed context, ``0`` hidden. Same shape as ``values``.

    Returns
    -------
    numpy.ndarray
        Context a method is allowed to read.
    """
    observed = np.asarray(context_mask) == _MASK_OBSERVED
    return np.where(observed, np.asarray(values), _SENTINEL)


def hide_train_protocol_cells(bundle: ProtocolWindows) -> ProtocolWindows:
    """Return a copy whose train native mask matches the protocol context.

    A train cell the protocol hides is stored as the sentinel with native
    mask 0. Val and test windows are copied unchanged, so their native
    masks stay the dataset's own missingness.

    Parameters
    ----------
    bundle : ProtocolWindows
        Windows from ``windows_from_pypots``.

    Returns
    -------
    ProtocolWindows
        New bundle. ``bundle`` is not modified.
    """
    values = np.array(bundle.values, copy=True)
    native = np.array(bundle.native_masks, copy=True)
    hidden = np.zeros(values.shape, dtype=bool)
    hidden[bundle.train_idx] = (
        np.asarray(bundle.context_masks[bundle.train_idx]) == _MASK_MISSING
    )
    values[hidden] = _SENTINEL
    native[bundle.train_idx] = bundle.context_masks[bundle.train_idx]
    return ProtocolWindows(
        values=values,
        native_masks=native,
        context_masks=bundle.context_masks,
        entity_ids=bundle.entity_ids,
        train_idx=bundle.train_idx,
        val_idx=bundle.val_idx,
        test_idx=bundle.test_idx,
    )


def array_with_hidden_nan(
        values: np.ndarray,
        context_mask: np.ndarray,
) -> np.ndarray:
    """Build a PyPOTS ``X`` array from stored values and a context mask.

    Conversion follows the mask. An observed zero stays ``0.0`` and is not
    turned into a missing cell.

    Parameters
    ----------
    values : numpy.ndarray
        Stored windows.
    context_mask : numpy.ndarray
        ``1`` visible, ``0`` hidden.

    Returns
    -------
    numpy.ndarray
        Float64 copy with NaN where the context mask is missing.
    """
    observed = np.asarray(context_mask) == _MASK_OBSERVED
    out = np.array(np.asarray(values), dtype=np.float64, copy=True)
    out[~observed] = np.nan
    return out


def masked_mae(
        predictions: np.ndarray,
        targets: np.ndarray,
        masks: np.ndarray | None = None,
) -> float:
    """Mean absolute error, matching ``pypots.nn.functional.calc_mae``.

    Parameters
    ----------
    predictions : numpy.ndarray
        Finite predictions, same shape as ``targets``.
    targets : numpy.ndarray
        Finite targets.
    masks : numpy.ndarray or None, optional
        ``1`` keeps a cell. ``None`` uses every cell (a plain mean).

    Returns
    -------
    float
        Masked sum divided by ``sum(masks) + 1e-12``, or the unmasked mean.
    """
    pred, tgt, mask = _finite_pair(predictions, targets, masks)
    error = np.abs(pred - tgt)
    if mask is None:
        return float(np.mean(error))
    return float(np.sum(error * mask) / (np.sum(mask) + _DENOM_EPS))


def masked_mse(
        predictions: np.ndarray,
        targets: np.ndarray,
        masks: np.ndarray | None = None,
) -> float:
    """Mean squared error, matching ``pypots.nn.functional.calc_mse``.

    Parameters
    ----------
    predictions : numpy.ndarray
        Finite predictions, same shape as ``targets``.
    targets : numpy.ndarray
        Finite targets.
    masks : numpy.ndarray or None, optional
        ``1`` keeps a cell. ``None`` uses every cell (a plain mean).

    Returns
    -------
    float
        Masked sum of squares divided by ``sum(masks) + 1e-12``.
    """
    pred, tgt, mask = _finite_pair(predictions, targets, masks)
    error = np.square(pred - tgt)
    if mask is None:
        return float(np.mean(error))
    return float(np.sum(error * mask) / (np.sum(mask) + _DENOM_EPS))


def masked_mre(
        predictions: np.ndarray,
        targets: np.ndarray,
        masks: np.ndarray | None = None,
) -> float:
    """Mean relative error, matching ``pypots.nn.functional.calc_mre``.

    Parameters
    ----------
    predictions : numpy.ndarray
        Finite predictions, same shape as ``targets``.
    targets : numpy.ndarray
        Finite targets.
    masks : numpy.ndarray or None, optional
        ``1`` keeps a cell. The denominator is the masked sum of
        ``abs(targets)``.

    Returns
    -------
    float
        Sum of absolute errors divided by ``sum(abs(targets)) + 1e-12``.
    """
    pred, tgt, mask = _finite_pair(predictions, targets, masks)
    error = np.abs(pred - tgt)
    if mask is None:
        denom = np.sum(np.abs(tgt)) + _DENOM_EPS
        return float(np.sum(error) / denom)
    denom = np.sum(np.abs(tgt * mask)) + _DENOM_EPS
    return float(np.sum(error * mask) / denom)


def _stack_splits(
        splits: dict,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Concatenate train, val, and test along the window axis.

    Parameters
    ----------
    splits : dict
        PyPOTS split arrays.

    Returns
    -------
    visible : numpy.ndarray
        Stacked model inputs.
    truth : numpy.ndarray
        Stacked ``X_ori``.
    counts : tuple of int
        Train, val, and test window counts.
    """
    pairs = [
        _one_split(splits, x_key, ori_key)
        for x_key, ori_key in _SPLIT_PAIRS
    ]
    visible = np.concatenate(
        [pair[0] for pair in pairs],
        axis=_WINDOW_AXIS,
    )
    truth = np.concatenate(
        [pair[1] for pair in pairs],
        axis=_WINDOW_AXIS,
    )
    counts = (
        int(pairs[_TRAIN_SLOT][_VISIBLE].shape[_WINDOW_AXIS]),
        int(pairs[_VAL_SLOT][_VISIBLE].shape[_WINDOW_AXIS]),
        int(pairs[_TEST_SLOT][_VISIBLE].shape[_WINDOW_AXIS]),
    )
    return visible, truth, counts


def _one_split(
        splits: dict,
        x_key: str,
        ori_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one split's ``X`` and ``X_ori`` as arrays.

    Parameters
    ----------
    splits : dict
        PyPOTS split dict.
    x_key : str
        Key of the masked input.
    ori_key : str
        Key of the ground truth.

    Returns
    -------
    x : numpy.ndarray
        Masked input.
    ori : numpy.ndarray
        Ground truth, same shape as ``x``.

    Raises
    ------
    ValueError
        If a key is missing or the two arrays differ in shape.
    """
    if x_key not in splits or ori_key not in splits:
        raise ValueError(f"splits missing {x_key!r} or {ori_key!r}")
    visible = np.asarray(splits[x_key])
    truth = np.asarray(splits[ori_key])
    if visible.shape != truth.shape:
        raise ValueError(
            f"{x_key} shape {visible.shape} != {ori_key} shape {truth.shape}"
        )
    return visible, truth


def _finite_pair(
        predictions: np.ndarray,
        targets: np.ndarray,
        masks: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate prediction, target, and optional mask arrays.

    Parameters
    ----------
    predictions : numpy.ndarray
        Predictions.
    targets : numpy.ndarray
        Targets.
    masks : numpy.ndarray or None
        Optional inclusion mask.

    Returns
    -------
    pred, tgt, mask : numpy.ndarray
        Float64 copies. ``mask`` is ``None`` when the caller passed none.

    Raises
    ------
    ValueError
        On a shape mismatch or a NaN.
    """
    pred = np.asarray(predictions, dtype=np.float64)
    tgt = np.asarray(targets, dtype=np.float64)
    if pred.shape != tgt.shape:
        raise ValueError(
            f"predictions shape {pred.shape} != targets shape {tgt.shape}"
        )
    if masks is None:
        if np.isnan(pred).any() or np.isnan(tgt).any():
            raise ValueError("predictions and targets must be finite")
        return pred, tgt, None
    mask = np.asarray(masks, dtype=np.float64)
    if mask.shape != tgt.shape:
        raise ValueError(
            f"masks shape {mask.shape} != targets shape {tgt.shape}"
        )
    if np.isnan(mask).any():
        raise ValueError("masks must be finite")
    scored = mask != 0.0
    if np.isnan(pred[scored]).any() or np.isnan(tgt[scored]).any():
        raise ValueError(
            "predictions and targets must be finite on scored cells"
        )
    # nan * 0 is nan, so unscored holes must leave the sum.
    pred = np.where(scored, pred, 0.0)
    tgt = np.where(scored, tgt, 0.0)
    return pred, tgt, mask
