"""Window-level policy names, real-hour gap runs, and the window chooser.

Constants
---------
POLICY_TIMEFILL
    Whole-window diffusion fill. Selected when ``long_gap`` is omitted.
POLICY_LINEAR
    Whole-window linear fill. Used only after a cutoff is set.
REGIME_INTERIOR
    A missing run with an observed real hour on both sides.
REGIME_EDGE
    A missing run that includes the first or last real hour.
RUN_EXCLUDED
    A missing run bounded by a pad. Not a regime.

Classes
-------
GapRun
    One contiguous missing run on real hours.

Functions
---------
choose_window
    Pick timefill or linear for one window.
label_real_runs
    Label missing runs on one feature.
place_gap
    Punch one eligible gap per window and feature.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from src.data.schema import BATCH_AXIS, MASK_MISSING, MASK_OBSERVED, N_AXES

POLICY_TIMEFILL = "timefill"
POLICY_LINEAR = "linear"
REGIME_INTERIOR = "interior"
REGIME_EDGE = "edge"
RUN_EXCLUDED = "excluded"

_REAL_ROW_MIN = 0
_WINDOW_RANK = 2
_MASK_TOL = 1e-6
_SIDE_BOUNDARY = "boundary"
_SIDE_PAD = "pad"
_SIDE_OBSERVED = "observed"
_SIDE_MISSING = "missing"
_WINDOW_FEATURE_AXIS = 1

__all__ = [
    "POLICY_LINEAR",
    "POLICY_TIMEFILL",
    "REGIME_EDGE",
    "REGIME_INTERIOR",
    "RUN_EXCLUDED",
    "GapRun",
    "choose_window",
    "label_real_runs",
    "place_gap",
]


class GapRun(NamedTuple):
    """One contiguous run of missing real hours.

    Public methods
    --------------
    stop
        Exclusive end index on the tensor axis.
    contains
        Whether a tensor index lies in the run.

    Instance variables
    ------------------
    start : int
        Inclusive tensor index of the first missing real hour.
    length : int
        Real hours in the run. Pads are not counted.
    label : str
        ``interior``, ``edge``, or ``excluded``.
    """

    start: int
    length: int
    label: str

    def stop(self) -> int:
        """Return the exclusive end index.

        Returns
        -------
        int
            ``start + length``.
        """
        return self.start + self.length

    def contains(self, index: int) -> bool:
        """Return whether ``index`` lies in this run.

        Parameters
        ----------
        index : int
            Tensor time index.

        Returns
        -------
        bool
            True when ``start <= index < stop``.
        """
        return self.start <= int(index) < self.stop()


def label_real_runs(
        observed: np.ndarray,
        row_index: np.ndarray | None = None,
) -> tuple[GapRun, ...]:
    """Label missing runs on one feature.

    A pad (``row_index < 0``) is not an hour. With ``row_index is None``,
    every index is a real hour.
    shortcut: a native gap joins the run, so there is no third edge bucket;
    upgrade if a cutoff needs that case.

    Parameters
    ----------
    observed : numpy.ndarray
        Observation mask shaped ``(T,)``. ``1`` is observed.
    row_index : numpy.ndarray or None, optional
        Source row per time, shaped ``(T,)``.

    Returns
    -------
    tuple of GapRun
        Runs in time order.
    """
    series = np.asarray(observed, dtype=np.float32).reshape(-1)
    real = _real_hours(int(series.shape[0]), row_index)
    missing = real & ~_is_observed(series)
    return tuple(_collect_runs(missing, real, _is_observed(series)))


def place_gap(
        m_native: np.ndarray,
        length: int,
        regime: str,
        seed: int,
        row_index: np.ndarray | None = None,
) -> np.ndarray:
    """Punch one gap of ``length`` on each eligible feature.

    A start is kept when the punched run has that length and ``regime``.
    One generator seeded with ``seed`` walks windows and features in order.

    Parameters
    ----------
    m_native : numpy.ndarray
        Native mask shaped ``(B, T, F)``.
    length : int
        Positive gap length.
    regime : str
        ``interior`` or ``edge``.
    seed : int
        Mask seed.
    row_index : numpy.ndarray or None, optional
        ``(T,)`` or ``(B, T)``. ``None`` means every hour is real.

    Returns
    -------
    numpy.ndarray
        Artificial mask shaped ``(B, T, F)``. ``0`` on punched hours.
    """
    if int(length) <= 0:
        raise ValueError(f"length must be positive, got {length}")
    if regime not in (REGIME_INTERIOR, REGIME_EDGE):
        raise ValueError(
            f"regime must be one of {(REGIME_INTERIOR, REGIME_EDGE)}, "
            f"got {regime!r}"
        )
    native = np.asarray(m_native, dtype=np.float32)
    if native.ndim != N_AXES:
        raise ValueError(
            f"m_native must have shape (B, T, F), got {native.shape}"
        )
    artificial = np.full(native.shape, MASK_OBSERVED, dtype=np.float32)
    generator = np.random.default_rng(int(seed))
    batch = int(native.shape[BATCH_AXIS])
    for batch_index in range(batch):
        _punch_window(
            (artificial[batch_index], native[batch_index]),
            _rows_for_window(row_index, batch_index),
            int(length),
            str(regime),
            generator,
        )
    return artificial


def choose_window(
        values: np.ndarray,
        mask: np.ndarray,
        long_gap: int | None,
        row_index: np.ndarray | None = None,
        valid_len: int | None = None,
) -> str:
    """Choose ``timefill`` or ``linear`` for one window.

    Magnitudes in ``values`` are ignored. ``long_gap is None`` selects
    TimeFill before any run is read. An edge run selects TimeFill at any
    length. An interior run longer than ``long_gap`` selects TimeFill.
    Otherwise the window is linear.

    Parameters
    ----------
    values : numpy.ndarray
        Window values shaped ``(T, F)``.
    mask : numpy.ndarray
        Observation mask shaped ``(T, F)``. ``1`` is observed.
    long_gap : int or None
        Interior length cutoff. ``None`` means always TimeFill.
        A run of this length is linear; one hour longer is TimeFill.
        A NumPy integer is accepted.
    row_index : numpy.ndarray or None, optional
        Source row per time, shaped ``(T,)``. Used when given.
    valid_len : int or None, optional
        Leading real-hour count, used only when ``row_index`` is omitted.
        Indexes ``t >= valid_len`` are pads. A NumPy integer is accepted.

    Returns
    -------
    str
        ``POLICY_TIMEFILL`` or ``POLICY_LINEAR``.

    Raises
    ------
    ValueError
        If the mask is not one non-empty ``(T, F)`` window, ``values``
        does not match it, ``long_gap`` is not ``None`` or a non-negative
        int, or ``valid_len`` is outside ``0..T``.
    """
    if long_gap is None:
        return POLICY_TIMEFILL
    cutoff = _require_count(long_gap, "long_gap")
    observed = np.asarray(mask, dtype=np.float32)
    if observed.ndim != _WINDOW_RANK or 0 in observed.shape:
        raise ValueError(
            f"mask must be one (T, F) window, got {observed.shape}"
        )
    if np.shape(values) != observed.shape:
        raise ValueError(
            "values and mask shapes must match; "
            f"got values={np.shape(values)}, mask={observed.shape}"
        )
    rows = row_index
    if rows is None and valid_len is not None:
        seq_len = int(observed.shape[0])
        counted = _require_count(valid_len, "valid_len", seq_len)
        rows = np.arange(seq_len)
        rows[counted:] = _REAL_ROW_MIN - 1
    for feature_index in range(int(observed.shape[_WINDOW_FEATURE_AXIS])):
        for run in label_real_runs(observed[:, feature_index], rows):
            if run.label == REGIME_EDGE:
                return POLICY_TIMEFILL
            # shortcut: excluded runs stay linear, upgrade if a cutoff must
            # treat pad-bounded real holes as long gaps.
            if run.label == REGIME_INTERIOR and run.length > cutoff:
                return POLICY_TIMEFILL
    return POLICY_LINEAR


def _require_count(value: object, name: str, upper: int | None = None) -> int:
    """Return a non-negative count from a Python or NumPy integer.

    Parameters
    ----------
    value : object
        Python ``int`` or NumPy integer. Booleans are rejected.
    name : str
        Argument name used in the error.
    upper : int or None, optional
        Inclusive maximum. ``None`` means no maximum.

    Returns
    -------
    int
        The counted value.

    Raises
    ------
    ValueError
        If ``value`` is not an integer, is negative, or exceeds ``upper``.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value,
            (int, np.integer),
    ):
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    count = int(value)
    if count < 0 or (upper is not None and count > upper):
        bound = f"0..{upper}" if upper is not None else ">= 0"
        raise ValueError(f"{name} must be in {bound}, got {value!r}")
    return count


def _real_hours(seq_len: int, row_index: np.ndarray | None) -> np.ndarray:
    """Return a boolean mask of real hours shaped ``(T,)``."""
    if row_index is None:
        return np.ones(seq_len, dtype=bool)
    rows = np.asarray(row_index).reshape(-1)
    if int(rows.shape[0]) != seq_len:
        raise ValueError(
            "row_index length must match time, "
            f"got {int(rows.shape[0])} and T={seq_len}"
        )
    return rows >= _REAL_ROW_MIN


def _is_observed(series: np.ndarray) -> np.ndarray:
    """Return True where the mask value is observed."""
    return np.abs(series - MASK_OBSERVED) < _MASK_TOL


def _collect_runs(
        missing: np.ndarray,
        real: np.ndarray,
        observed: np.ndarray,
) -> list[GapRun]:
    """Walk one feature and return its missing runs."""
    runs: list[GapRun] = []
    index = 0
    seq_len = int(missing.shape[0])
    while index < seq_len:
        if not bool(missing[index]):
            index += 1
            continue
        start = index
        index += 1
        while index < seq_len and bool(missing[index]):
            index += 1
        length = index - start
        runs.append(GapRun(start, length, _label_run(start, length, real, observed)))
    return runs


def _label_run(
        start: int,
        length: int,
        real: np.ndarray,
        observed: np.ndarray,
) -> str:
    """Classify one run that contains only real hours."""
    real_times = np.flatnonzero(real)
    first_real = int(real_times[0])
    last_real = int(real_times[-1])
    end = start + length
    left = _side_kind(start - 1, real, observed, start == first_real)
    right = _side_kind(end, real, observed, (end - 1) == last_real)
    # shortcut: a pad beside the first or last real hour labels the run
    # excluded, upgrade when an internal pad must still count as edge.
    if _SIDE_PAD in (left, right):
        return RUN_EXCLUDED
    if left == _SIDE_OBSERVED and right == _SIDE_OBSERVED:
        return REGIME_INTERIOR
    if _SIDE_BOUNDARY in (left, right):
        return REGIME_EDGE
    return RUN_EXCLUDED


def _side_kind(
        index: int,
        real: np.ndarray,
        observed: np.ndarray,
        at_series_end: bool,
) -> str:
    """Return boundary, pad, observed, or missing for one side of a run."""
    if at_series_end:
        return _SIDE_BOUNDARY
    seq_len = int(real.shape[0])
    if index < 0 or index >= seq_len:
        return _SIDE_BOUNDARY
    if not bool(real[index]):
        return _SIDE_PAD
    if bool(observed[index]):
        return _SIDE_OBSERVED
    return _SIDE_MISSING


def _punch_window(
        window: tuple[np.ndarray, np.ndarray],
        row_index: np.ndarray | None,
        length: int,
        regime: str,
        generator: np.random.Generator,
) -> None:
    """Punch one window. ``window`` is ``(artificial, native)`` shaped ``(T, F)``."""
    artificial_tf, native_tf = window
    n_features = int(native_tf.shape[_WINDOW_FEATURE_AXIS])
    for feature_index in range(n_features):
        starts = _eligible_starts(
            native_tf[:, feature_index],
            row_index,
            length,
            regime,
        )
        if not starts:
            continue
        choice = starts[int(generator.integers(len(starts)))]
        artificial_tf[choice:choice + length, feature_index] = MASK_MISSING


def _rows_for_window(
        row_index: np.ndarray | None,
        batch_index: int,
) -> np.ndarray | None:
    """Return the ``(T,)`` row index for one window."""
    if row_index is None:
        return None
    rows = np.asarray(row_index)
    if rows.ndim == 1:
        return rows
    return rows[batch_index]


def _eligible_starts(
        series: np.ndarray,
        row_index: np.ndarray | None,
        length: int,
        regime: str,
) -> list[int]:
    """Return starts whose punched run has this length and label."""
    values = np.asarray(series, dtype=np.float32)
    seq_len = int(values.shape[0])
    real = _real_hours(seq_len, row_index)
    native_obs = _is_observed(values)
    starts: list[int] = []
    for start in range(max(seq_len - length + 1, 0)):
        span = slice(start, start + length)
        if not bool(np.all(real[span] & native_obs[span])):
            continue
        candidate = np.array(values, copy=True)
        candidate[span] = MASK_MISSING
        matched = [
            run
            for run in label_real_runs(candidate, row_index)
            if run.start == start and run.length == length and run.label == regime
        ]
        if len(matched) == 1:
            starts.append(start)
    return starts
