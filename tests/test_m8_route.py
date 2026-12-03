"""WP2 tests: one policy per window. No checkpoint.

Imports sit inside each test so a missing chooser fails that test.

Tests
-----
test_omitted_cutoff_is_timefill
    ``long_gap is None`` selects TimeFill on an all-observed window.
test_all_observed_is_linear_when_cutoff_set
    A cutoff with no real gap selects linear.
test_interior_cutoff_boundary
    Length ``long_gap`` is linear. Length ``long_gap + 1`` is TimeFill.
test_pad_tail_does_not_select_timefill
    Mask zeros on ``row_index < 0`` do not move the window to TimeFill.
test_valid_len_pad_tail_does_not_select_timefill
    The same tail expressed as ``t >= valid_len``.
test_short_edge_selects_timefill
    An edge run of length 1 selects TimeFill under a large cutoff.
test_one_long_feature_selects_one_policy
    A long gap on one feature returns one ``timefill`` string.
test_batch_window_is_rejected
    A ``(B, T, F)`` batch raises.
test_bad_cutoff_and_valid_len_are_rejected
    A non-int or negative cutoff, and a negative ``valid_len``, raise.
test_numpy_int_cutoff_and_valid_len_are_accepted
    ``np.int64`` is a legal cutoff and a legal ``valid_len``.
test_long_excluded_run_stays_linear
    A pad-bounded real run longer than the cutoff stays linear.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.schema import MASK_MISSING, MASK_OBSERVED

_SEQ_LEN = 8
_REAL_LEN = 4
_FEATURES = 1
_TWO_FEATURES = 2
_CUTOFF = 2
_LONG_CUTOFF = 8
_HOLE_START = 2
_EDGE_LEN = 1
_PAD_ROW = -1
_FIRST_FEATURE = 0
_SECOND_FEATURE = 1
_BAD_CUTOFF = -1
_FLOAT_CUTOFF = 2.9
_BAD_VALID_LEN = -3
_EXCLUDED_START = 1
_EXCLUDED_LEN = 3


def test_omitted_cutoff_is_timefill() -> None:
    """An omitted cutoff selects TimeFill even when every hour is observed."""
    from src.baselines.route import POLICY_TIMEFILL, choose_window

    values, mask = _observed_window(_FEATURES)
    assert choose_window(values, mask, None) == POLICY_TIMEFILL


def test_all_observed_is_linear_when_cutoff_set() -> None:
    """A cutoff with no real gap selects linear."""
    from src.baselines.route import POLICY_LINEAR, choose_window

    values, mask = _observed_window(_FEATURES)
    assert choose_window(values, mask, _CUTOFF) == POLICY_LINEAR


def test_interior_cutoff_boundary() -> None:
    """A bracketed run of length ``long_gap`` is linear; one hour more is not."""
    from src.baselines.route import POLICY_LINEAR, POLICY_TIMEFILL, choose_window

    at_cutoff = _punch(_observed_window(_FEATURES), _HOLE_START, _CUTOFF)
    past_cutoff = _punch(
        _observed_window(_FEATURES),
        _HOLE_START,
        _CUTOFF + 1,
    )
    assert choose_window(*at_cutoff, _CUTOFF) == POLICY_LINEAR
    assert choose_window(*past_cutoff, _CUTOFF) == POLICY_TIMEFILL


def test_pad_tail_does_not_select_timefill() -> None:
    """A missing pad tail stays linear when the real hours are observed."""
    from src.baselines.route import POLICY_LINEAR, choose_window

    values, mask = _pad_tail_window()
    rows = np.arange(_SEQ_LEN)
    rows[_REAL_LEN:] = _PAD_ROW
    assert choose_window(values, mask, _CUTOFF, row_index=rows) == POLICY_LINEAR


def test_valid_len_pad_tail_does_not_select_timefill() -> None:
    """Indexes at and after ``valid_len`` are pads, not a gap."""
    from src.baselines.route import POLICY_LINEAR, choose_window

    values, mask = _pad_tail_window()
    choice = choose_window(values, mask, _CUTOFF, valid_len=_REAL_LEN)
    assert choice == POLICY_LINEAR


def test_short_edge_selects_timefill() -> None:
    """An edge run shorter than the cutoff still selects TimeFill."""
    from src.baselines.route import POLICY_TIMEFILL, choose_window

    values, mask = _punch(_observed_window(_FEATURES), 0, _EDGE_LEN)
    assert choose_window(values, mask, _LONG_CUTOFF) == POLICY_TIMEFILL


def test_one_long_feature_selects_one_policy() -> None:
    """One long feature selects TimeFill for the whole window."""
    from src.baselines.route import POLICY_TIMEFILL, choose_window

    values, mask = _observed_window(_TWO_FEATURES)
    mask[
        _HOLE_START:_HOLE_START + _CUTOFF,
        _FIRST_FEATURE,
    ] = MASK_MISSING
    mask[
        _HOLE_START:_HOLE_START + _CUTOFF + 1,
        _SECOND_FEATURE,
    ] = MASK_MISSING
    choice = choose_window(values, mask, _CUTOFF)
    assert isinstance(choice, str)
    assert choice == POLICY_TIMEFILL


def test_batch_window_is_rejected() -> None:
    """A batch shaped ``(B, T, F)`` is not one window."""
    from src.baselines.route import choose_window

    values, mask = _observed_window(_FEATURES)
    with pytest.raises(ValueError):
        choose_window(values[np.newaxis, ...], mask[np.newaxis, ...], _CUTOFF)


def test_bad_cutoff_and_valid_len_are_rejected() -> None:
    """A bad cutoff or a negative ``valid_len`` raises on an observed window."""
    from src.baselines.route import choose_window

    values, mask = _observed_window(_FEATURES)
    with pytest.raises(ValueError):
        choose_window(values, mask, _BAD_CUTOFF)
    with pytest.raises(ValueError):
        choose_window(values, mask, True)
    with pytest.raises(ValueError):
        choose_window(values, mask, _FLOAT_CUTOFF)
    with pytest.raises(ValueError):
        choose_window(values, mask, _CUTOFF, valid_len=_BAD_VALID_LEN)


def test_numpy_int_cutoff_and_valid_len_are_accepted() -> None:
    """``np.int64`` counts as a cutoff and as ``valid_len``."""
    from src.baselines.route import POLICY_LINEAR, POLICY_TIMEFILL, choose_window

    values, mask = _punch(
        _observed_window(_FEATURES),
        _HOLE_START,
        _CUTOFF + 1,
    )
    assert choose_window(values, mask, np.int64(_CUTOFF)) == POLICY_TIMEFILL
    pad_values, pad_mask = _pad_tail_window()
    choice = choose_window(
        pad_values,
        pad_mask,
        np.int64(_CUTOFF),
        valid_len=np.int64(_REAL_LEN),
    )
    assert choice == POLICY_LINEAR


def test_long_excluded_run_stays_linear() -> None:
    """A pad-bounded real run longer than the cutoff stays linear."""
    from src.baselines.route import POLICY_LINEAR, choose_window

    values, mask = _observed_window(_FEATURES)
    pad_at = _EXCLUDED_START + _EXCLUDED_LEN
    mask[_EXCLUDED_START:pad_at, _FIRST_FEATURE] = MASK_MISSING
    rows = np.arange(_SEQ_LEN)
    rows[pad_at] = _PAD_ROW
    choice = choose_window(values, mask, _CUTOFF, row_index=rows)
    assert choice == POLICY_LINEAR


def _observed_window(n_features: int) -> tuple[np.ndarray, np.ndarray]:
    """Return zero values and an all-observed mask.

    Parameters
    ----------
    n_features : int
        Feature count ``F``.

    Returns
    -------
    tuple of numpy.ndarray
        ``values`` and ``mask``, each shaped ``(T, F)``.
    """
    shape = (_SEQ_LEN, n_features)
    values = np.zeros(shape, dtype=np.float32)
    mask = np.full(shape, MASK_OBSERVED, dtype=np.float32)
    return values, mask


def _pad_tail_window() -> tuple[np.ndarray, np.ndarray]:
    """Return a window whose real hours are observed and whose tail is missing.

    Returns
    -------
    tuple of numpy.ndarray
        ``values`` and ``mask``, each shaped ``(T, 1)``.
    """
    values, mask = _observed_window(_FEATURES)
    mask[_REAL_LEN:] = MASK_MISSING
    return values, mask


def _punch(
        window: tuple[np.ndarray, np.ndarray],
        start: int,
        length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mark one missing run on the first feature.

    Parameters
    ----------
    window : tuple of numpy.ndarray
        ``values`` and ``mask`` from ``_observed_window``.
    start : int
        Inclusive time index.
    length : int
        Number of hours to mark missing.

    Returns
    -------
    tuple of numpy.ndarray
        The same ``values`` and the punched ``mask``.
    """
    values, mask = window
    mask[start:start + length, _FIRST_FEATURE] = MASK_MISSING
    return values, mask
