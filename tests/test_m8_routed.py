"""WP3 tests: an omitted cutoff copies TimeFill. No checkpoint.

Tests
-----
test_omitted_cutoff_copies_timefill
    ``long_gap is None`` returns the TimeFill MAE, CRPS, and wall time.
test_set_cutoff_raises
    A finite cutoff raises.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ROUTED_SCRIPT = _REPO_ROOT / "scripts" / "run_m8_routed.py"
_MODULE_NAME = "run_m8_routed_wp3"
_MAE = 1.25
_CRPS = 0.5
_WALL_S = 3.0
_SET_CUTOFF = 4


def test_omitted_cutoff_copies_timefill() -> None:
    """An omitted cutoff returns the TimeFill MAE, CRPS, and wall time."""
    routed = _load_routed()
    copied = routed.routed_from_timefill(None, _MAE, _CRPS, _WALL_S)
    assert copied == (_MAE, _CRPS, _WALL_S)


def test_set_cutoff_raises() -> None:
    """A finite cutoff raises."""
    routed = _load_routed()
    with pytest.raises(ValueError):
        routed.routed_from_timefill(_SET_CUTOFF, _MAE, _CRPS, _WALL_S)


def _load_routed():
    """Load ``scripts/run_m8_routed.py``.

    Returns
    -------
    module
        The routed-column script.
    """
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, _ROUTED_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {_ROUTED_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except FileNotFoundError:
        sys.modules.pop(_MODULE_NAME, None)
        raise
    return module
