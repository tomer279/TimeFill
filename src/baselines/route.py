"""Window-level policy names for Milestone 8.

The chooser that returns one of these names is a later work package.

Constants
---------
POLICY_TIMEFILL
    Whole-window diffusion fill. Selected when ``long_gap`` is omitted.
POLICY_LINEAR
    Whole-window linear fill. Used only after a cutoff is set.
"""

from __future__ import annotations

POLICY_TIMEFILL = "timefill"
POLICY_LINEAR = "linear"

__all__ = [
    "POLICY_LINEAR",
    "POLICY_TIMEFILL",
]
