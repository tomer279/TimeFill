"""M9 bench-file contract.

Classes
-------
BenchM9Config
    Load ``configs/bench_m9*.yaml`` and check the Milestone 9 keys.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Mapping

import yaml

_METHODS = frozenset({
    "timefill",
    "locf",
    "linear",
    "linear_resid",
    "gbm",
    "gbm_resid",
})
_TOP_KEYS = frozenset({
    "real_config",
    "data",
    "protocols",
    "sample",
    "seeds",
    "methods",
    "baselines",
    "report",
    "save_predictions",
    "artifact_dir",
    "smoke",
})
_M9_PREFIX = "artifacts/m9/"
_CLAIM_ARTIFACT = "artifacts/m9/bench"
_REAL_CONFIG = "configs/real_m7_5.yaml"
_GRID_KEYS = ("data", "protocols", "seeds", "sample")
_FROZEN_DIRS = (
    "artifacts/m2",
    "artifacts/m3",
    "artifacts/m7",
    "artifacts/m7_5",
    "artifacts/m8",
)
_BASELINES = {
    "edge_policy": "train_feature_mean",
    "point_metrics": "degenerate_k1",
    "resid_bank": {
        "k_samples": 50,
        "fit_split": "val",
        "fit_mask_seeds": [201, 202, 203, 204],
        "distance_bins": [1.5, 2.5, 4.5, 8.5, 50],
        "level_bins": 5,
        "min_cell_count": 30,
    },
    "gbm": {
        "fit_split": "train",
        "fit_mask_seeds": [101, 102, 103, 104],
        "max_cells_per_feature": 200000,
        "loss": "absolute_error",
        "max_iter": 300,
        "learning_rate": 0.1,
        "max_leaf_nodes": 63,
        "random_state": 0,
        "artifact_dir": "artifacts/m9/baselines",
    },
}
_REPORT = {
    "normalized_metrics": True,
    "paired": {
        "reference_method": "timefill",
        "bootstrap": {
            "unit": "window",
            "n_boot": 2000,
            "seed": 0,
            "ci": 0.95,
        },
    },
}


class BenchM9Config:
    """Parsed ``bench_m9`` YAML.

    ``run_m3_benchmark.py`` validates this type when ``methods`` is not
    only timefill, locf, and linear.

    Public methods
    --------------
    from_path
        Load a YAML file.
    method_names
        Enabled method names in file order.
    validate
        Raise ``ValueError`` when the Milestone 9 contract is broken.

    Instance variables
    ------------------
    _raw : dict
        Parsed YAML root.
    """

    def __init__(self, raw: Mapping[str, object]) -> None:
        """Store a parsed bench mapping.

        Parameters
        ----------
        raw : mapping
            YAML root. Copied so later edits to the caller's dict do not
            change this config.
        """
        self._raw = dict(raw)

    @classmethod
    def from_path(cls, path: Path | str) -> "BenchM9Config":
        """Load a bench YAML file.

        Parameters
        ----------
        path : path-like
            ``configs/bench_m9.yaml`` or the thin file.

        Returns
        -------
        BenchM9Config
            Unvalidated config. Call ``validate`` before use.

        Raises
        ------
        FileNotFoundError
            If ``path`` is not a file.
        ValueError
            If the root is not a mapping.
        """
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"bench config not found: {file_path}")
        with file_path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        if not isinstance(raw, dict):
            raise ValueError("bench config root must be a mapping")
        return cls(raw)

    def method_names(self) -> tuple[str, ...]:
        """Return method names in file order.

        Returns
        -------
        tuple of str
            Entries of ``methods``.
        """
        return tuple(str(name) for name in self._raw["methods"])

    def validate(self) -> None:
        """Raise ``ValueError`` when M9 keys are missing or illegal."""
        unknown = sorted(set(self._raw) - _TOP_KEYS)
        if unknown:
            raise ValueError(f"unknown bench keys: {unknown}")
        if self._raw.get("real_config") != _REAL_CONFIG:
            raise ValueError(f"real_config must be {_REAL_CONFIG}")
        for key in _GRID_KEYS:
            section = self._raw.get(key)
            if not isinstance(section, dict) or not section:
                raise ValueError(f"{key} must be a non-empty mapping")
        self._check_methods()
        artifact = _check_artifact_dir(self._raw.get("artifact_dir"))
        if artifact == _CLAIM_ARTIFACT:
            _check_claim_smoke(self._raw.get("smoke"))
        if self._raw.get("baselines") != _BASELINES:
            raise ValueError("baselines must match the M9 contract")
        if self._raw.get("report") != _REPORT:
            raise ValueError("report must match the M9 contract")
        if self._raw.get("save_predictions") is not True:
            raise ValueError("save_predictions must be true")

    def _check_methods(self) -> None:
        """Raise if ``methods`` is missing, duplicated, or unknown."""
        raw_methods = self._raw.get("methods")
        if not isinstance(raw_methods, list) or not raw_methods:
            raise ValueError("methods must be a non-empty list")
        names = tuple(str(name) for name in raw_methods)
        if len(names) != len(set(names)):
            raise ValueError("duplicate method in methods")
        for name in names:
            if name not in _METHODS:
                raise ValueError(f"unknown method {name}")


def _check_claim_smoke(smoke: object) -> None:
    """Require an uncapped smoke block on the claim bench.

    Parameters
    ----------
    smoke : object
        The ``smoke`` mapping from a file whose artifact dir is
        ``artifacts/m9/bench``.

    Raises
    ------
    ValueError
        If ``max_windows`` is set. The loader applies that key even
        without ``--smoke``.
    """
    if not isinstance(smoke, dict) or smoke.get("max_windows") is not None:
        raise ValueError(
            "smoke.max_windows must be null for artifacts/m9/bench"
        )


def _check_artifact_dir(path: object) -> str:
    """Return a normalized ``artifacts/m9/`` path, or raise.

    Parameters
    ----------
    path : object
        YAML ``artifact_dir`` value. Backslashes are separators.
        A ``..`` segment is rejected before the prefix check.

    Returns
    -------
    str
        Posix path without a trailing slash.

    Raises
    ------
    ValueError
        If the path is not under ``artifacts/m9/``, contains ``..``,
        or is a frozen claim directory.
    """
    if not isinstance(path, str) or not path.strip():
        raise ValueError(
            f"artifact_dir must be under {_M9_PREFIX}, got {path!r}"
        )
    posix = path.replace("\\", "/").strip()
    parts = PurePosixPath(posix).parts
    if posix.startswith("/") or (parts and parts[0].endswith(":")):
        raise ValueError(f"artifact_dir must be repo-relative, got {path}")
    if ".." in parts:
        raise ValueError(f"artifact_dir must not contain '..': {path}")
    norm = str(PurePosixPath(posix)).rstrip("/")
    if not norm.startswith(_M9_PREFIX):
        raise ValueError(
            f"artifact_dir must be under {_M9_PREFIX}, got {path!r}"
        )
    for banned in _FROZEN_DIRS:
        if norm == banned or norm.startswith(banned + "/"):
            raise ValueError(f"artifact_dir is a frozen claim dir: {path}")
    return norm


__all__ = ["BenchM9Config"]
