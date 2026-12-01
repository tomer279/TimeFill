"""WP0 tests: M8 policy names and the bench_m8.yaml contract.

Tests
-----
test_policy_names_match_method_strings
    Import ``timefill`` and ``linear`` from ``src.baselines.route``.
test_bench_m8_copies_m7_5_grid_and_checkpoint
    Every parsed field matches M7.5 except ``artifact_dir``.
test_bench_m8_omits_cutoff_and_claim_dirs
    No ``long_gap`` key at any depth, and ``artifact_dir`` is not a claim directory.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_M75_PATH = REPO_ROOT / "configs" / "bench_m7_5.yaml"
BENCH_M8_PATH = REPO_ROOT / "configs" / "bench_m8.yaml"

_M75_CHECKPOINT = "artifacts/m7_5/train/checkpoints/best_score_net.eqx"
_M75_SCALER = "artifacts/m7_5/train/checkpoints/feature_scaler.npz"
_M8_ARTIFACT_DIR = "artifacts/m8"
_BANNED_ARTIFACT_DIRS = (
    "artifacts/m3",
    "artifacts/m7_5/bench_grid",
)


def _load_bench(path: Path) -> dict:
    """Return a bench YAML root mapping.

    Parameters
    ----------
    path : pathlib.Path
        Repo-relative bench file.

    Returns
    -------
    dict
        Parsed root mapping.
    """
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise AssertionError("bench YAML root must be a mapping")
    return raw


def test_policy_names_match_method_strings() -> None:
    """Route labels match the existing method names."""
    from src.baselines.route import POLICY_LINEAR, POLICY_TIMEFILL

    assert POLICY_TIMEFILL == "timefill"
    assert POLICY_LINEAR == "linear"


def _without_artifact_dir(raw: dict) -> dict:
    """Return a bench mapping with ``artifact_dir`` removed.

    Parameters
    ----------
    raw : dict
        Parsed bench YAML.

    Returns
    -------
    dict
        Copy of ``raw`` without the artifact directory key.
    """
    trimmed = dict(raw)
    trimmed.pop("artifact_dir", None)
    return trimmed


def _has_key(node: object, key: str) -> bool:
    """Return whether ``key`` appears at any mapping depth.

    Parameters
    ----------
    node : object
        A YAML node: mapping, list, or scalar.
    key : str
        Mapping key to find.

    Returns
    -------
    bool
        True when ``key`` is present on this node or a child.
    """
    if isinstance(node, dict):
        return key in node or any(
            _has_key(child, key) for child in node.values()
        )
    if isinstance(node, list):
        return any(_has_key(child, key) for child in node)
    return False


def test_bench_m8_copies_m7_5_grid_and_checkpoint() -> None:
    """Every bench field matches M7.5 except the artifact directory."""
    assert BENCH_M8_PATH.is_file()
    m75 = _load_bench(BENCH_M75_PATH)
    m8 = _load_bench(BENCH_M8_PATH)
    assert _without_artifact_dir(m8) == _without_artifact_dir(m75)
    assert m8["data"]["checkpoint"] == _M75_CHECKPOINT
    assert m8["data"]["scaler"] == _M75_SCALER
    assert m8["artifact_dir"] == _M8_ARTIFACT_DIR


def test_bench_m8_omits_cutoff_and_claim_dirs() -> None:
    """No cutoff key at any depth, and the claim dirs are not targets."""
    raw = _load_bench(BENCH_M8_PATH)
    assert _has_key({"data": {"long_gap": 4}}, "long_gap")
    assert not _has_key(raw, "long_gap")
    assert raw["artifact_dir"] not in _BANNED_ARTIFACT_DIRS
