"""WP0 tests: M9 bench contract and the block-linear agreement locks.

Tests
-----
test_bench_m9_yaml_matches_m7_5_grid
    Full bench file keeps the M7.5 grid and adds the six M9 methods.
test_bench_m9_thin_is_capped
    Thin bench is one seed pair with the smoke window cap and small K.
test_bench_m9_validate_accepts_both_configs
    ``BenchM9Config.validate`` accepts both M9 bench files.
test_bench_m9_validate_rejects_unknown_method
    A method outside the six names raises ``ValueError``.
test_bench_m9_validate_rejects_broken_contract
    Missing grid keys, a parent-dir artifact path, and a capped claim bench raise.
test_bench_m9_validate_accepts_windows_separators
    Backslashes in ``artifact_dir`` still name ``artifacts/m9/bench``.
test_legacy_bench_methods_unchanged
    M3 / M7.5 / M8 bench files stay on timefill, locf, and linear.
test_linear_matches_reference_on_interior_gap
    Repo and reference linear agree on a bracketed gap.
test_linear_matches_reference_on_leading_gap
    A leading gap is filled with the shared mean, not a left extrapolation.
test_audit_script_sixteen_windows
    The block-linear audit script exits 0 on a 16-window slice.
test_audit_script_prints_seed_spans
    ``--mask-seeds`` and ``--reference-seeds`` each print a summary line.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_M75_PATH = REPO_ROOT / "configs" / "bench_m7_5.yaml"
BENCH_M9_PATH = REPO_ROOT / "configs" / "bench_m9.yaml"
BENCH_M9_THIN_PATH = REPO_ROOT / "configs" / "bench_m9_thin.yaml"
_REFERENCE_COMMON = REPO_ROOT / "scripts" / "external_eval" / "common.py"
_AUDIT_SCRIPT = REPO_ROOT / "scripts" / "m9_audit_block_linear.py"
_WINDOWS_NPZ = REPO_ROOT / "data" / "processed" / "m2" / "windows.npz"

_GRID_KEYS = ("real_config", "data", "protocols", "seeds", "sample")
_K_FULL = 50
_K_THIN = 8
_SOLVER_THIN = 20
_THIN_MASK_SEED = 0
_THIN_SAMPLE_SEED = 1
_THIN_MAX_WINDOWS = 64
_M9_ARTIFACT_DIR = "artifacts/m9/bench"
_M9_THIN_ARTIFACT_DIR = "artifacts/m9/bench_thin"
_M9_METHODS = (
    "timefill",
    "locf",
    "linear",
    "linear_resid",
    "gbm",
    "gbm_resid",
)
_LEGACY_METHODS = ("timefill", "locf", "linear")
_LEGACY_BENCH_PATHS = (
    REPO_ROOT / "configs" / "bench_m3.yaml",
    REPO_ROOT / "configs" / "bench_m7_5.yaml",
    REPO_ROOT / "configs" / "bench_m7_5_thin.yaml",
    REPO_ROOT / "configs" / "bench_m8.yaml",
)
_BANNED_LEGACY_KEYS = ("resid_bank", "gbm", "linear_impl")
_UNKNOWN_METHOD = "gbm_typo"

_BATCH_COUNT = 1
_SERIES_LEN = 8
_FEATURE_COUNT = 1
_INTERIOR_LEFT_TIME = 1
_INTERIOR_RIGHT_TIME = 4
_INTERIOR_LEFT_VALUE = 10.0
_INTERIOR_RIGHT_VALUE = 40.0
_LEADING_STOP = 3
_FIRST_OBS_TIME = 3
_SECOND_OBS_TIME = 6
_OBS_VALUE = 5.0
_FALLBACK_MEAN = -7.5
_AGREE_ATOL = 1e-5
_AGREE_RTOL = 1e-5
_MAX_ABS_FILL = 1e-3
_TRAILING_START = 5

_RESID_K = 50
_RESID_FIT_SEEDS = (201, 202, 203, 204)
_DISTANCE_BINS = (1.5, 2.5, 4.5, 8.5, 50.0)
_LEVEL_BINS = 5
_MIN_CELL_COUNT = 30
_GBM_FIT_SEEDS = (101, 102, 103, 104)
_GBM_MAX_CELLS = 200_000
_GBM_MAX_ITER = 300
_GBM_LEARNING_RATE = 0.1
_GBM_MAX_LEAF_NODES = 63
_GBM_RANDOM_STATE = 0
_GBM_ARTIFACT_DIR = "artifacts/m9/baselines"
_BOOT_N = 2000
_BOOT_SEED = 0
_BOOT_CI = 0.95
_AUDIT_MAX_WINDOWS = 16
_AUDIT_TIMEOUT_S = 30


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


def _load_reference_linear():
    """Load ``linear`` from the read-only external reference module.

    Returns
    -------
    callable
        ``linear(values, mask, means)`` for a ``(B, T, F)`` batch.
    """
    spec = importlib.util.spec_from_file_location(
        "m9_reference_common",
        _REFERENCE_COMMON,
    )
    if spec is None or spec.loader is None:
        raise ImportError(_REFERENCE_COMMON)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.linear


def _baselines_surface() -> dict:
    """Return the walkthrough §3 ``baselines`` mapping.

    Returns
    -------
    dict
        Edge policy, residual bank, and GBM block.
    """
    return {
        "edge_policy": "train_feature_mean",
        "point_metrics": "degenerate_k1",
        "resid_bank": {
            "k_samples": _RESID_K,
            "fit_split": "val",
            "fit_mask_seeds": list(_RESID_FIT_SEEDS),
            "distance_bins": list(_DISTANCE_BINS),
            "level_bins": _LEVEL_BINS,
            "min_cell_count": _MIN_CELL_COUNT,
        },
        "gbm": {
            "fit_split": "train",
            "fit_mask_seeds": list(_GBM_FIT_SEEDS),
            "max_cells_per_feature": _GBM_MAX_CELLS,
            "loss": "absolute_error",
            "max_iter": _GBM_MAX_ITER,
            "learning_rate": _GBM_LEARNING_RATE,
            "max_leaf_nodes": _GBM_MAX_LEAF_NODES,
            "random_state": _GBM_RANDOM_STATE,
            "artifact_dir": _GBM_ARTIFACT_DIR,
        },
    }


def _report_surface() -> dict:
    """Return the walkthrough §3 ``report`` mapping.

    Returns
    -------
    dict
        Normalized-metric flag and the paired-bootstrap block.
    """
    return {
        "normalized_metrics": True,
        "paired": {
            "reference_method": "timefill",
            "bootstrap": {
                "unit": "window",
                "n_boot": _BOOT_N,
                "seed": _BOOT_SEED,
                "ci": _BOOT_CI,
            },
        },
    }


def test_bench_m9_yaml_matches_m7_5_grid() -> None:
    """Full bench keeps the M7.5 grid, real_config, and six method names."""
    assert BENCH_M9_PATH.is_file()
    m75 = _load_bench(BENCH_M75_PATH)
    m9 = _load_bench(BENCH_M9_PATH)
    for key in _GRID_KEYS:
        assert m9[key] == m75[key]
    assert m9["sample"]["K_samples"] == _K_FULL
    assert m9["methods"] == list(_M9_METHODS)
    assert m9["artifact_dir"] == _M9_ARTIFACT_DIR
    assert m9["smoke"]["max_windows"] is None


def test_bench_m9_thin_is_capped() -> None:
    """Thin bench is one seed pair, K=8, 20 steps, and 64 windows."""
    assert BENCH_M9_THIN_PATH.is_file()
    m75 = _load_bench(BENCH_M75_PATH)
    thin = _load_bench(BENCH_M9_THIN_PATH)
    assert thin["real_config"] == m75["real_config"]
    assert thin["data"] == m75["data"]
    assert thin["protocols"] == m75["protocols"]
    assert thin["seeds"]["mask"] == _THIN_MASK_SEED
    assert thin["seeds"]["sample"] == _THIN_SAMPLE_SEED
    assert thin["sample"]["K_samples"] == _K_THIN
    assert thin["sample"]["solver_steps"] == _SOLVER_THIN
    assert thin["smoke"]["max_windows"] == _THIN_MAX_WINDOWS
    assert thin["smoke"]["K_samples"] == _K_THIN
    assert thin["smoke"]["solver_steps"] == _SOLVER_THIN
    assert thin["methods"] == list(_M9_METHODS)
    assert thin["artifact_dir"] == _M9_THIN_ARTIFACT_DIR


def test_bench_m9_validate_accepts_both_configs() -> None:
    """Both M9 bench files pass ``BenchM9Config.validate``."""
    from src.eval.m9_config import BenchM9Config

    BenchM9Config.from_path(BENCH_M9_PATH).validate()
    BenchM9Config.from_path(BENCH_M9_THIN_PATH).validate()


def test_bench_m9_validate_rejects_unknown_method(tmp_path: Path) -> None:
    """A method outside the six names raises ``ValueError`` naming it."""
    from src.eval.m9_config import BenchM9Config

    raw = _load_bench(BENCH_M75_PATH)
    raw["methods"] = [_UNKNOWN_METHOD]
    raw["artifact_dir"] = _M9_ARTIFACT_DIR
    raw["baselines"] = _baselines_surface()
    raw["report"] = _report_surface()
    raw["save_predictions"] = True
    path = tmp_path / "bench_m9_bad.yaml"
    path.write_text(
        yaml.safe_dump(raw),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=_UNKNOWN_METHOD):
        BenchM9Config.from_path(path).validate()


def _break_bench(raw: dict, case: str) -> str:
    """Break one contract rule and return the ``ValueError`` pattern.

    Parameters
    ----------
    raw : dict
        Parsed ``bench_m9.yaml``. Mutated in place.
    case : str
        Which rule to break.

    Returns
    -------
    str
        Substring a raised ``ValueError`` must contain.
    """
    if case == "parent_dir":
        raw["artifact_dir"] = "artifacts/m9/../m7_5/bench_grid"
        return "must not contain"
    if case == "no_real_config":
        del raw["real_config"]
        return "real_config"
    if case == "m2_real_config":
        raw["real_config"] = "configs/real_m2.yaml"
        return "real_config"
    if case == "no_grid":
        for key in ("data", "protocols", "seeds", "sample"):
            del raw[key]
        return "data"
    if case == "capped_claim_bench":
        raw["smoke"]["max_windows"] = _THIN_MAX_WINDOWS
        return "max_windows"
    if case == "no_methods":
        del raw["methods"]
        return "methods"
    if case == "duplicate_methods":
        raw["methods"] = ["linear", "linear"]
        return "duplicate"
    if case == "resid_k":
        raw["baselines"]["resid_bank"]["k_samples"] = 1
        return "baselines"
    if case == "save_predictions_false":
        raw["save_predictions"] = False
        return "save_predictions"
    if case == "absolute_dir":
        raw["artifact_dir"] = "/artifacts/m9/bench"
        return "repo-relative"
    raise AssertionError(case)


@pytest.mark.parametrize(
    "case",
    [
        "parent_dir",
        "no_real_config",
        "m2_real_config",
        "no_grid",
        "capped_claim_bench",
        "no_methods",
        "duplicate_methods",
        "resid_k",
        "save_predictions_false",
        "absolute_dir",
    ],
)
def test_bench_m9_validate_rejects_broken_contract(
        tmp_path: Path,
        case: str,
) -> None:
    """Broken M9 contracts raise ``ValueError``, including a missing list."""
    from src.eval.m9_config import BenchM9Config

    raw = _load_bench(BENCH_M9_PATH)
    match = _break_bench(raw, case)
    path = tmp_path / "bench_m9_bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        BenchM9Config.from_path(path).validate()


def test_bench_m9_validate_accepts_windows_separators(tmp_path: Path) -> None:
    """A backslash artifact path normalizes to the claim directory."""
    from src.eval.m9_config import BenchM9Config

    raw = _load_bench(BENCH_M9_PATH)
    raw["artifact_dir"] = "artifacts\\m9\\bench"
    path = tmp_path / "bench_m9_windows.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    BenchM9Config.from_path(path).validate()


def test_legacy_bench_methods_unchanged() -> None:
    """Legacy bench files list only timefill, locf, and linear."""
    for path in _LEGACY_BENCH_PATHS:
        raw = _load_bench(path)
        assert raw["methods"] == list(_LEGACY_METHODS)
        for key in _BANNED_LEGACY_KEYS:
            assert not _has_key(raw, key)


def test_linear_matches_reference_on_interior_gap() -> None:
    """Bracketed gap fills agree, and observed knots stay unchanged."""
    import numpy as np

    from src.baselines.linear import LinearImputer
    from src.data.schema import (
        MASK_MISSING,
        MASK_OBSERVED,
        MISSING_VALUE_SENTINEL,
    )

    reference_linear = _load_reference_linear()
    values = np.full(
        (_BATCH_COUNT, _SERIES_LEN, _FEATURE_COUNT),
        MISSING_VALUE_SENTINEL,
        dtype=np.float64,
    )
    mask = np.full(
        (_BATCH_COUNT, _SERIES_LEN, _FEATURE_COUNT),
        MASK_MISSING,
        dtype=np.float64,
    )
    values[:, _INTERIOR_LEFT_TIME, :] = _INTERIOR_LEFT_VALUE
    values[:, _INTERIOR_RIGHT_TIME, :] = _INTERIOR_RIGHT_VALUE
    mask[:, _INTERIOR_LEFT_TIME, :] = MASK_OBSERVED
    mask[:, _INTERIOR_RIGHT_TIME, :] = MASK_OBSERVED
    means = np.full((_FEATURE_COUNT,), _FALLBACK_MEAN, dtype=np.float64)
    repo = np.asarray(
        LinearImputer(means).impute(values, mask),
        dtype=np.float64,
    )
    reference = reference_linear(values, mask, means)
    np.testing.assert_allclose(
        repo,
        reference,
        atol=_AGREE_ATOL,
        rtol=_AGREE_RTOL,
    )
    np.testing.assert_allclose(
        repo[:, _INTERIOR_LEFT_TIME, :],
        values[:, _INTERIOR_LEFT_TIME, :],
    )
    np.testing.assert_allclose(
        repo[:, _INTERIOR_RIGHT_TIME, :],
        values[:, _INTERIOR_RIGHT_TIME, :],
    )
    np.testing.assert_allclose(
        repo[:, _TRAILING_START:, :],
        _FALLBACK_MEAN,
        atol=_AGREE_ATOL,
        rtol=_AGREE_RTOL,
    )


def test_linear_matches_reference_on_leading_gap() -> None:
    """Leading cells equal the shared mean on both implementations."""
    import numpy as np

    from src.baselines.linear import LinearImputer
    from src.data.schema import MASK_MISSING, MASK_OBSERVED

    reference_linear = _load_reference_linear()
    values = np.zeros(
        (_BATCH_COUNT, _SERIES_LEN, _FEATURE_COUNT),
        dtype=np.float64,
    )
    mask = np.full(
        (_BATCH_COUNT, _SERIES_LEN, _FEATURE_COUNT),
        MASK_MISSING,
        dtype=np.float64,
    )
    values[:, _FIRST_OBS_TIME, :] = _OBS_VALUE
    values[:, _SECOND_OBS_TIME, :] = _OBS_VALUE
    mask[:, _FIRST_OBS_TIME, :] = MASK_OBSERVED
    mask[:, _SECOND_OBS_TIME, :] = MASK_OBSERVED
    means = np.full((_FEATURE_COUNT,), _FALLBACK_MEAN, dtype=np.float64)
    repo = np.asarray(
        LinearImputer(means).impute(values, mask),
        dtype=np.float64,
    )
    reference = reference_linear(values, mask, means)
    np.testing.assert_allclose(
        repo,
        reference,
        atol=_AGREE_ATOL,
        rtol=_AGREE_RTOL,
    )
    np.testing.assert_allclose(
        repo[:, :_LEADING_STOP, :],
        _FALLBACK_MEAN,
        atol=_AGREE_ATOL,
        rtol=_AGREE_RTOL,
    )


def test_audit_script_sixteen_windows() -> None:
    """The audit script exits 0 within 30s on 16 test windows."""
    if not _WINDOWS_NPZ.is_file():
        pytest.skip("m2 windows are not in this checkout")
    completed = subprocess.run(
        [
            sys.executable,
            str(_AUDIT_SCRIPT),
            "--config",
            str(BENCH_M9_PATH),
            "--max-windows",
            str(_AUDIT_MAX_WINDOWS),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=_AUDIT_TIMEOUT_S,
    )
    assert completed.returncode == 0, completed.stderr
    fields = dict(
        line.split(maxsplit=1) for line in completed.stdout.splitlines()
        if line.split()
    )
    assert int(fields["n_target"]) > 0
    assert float(fields["max_abs_fill_diff"]) < _MAX_ABS_FILL


def test_audit_script_prints_seed_spans() -> None:
    """``--mask-seeds`` and ``--reference-seeds`` print both summary lines."""
    if not _WINDOWS_NPZ.is_file():
        pytest.skip("m2 windows are not in this checkout")
    completed = subprocess.run(
        [
            sys.executable,
            str(_AUDIT_SCRIPT),
            "--config",
            str(BENCH_M9_PATH),
            "--max-windows",
            "16",
            "--mask-seeds",
            "0-1",
            "--reference-seeds",
            "2",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=_AUDIT_TIMEOUT_S,
    )
    assert completed.returncode == 0, completed.stderr
    assert "draw jax 0-1 " in completed.stdout
    assert "draw numpy 0-1 " in completed.stdout
