"""Score TimeFill and linear by gap length on the existing M7.5 checkpoint.

Writes ``artifacts/m8/gap_length.csv`` after every length and regime has
scored cells. Does not set ``long_gap``. Does not call the M3 writer.

Example
-------
python scripts/run_m8_gap_slice.py --config configs/bench_m8.yaml
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# pylint: disable=wrong-import-position
from src.baselines.linear import LinearImputer
from src.baselines.route import (
    POLICY_LINEAR,
    POLICY_TIMEFILL,
    REGIME_EDGE,
    REGIME_INTERIOR,
    place_gap,
)
from src.data.schema import MASK_MISSING, MASK_OBSERVED, TIME_AXIS, apply_missing_sentinel
from src.eval.m2_val_impute import OriginalScaleRestorer, metric_observation_mask
from src.eval.m3_panels import point_fill_as_ensemble
from src.eval.metrics import EvalTensors, ImputationEvaluator
from src.sample.reverse_sde import ImputeQuery, ReverseSDEImputer, grid_timestamps
import scripts.run_m3_benchmark as _bench
# pylint: enable=wrong-import-position

_GAP_LENGTHS = (1, 2, 4, 8, 16)
_REGIMES = (REGIME_INTERIOR, REGIME_EDGE)
_CSV_NAME = "gap_length.csv"
_M8_DIR = "artifacts/m8"
_DEFAULT_REAL = _REPO_ROOT / "configs" / "real_m7_5.yaml"
_DEFAULT_BENCH = _REPO_ROOT / "configs" / "bench_m8.yaml"
_MASK_TOL = 1e-6
_COLUMNS = (
    "gap_len",
    "regime",
    "method",
    "mae",
    "rmse",
    "crps",
    "coverage_90",
    "n_target_cells",
    "mask_seed",
    "sample_seed",
    "split",
    "point_estimate",
)
_LENGTH = 0
_REGIME = 1
_ARTIFICIAL = 2
_COUNT = 3
_TRUTH = 1
_LINEAR = 2
_NATIVE = 5


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for the gap-length slice.

    Parameters
    ----------
    argv : list of str or None, optional
        Argument vector. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed flags.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_DEFAULT_BENCH)
    parser.add_argument(
        "--real-config",
        type=Path,
        default=_DEFAULT_REAL,
        help="Real YAML for eps parameterization. Default: real_m7_5.yaml.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Place, score, and write the length table.

    Parameters
    ----------
    argv : list of str or None, optional
        Optional CLI args.

    Returns
    -------
    pathlib.Path
        CSV written under ``artifacts/m8``.
    """
    args = parse_args(argv)
    loader = _bench.BenchM3ConfigLoader(_REPO_ROOT)
    plan = loader.resolve(loader.load(args.config), smoke=False)
    _require_m8(plan.paths.artifact_dir)
    plan.require_inputs()
    bundle = _bench.load_data_bundle(plan)
    context = _bench.load_impute_context(plan, args.real_config)
    native = np.asarray(bundle.windows.m_native, dtype=np.float32)
    placed = _placements(native, int(plan.seeds.mask))
    rows = _score_all(bundle, context, plan, placed)
    destination = _write_csv(plan.paths.artifact_dir / _CSV_NAME, rows)
    print(f"Wrote {destination}")
    return destination


def _require_m8(artifact_dir: Path) -> None:
    """Refuse any artifact directory other than ``artifacts/m8``."""
    relative = Path(artifact_dir).resolve().relative_to(_REPO_ROOT.resolve())
    if relative.as_posix() != _M8_DIR:
        raise ValueError(
            f"WP1 writes {_M8_DIR}/{_CSV_NAME} only, got {relative.as_posix()}"
        )


def _placements(native: np.ndarray, mask_seed: int) -> list[tuple]:
    """Place every length and regime. Raise when a cell has no targets."""
    placed = []
    for length in _GAP_LENGTHS:
        for regime in _REGIMES:
            artificial = place_gap(native, length, regime, mask_seed)
            count = _target_count(native, artificial)
            if count == 0:
                raise ValueError(
                    f"no scored cells for gap_len={length} regime={regime}"
                )
            placed.append((length, regime, artificial, count))
    return placed


def _target_count(m_native: np.ndarray, m_artificial: np.ndarray) -> int:
    """Count native-observed cells punched by the artificial mask."""
    native_obs = np.abs(m_native - MASK_OBSERVED) < _MASK_TOL
    punched = np.abs(m_artificial - MASK_MISSING) < _MASK_TOL
    return int(np.sum(native_obs & punched))


def _score_all(bundle, context, plan, placed: list[tuple]) -> list[dict]:
    """Impute every placed mask and return CSV rows."""
    seq_len = int(bundle.windows.values_n.shape[TIME_AXIS])
    timefill = _build_runner(context, seq_len, int(plan.sample.k_samples))
    rows: list[dict] = []
    for item in placed:
        rows.extend(_score_one(bundle, timefill, plan, item))
    return rows


def _score_one(bundle, timefill, plan, placed_item: tuple) -> tuple[dict, dict]:
    """Score one placed mask in original units."""
    prepared = _prepare(bundle, placed_item[_ARTIFICIAL])
    mean, samples = _diffuse(prepared, timefill, int(plan.seeds.sample))
    evaluator = ImputationEvaluator(
        point_estimate=str(plan.sample.point_estimate),
    )
    metric = metric_observation_mask(
        prepared[_NATIVE],
        jnp.asarray(placed_item[_ARTIFICIAL]),
    )
    timefill_row = _metric_row(
        plan,
        placed_item,
        POLICY_TIMEFILL,
        evaluator.compute(_tensors(prepared, mean, samples, metric)),
    )
    linear_fill = prepared[_LINEAR]
    linear_row = _metric_row(
        plan,
        placed_item,
        POLICY_LINEAR,
        evaluator.compute(
            _tensors(
                prepared,
                linear_fill,
                point_fill_as_ensemble(linear_fill),
                metric,
            )
        ),
    )
    return timefill_row, linear_row


def _prepare(bundle, artificial: np.ndarray) -> tuple:
    """Restore truth and the linear fill.

    shortcut: same restore order as M3BenchmarkRunner._original_unit_context
    and _timefill; upgrade if those methods are public.

    Returns
    -------
    tuple
        ``restorer, truth, linear, x_obs, m_eval, native``.
    """
    native = jnp.asarray(bundle.windows.m_native)
    m_eval = native * jnp.asarray(artificial)
    x_obs = apply_missing_sentinel(bundle.windows.values_n, m_eval)
    restorer = OriginalScaleRestorer(bundle.scaler)
    truth = restorer.restore_windows(bundle.windows.values_n, native)
    observations = restorer.restore_windows(x_obs, m_eval)
    linear = LinearImputer(bundle.feature_means()).impute(observations, m_eval)
    return restorer, truth, linear, x_obs, m_eval, native


def _diffuse(prepared: tuple, timefill, sample_seed: int):
    """Run TimeFill and restore samples with the native mask."""
    restorer, _truth, _linear, x_obs, m_eval, native = prepared
    samples_n, _mean_n, _quantiles = timefill(
        x_obs,
        m_eval,
        jax.random.PRNGKey(sample_seed),
    )
    return restorer.restore_mean_from_samples(samples_n, native)


def _tensors(prepared: tuple, mean, samples, metric) -> EvalTensors:
    """Pack truth, a fill, samples, and the metric mask."""
    return EvalTensors(
        truth=prepared[_TRUTH],
        mean=mean,
        samples=samples,
        mask=metric,
    )


def _metric_row(plan, placed_item: tuple, method: str, table) -> dict:
    """One CSV row for one method."""
    return {
        "gap_len": int(placed_item[_LENGTH]),
        "regime": str(placed_item[_REGIME]),
        "method": method,
        "mae": float(table.mae),
        "rmse": float(table.rmse),
        "crps": float(table.crps),
        "coverage_90": float(table.coverage_90),
        "n_target_cells": int(placed_item[_COUNT]),
        "mask_seed": int(plan.seeds.mask),
        "sample_seed": int(plan.seeds.sample),
        "split": str(plan.selection.split_name),
        "point_estimate": str(plan.sample.point_estimate),
    }


def _build_runner(context, seq_len: int, k_samples: int):
    """Return one jitted reverse-SDE call, reused across placements."""
    timestamps = grid_timestamps(seq_len)

    @eqx.filter_jit
    def run(observations, mask, key):
        imputer = ReverseSDEImputer(context)
        return imputer.impute(
            ImputeQuery(
                observations=observations,
                mask=mask,
                timestamps=timestamps,
                key=key,
                k_samples=k_samples,
            )
        )

    return run


def _write_csv(path: Path, rows: list[dict]) -> Path:
    """Write the length table. Caller has already scored every cell."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return destination


if __name__ == "__main__":
    main()
