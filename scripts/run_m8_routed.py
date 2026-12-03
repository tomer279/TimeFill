"""Score TimeFill, linear, and routed on the M7.5 protocols.

One seed pair (the first pair in the bench file). An omitted ``long_gap``
copies TimeFill into the routed column. A present ``long_gap`` raises.
The first protocol's ``wall_s`` includes compilation. TimeFill's clock
includes restoring the ``K`` samples; linear's clock is the fill only.
Does not call the M3 writer.

Example
-------
python scripts/run_m8_routed.py --config configs/bench_m8.yaml
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# pylint: disable=wrong-import-position
from src.baselines.linear import LinearImputer
from src.baselines.route import POLICY_LINEAR, POLICY_TIMEFILL, choose_window
from src.data.schema import TIME_AXIS
from src.eval.m2_val_impute import metric_observation_mask
from src.eval.m3_data import ProtocolComposeRequest, compose_protocol_masks
from src.eval.m3_panels import point_fill_as_ensemble
from src.eval.metrics import EvalTensors, ImputationEvaluator
import scripts.run_m3_benchmark as _bench
import scripts.run_m8_gap_slice as _slice
# pylint: enable=wrong-import-position

_CSV_NAME = "routed.csv"
_ROUTED = "routed"
_DEFAULT_REAL = _REPO_ROOT / "configs" / "real_m7_5.yaml"
_DEFAULT_BENCH = _REPO_ROOT / "configs" / "bench_m8.yaml"
_FIRST_WINDOW = 0
_PROBE = 0.0
_COLUMNS = (
    "method",
    "protocol",
    "mask_rate",
    "block_len",
    "mae",
    "crps",
    "wall_s",
    "mask_seed",
    "sample_seed",
    "n_target_cells",
)


def routed_from_timefill(long_gap, mae, crps, wall_s):
    """Return the TimeFill numbers when the cutoff is omitted.

    shortcut: a set long_gap needs a per-window stitch, upgrade from a
    gap_length.csv row.

    Parameters
    ----------
    long_gap : int or None
        Interior cutoff. ``None`` copies TimeFill.
    mae : float
        TimeFill MAE for one protocol.
    crps : float
        TimeFill CRPS for one protocol.
    wall_s : float
        TimeFill wall seconds for one protocol.

    Returns
    -------
    tuple of float
        ``(mae, crps, wall_s)``.

    Raises
    ------
    ValueError
        If ``long_gap`` is set.
    """
    if long_gap is not None:
        raise ValueError(
            f"long_gap is {long_gap}; this run only copies TimeFill"
        )
    return mae, crps, wall_s


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for the routed column.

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
    """Score five protocols and write ``artifacts/m8/routed.csv``.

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
    raw = loader.load(args.config)
    _refuse_cutoff(raw)
    plan = loader.resolve(raw, smoke=False)
    _slice._require_m8(plan.paths.artifact_dir)
    bundle = _bench.load_data_bundle(plan)
    context = _bench.load_impute_context(plan, args.real_config)
    seq_len = int(bundle.windows.values_n.shape[TIME_AXIS])
    runner = _slice._build_runner(
        context,
        seq_len,
        int(plan.sample.k_samples),
    )
    protocols = plan.protocol_grid()
    rows = _all_rows(bundle, runner, plan, protocols)
    destination = _write_csv(plan.paths.artifact_dir / _CSV_NAME, rows)
    print("n_seeds=1")
    print(f"Wrote {destination}")
    return destination


def _refuse_cutoff(raw: dict) -> None:
    """Raise when the bench file contains ``long_gap``."""
    if "long_gap" not in raw:
        return
    routed_from_timefill(raw["long_gap"], _PROBE, _PROBE, _PROBE)
    raise ValueError("long_gap is present; this run only copies TimeFill")


def _all_rows(bundle, runner, plan, protocols) -> list[dict]:
    """Score every protocol. The routed row copies TimeFill."""
    rows: list[dict] = []
    for protocol in protocols:
        rows.extend(_protocol_rows(bundle, runner, plan, protocol))
    return rows


def _protocol_rows(bundle, runner, plan, protocol) -> list[dict]:
    """Score one protocol."""
    masks = _compose(bundle, plan, protocol)
    prepared = _slice._prepare(bundle, np.asarray(masks.m_artificial))
    _require_timefill(prepared)
    timed = (
        _time_diffuse(prepared, runner, int(plan.seeds.sample)),
        _time_linear(bundle, prepared),
    )
    return _rows_from_timed(plan, protocol, masks, prepared, timed)


def _rows_from_timed(plan, protocol, masks, prepared, timed) -> list[dict]:
    """Build the timefill, linear, and routed rows."""
    diffuse, linear_timed = timed
    (mean, samples), wall_tf = diffuse
    linear_mean, wall_lin = linear_timed
    point = str(plan.sample.point_estimate)
    artificial = masks.m_artificial
    tf_table = _metrics(prepared, (mean, samples), point, artificial)
    lin_table = _metrics(
        prepared,
        (linear_mean, point_fill_as_ensemble(linear_mean)),
        point,
        artificial,
    )
    copied = routed_from_timefill(None, tf_table.mae, tf_table.crps, wall_tf)
    n_targets = masks.n_target_cells()
    print(
        f"{protocol.name} mask_rate={protocol.mask_rate} "
        f"block_len={protocol.block_len} "
        f"timefill_s={wall_tf:.1f} linear_s={wall_lin:.1f}"
    )
    return [
        _row(
            protocol,
            POLICY_TIMEFILL,
            (tf_table.mae, tf_table.crps, wall_tf),
            plan.seeds,
            n_targets,
        ),
        _row(
            protocol,
            POLICY_LINEAR,
            (lin_table.mae, lin_table.crps, wall_lin),
            plan.seeds,
            n_targets,
        ),
        _row(protocol, _ROUTED, copied, plan.seeds, n_targets),
    ]


def _compose(bundle, plan, protocol):
    """Draw the artificial mask for one protocol and the first seed pair."""
    return compose_protocol_masks(
        ProtocolComposeRequest(
            protocol=protocol,
            windows=bundle.windows,
            key=jax.random.PRNGKey(int(plan.seeds.mask)),
        )
    )


def _require_timefill(prepared) -> None:
    """Require window 0 to select TimeFill when the cutoff is omitted."""
    _restorer, _truth, _skipped, _x_obs, m_eval, _native = prepared
    mask = np.asarray(m_eval[_FIRST_WINDOW])
    choice = choose_window(np.zeros_like(mask), mask, None)
    if choice != POLICY_TIMEFILL:
        raise RuntimeError(f"omitted cutoff selected {choice}")


def _time_diffuse(prepared, runner, sample_seed):
    """Time one reverse-SDE call, including the device wait."""
    def run():
        return _slice._diffuse(prepared, runner, sample_seed)
    return _elapsed(run)


def _time_linear(bundle, prepared):
    """Time one linear fill, including the device wait."""
    restorer, _truth, _skipped, x_obs, m_eval, _native = prepared
    observations = restorer.restore_windows(x_obs, m_eval)
    means = bundle.feature_means()

    def fill():
        return LinearImputer(means).impute(observations, m_eval)

    return _elapsed(fill)


def _elapsed(work):
    """Return ``(result, seconds)`` after JAX values are ready.

    Parameters
    ----------
    work : callable
        Zero-argument computation returning arrays.

    Returns
    -------
    tuple
        The computation result and the elapsed seconds.
    """
    started = time.perf_counter()
    result = work()
    for leaf in jax.tree_util.tree_leaves(result):
        leaf.block_until_ready()
    return result, time.perf_counter() - started


def _metrics(prepared, fill, point_estimate, artificial):
    """Score one fill in original units."""
    _restorer, truth, _skipped, _x_obs, _m_eval, native = prepared
    mean, samples = fill
    evaluator = ImputationEvaluator(point_estimate=str(point_estimate))
    mask = metric_observation_mask(native, jnp.asarray(artificial))
    return evaluator.compute(
        EvalTensors(truth=truth, mean=mean, samples=samples, mask=mask)
    )


def _row(protocol, method, scores, seeds, n_targets) -> dict:
    """One CSV row. ``scores`` is ``(mae, crps, wall_s)``."""
    mae, crps, wall_s = scores
    return {
        "method": method,
        "protocol": protocol.name,
        "mask_rate": _blank(protocol.mask_rate),
        "block_len": _blank(protocol.block_len),
        "mae": float(mae),
        "crps": float(crps),
        "wall_s": float(wall_s),
        "mask_seed": int(seeds.mask),
        "sample_seed": int(seeds.sample),
        "n_target_cells": int(n_targets),
    }


def _blank(value):
    """Return an empty CSV cell for ``None``."""
    if value is None:
        return ""
    return value


def _write_csv(path: Path, rows: list[dict]) -> Path:
    """Write the routed table. Caller has already scored every protocol."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return destination


if __name__ == "__main__":
    main()
