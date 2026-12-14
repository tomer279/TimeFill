"""Write corrected CRPS for the borderline TimeFill settings.

``gbm_resid`` is a fixed quantile grid, so its stored CRPS is the
reference and is not corrected. Output is
``artifacts/m9/cost/fair_crps.csv``.

Functions
---------
main
    Rerun the subset on MCAR 30% and block 8 and write the CSV.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# pylint: disable=wrong-import-position
import jax
import jax.numpy as jnp
import numpy as np

from scripts import m9_cost_curve as curve
from src.baselines.gbm import GbmImputer
from src.baselines.residual_bank import ResidualBankEnsemble
from src.data.schema import TIME_AXIS
from src.eval.m3_benchmark import _make_bench_impute_runner
from src.eval.m9_cost import refuse_cost_output, score_fill, select_cost_protocols
from src.eval.metrics import EvalTensors, empirical_crps_fair
from src.eval.split_pin import read_split_manifest

_DEFAULT_CONFIG = Path("configs") / "bench_m9.yaml"
_OUT = _REPO / "artifacts" / "m9" / "cost" / "fair_crps.csv"
_FAIR_PAIRS = ((8, 20), (20, 20), (8, 50))
_TIMEFILL = "timefill"
_GBM_RESID = "gbm_resid"
_MEDIAN = "median"
_MEAN = "mean"
_COLUMNS = (
    "protocol",
    "mask_rate",
    "block_len",
    "method",
    "k_samples",
    "solver_steps",
    "crps",
    "crps_fair",
)


def main(argv: list[str] | None = None) -> Path:
    """Rerun the fair subset and return the CSV path.

    Parameters
    ----------
    argv : list of str or None, optional
        Optional CLI arguments.

    Returns
    -------
    pathlib.Path
        ``artifacts/m9/cost/fair_crps.csv``.
    """
    args = _parse(argv)
    refuse_cost_output(_OUT.parent)
    _refuse_existing(_OUT, bool(args.overwrite))
    loaded = curve._load(args.config)
    bundle = curve._bundle(loaded["plan"], None)
    _write(_rows(loaded, bundle), _OUT)
    return _OUT


def _parse(argv: list[str] | None) -> argparse.Namespace:
    """Parse the config path and ``--overwrite``."""
    parser = argparse.ArgumentParser(description="Fair CRPS for a few settings")
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _refuse_existing(path: Path, overwrite: bool) -> None:
    """Raise when the fair CSV already exists."""
    if overwrite or not path.is_file():
        return
    raise FileExistsError(f"{path} exists; pass --overwrite")


def _rows(loaded: dict, bundle) -> list:
    """Score ``gbm_resid`` and the three TimeFill pairs on both protocols."""
    seq_len = int(bundle.windows.values_n.shape[TIME_AXIS])
    slots = _slots(loaded, seq_len)
    gbm, bank = _models(loaded)
    job = _job(bundle, gbm)
    protocols = select_cost_protocols(loaded["plan"].protocol_grid())
    rows: list = []
    for protocol in protocols:
        rows.extend(_protocol(job, protocol, slots, bank))
        _write(rows, _OUT)
    return rows


def _slots(loaded: dict, seq_len: int) -> dict:
    """One runner per fair pair. Contexts load once per step count."""
    contexts: dict = {}
    slots: dict = {}
    for k_samples, steps in _FAIR_PAIRS:
        if steps not in contexts:
            contexts[steps] = curve.load_impute_context(
                curve._plan_with_steps(loaded["plan"], steps),
                loaded["real_path"],
            )
        slots[(k_samples, steps)] = {
            "run": _make_bench_impute_runner(
                contexts[steps],
                seq_len,
                k_samples,
            ),
            "call": None,
            "compile_seconds": 0.0,
            "compile_reported": False,
        }
    return slots


def _models(loaded: dict) -> tuple:
    """Load the saved GBM and residual bank. Nothing is fit or written."""
    manifest = read_split_manifest(loaded["plan"].paths.checkpoint.parent)
    if manifest is None:
        raise ValueError("split manifest missing beside the checkpoint")
    root = curve._under_repo(loaded["raw"]["baselines"]["gbm"]["artifact_dir"])
    gbm = GbmImputer.load(root / curve._GBM_DIR, manifest)
    bank = ResidualBankEnsemble.load(root / curve._BANK_DIR, manifest, gbm)
    return gbm, bank


def _job(bundle, gbm) -> dict:
    """The pieces ``_draw`` and ``_gbm_row`` read."""
    return {
        "bundle": bundle,
        "n_windows": bundle.windows.n_windows(),
        "hardware": curve.hardware_note(),
        "full_test": False,
        "baselines": {
            "gbm": gbm,
            "gbm_fit": 0.0,
            "gbm_setting": curve._baseline_setting("gbm"),
        },
    }


def _protocol(job: dict, protocol, slots: dict, bank) -> list:
    """One protocol: stored ``gbm_resid``, then the three corrected rows."""
    drawn = curve._draw(job, protocol)
    point, _gbm_row = curve._gbm_row(job, protocol, drawn)
    rows = [_resid_row(protocol, drawn, point, bank)]
    rows.extend(_timefill(protocol, drawn, slots))
    return rows


def _resid_row(protocol, drawn: dict, point, bank) -> dict:
    """Stored CRPS for the quantile bank. ``crps_fair`` stays empty."""
    obs = np.asarray(drawn["observed"])
    mask = np.asarray(drawn["masks"].m_eval)
    samples = bank.sample(obs, mask)
    score = score_fill(
        drawn["truth"],
        point,
        samples,
        drawn["metric"],
        _MEAN,
    )
    setting = curve._baseline_setting(_GBM_RESID)
    knobs = (int(setting.k_samples), setting.solver_steps)
    print(f"{protocol.name} {_GBM_RESID} crps={score.crps:.6f}", flush=True)
    return _record(protocol, _GBM_RESID, knobs, score.crps, None)


def _timefill(protocol, drawn: dict, slots: dict) -> list:
    """Corrected CRPS for each fair pair. The stored CRPS is kept too."""
    batch = (
        drawn["masks"].x_obs_n,
        drawn["masks"].m_eval,
        jax.random.PRNGKey(curve._SAMPLE_SEED),
        drawn["masks"].m_native,
    )
    rows = []
    for k_samples, steps in _FAIR_PAIRS:
        mean, samples, seconds, _compile = curve._time_timefill(
            slots[(k_samples, steps)],
            batch,
            drawn["restorer"],
        )
        score = score_fill(
            drawn["truth"],
            mean,
            samples,
            drawn["metric"],
            _MEDIAN,
        )
        fair = _fair_value(drawn["truth"], samples, drawn["metric"])
        print(
            f"{protocol.name} {_TIMEFILL} K={k_samples} steps={steps} "
            f"{seconds:.1f}s crps={score.crps:.6f} fair={fair:.6f}",
            flush=True,
        )
        rows.append(
            _record(protocol, _TIMEFILL, (k_samples, steps), score.crps, fair)
        )
    return rows


def _fair_value(truth, samples, mask) -> float:
    """Return the distinct-draw CRPS for one TimeFill fill."""
    tensors = EvalTensors(
        truth=jnp.asarray(truth),
        mean=jnp.asarray(truth),
        samples=jnp.asarray(samples),
        mask=jnp.asarray(mask),
    )
    return float(empirical_crps_fair(tensors))


def _record(protocol, method: str, knobs: tuple, crps: float, fair) -> dict:
    """One CSV row. ``fair`` is ``None`` for ``gbm_resid``."""
    k_samples, steps = knobs
    return {
        "protocol": protocol.name,
        "mask_rate": protocol.mask_rate,
        "block_len": protocol.block_len,
        "method": method,
        "k_samples": k_samples,
        "solver_steps": steps,
        "crps": crps,
        "crps_fair": fair,
    }


def _write(rows: list, path: Path) -> None:
    """Write the fair CSV, replacing any previous file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
