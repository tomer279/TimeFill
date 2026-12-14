"""TimeFill cost curve on the Beijing test split.

Varies ``K`` and solver steps at the call site. Writes
``artifacts/m9/cost/cost_curve.csv`` and ``cost_curve.png``.
Does not refit baselines and does not write the bench artifact dir.

Functions
---------
parse_args
    CLI for the bench config, ``--overwrite``, and ``--max-windows``.
main
    Load the M7.5 checkpoint, time the grid, and write both files.
hardware_note
    CPU model, JAX backend, and GPU name.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# pylint: disable=wrong-import-position
import jax
import jax.numpy as jnp
import numpy as np

from scripts.run_m3_benchmark import (
    BenchM3ConfigLoader,
    BenchM3Plan,
    BenchRunKnobs,
    SampleKnobs,
    load_data_bundle,
    load_impute_context,
    resolve_real_config_path,
)
from src.baselines.gbm import GbmImputer
from src.baselines.linear import LinearImputer
from src.baselines.residual_bank import ResidualBankEnsemble
from src.data.schema import TIME_AXIS
from src.eval.m2_val_impute import OriginalScaleRestorer
from src.eval.m3_benchmark import _make_bench_impute_runner
from src.eval.m3_data import ProtocolComposeRequest, compose_protocol_masks
from src.eval.m3_panels import point_fill_as_ensemble
from src.eval.m9_cost import (
    CostClock,
    assert_matches_bench,
    assert_row_matches_bench,
    beating_on_both,
    cheapest_beating,
    cost_settings,
    refuse_cost_output,
    refuse_nonempty_artifact_dir,
    require_hardware,
    score_fill,
    select_cost_protocols,
    write_cost_csv,
    write_cost_figure,
)
from src.eval.split_pin import read_split_manifest

_DEFAULT_CONFIG = _REPO / "configs" / "bench_m9.yaml"
_OUT_DIR = _REPO / "artifacts" / "m9" / "cost"
_CSV_NAME = "cost_curve.csv"
_FAILED_CSV = "cost_curve.FAILED.csv"
_FIG_NAME = "cost_curve.png"
_REFERENCE_K = 50
_REFERENCE_STEPS = 100
_META_NAME = "fit_meta.json"
_GBM_DIR = "gbm"
_BANK_DIR = "gbm_resid"
_MASK_SEED = 0
_SAMPLE_SEED = 1
_MEDIAN = "median"
_MEAN = "mean"
_COMPILE_SECONDS = 0.0
_LINEAR_FIT = 0.0
_FULL_WINDOWS = 1094
_GPU_NONE = "none"
_CPU_KEY_PATH = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
_CPU_VALUE = "ProcessorNameString"
_BENCH_HINT = (
    "py -3 scripts/run_m3_benchmark.py --config configs/bench_m9.yaml"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the cost-curve CLI.

    Parameters
    ----------
    argv : list of str or None, optional
        Arguments, or ``None`` for ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        ``config``, ``overwrite``, and ``max_windows``.
    """
    parser = argparse.ArgumentParser(
        description="TimeFill K x solver-step cost curve",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG,
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)
    return parser.parse_args(argv)


def hardware_note() -> dict:
    """Return the CPU model, JAX backend, and GPU name.

    Returns
    -------
    dict
        ``cpu_model``, ``jax_backend``, and ``gpu`` (``none`` on CPU).
    """
    cpu = _cpu_model()
    devices = [str(device) for device in jax.devices()]
    gpu_devices = [name for name in devices if "cpu" not in name.lower()]
    gpu = _GPU_NONE if not gpu_devices else ",".join(gpu_devices)
    note = {
        "jax_backend": str(jax.default_backend()),
        "cpu_model": cpu,
        "gpu": gpu,
    }
    require_hardware(note)
    return note


def main(argv: list[str] | None = None) -> Path:
    """Run the cost curve and return the CSV path.

    Parameters
    ----------
    argv : list of str or None, optional
        Optional CLI arguments.

    Returns
    -------
    pathlib.Path
        ``artifacts/m9/cost/cost_curve.csv``.
    """
    args = parse_args(argv)
    refuse_cost_output(_OUT_DIR)
    refuse_nonempty_artifact_dir(_OUT_DIR, bool(args.overwrite))
    png = _OUT_DIR / _FIG_NAME
    if png.is_file():
        png.unlink()
    rows = _collect(args)
    csv_path = write_cost_csv(tuple(rows), _OUT_DIR / _CSV_NAME)
    write_cost_figure(tuple(rows), _OUT_DIR / _FIG_NAME)
    _print_winners(rows)
    if rows and bool(rows[0]["full_test"]):
        try:
            assert_matches_bench(tuple(rows))
        except ValueError:
            _mark_failed(csv_path)
            raise
    return csv_path


def _collect(args: argparse.Namespace) -> list:
    """Time every setting on both protocols."""
    loaded = _load(args.config)
    bundle = _bundle(loaded["plan"], args.max_windows)
    job = _job(loaded, bundle)
    rows: list = []
    csv_path = _OUT_DIR / _CSV_NAME
    for protocol in job["protocols"]:
        for row in _protocol_rows(job, protocol):
            rows.append(row)
            write_cost_csv(tuple(rows), csv_path)
            if not job["full_test"]:
                continue
            try:
                assert_row_matches_bench(row)
            except ValueError:
                _mark_failed(csv_path)
                raise
    return rows


def _load(config_path: Path) -> dict:
    """Return the bench plan, raw YAML, and real-config path."""
    path = config_path if config_path.is_absolute() else _REPO / config_path
    loader = BenchM3ConfigLoader(_REPO)
    raw = loader.load(path)
    plan = loader.resolve(raw, smoke=False)
    real_path = resolve_real_config_path(raw, None, _REPO)
    return {"plan": plan, "raw": raw, "real_path": real_path}


def _bundle(plan, max_windows: int | None):
    """Load the test split, then apply the CLI window cap."""
    bundle = load_data_bundle(plan)
    if max_windows is None:
        return bundle
    return replace(bundle, windows=bundle.windows.truncate(int(max_windows)))


def _job(loaded: dict, bundle) -> dict:
    """Runners, baselines, and the hardware note for the loop."""
    seq_len = int(bundle.windows.values_n.shape[TIME_AXIS])
    n_windows = bundle.windows.n_windows()
    return {
        "bundle": bundle,
        "slots": _slots(loaded["plan"], loaded["real_path"], seq_len),
        "baselines": _baselines(loaded, bundle.scaler),
        "protocols": select_cost_protocols(loaded["plan"].protocol_grid()),
        "n_windows": n_windows,
        "hardware": hardware_note(),
        "full_test": n_windows == _FULL_WINDOWS,
        "timefill": _reference_first(tuple(
            setting for setting in cost_settings() if setting.is_timefill()
        )),
    }


def _slots(plan, real_path: Path, seq_len: int) -> dict:
    """One compiled runner per ``(K, steps)``. Contexts load per step count."""
    contexts: dict = {}
    slots: dict = {}
    for setting in cost_settings():
        if not setting.is_timefill():
            continue
        steps = int(setting.solver_steps)
        if steps not in contexts:
            contexts[steps] = load_impute_context(
                _plan_with_steps(plan, steps),
                real_path,
            )
        slots[(int(setting.k_samples), steps)] = {
            "run": _make_bench_impute_runner(
                contexts[steps],
                seq_len,
                int(setting.k_samples),
            ),
            "call": None,
            "compile_seconds": _COMPILE_SECONDS,
            "compile_reported": False,
        }
    return slots


def _plan_with_steps(plan, steps: int) -> BenchM3Plan:
    """Copy ``plan`` with a different solver step count."""
    sample = SampleKnobs(
        k_samples=int(plan.sample.k_samples),
        solver_steps=int(steps),
        diffusion_impl=str(plan.sample.diffusion_impl),
        point_estimate=str(plan.sample.point_estimate),
    )
    knobs = BenchRunKnobs(
        sample=sample,
        seeds=plan.seeds,
        selection=plan.selection,
        seed_pairs=plan.seed_pairs,
    )
    return BenchM3Plan(plan.paths, knobs, plan.protocols_cfg)


def _baselines(loaded: dict, scaler) -> dict:
    """Load saved GBM and ``gbm_resid``. A missing file raises."""
    manifest = read_split_manifest(loaded["plan"].paths.checkpoint.parent)
    if manifest is None:
        raise ValueError("split manifest missing beside the checkpoint")
    root = _under_repo(loaded["raw"]["baselines"]["gbm"]["artifact_dir"])
    gbm_dir = root / _GBM_DIR
    bank_dir = root / _BANK_DIR
    _require_saved(gbm_dir)
    _require_saved(bank_dir)
    gbm = GbmImputer.load(gbm_dir, manifest)
    gbm_fit = _gbm_fit_seconds(gbm)
    bank_only = _time_bank_fit(loaded, gbm, scaler)
    print(
        f"gbm_resid fit {gbm_fit + bank_only:.1f}s "
        f"(gbm {gbm_fit:.1f}s + bank {bank_only:.1f}s, bank not saved)"
    )
    return {
        "gbm": gbm,
        "bank": ResidualBankEnsemble.load(bank_dir, manifest, gbm),
        "gbm_fit": gbm_fit,
        "bank_fit": gbm_fit + bank_only,
        "linear": _baseline_setting("linear"),
        "gbm_setting": _baseline_setting("gbm"),
        "bank_setting": _baseline_setting("gbm_resid"),
    }


def _baseline_setting(method: str):
    """Return the one non-TimeFill setting with this method name."""
    found = [
        setting
        for setting in cost_settings()
        if setting.method == method
    ]
    return found[0]


def _require_saved(path: Path) -> None:
    """Raise with the bench command when ``fit_meta.json`` is absent."""
    if (path / _META_NAME).is_file():
        return
    raise FileNotFoundError(
        f"missing baseline artifact {path}. Fit it with {_BENCH_HINT}"
    )


def _gbm_fit_seconds(model) -> float:
    """Read ``fit_seconds`` from the GBM meta the loader just checked."""
    payload = json.loads(Path(model.fit_meta_path()).read_text(encoding="utf-8"))
    return float(payload["fit_seconds"])


def _time_bank_fit(loaded: dict, gbm, scaler) -> float:
    """Time a val-split bank fit in memory. Nothing is written."""
    from src.baselines.residual_bank import ResidualBankConfig, ResidualWindows
    from src.data.real import load_processed_dataset

    plan = loaded["plan"]
    dataset, split = load_processed_dataset(plan.paths.processed_dir)
    rows = np.asarray(split.val_idx, dtype=np.int64)
    windows = ResidualWindows(
        values=np.asarray(dataset.values[rows], dtype=np.float32),
        m_native=np.asarray(dataset.native_masks[rows], dtype=np.float32),
        row_index=rows,
        processed_dir=plan.paths.processed_dir,
        checkpoint_dir=plan.paths.checkpoint.parent,
    )
    bank = ResidualBankEnsemble(gbm)
    started = time.perf_counter()
    bank.fit(
        windows,
        scaler,
        ResidualBankConfig.from_mapping(loaded["raw"]["baselines"]["resid_bank"]),
    )
    return time.perf_counter() - started


def _under_repo(path_str: str) -> Path:
    """Resolve a repo-relative path."""
    path = Path(path_str)
    if path.is_absolute():
        return path
    return _REPO / path


def _reference_first(settings: tuple) -> tuple:
    """Put ``(K=50, 100 steps)`` first so a bad sampler fails early."""
    reference = (_REFERENCE_K, _REFERENCE_STEPS)

    def later(setting) -> bool:
        pair = (int(setting.k_samples), int(setting.solver_steps))
        return pair != reference

    return tuple(sorted(settings, key=later))


def _mark_failed(csv_path: Path) -> None:
    """Rename a bad full-run CSV so it is not the file WP7 quotes."""
    failed = csv_path.with_name(_FAILED_CSV)
    if failed.is_file():
        failed.unlink()
    if csv_path.is_file():
        csv_path.replace(failed)
    png = csv_path.with_name(_FIG_NAME)
    if png.is_file():
        png.unlink()


def _protocol_rows(job: dict, protocol):
    """Time baselines, then ``(50, 100)``, then the rest of the grid."""
    drawn = _draw(job, protocol)
    yield from _baseline_rows(job, protocol, drawn)
    yield from _timefill_rows(job, protocol, drawn)


def _draw(job: dict, protocol) -> dict:
    """Draw one mask and restore truth and context to original units."""
    masks = compose_protocol_masks(
        ProtocolComposeRequest(
            protocol=protocol,
            windows=job["bundle"].windows,
            key=jax.random.PRNGKey(_MASK_SEED),
        )
    )
    restorer = OriginalScaleRestorer(job["bundle"].scaler)
    truth = restorer.restore_windows(
        job["bundle"].windows.values_n,
        masks.m_native,
    )
    observed = restorer.restore_windows(masks.x_obs_n, masks.m_eval)
    return {
        "masks": masks,
        "restorer": restorer,
        "truth": truth,
        "observed": observed,
        "metric": masks.metric_mask(),
        "n_targets": masks.n_target_cells(),
        "n_windows": job["n_windows"],
        "hardware": job["hardware"],
        "full_test": job["full_test"],
    }


def _timefill_rows(job: dict, protocol, drawn: dict) -> list:
    """Time each ``(K, steps)`` pair. Compile once, then both protocols."""
    key = jax.random.PRNGKey(_SAMPLE_SEED)
    batch = (
        drawn["masks"].x_obs_n,
        drawn["masks"].m_eval,
        key,
        drawn["masks"].m_native,
    )
    for setting in job["timefill"]:
        slot = job["slots"][(int(setting.k_samples), int(setting.solver_steps))]
        mean, samples, impute_s, compile_s = _time_timefill(
            slot,
            batch,
            drawn["restorer"],
        )
        print(
            f"{protocol.name} {setting.method} "
            f"K={setting.k_samples} steps={setting.solver_steps} "
            f"{impute_s:.1f}s"
        )
        yield _scored_row(
            protocol,
            setting,
            drawn,
            (mean, samples),
            (impute_s, compile_s, None),
        )


def _baseline_rows(job: dict, protocol, drawn: dict):
    """Time linear, GBM, and ``gbm_resid`` on the original-unit context."""
    yield _linear_row(job, protocol, drawn)
    point, row = _gbm_row(job, protocol, drawn)
    yield row
    yield _bank_row(job, protocol, drawn, point)


def _linear_row(job: dict, protocol, drawn: dict) -> dict:
    """Time one linear fill. Fit time is 0."""
    def fill():
        return LinearImputer(job["bundle"].feature_means()).impute(
            drawn["observed"],
            drawn["masks"].m_eval,
        )

    point, seconds = _elapsed(fill)
    samples = point_fill_as_ensemble(point)
    return _scored_row(
        protocol,
        job["baselines"]["linear"],
        drawn,
        (point, samples),
        (seconds, _COMPILE_SECONDS, _LINEAR_FIT),
    )


def _gbm_row(job: dict, protocol, drawn: dict) -> tuple:
    """Time one GBM fill. Fit time is the saved meta value."""
    obs = np.asarray(drawn["observed"])
    mask = np.asarray(drawn["masks"].m_eval)

    def fill():
        return job["baselines"]["gbm"].impute(obs, mask)

    point, seconds = _elapsed(fill)
    samples = point_fill_as_ensemble(jnp.asarray(point))
    row = _scored_row(
        protocol,
        job["baselines"]["gbm_setting"],
        drawn,
        (jnp.asarray(point), samples),
        (seconds, _COMPILE_SECONDS, job["baselines"]["gbm_fit"]),
    )
    return point, row


def _bank_row(job: dict, protocol, drawn: dict, point) -> dict:
    """Time ``sample`` only. MAE reuses the GBM point, outside the clock."""
    obs = np.asarray(drawn["observed"])
    mask = np.asarray(drawn["masks"].m_eval)

    def fill():
        return job["baselines"]["bank"].sample(obs, mask)

    samples, seconds = _elapsed(fill)
    return _scored_row(
        protocol,
        job["baselines"]["bank_setting"],
        drawn,
        (point, samples),
        (seconds, _COMPILE_SECONDS, job["baselines"]["bank_fit"]),
    )


def _scored_row(protocol, setting, drawn, fill, timing) -> dict:
    """Score outside the clock and build one CSV row."""
    point, samples = fill
    impute_s, compile_s, fit_s = timing
    estimate = _MEDIAN if setting.is_timefill() else _MEAN
    score = score_fill(
        drawn["truth"],
        point,
        samples,
        drawn["metric"],
        estimate,
    )
    clock = CostClock(float(impute_s), float(compile_s), drawn["n_windows"])
    note = dict(drawn["hardware"])
    note["fit_seconds"] = fit_s
    note["full_test"] = drawn["full_test"]
    note["n_target_cells"] = drawn["n_targets"]
    row = _result_row(protocol, setting, score, clock, note)
    return row


def _result_row(protocol, setting, score, clock, note: dict) -> dict:
    """One locked CSV row."""
    fields = protocol.table_fields()
    return {
        "protocol": protocol.name,
        "mask_rate": fields["mask_rate"],
        "block_len": fields["block_len"],
        "method": setting.method,
        "k_samples": int(setting.k_samples),
        "solver_steps": setting.solver_steps,
        "mae": score.mae,
        "crps": score.crps,
        "coverage_90": score.coverage_90,
        "n_windows": clock.n_windows,
        "n_target_cells": note["n_target_cells"],
        "impute_seconds": clock.impute_seconds,
        "seconds_per_window": clock.per_window(),
        "compile_seconds": clock.compile_seconds,
        "fit_seconds": note["fit_seconds"],
        "mask_seed": _MASK_SEED,
        "sample_seed": _SAMPLE_SEED,
        "full_test": note["full_test"],
        "jax_backend": note["jax_backend"],
        "cpu_model": note["cpu_model"],
        "gpu": note["gpu"],
    }


def _time_timefill(slot: dict, batch: tuple, restorer):
    """Compile on the first call, then time one steady solve plus restore."""
    if slot["call"] is None:
        compiled = _compile(slot["run"], batch)
        if compiled is None:
            return _time_twice(slot, batch, restorer)
        slot["call"] = compiled[0]
        slot["compile_seconds"] = compiled[1]

    def work():
        return _solve_and_restore(slot["call"], batch, restorer)

    (mean, samples), seconds = _elapsed(work)
    return mean, samples, seconds, _compile_column(slot)


def _time_twice(slot: dict, batch: tuple, restorer):
    """Warm up once when ``lower`` is missing. Record the second call."""
    def work():
        return _solve_and_restore(slot["run"], batch, restorer)

    _first, first_s = _elapsed(work)
    (mean, samples), second_s = _elapsed(work)
    del _first
    slot["call"] = slot["run"]
    slot["compile_seconds"] = max(0.0, first_s - second_s)
    return mean, samples, second_s, _compile_column(slot)


def _compile_column(slot: dict) -> float:
    """Return compile time once. Later protocols store 0."""
    if slot["compile_reported"]:
        return _COMPILE_SECONDS
    slot["compile_reported"] = True
    return float(slot["compile_seconds"])


def _cpu_model() -> str:
    """Return the Windows processor name, else the platform string."""
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                _CPU_KEY_PATH,
            ) as key:
                name, _kind = winreg.QueryValueEx(key, _CPU_VALUE)
        except OSError:
            name = ""
        text = str(name).strip()
        if text != "":
            return text
    cpu = platform.processor()
    if cpu == "":
        cpu = platform.uname().processor
    if cpu == "":
        cpu = platform.machine()
    return cpu


def _compile(run, batch: tuple):
    """Return ``(executable, seconds)``, or ``None`` when ``lower`` is absent."""
    lower = getattr(run, "lower", None)
    if not callable(lower):
        return None
    obs, mask, key, _native = batch
    started = time.perf_counter()
    try:
        compiled = lower(obs, mask, key).compile()
    except (AttributeError, TypeError):
        return None
    return compiled, time.perf_counter() - started


def _solve_and_restore(call, batch: tuple, restorer):
    """Run one solve, wait, and restore the samples to original units."""
    obs, mask, key, native = batch
    samples_n, mean_n, quantiles = call(obs, mask, key)
    _ready((samples_n, mean_n, quantiles))
    return restorer.restore_mean_from_samples(samples_n, native)


def _elapsed(work):
    """Return ``(result, seconds)`` after device values are ready."""
    started = time.perf_counter()
    result = work()
    _ready(result)
    return result, time.perf_counter() - started


def _ready(tree) -> None:
    """Block until each JAX leaf is computed. NumPy leaves are skipped."""
    for leaf in jax.tree_util.tree_leaves(tree):
        ready = getattr(leaf, "block_until_ready", None)
        if ready is not None:
            ready()


def _print_winners(rows: list) -> None:
    """Print the per-protocol winner and the shared pair."""
    table = tuple(rows)
    for protocol in _unique_protocols(table):
        winner = cheapest_beating(table, protocol)
        if winner is None:
            print(f"{protocol.name}: no TimeFill CRPS win")
            continue
        print(
            f"{protocol.name}: K={winner['k_samples']} "
            f"steps={winner['solver_steps']}"
        )
    shared = beating_on_both(table)
    if shared is None:
        print("no single pair beats gbm_resid on both protocols")
        return
    print(
        f"both: K={shared['k_samples']} steps={shared['solver_steps']}"
    )


def _unique_protocols(rows: tuple):
    """Rebuild the protocol keys present in ``rows``."""
    from src.eval.m3_table import ProtocolKey

    found = []
    seen = set()
    for row in rows:
        identity = (row["protocol"], row["mask_rate"], row["block_len"])
        if identity in seen:
            continue
        seen.add(identity)
        found.append(
            ProtocolKey(
                name=str(row["protocol"]),
                mask_rate=row["mask_rate"],
                block_len=row["block_len"],
            )
        )
    return tuple(found)


if __name__ == "__main__":
    main()
