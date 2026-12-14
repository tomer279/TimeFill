"""Cost-curve grid, clocks, scores, and the CSV / figure writers.

Classes
-------
CostSetting
    One method and its ``K`` / solver-step pair.
CostClock
    Impute time, compile time, and the per-window quotient.
FillScore
    MAE, CRPS, and coverage_90 for one fill.

Functions
---------
cost_settings
    TimeFill grid plus linear, GBM, and ``gbm_resid``.
select_cost_protocols
    Keep MCAR 30% and block length 8.
score_fill
    Score one fill with ``ImputationEvaluator``.
cheapest_beating
    Fastest TimeFill row that strictly beats ``gbm_resid`` on CRPS.
beating_on_both
    The pair that beats ``gbm_resid`` on both protocols at the lowest
    total seconds.
assert_matches_bench
    Fail a full run whose claim rows differ from the M9 bench.
assert_row_matches_bench
    Fail one claim row as soon as it is written.
write_cost_csv
    Write the locked cost-curve columns.
write_cost_figure
    CRPS against seconds per window, log x-axis, two panels.
refuse_cost_output
    Accept only ``artifacts/m9/cost``.
refuse_nonempty_artifact_dir
    Refuse a nonempty directory unless ``overwrite`` is set.
require_hardware
    Reject a blank CPU model.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from src.eval.m3_table import ProtocolKey
from src.eval.metrics import EvalTensors, ImputationEvaluator

_TIMEFILL = "timefill"
_LINEAR = "linear"
_GBM = "gbm"
_GBM_RESID = "gbm_resid"
_MCAR_NAME = "mcar"
_BLOCK_NAME = "block"
_MCAR_RATE = 0.30
_BLOCK_LEN = 8
_K_VALUES = (8, 20, 50)
_STEP_VALUES = (20, 50, 100)
_BASELINE_K = 1
_RESID_K = 50
_N_PANELS = 2
_PANEL_NAMES = (_MCAR_NAME, _BLOCK_NAME)
_PANEL_TITLES = ("MCAR 30%", "block 8")
_X_LABEL = "seconds per window"
_Y_LABEL = "CRPS"
_LOG_SCALE = "log"
_TIMEFILL_COLOR = "C0"
_RESID_COLOR = "C3"
_DASHED = "--"
_BASELINE_STYLE = {
    _LINEAR: ("s", "black"),
    _GBM: ("D", "0.45"),
    _GBM_RESID: ("X", _RESID_COLOR),
}
_MEDIAN = "median"
_MEAN = "mean"
_METRIC_NAMES = ("mae", "crps", "coverage_90")
_COST_DIR = "artifacts/m9/cost"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_CPU_KEY = "cpu_model"
_CLAIM_TOL = 1e-3
_CLAIM_ID = (
    "protocol",
    "mask_rate",
    "block_len",
    "method",
    "k_samples",
    "solver_steps",
)
_CLAIM_CELLS = "n_target_cells"
_BENCH_CLAIM = (
    {
        "protocol": _MCAR_NAME,
        "mask_rate": _MCAR_RATE,
        "block_len": None,
        "method": _TIMEFILL,
        "k_samples": 50,
        "solver_steps": 100,
        "check": {
            "mae": 26.039127349853516,
            "crps": 19.420501708984375,
            "coverage_90": 0.8991422057151794,
            "n_target_cells": 122_172,
        },
    },
    {
        "protocol": _MCAR_NAME,
        "mask_rate": _MCAR_RATE,
        "block_len": None,
        "method": _GBM_RESID,
        "k_samples": 50,
        "solver_steps": None,
        "check": {
            "mae": 29.869094848632812,
            "crps": 23.05790138244629,
            "n_target_cells": 122_172,
        },
    },
    {
        "protocol": _BLOCK_NAME,
        "mask_rate": None,
        "block_len": _BLOCK_LEN,
        "method": _TIMEFILL,
        "k_samples": 50,
        "solver_steps": 100,
        "check": {
            "mae": 41.78599166870117,
            "crps": 30.618745803833008,
            "coverage_90": 0.8781355023384094,
            "n_target_cells": 50_909,
        },
    },
    {
        "protocol": _BLOCK_NAME,
        "mask_rate": None,
        "block_len": _BLOCK_LEN,
        "method": _GBM_RESID,
        "k_samples": 50,
        "solver_steps": None,
        "check": {
            "mae": 50.360477447509766,
            "crps": 37.82014083862305,
            "n_target_cells": 50_909,
        },
    },
)

_COST_COLUMNS = (
    "protocol",
    "mask_rate",
    "block_len",
    "method",
    "k_samples",
    "solver_steps",
    "mae",
    "crps",
    "coverage_90",
    "n_windows",
    "n_target_cells",
    "impute_seconds",
    "seconds_per_window",
    "compile_seconds",
    "fit_seconds",
    "mask_seed",
    "sample_seed",
    "full_test",
    "jax_backend",
    "cpu_model",
    "gpu",
)


@dataclass(frozen=True)
class CostSetting:
    """One cost-curve method and the knobs that define it.

    Public methods
    --------------
    is_timefill
        Whether this row is the diffusion sampler.
    work_units
        ``K * steps`` for TimeFill, otherwise 0.

    Instance variables
    ------------------
    method : str
        ``timefill``, ``linear``, ``gbm``, or ``gbm_resid``.
    k_samples : int
        Posterior or residual sample count.
    solver_steps : int or None
        Euler steps. Baselines have none.
    """

    method: str
    k_samples: int
    solver_steps: int | None

    def is_timefill(self) -> bool:
        """Return whether this setting is the TimeFill sampler."""
        return self.method == _TIMEFILL

    def work_units(self) -> int:
        """Return ``K * steps``, or 0 when there is no solver."""
        if self.solver_steps is None:
            return 0
        return int(self.k_samples) * int(self.solver_steps)


@dataclass(frozen=True)
class CostClock:
    """Wall time for one impute, with compile kept out of the quotient.

    Public methods
    --------------
    per_window
        Impute seconds divided by the window count.
    as_dict
        The three stored fields.

    Instance variables
    ------------------
    impute_seconds : float
        Steady impute time, compile excluded.
    compile_seconds : float
        Compile time for this shape. Not part of ``per_window``.
    n_windows : int
        Windows in the timed batch.
    """

    impute_seconds: float
    compile_seconds: float
    n_windows: int

    def per_window(self) -> float:
        """Return impute seconds per window."""
        return float(self.impute_seconds) / float(self.n_windows)

    def as_dict(self) -> dict:
        """Return the clock fields."""
        return {
            "impute_seconds": float(self.impute_seconds),
            "compile_seconds": float(self.compile_seconds),
            "n_windows": int(self.n_windows),
        }


@dataclass(frozen=True)
class FillScore:
    """MAE, CRPS, and 90% coverage for one method on one protocol.

    Public methods
    --------------
    as_dict
        The three metrics.
    metric_names
        Column names in CSV order.

    Instance variables
    ------------------
    mae : float
        Masked MAE. TimeFill uses the sample median.
    crps : float
        Empirical CRPS on the sample axis.
    coverage_90 : float
        Fraction of target cells inside the central 90% interval.
    """

    mae: float
    crps: float
    coverage_90: float

    def as_dict(self) -> dict:
        """Return the three metrics."""
        return {
            "mae": float(self.mae),
            "crps": float(self.crps),
            "coverage_90": float(self.coverage_90),
        }

    def metric_names(self) -> tuple[str, ...]:
        """Return the metric column names."""
        return _METRIC_NAMES


def cost_settings() -> tuple[CostSetting, ...]:
    """Return the TimeFill grid and the three baseline settings.

    Returns
    -------
    tuple of CostSetting
        Nine TimeFill pairs, then linear, GBM, and ``gbm_resid``.
    """
    timefill = [
        CostSetting(_TIMEFILL, int(k_samples), int(steps))
        for k_samples in _K_VALUES
        for steps in _STEP_VALUES
    ]
    baselines = (
        CostSetting(_LINEAR, _BASELINE_K, None),
        CostSetting(_GBM, _BASELINE_K, None),
        CostSetting(_GBM_RESID, _RESID_K, None),
    )
    return tuple(timefill) + baselines


def select_cost_protocols(
        protocols: tuple[ProtocolKey, ...],
) -> tuple[ProtocolKey, ...]:
    """Keep MCAR 30% and block length 8.

    Parameters
    ----------
    protocols : tuple of ProtocolKey
        A bench protocol grid.

    Returns
    -------
    tuple of ProtocolKey
        The two cost-curve protocols, in the input order.
    """
    kept = [
        protocol
        for protocol in protocols
        if _is_cost_protocol(protocol)
    ]
    return tuple(kept)


def score_fill(truth, mean, samples, mask, point_estimate: str) -> FillScore:
    """Score one fill on the cells where ``mask`` is 0.

    Parameters
    ----------
    truth, mean, samples, mask : array
        ``EvalTensors`` layout. ``samples`` is ``(B, K, T, F)``.
    point_estimate : str
        ``median`` for TimeFill MAE, ``mean`` for a baseline point fill.

    Returns
    -------
    FillScore
        MAE, CRPS, and coverage_90.
    """
    import jax.numpy as jnp

    # shortcut: self-pairs inflate small-K CRPS. Corrected scores for
    # the borderline pairs are in artifacts/m9/cost/fair_crps.csv.
    # gbm_resid is a quantile grid, so that file leaves its CRPS stored.
    table = ImputationEvaluator(point_estimate=str(point_estimate)).compute(
        EvalTensors(
            truth=jnp.asarray(truth),
            mean=jnp.asarray(mean),
            samples=jnp.asarray(samples),
            mask=jnp.asarray(mask),
        )
    )
    return FillScore(
        mae=float(table.mae),
        crps=float(table.crps),
        coverage_90=float(table.coverage_90),
    )


def cheapest_beating(
        rows: tuple[dict, ...],
        protocol: ProtocolKey,
) -> dict | None:
    """Return the fastest TimeFill row that strictly beats ``gbm_resid``.

    Parameters
    ----------
    rows : tuple of dict
        Cost rows. Several protocols may be mixed.
    protocol : ProtocolKey
        Protocol to rank.

    Returns
    -------
    dict or None
        The winning row, or ``None`` when every TimeFill CRPS is at
        least the ``gbm_resid`` CRPS.
    """
    matched = [row for row in rows if _same_protocol(row, protocol)]
    resid = [row for row in matched if row["method"] == _GBM_RESID]
    if not resid:
        return None
    resid_crps = float(resid[0]["crps"])
    winners = [
        row
        for row in matched
        if row["method"] == _TIMEFILL and float(row["crps"]) < resid_crps
    ]
    if not winners:
        return None
    return min(winners, key=_speed_key)


def beating_on_both(rows: tuple[dict, ...]) -> dict | None:
    """Pick the pair that beats ``gbm_resid`` on both protocols.

    The score is the sum of seconds per window. Equal totals use the
    smaller ``K * steps``, then the smaller ``K``.

    Parameters
    ----------
    rows : tuple of dict
        Rows for both cost protocols.

    Returns
    -------
    dict or None
        One winning row, or ``None`` when no pair wins on both.
    """
    protocols = _protocols_in(rows)
    if len(protocols) != _N_PANELS:
        return None
    grouped: dict[tuple, list] = {}
    for row in rows:
        if row["method"] != _TIMEFILL:
            continue
        grouped.setdefault(_knobs(row), []).append(row)
    winners = [
        group
        for group in grouped.values()
        if _beats_both(group, rows, protocols)
    ]
    if not winners:
        return None
    return min(winners, key=_sum_key)[0]


def assert_matches_bench(rows: tuple[dict, ...]) -> None:
    """Raise when the K=50, 100-step rows differ from the M9 bench.

    Parameters
    ----------
    rows : tuple of dict
        Cost rows from a full test-split run.

    Raises
    ------
    ValueError
        When a claim row is missing or a metric is outside 1e-3.
    """
    for spec in _BENCH_CLAIM:
        found = _claim_row(rows, spec)
        _claim_close(found, spec)


def assert_row_matches_bench(row: dict) -> None:
    """Raise when ``row`` is a bench claim and misses the bench value.

    Parameters
    ----------
    row : dict
        One cost row. Other rows return without checking.

    Raises
    ------
    ValueError
        When a claim metric is outside 1e-3, or the cell count differs.
    """
    for spec in _BENCH_CLAIM:
        if all(row.get(key) == spec[key] for key in _CLAIM_ID):
            _claim_close(row, spec)
            return


def write_cost_csv(rows: tuple[dict, ...], path: Path) -> Path:
    """Write cost rows with the locked column order.

    Parameters
    ----------
    rows : tuple of dict
        One dict per method and protocol.
    path : pathlib.Path
        Destination CSV.

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return destination


def write_cost_figure(rows: tuple[dict, ...], path: Path) -> Path:
    """Plot CRPS against seconds per window on two log-x panels.

    Parameters
    ----------
    rows : tuple of dict
        Rows with ``protocol``, ``seconds_per_window``, and ``crps``.
    path : pathlib.Path
        Destination PNG.

    Returns
    -------
    pathlib.Path
        ``path`` after ``save_figure``.
    """
    import matplotlib.pyplot as plt

    from src.plot_io import save_figure

    fig, axes = plt.subplots(1, _N_PANELS)
    for axis, name, title in zip(axes, _PANEL_NAMES, _PANEL_TITLES):
        _draw_panel(axis, rows, name, title)
    return save_figure(fig, path)


def refuse_cost_output(path: Path) -> None:
    """Raise unless ``path`` resolves to ``artifacts/m9/cost``.

    Parameters
    ----------
    path : pathlib.Path
        Intended output directory.

    Raises
    ------
    ValueError
        When the resolved path is not the cost directory.
    """
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(_REPO_ROOT)
    except ValueError as exc:
        raise ValueError(
            f"cost output must be {_COST_DIR}, got {path}"
        ) from exc
    if relative.as_posix() != _COST_DIR:
        raise ValueError(
            f"cost output must be {_COST_DIR}, got {relative.as_posix()}"
        )


def refuse_nonempty_artifact_dir(path: Path, overwrite: bool) -> None:
    """Raise when ``path`` already holds files and ``overwrite`` is false.

    Parameters
    ----------
    path : pathlib.Path
        Directory that will receive the cost curve.
    overwrite : bool
        True when the user passed ``--overwrite``.

    Raises
    ------
    FileExistsError
        When the directory exists and is not empty.
    """
    folder = Path(path)
    if overwrite or not folder.exists():
        return
    if any(folder.iterdir()):
        raise FileExistsError(
            f"{folder} is not empty; pass --overwrite to replace its files"
        )


def require_hardware(row: dict) -> None:
    """Raise when the CPU model is blank.

    Parameters
    ----------
    row : dict
        A cost row or a hardware note.

    Raises
    ------
    ValueError
        When ``cpu_model`` is missing or empty.
    """
    cpu = str(row.get(_CPU_KEY, "")).strip()
    if cpu == "":
        raise ValueError("cpu_model is empty")


def _is_cost_protocol(protocol: ProtocolKey) -> bool:
    """Return whether ``protocol`` is MCAR 30% or block 8."""
    if protocol.name == _MCAR_NAME and protocol.mask_rate == _MCAR_RATE:
        return True
    return protocol.is_block() and protocol.block_len == _BLOCK_LEN


def _same_protocol(row: dict, protocol: ProtocolKey) -> bool:
    """Return whether ``row`` belongs to ``protocol``."""
    return (
        row["protocol"] == protocol.name
        and row["mask_rate"] == protocol.mask_rate
        and row["block_len"] == protocol.block_len
    )


def _speed_key(row: dict) -> tuple:
    """Sort by seconds, then ``K * steps``, then ``K``."""
    steps = row["solver_steps"]
    product = 0 if steps is None else int(row["k_samples"]) * int(steps)
    return (
        float(row["seconds_per_window"]),
        product,
        int(row["k_samples"]),
    )


def _beats_both(group: list, rows, protocols) -> bool:
    """Return whether this ``(K, steps)`` group beats both protocols."""
    if len(group) != len(protocols):
        return False
    for protocol in protocols:
        resid = _resid_crps(rows, protocol)
        matched = [row for row in group if _same_protocol(row, protocol)]
        if resid is None or len(matched) != 1:
            return False
        if float(matched[0]["crps"]) >= resid:
            return False
    return True


def _resid_crps(rows, protocol: ProtocolKey):
    """Return ``gbm_resid`` CRPS on ``protocol``, or ``None``."""
    matched = [
        row
        for row in rows
        if row["method"] == _GBM_RESID and _same_protocol(row, protocol)
    ]
    if not matched:
        return None
    return float(matched[0]["crps"])


def _sum_key(group: list) -> tuple:
    """Sort by total seconds, then ``K * steps``, then ``K``."""
    seconds = sum(float(row["seconds_per_window"]) for row in group)
    return (seconds,) + _speed_key(group[0])[1:]


def _claim_row(rows, spec: dict) -> dict:
    """Return the one cost row named by ``spec``."""
    found = [
        row
        for row in rows
        if all(row.get(key) == spec[key] for key in _CLAIM_ID)
    ]
    if len(found) != 1:
        raise ValueError(
            f"expected one bench row for {spec['method']} "
            f"{spec['protocol']}, found {len(found)}"
        )
    return found[0]


def _claim_close(row: dict, spec: dict) -> None:
    """Raise when ``row`` misses the bench numbers in ``spec``."""
    for key, wanted in spec["check"].items():
        if key == _CLAIM_CELLS:
            if int(row[key]) != int(wanted):
                raise ValueError(
                    f"{spec['method']} {spec['protocol']} {key} "
                    f"{row[key]} != {wanted}"
                )
            continue
        if abs(float(row[key]) - float(wanted)) > _CLAIM_TOL:
            raise ValueError(
                f"{spec['method']} {spec['protocol']} {key} "
                f"{row[key]} != {wanted}"
            )


def _knobs(row: dict) -> tuple:
    """Return ``(k_samples, solver_steps)``."""
    return (row["k_samples"], row["solver_steps"])


def _protocols_in(rows: tuple[dict, ...]) -> tuple[ProtocolKey, ...]:
    """Return the distinct protocols in row order."""
    found: list[ProtocolKey] = []
    seen: set[tuple] = set()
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


def _draw_panel(axis, rows: tuple[dict, ...], name: str, title: str) -> None:
    """Draw one protocol panel.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Panel to draw on.
    rows : tuple of dict
        Full cost table.
    name : str
        ``mcar`` or ``block``.
    title : str
        Panel title.
    """
    axis.set_xscale(_LOG_SCALE)
    axis.set_title(title)
    axis.set_xlabel(_X_LABEL)
    axis.set_ylabel(_Y_LABEL)
    resid_crps = None
    for row in rows:
        if row["protocol"] != name:
            continue
        seconds = row["seconds_per_window"]
        crps = row["crps"]
        if row["method"] == _GBM_RESID:
            resid_crps = crps
        if row["method"] == _TIMEFILL:
            axis.scatter([seconds], [crps], marker="o", color=_TIMEFILL_COLOR)
            label = f"{row['k_samples']}/{row['solver_steps']}"
            axis.annotate(label, (seconds, crps))
            continue
        marker, color = _BASELINE_STYLE.get(row["method"], ("o", "black"))
        axis.scatter(
            [seconds],
            [crps],
            marker=marker,
            color=color,
            label=row["method"],
        )
    if resid_crps is not None:
        axis.axhline(resid_crps, linestyle=_DASHED, color=_RESID_COLOR)
        axis.legend()
