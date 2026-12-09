"""M9 benchmark session: new methods, prediction files, and the M7.5 check.

Classes
-------
FittedBaselines
    Load or fit GBM and the two residual banks.
M9BenchmarkSession
    Runner subclass that scores the new methods and writes predictions.

Functions
---------
timefill_pairs
    Keep sample seed 1.
prediction_slug
    ``mcar10`` / ``block8`` file tokens.
write_prediction_npz
    Float16 sample arrays for WP4.
cell_weighted_normalized
    Target-cell ``|error| / std`` and CRPS / std.
match_timefill_rows
    Compare TimeFill rows with the frozen M7.5 grid.
run_m9_benchmark
    Fit baselines, score the grid, and write ``artifacts/m9/bench``.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from src.baselines.gbm import GbmFitConfig, GbmImputer, GbmTrainWindows
from src.baselines.linear import LinearImputer
from src.baselines.residual_bank import (
    ResidualBankConfig,
    ResidualBankEnsemble,
    ResidualWindows,
)
from src.data.real.io import load_processed_dataset
from src.eval.m3_benchmark import (
    BenchmarkComparisonPlotter,
    M3BenchmarkRunner,
    MethodScoreInput,
    MetricRecord,
    ProtocolKey,
    RunGrid,
    RunMeta,
    ScoreBlock,
    SeedPair,
)
from src.eval.m3_panels import M3ArtifactPaths
from src.eval.m3_table import (
    MetricsTableAssembler,
    aggregate_seed_metric_rows,
    format_csv_cell,
    point_method_names,
    write_metrics_summary_csv,
    write_per_feature_csv,
)
from src.eval.metrics import ImputationEvaluator
from src.eval.split_pin import read_split_manifest

_TIMEFILL = "timefill"
_GBM = "gbm"
_LINEAR = "linear"
_LINEAR_DIR = "linear_resid"
_GBM_BANK = "gbm_resid"
_GBM_DIR = "gbm"
_EXTRA_METHODS = frozenset({_GBM, _LINEAR_DIR, _GBM_BANK})
_RESID_METHODS = frozenset({_LINEAR_DIR, _GBM_BANK})
_MEAN = "mean"
_MEDIAN = "median"
_ENSEMBLE = "ensemble"
_DEGENERATE = "degenerate_k1"
_TIMEFILL_SAMPLE = 1
_PERCENT = 100
_SAMPLE_AXIS = 1
_RANK3 = 3
_PAIR_FACTOR = 2.0
_MASK_MID = 0.5
_KEY_ATOL = 1.0e-9
_RATE_ATOL = 1.0e-9
_CONSISTENCY_ATOL = 1.0e-3
_MCAR_10 = 0.10
_PANEL_BATCH = 0
_PANEL_FEATURE = 0
_PANEL_MASK = 0
_PANEL_SAMPLE = 1
_CLAIM_K = 50
_CLAIM_STEPS = 100
_CLAIM_SPLIT = "test"
_META_NAME = "fit_meta.json"
_LOADED = "loaded"
_FIT = "fit"
_PREDS = "preds"
_PANELS = "panels"
_GBM_PANEL = "comparison_timefill_gbm_linear.png"
_NORMALIZED = "normalized.csv"
_STD_JSON = "normalized_std.json"
_FIT_TIMES = "fit_times.json"
_CONSISTENCY = "consistency.json"
_M2_STD = Path("artifacts/m2/checkpoints/feature_scaler.npz")
_REFERENCE = Path("artifacts/m7_5/bench_grid/metrics_by_rate.csv")
_COMPARE = ("mae", "rmse", "crps", "coverage_50", "coverage_90")
_NORM_FIELDS = (
    "method",
    "protocol",
    "mask_rate",
    "block_len",
    "mask_seed",
    "sample_seed",
    "mae",
    "crps",
)


def timefill_pairs(pairs: tuple) -> tuple:
    """Keep pairs whose sample seed is 1.

    Parameters
    ----------
    pairs : tuple of SeedPair
        Cartesian mask × sample grid.

    Returns
    -------
    tuple of SeedPair
        Mask seeds unchanged, sample seed 1 only.
    """
    return tuple(
        pair for pair in pairs if int(pair.sample) == _TIMEFILL_SAMPLE
    )


def prediction_slug(protocol: ProtocolKey) -> str:
    """Return a filename token that distinguishes rates and block lengths.

    Parameters
    ----------
    protocol : ProtocolKey
        One MCAR rate or one block length.

    Returns
    -------
    str
        ``mcar10`` or ``block8``.
    """
    if protocol.is_block():
        return f"block{int(protocol.block_len)}"
    percent = int(round(float(protocol.mask_rate) * _PERCENT))
    return f"mcar{percent}"


def write_prediction_npz(path, arrays: dict) -> Path:
    """Write one protocol × seed prediction file.

    Parameters
    ----------
    path : path-like
        Destination ``.npz``.
    arrays : dict
        ``metric_mask``, ``truth``, and ``{method}_point`` / ``_samples``.

    Returns
    -------
    pathlib.Path
        Path written. Sample arrays are float16 when they fit, else float32.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for key, value in arrays.items():
        array = np.asarray(value)
        if str(key).endswith("_samples"):
            array = np.asarray(array, dtype=np.float64)
            widest = float(np.finfo(np.float16).max)
            finite = bool(np.isfinite(array).all())
            if finite and float(np.max(np.abs(array))) <= widest:
                array = array.astype(np.float16)
            else:
                print(f"{key} kept as float32: value does not fit float16")
                array = np.asarray(value, dtype=np.float32)
        payload[str(key)] = array
    np.savez_compressed(out, **payload)
    return out


def cell_weighted_normalized(truth, point, samples, target, std) -> tuple:
    """Cell-weighted ``|error| / std`` and CRPS / std on target cells.

    Parameters
    ----------
    truth, point : array-like
        Original-unit arrays shaped ``(B, T, F)``.
    samples : array-like
        Draws shaped ``(B, K, T, F)``.
    target : array-like
        Boolean mask, True on scored cells.
    std : array-like
        Per-feature scale shaped ``(F,)``.

    Returns
    -------
    tuple of float
        ``(normalized MAE, normalized CRPS)``.
    """
    truth_np = np.asarray(truth, dtype=np.float64)
    point_np = np.asarray(point, dtype=np.float64)
    draws = np.asarray(samples, dtype=np.float64)
    scored = np.asarray(target, dtype=bool)
    scale = np.asarray(std, dtype=np.float64).reshape((1, 1, -1))
    if int(scale.shape[-1]) != int(truth_np.shape[-1]):
        raise ValueError("std length does not match features")
    if not bool(np.any(scored)):
        raise ValueError("normalized score has no target cells")
    ratio = np.abs(point_np - truth_np) / scale
    crps = _per_cell_crps(draws, truth_np) / scale
    return float(ratio[scored].mean()), float(crps[scored].mean())


def match_timefill_rows(got, reference_csv, atol: float = _CONSISTENCY_ATOL) -> None:
    """Raise when a TimeFill sample-seed-1 row misses the frozen grid.

    Parameters
    ----------
    got : sequence of MetricRecord
        Rows just scored.
    reference_csv : path-like
        ``artifacts/m7_5/bench_grid/metrics_by_rate.csv``.
    atol : float, optional
        Allowed absolute gap on MAE, RMSE, CRPS, and both coverages.

    Raises
    ------
    ValueError
        If the reference file is missing, a row has no partner, the
        target count differs, or a metric is outside ``atol``.
    """
    path = Path(reference_csv)
    if not path.is_file():
        raise ValueError(f"reference metrics missing: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        reference = list(csv.DictReader(handle))
    for record in got:
        payload = record.as_dict()
        if payload["method"] != _TIMEFILL:
            continue
        if int(payload["sample_seed"]) != _TIMEFILL_SAMPLE:
            continue
        partner = _reference_row(reference, payload)
        if partner is None:
            raise ValueError(_missing_row(payload))
        _check_partner(payload, partner, atol)


def run_m9_benchmark(plan, data, context, raw: dict, repo_root: Path) -> list:
    """Score the M9 grid and write the bench directory.

    Parameters
    ----------
    plan : BenchM3Plan
        Resolved paths, seeds, and sample knobs.
    data : DataBundle
        Score-split windows. Fit uses the full train and val splits.
    context : ImputeContext
        TimeFill imputer.
    raw : dict
        Bench YAML, including the ``baselines`` block.
    repo_root : pathlib.Path
        Repository root for the M2 std file and the frozen grid.

    Returns
    -------
    list of dict
        Long-form metric rows.
    """
    baselines = FittedBaselines.load_or_fit(_fit_spec(plan, data, raw, repo_root))
    std = _m2_std(repo_root)
    session = _session(data, context, plan.to_run_grid(), baselines, std)
    if _is_claim(plan):
        session.reference_csv = repo_root / _REFERENCE
    outputs = _seed_loop(plan, session)
    _write_bench(plan, outputs, baselines, std, repo_root)
    return [row.as_dict() for row in outputs[0]]


class FittedBaselines:
    """GBM and both residual banks, loaded or fit once.

    Public methods
    --------------
    load_or_fit
        Load a matching ``fit_meta.json`` or fit and save.
    fill
        Point fill and samples for one baseline name.

    Instance variables
    ------------------
    gbm : GbmImputer
        Train-fit point model.
    linear_bank, gbm_bank : ResidualBankEnsemble
        Val-fit residual banks.
    resid_k : int
        ``baselines.resid_bank.k_samples``.
    fit_record : dict
        Seconds and ``loaded`` / ``fit`` for each directory.
    """

    def __init__(self, models: tuple, resid_k: int, fit_record: dict) -> None:
        """Store models that were loaded or just fit.

        Parameters
        ----------
        models : tuple
            ``(gbm, linear_resid, gbm_resid)``.
        resid_k : int
            Quantile count recorded on residual rows.
        fit_record : dict
            Per-directory seconds and source.
        """
        self.gbm, self.linear_bank, self.gbm_bank = models
        self.resid_k = int(resid_k)
        self.fit_record = fit_record

    @classmethod
    def load_or_fit(cls, spec: dict) -> "FittedBaselines":
        """Load matching artifacts or fit them. A hash mismatch raises.

        Parameters
        ----------
        spec : dict
            ``artifact_dir``, ``manifest``, and, when a fit is required,
            ``scaler``, ``gbm``, ``resid_bank``, ``train``, and ``val``.

        Returns
        -------
        FittedBaselines
            Models ready to impute.

        Raises
        ------
        ValueError
            If a saved ``fit_meta.json`` does not match ``manifest``.
        """
        root = Path(spec["artifact_dir"])
        manifest = spec["manifest"]
        gbm, gbm_seconds, gbm_source = _gbm_model(root, manifest, spec)
        linear_imputer = LinearImputer(spec["scaler"].original_unit_means())
        linear, linear_seconds, linear_source = _bank_model(
            root,
            _LINEAR_DIR,
            manifest,
            spec,
            linear_imputer,
        )
        gbm_bank, bank_seconds, bank_source = _bank_model(
            root,
            _GBM_BANK,
            manifest,
            spec,
            gbm,
        )
        record = _fit_record((
            (_GBM_DIR, gbm_seconds, gbm_source),
            (_LINEAR_DIR, linear_seconds, linear_source),
            (_GBM_BANK, bank_seconds, bank_source),
        ))
        resid_k = int(spec["resid_bank"]["k_samples"])
        return cls((gbm, linear, gbm_bank), resid_k, record)

    def fill(self, method: str, observations, mask) -> tuple:
        """Return the point fill and samples in original units.

        Parameters
        ----------
        method : str
            ``gbm``, ``linear_resid``, or ``gbm_resid``.
        observations, mask : array-like
            Original-unit context and ``m_eval``, shaped ``(B, T, F)``.

        Returns
        -------
        point, samples : numpy.ndarray
            Point ``(B, T, F)`` and samples ``(B, K, T, F)``. ``gbm`` has
            ``K = 1``.
        """
        if method == _GBM:
            point = self.gbm.impute(observations, mask)
            return point, np.expand_dims(point, axis=_SAMPLE_AXIS)
        if method == _LINEAR_DIR:
            bank = self.linear_bank
        elif method == _GBM_BANK:
            bank = self.gbm_bank
        else:
            raise ValueError(f"unknown baseline {method}")
        return bank.point(observations, mask), bank.sample(observations, mask)


class M9BenchmarkSession(M3BenchmarkRunner):
    """M3 runner plus GBM, residual banks, predictions, and normalized rows.

    Public methods
    --------------
    collect
        Score every protocol and write prediction NPZ files.
    run
        Inherited. Writes the M3 tables from ``collect``.

    Instance variables
    ------------------
    baselines : FittedBaselines or None
        Fitted models. None until the CLI attaches them.
    std : numpy.ndarray or None
        M2 scaler ``std`` used for ``normalized.csv``.
    pred_dir : pathlib.Path or None
        ``preds/`` directory.
    reference_csv : pathlib.Path or None
        Frozen M7.5 grid. Set only on the claim run, checked per pair.
    normalized_rows : list of dict
        One row per method × protocol × seed pair from the last ``collect``.
    panel_series : dict or None
        Batch 0, feature 0, MCAR 10%, mask 0, sample 1.
    """

    def __init__(self, data, context, grid: RunGrid) -> None:
        """Attach data and leave the baselines unset.

        Parameters
        ----------
        data : DataBundle
            Score windows and the bench scaler.
        context : ImputeContext
            TimeFill context.
        grid : RunGrid
            Protocols, methods, and seeds for this call.
        """
        super().__init__(data, context, grid)
        self.baselines = None
        self.std = None
        self.pred_dir = None
        self.reference_csv = None
        self.normalized_rows: list[dict] = []
        self.panel_series = None
        self._extra_fills: dict = {}
        self._last_packs: dict = {}
        self._last_mask = None

    def collect(self):
        """Score the grid. Write predictions when ``pred_dir`` is set.

        Returns
        -------
        rows, per_feature_rows, panel_view
            Same triple as ``M3BenchmarkRunner.collect``.
        """
        self.normalized_rows = []
        rows_out: list[MetricRecord] = []
        feature_rows: list[dict] = []
        panel_view = None
        for protocol in self.grid.protocols:
            rows, view, per_feature = self._run_protocol(protocol)
            _check_protocol(self, rows)
            self._save_protocol(protocol)
            rows_out.extend(rows)
            feature_rows.extend(per_feature)
            if panel_view is None and view is not None:
                panel_view = view
        return rows_out, feature_rows, panel_view

    def _mae_estimate(self, method: str) -> str:
        """Median for TimeFill. Every baseline uses the point fill."""
        if method == _TIMEFILL:
            return _MEDIAN
        return _MEAN

    def _row_from_score(
            self,
            method: str,
            protocol: ProtocolKey,
            pack: MethodScoreInput,
            n_targets: int,
            pack_norm: MethodScoreInput,
    ) -> MetricRecord:
        """Score one method. Residual rows record the bank's ``K``."""
        estimate = self._mae_estimate(method)
        table = _evaluate(pack, estimate)
        table_norm = _evaluate(pack_norm, estimate)
        policy = _DEGENERATE if method in point_method_names() else _ENSEMBLE
        return MetricRecord(
            method=method,
            protocol=protocol,
            scores=ScoreBlock.from_table(table),
            meta=RunMeta(
                seeds=self.grid.seeds,
                split=self.data.windows.split_name,
                k_samples=self._recorded_k(method),
                point_metrics=policy,
                split_pinned=bool(self.data.windows.split_pinned),
            ),
            n_target_cells=n_targets,
            scores_norm=ScoreBlock.from_table(table_norm),
        )

    def _recorded_k(self, method: str) -> int:
        """Bank ``K`` for residual rows, otherwise the TimeFill ``K``."""
        if method in _RESID_METHODS and self.baselines is not None:
            return int(self.baselines.resid_k)
        return int(self.grid.k_samples)

    def _extra_packs(self, scored, metric_mask):
        """GBM and residual banks on the original-unit context."""
        self._extra_fills = {}
        if self.baselines is None:
            return {}
        observations = np.asarray(scored.observations(), dtype=np.float32)
        eval_mask = np.asarray(self._protocol_masks.m_eval, dtype=np.float32)
        truth = scored.truth()
        packs = {}
        for method in self.grid.methods:
            if method not in _EXTRA_METHODS:
                continue
            point, samples = self.baselines.fill(method, observations, eval_mask)
            self._extra_fills[method] = (point, samples)
            packs[method] = MethodScoreInput(
                truth=truth,
                mean=jnp.asarray(point),
                samples=jnp.asarray(samples),
                metric_mask=metric_mask,
            )
        return packs

    def _extra_packs_norm(self, masks, scored, metric_mask):
        """Same fills after ``scaler.transform``. ``scored`` is unused."""
        del scored
        packs = {}
        native = masks.m_native
        truth_n = self.data.windows.values_n
        for method, (point, samples) in self._extra_fills.items():
            point_n = _scale_stack(self.data.scaler, point, native)
            samples_n = _scale_stack(self.data.scaler, samples, native)
            packs[method] = MethodScoreInput(
                truth=truth_n,
                mean=jnp.asarray(point_n),
                samples=jnp.asarray(samples_n),
                metric_mask=metric_mask,
            )
        return packs

    def _method_packs(self, scored, timefill, metric_mask):
        """Parent packs, plus a stash used to write the NPZ."""
        packs = super()._method_packs(scored, timefill, metric_mask)
        self._last_packs = packs
        self._last_mask = metric_mask
        return packs

    def _save_protocol(self, protocol: ProtocolKey) -> None:
        """Write the NPZ and remember normalized rows and the panel slice."""
        if self.pred_dir is not None:
            _write_pred(self, protocol)
        if self.std is not None:
            _append_norm(self, protocol)
        _capture_panel(self, protocol)


def _evaluate(pack: MethodScoreInput, estimate: str):
    """Score one pack with the named point estimate."""
    evaluator = ImputationEvaluator(point_estimate=estimate)
    return evaluator.compute(pack.as_eval_tensors())


def _per_cell_crps(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Empirical CRPS, same reduction as ``src.eval.metrics``."""
    truth_exp = np.expand_dims(truth, axis=_SAMPLE_AXIS)
    abs_err = np.mean(np.abs(samples - truth_exp), axis=_SAMPLE_AXIS)
    ordered = np.sort(samples, axis=_SAMPLE_AXIS)
    draws = int(ordered.shape[_SAMPLE_AXIS])
    index = np.arange(draws, dtype=np.float64)
    coeff = (_PAIR_FACTOR * index) - draws + 1.0
    weighted = np.sum(
        ordered * coeff.reshape((1, draws, 1, 1)),
        axis=_SAMPLE_AXIS,
    )
    pairwise = (_PAIR_FACTOR / float(draws * draws)) * weighted
    return abs_err - pairwise / _PAIR_FACTOR


def _reference_row(rows: list, payload: dict):
    """Return the frozen row for this TimeFill key, or None."""
    for row in rows:
        if _matches(payload, row):
            return row
    return None


def _matches(payload: dict, row: dict) -> bool:
    """True when protocol, rates, and both seeds agree."""
    if row.get("method") != _TIMEFILL:
        return False
    if int(row["sample_seed"]) != _TIMEFILL_SAMPLE:
        return False
    if row["protocol"] != payload["protocol"]:
        return False
    if int(row["mask_seed"]) != int(payload["mask_seed"]):
        return False
    if not _same_cell(row.get("mask_rate"), payload.get("mask_rate")):
        return False
    return _same_cell(row.get("block_len"), payload.get("block_len"))


def _same_cell(left, right) -> bool:
    """True when both cells are blank or their floats match."""
    left_blank = left is None or left == ""
    right_blank = right is None or right == ""
    if left_blank or right_blank:
        return left_blank and right_blank
    return abs(float(left) - float(right)) <= _KEY_ATOL


def _missing_row(payload: dict) -> str:
    """Name the TimeFill key that the frozen grid does not contain."""
    return (
        "no reference TimeFill row for "
        f"protocol={payload['protocol']} mask_rate={payload['mask_rate']} "
        f"block_len={payload['block_len']} mask_seed={payload['mask_seed']}"
    )


def _check_partner(payload: dict, partner: dict, atol: float) -> None:
    """Raise on a target-count or metric miss."""
    got_cells = int(payload["n_target_cells"])
    ref_cells = int(partner["n_target_cells"])
    if got_cells != ref_cells:
        raise ValueError(
            f"n_target_cells mismatch: got {got_cells} reference {ref_cells}"
        )
    for name in _COMPARE:
        gap = abs(float(partner[name]) - float(payload[name]))
        if gap > atol:
            raise ValueError(f"{name} differs by {gap} (atol {atol})")


def _gbm_model(root: Path, manifest: dict, spec: dict) -> tuple:
    """Load GBM or fit it. A saved hash mismatch propagates."""
    directory = Path(root) / _GBM_DIR
    meta = directory / _META_NAME
    if meta.is_file():
        model = GbmImputer.load(directory, manifest)
        seconds = _meta_seconds(meta)
        _announce(_GBM_DIR, seconds, _LOADED)
        return model, seconds, _LOADED
    model = _fit_gbm(spec, directory)
    seconds = _meta_seconds(directory / _META_NAME)
    _announce(_GBM_DIR, seconds, _FIT)
    return model, seconds, _FIT


def _fit_gbm(spec: dict, directory: Path) -> GbmImputer:
    """Fit on the full train split and reload the saved model."""
    windows = _windows(spec, "train", GbmTrainWindows)
    model = GbmImputer().fit(windows, spec["scaler"], _gbm_config(spec["gbm"]))
    model.save(directory, overwrite=False)
    return GbmImputer.load(directory, spec["manifest"])


def _gbm_config(raw: dict) -> GbmFitConfig:
    """Build the fit config from the bench ``gbm`` mapping."""
    return GbmFitConfig(
        fit_mask_seeds=tuple(int(seed) for seed in raw["fit_mask_seeds"]),
        max_cells_per_feature=int(raw["max_cells_per_feature"]),
        loss=str(raw["loss"]),
        max_iter=int(raw["max_iter"]),
        learning_rate=float(raw["learning_rate"]),
        max_leaf_nodes=int(raw["max_leaf_nodes"]),
        random_state=int(raw["random_state"]),
        artifact_dir=str(raw["artifact_dir"]),
    )


def _bank_model(root, name: str, manifest: dict, spec: dict, imputer) -> tuple:
    """Load one bank or fit it on the full val split."""
    directory = Path(root) / name
    if (directory / _META_NAME).is_file():
        loaded = ResidualBankEnsemble.load(directory, manifest, imputer)
        _announce(name, None, _LOADED)
        return loaded, None, _LOADED
    loaded, seconds = _fit_bank(spec, directory, imputer)
    _announce(name, seconds, _FIT)
    return loaded, seconds, _FIT


def _fit_bank(spec: dict, directory: Path, imputer) -> tuple:
    """Fit, save, and reload one residual bank. Return ``(bank, seconds)``."""
    windows = _windows(spec, "val", ResidualWindows)
    cfg = ResidualBankConfig.from_mapping(spec["resid_bank"])
    bank = ResidualBankEnsemble(imputer)
    started = time.perf_counter()
    bank.fit(windows, spec["scaler"], cfg)
    seconds = time.perf_counter() - started
    bank.save(directory, overwrite=False)
    loaded = ResidualBankEnsemble.load(directory, spec["manifest"], imputer)
    return loaded, seconds


def _windows(spec: dict, key: str, cls):
    """Build train or val windows from the spec tuple."""
    values, native, rows, processed, checkpoint = spec[key]
    return cls(
        values=values,
        m_native=native,
        row_index=rows,
        processed_dir=processed,
        checkpoint_dir=checkpoint,
    )


def _meta_seconds(path: Path) -> float:
    """Read ``fit_seconds`` from a GBM ``fit_meta.json``."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload["fit_seconds"])


def _announce(name: str, seconds, source: str) -> None:
    """Print whether this directory was loaded or fit."""
    if source == _LOADED and seconds is None:
        print("loaded " + name)
        return
    if source == _LOADED:
        print(f"loaded {name} ({float(seconds):.1f}s)")
        return
    print(f"fit {name} {float(seconds):.1f}s")


def _fit_record(entries: tuple) -> dict:
    """Map each directory to seconds and source."""
    payload = {}
    for name, seconds, source in entries:
        payload[name] = {"seconds": seconds, "source": source}
    return payload


def _fit_spec(plan, data, raw: dict, repo: Path) -> dict:
    """Full train and val windows. The score cap is not applied."""
    processed = plan.paths.processed_dir
    checkpoint = plan.paths.checkpoint.parent
    dataset, split = load_processed_dataset(processed)
    manifest = read_split_manifest(checkpoint)
    if manifest is None:
        raise ValueError(f"split manifest missing under {checkpoint}")
    gbm_raw = raw["baselines"]["gbm"]
    return {
        "artifact_dir": _under_repo(repo, str(gbm_raw["artifact_dir"])),
        "manifest": manifest,
        "scaler": data.scaler,
        "gbm": gbm_raw,
        "resid_bank": raw["baselines"]["resid_bank"],
        "train": _slice_rows(dataset, split.train_idx, processed, checkpoint),
        "val": _slice_rows(dataset, split.val_idx, processed, checkpoint),
    }


def _slice_rows(dataset, index, processed: Path, checkpoint: Path) -> tuple:
    """Copy every indexed window. No smoke cap."""
    rows = np.asarray(index, dtype=np.int64)
    values = np.asarray(dataset.values[rows], dtype=np.float32)
    native = np.asarray(dataset.native_masks[rows], dtype=np.float32)
    return values, native, rows, processed, checkpoint


def _under_repo(repo: Path, path_str: str) -> Path:
    """Resolve a repo-relative path."""
    path = Path(path_str)
    if path.is_absolute():
        return path
    return repo / path


def _m2_std(repo: Path) -> np.ndarray:
    """Read the M2 scaler std. This is not the bench scaler."""
    path = repo / _M2_STD
    if not path.is_file():
        raise ValueError(f"M2 scaler missing: {path}")
    with np.load(path) as handle:
        return np.asarray(handle["std"], dtype=np.float64)


def _seed_loop(plan, session) -> tuple:
    """Score every seed pair. TimeFill runs only at sample seed 1."""
    base = plan.to_run_grid()
    bag = {
        "rows": [],
        "features": [],
        "norm": [],
        "panel": None,
        "locked": False,
    }
    for pair in plan.seed_pairs:
        _one_pair(session, base, pair, bag)
        _checkpoint_tables(session, base.artifact_dir, bag)
    return (
        bag["rows"],
        bag["features"],
        bag["panel"],
        bag["norm"],
        session.panel_series,
    )


def _session(data, context, grid, baselines, std) -> M9BenchmarkSession:
    """One session reused across seed pairs so the imputer is compiled once."""
    session = M9BenchmarkSession(data, context, grid)
    session.baselines = baselines
    session.std = std
    session.pred_dir = grid.artifact_dir / _PREDS
    return session


def _one_pair(session, base, pair, bag: dict) -> None:
    """Score one seed pair and keep the preferred comparison panel."""
    session.grid = RunGrid(
        protocols=base.protocols,
        methods=_methods_for_pair(base.methods, pair),
        seeds=pair,
        k_samples=base.k_samples,
        artifact_dir=base.artifact_dir,
        point_estimate=base.point_estimate,
    )
    print(f"seed_pair mask={pair.mask} sample={pair.sample}")
    rows, features, view = session.collect()
    bag["rows"].extend(rows)
    bag["features"].extend(features)
    bag["norm"].extend(session.normalized_rows)
    _keep_panel(bag, pair, view)


def _methods_for_pair(methods: tuple, pair) -> tuple:
    """Drop TimeFill when the sample seed is not 1."""
    if int(pair.sample) == _TIMEFILL_SAMPLE:
        return methods
    return tuple(name for name in methods if name != _TIMEFILL)


def _keep_panel(bag: dict, pair, view) -> None:
    """Prefer mask 0, sample 1. Otherwise keep the first view."""
    if view is None:
        return
    preferred = SeedPair(mask=_PANEL_MASK, sample=_PANEL_SAMPLE)
    if pair == preferred:
        bag["panel"] = view
        bag["locked"] = True
        return
    if not bag["locked"] and bag["panel"] is None:
        bag["panel"] = view


def _write_pred(session: M9BenchmarkSession, protocol: ProtocolKey) -> None:
    """Write ``preds/<slug>_m<mask>_s<sample>.npz``."""
    slug = prediction_slug(protocol)
    mask = int(session.grid.seeds.mask)
    sample = int(session.grid.seeds.sample)
    path = Path(session.pred_dir) / f"{slug}_m{mask}_s{sample}.npz"
    arrays = _pack_arrays(session._last_packs, session.grid.methods)
    write_prediction_npz(path, arrays)


def _pack_arrays(packs: dict, methods: tuple) -> dict:
    """Truth, metric mask, and each enabled method's point and samples."""
    first = packs[methods[0]]
    arrays = {
        "metric_mask": np.asarray(first.metric_mask),
        "truth": np.asarray(first.truth),
    }
    for method in methods:
        pack = packs[method]
        arrays[f"{method}_point"] = _point_array(method, pack)
        arrays[f"{method}_samples"] = np.asarray(pack.samples)
    return arrays


def _point_array(method: str, pack) -> np.ndarray:
    """TimeFill point is the sample median. Baselines use the pack mean."""
    if method == _TIMEFILL:
        samples = jnp.asarray(pack.samples)
        median = jnp.median(samples, axis=_SAMPLE_AXIS)
        return np.asarray(median, dtype=np.float32)
    return np.asarray(pack.mean)


def _append_norm(session: M9BenchmarkSession, protocol: ProtocolKey) -> None:
    """One normalized MAE / CRPS row per enabled method."""
    target = np.asarray(session._last_mask) < _MASK_MID
    seeds = session.grid.seeds
    for method in session.grid.methods:
        pack = session._last_packs[method]
        nmae, ncrps = cell_weighted_normalized(
            np.asarray(pack.truth),
            _point_array(method, pack),
            np.asarray(pack.samples),
            target,
            session.std,
        )
        row = {
            "method": method,
            "protocol": protocol.name,
            "mask_seed": int(seeds.mask),
            "sample_seed": int(seeds.sample),
            "mae": nmae,
            "crps": ncrps,
        }
        row.update(protocol.table_fields())
        session.normalized_rows.append(row)


def _capture_panel(session: M9BenchmarkSession, protocol: ProtocolKey) -> None:
    """Keep MCAR 10%, mask 0, sample 1, batch 0, feature 0."""
    if session.panel_series is not None:
        return
    if protocol.name != "mcar" or protocol.mask_rate is None:
        return
    if abs(float(protocol.mask_rate) - _MCAR_10) > _RATE_ATOL:
        return
    if int(session.grid.seeds.mask) != _PANEL_MASK:
        return
    if int(session.grid.seeds.sample) != _PANEL_SAMPLE:
        return
    needed = (_TIMEFILL, _GBM, _LINEAR)
    if any(name not in session._last_packs for name in needed):
        return
    session.panel_series = _panel_series(session._last_packs, session._last_mask)


def _panel_series(packs: dict, metric_mask) -> dict:
    """Slice the three point fills for the GBM comparison panel."""
    truth = np.asarray(packs[_LINEAR].truth)
    mask = np.asarray(metric_mask)
    timefill = _point_array(_TIMEFILL, packs[_TIMEFILL])
    gbm = np.asarray(packs[_GBM].mean)
    linear = np.asarray(packs[_LINEAR].mean)
    return {
        "truth": truth[_PANEL_BATCH, :, _PANEL_FEATURE],
        "timefill": timefill[_PANEL_BATCH, :, _PANEL_FEATURE],
        "gbm": gbm[_PANEL_BATCH, :, _PANEL_FEATURE],
        "linear": linear[_PANEL_BATCH, :, _PANEL_FEATURE],
        "missing": mask[_PANEL_BATCH, :, _PANEL_FEATURE] < _MASK_MID,
    }


def _scale_stack(scaler, values, mask) -> np.ndarray:
    """``scaler.transform`` over a point fill or a ``(B, K, T, F)`` stack."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == _RANK3:
        return np.asarray(scaler.transform(array, mask), dtype=np.float32)
    batch, draws, time_len, features = array.shape
    flat = array.reshape((batch * draws, time_len, features))
    tiled = np.broadcast_to(
        np.asarray(mask)[:, None, :, :],
        (batch, draws, time_len, features),
    )
    flat_mask = np.reshape(np.array(tiled), flat.shape)
    scaled = scaler.transform(flat, flat_mask)
    return np.asarray(scaled, dtype=np.float32).reshape(array.shape)


def _write_bench(plan, outputs: tuple, baselines, std, repo: Path) -> None:
    """Write the metric tables, normalized file, panel, and consistency."""
    rows, features, panel_view, norm_rows, series = outputs
    root = plan.paths.artifact_dir
    _write_metric_tables(root, rows, features, panel_view)
    _write_normalized(root, norm_rows, std)
    _write_json(root / _FIT_TIMES, baselines.fit_record)
    if series is not None:
        _write_gbm_panel(series, root / _PANELS / _GBM_PANEL)
    _consistency(plan, rows, repo)
    print(f"Wrote {root}")


def _write_metric_tables(root: Path, rows, features, panel_view) -> None:
    """Same tables the M3 runner writes, plus the existing LOCF panel."""
    paths = M3ArtifactPaths(root)
    paths.ensure()
    assembler = MetricsTableAssembler()
    for row in rows:
        assembler.append(row)
    assembler.write_csv(paths.metrics_csv())
    assembler.write_json(paths.metrics_json())
    write_per_feature_csv(paths.per_feature_csv(), features)
    summary = aggregate_seed_metric_rows(rows)
    write_metrics_summary_csv(paths.metrics_summary_csv(), summary)
    if panel_view is not None:
        BenchmarkComparisonPlotter().save(panel_view, paths.comparison_panel())
    print(f"Wrote {paths.metrics_csv()}")


def _write_normalized(root: Path, rows: list, std) -> None:
    """``normalized.csv`` and the std vector it used."""
    path = root / _NORMALIZED
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(_NORM_FIELDS))
        for row in rows:
            writer.writerow(
                [format_csv_cell(row.get(name)) for name in _NORM_FIELDS]
            )
    _write_json(root / _STD_JSON, {"std": np.asarray(std).tolist()})


def _write_json(path, payload: dict) -> None:
    """Write one JSON object."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_gbm_panel(series: dict, path: Path) -> None:
    """TimeFill median, GBM, and linear on one window."""
    import matplotlib.pyplot as plt

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    time_axis = np.arange(series["truth"].shape[0])
    figure, axis = plt.subplots(figsize=(8, 3))
    axis.plot(time_axis, series["truth"], color="black", lw=1.2, label="truth")
    axis.plot(time_axis, series["timefill"], color="C0", lw=1.2, label="TimeFill")
    axis.plot(time_axis, series["gbm"], color="C2", lw=1.2, label="GBM")
    axis.plot(time_axis, series["linear"], color="C3", lw=1.2, label="linear")
    missing = series["missing"]
    if bool(np.any(missing)):
        axis.scatter(
            time_axis[missing],
            series["truth"][missing],
            color="black",
            s=16,
            zorder=3,
        )
    axis.set_xlabel("t")
    axis.set_ylabel("value (original units)")
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    figure.savefig(out, dpi=120)
    plt.close(figure)


def _checkpoint_tables(session, artifact_dir, bag: dict) -> None:
    """Rewrite the metric tables after each pair so a crash keeps them."""
    _write_metric_tables(
        artifact_dir,
        bag["rows"],
        bag["features"],
        bag["panel"],
    )
    if session.std is not None:
        _write_normalized(artifact_dir, bag["norm"], session.std)


def _check_protocol(session, rows) -> None:
    """On the claim run, match this protocol before the next one starts."""
    path = session.reference_csv
    if path is None:
        return
    try:
        match_timefill_rows(rows, path, atol=_CONSISTENCY_ATOL)
    except ValueError as err:
        _write_json(
            Path(session.grid.artifact_dir) / _CONSISTENCY,
            {"ok": False, "error": str(err)},
        )
        raise


def _consistency(plan, rows, repo: Path) -> None:
    """Count rows on every run. Match the frozen grid on the claim run."""
    out = plan.paths.artifact_dir / _CONSISTENCY
    try:
        matched = _assert_complete(plan, rows)
    except ValueError as err:
        _write_json(out, {"ok": False, "error": str(err)})
        raise
    if not _is_claim(plan):
        print("consistency skipped: not the uncapped K=50 claim grid")
        _write_json(out, {"ok": False, "skipped": True, "n_matched": matched})
        return
    reference = repo / _REFERENCE
    try:
        match_timefill_rows(rows, reference, atol=_CONSISTENCY_ATOL)
    except ValueError as err:
        _write_json(out, {"ok": False, "error": str(err)})
        raise
    _write_json(
        out,
        {
            "ok": True,
            "atol": _CONSISTENCY_ATOL,
            "reference": str(reference),
            "n_matched": matched,
        },
    )


def _assert_complete(plan, rows) -> int:
    """Require every method on every protocol, including TimeFill.

    Returns
    -------
    int
        TimeFill rows the consistency check can match.

    Raises
    ------
    ValueError
        When a method is short a seed pair, or TimeFill has no rows.
    """
    grid = plan.to_run_grid()
    pairs = plan.seed_pairs
    timefill_n = len(timefill_pairs(pairs))
    matched = 0
    for protocol in grid.protocols:
        for method in grid.methods:
            found = _count_method(rows, method, protocol)
            need = timefill_n if method == _TIMEFILL else len(pairs)
            if found != need:
                raise ValueError(
                    f"{method} rate={protocol.mask_rate} "
                    f"block={protocol.block_len} has {found} rows, "
                    f"expected {need}"
                )
            if method == _TIMEFILL:
                matched += found
    if matched == 0:
        raise ValueError("benchmark produced no TimeFill rows")
    return matched


def _count_method(rows, method: str, protocol) -> int:
    """Count rows for one method and protocol."""
    return sum(
        1
        for row in rows
        if row.method == method and row.protocol == protocol
    )


def _is_claim(plan) -> bool:
    """True for the full test grid at K=50 and 100 solver steps.

    shortcut: thin and smoke runs skip bench_grid, upgrade when a capped
    run has its own reference table.
    """
    selection = plan.selection
    sample = plan.sample
    return (
        selection.max_windows is None
        and selection.split_name == _CLAIM_SPLIT
        and int(sample.k_samples) == _CLAIM_K
        and int(sample.solver_steps) == _CLAIM_STEPS
    )


__all__ = [
    "FittedBaselines",
    "M9BenchmarkSession",
    "cell_weighted_normalized",
    "match_timefill_rows",
    "prediction_slug",
    "run_m9_benchmark",
    "timefill_pairs",
    "write_prediction_npz",
]
