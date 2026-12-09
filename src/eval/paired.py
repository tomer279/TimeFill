"""Paired window-bootstrap tables from M9 prediction files.

Classes
-------
PairedSettings
    Reference method and the locked bootstrap block.

Functions
---------
load_prediction
    Load one prediction npz and cast samples to float32.
per_window_scores
    Per-window MAE and CRPS on target cells.
bootstrap_mean_ci
    Percentile interval for the mean of a window score.
win_rate
    Fraction of windows where the reference score is strictly lower.
weighted_feature_mean
    Cell-weighted mean of per-feature scores divided by std.
load_m2_std
    Read the M2 scaler ``std`` vector.
write_paired_tables
    Write ``paired.csv``, ``headline.csv``, and ``headline_meta.json``.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from src.eval.m9_benchmark import cell_weighted_normalized
from src.eval.metrics import EvalTensors, interval_coverage, masked_mae

_SAMPLE_SEED = 1
_SAMPLE_AXIS = 1
_SINGLE_DRAW = 1
_TIME_AXIS = 1
_FEATURE_AXIS = 2
_REDUCE_AXES = (_TIME_AXIS, _FEATURE_AXIS)
_PAIR_FACTOR = 2.0
_MASK_TARGET_TOL = 0.5
_COVERAGE_90 = 0.9
_WINDOW_UNIT = "window"
_ALL_FEATURES = "all"
_MAE = "mae"
_CRPS = "crps"
_POINT_SUFFIX = "_point"
_SAMPLE_SUFFIX = "_samples"
_PAIRED_CSV = "paired.csv"
_HEADLINE_CSV = "headline.csv"
_HEADLINE_META = "headline_meta.json"
_STD_KEY = "std"
_PATH_KEY = "path"
_M2_SCALER = Path("artifacts/m2/checkpoints/feature_scaler.npz")
_NAME_RE = re.compile(r"^(.+)_m(\d+)_s(\d+)\.npz$")
_METHOD_ORDER = (
    "locf",
    "linear",
    "linear_resid",
    "gbm",
    "gbm_resid",
)
_PAIRED_COLUMNS = (
    "protocol",
    "feature",
    "metric",
    "method",
    "mean_diff",
    "ci_lo",
    "ci_hi",
    "win_rate",
    "n_windows",
)
_HEADLINE_COLUMNS = (
    "protocol",
    "method",
    "mae_norm",
    "crps_norm",
    "coverage_90",
    "mae",
)


class PairedSettings:
    """Reference method and the locked window-bootstrap block.

    Public methods
    --------------
    from_report
        Build settings from a bench ``report`` mapping.
    bootstrap
        Return ``(n_boot, seed, ci)``.

    Instance variables
    ------------------
    reference : str
        Method subtracted from the others.
    n_boot : int
        Resamples of the window-mean difference.
    seed : int
        Seed passed to each bootstrap generator.
    ci : float
        Two-sided interval level.
    """

    def __init__(self, reference: str, n_boot: int, seed: int, ci: float) -> None:
        """Store one locked bootstrap block.

        Parameters
        ----------
        reference : str
            Method name subtracted from each challenger.
        n_boot : int
            Number of window resamples.
        seed : int
            Generator seed. Each call starts a new generator.
        ci : float
            Interval level in ``(0, 1)``.
        """
        self.reference = str(reference)
        self.n_boot = int(n_boot)
        self.seed = int(seed)
        self.ci = float(ci)

    @classmethod
    def from_report(cls, report: dict) -> "PairedSettings":
        """Read ``report.paired`` from a bench file.

        Parameters
        ----------
        report : dict
            The bench ``report`` mapping, including ``paired``.

        Returns
        -------
        PairedSettings
            Reference ``timefill`` and the bootstrap triple.

        Raises
        ------
        ValueError
            If the unit is not ``window`` or the level is outside ``(0, 1)``.
        """
        paired = report["paired"]
        boot = paired["bootstrap"]
        level = float(boot["ci"])
        resamples = int(boot["n_boot"])
        if str(boot.get("unit")) != _WINDOW_UNIT:
            raise ValueError("bootstrap unit must be window")
        if resamples < 1:
            raise ValueError("n_boot must be positive")
        if not 0.0 < level < 1.0:
            raise ValueError(f"ci must be in (0, 1), got {level}")
        return cls(
            str(paired["reference_method"]),
            resamples,
            int(boot["seed"]),
            level,
        )

    def bootstrap(self) -> tuple[int, int, float]:
        """Return ``(n_boot, seed, ci)``.

        Returns
        -------
        tuple
            Resample count, generator seed, and interval level.
        """
        return self.n_boot, self.seed, self.ci


def load_prediction(path: Path) -> dict:
    """Load one prediction file.

    Sample arrays are cast to float32. Other arrays are copied as stored.

    Parameters
    ----------
    path : pathlib.Path
        ``preds/{slug}_m{mask}_s{sample}.npz``.

    Returns
    -------
    dict
        Array name to a copied numpy array.
    """
    loaded = {}
    with np.load(path) as handle:
        for key in handle.files:
            array = np.array(handle[key])
            if str(key).endswith(_SAMPLE_SUFFIX):
                array = np.asarray(array, dtype=np.float32)
            loaded[str(key)] = array
    return loaded


def per_window_scores(truth, point, samples, metric_mask, feature):
    """MAE and CRPS for each window.

    MAE uses ``point``. CRPS uses the ensemble formula in
    ``cell_weighted_normalized``. A single draw is replaced by ``point``,
    because a stored ``K = 1`` sample may be float16. A cell is a target
    when ``abs(metric_mask) < 0.5``.

    Parameters
    ----------
    truth, point : array-like
        Original-unit arrays shaped ``(B, T, F)``.
    samples : array-like
        Draws shaped ``(B, K, T, F)``.
    metric_mask : array-like
        Observation-style mask shaped ``(B, T, F)``. ``0`` is a target.
    feature : int or None
        One feature index, or ``None`` for every feature.

    Returns
    -------
    tuple of numpy.ndarray
        MAE and CRPS shaped ``(B,)``. ``NaN`` where that window has no
        targets on the slice.
    """
    truth_np = np.asarray(truth, dtype=np.float64)
    point_np = np.asarray(point, dtype=np.float64)
    draws = _draws_for_scores(point_np, samples)
    mask = np.asarray(metric_mask)
    sliced = _slice_feature(truth_np, point_np, draws, mask, feature)
    return _reduce_windows(*sliced)


def bootstrap_mean_ci(values, n_boot: int, seed: int, ci: float):
    """Percentile interval for the mean.

    ``default_rng(seed)`` draws whole windows with replacement.

    Parameters
    ----------
    values : array-like
        One score per window. Non-finite values are dropped.
    n_boot : int
        Number of resampled means.
    seed : int
        Seed for a new generator.
    ci : float
        Two-sided level, for example ``0.95``.

    Returns
    -------
    tuple of float
        Sample mean, lower quantile, upper quantile. All ``NaN`` when
        ``values`` has no finite entries.
    """
    finite = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = finite[np.isfinite(finite)]
    count = int(finite.shape[0])
    if count == 0:
        missing = float("nan")
        return missing, missing, missing
    generator = np.random.default_rng(seed)
    picked = generator.integers(0, count, size=(int(n_boot), count))
    means = finite[picked].mean(axis=1)
    alpha = (1.0 - float(ci)) / _PAIR_FACTOR
    low = float(np.quantile(means, alpha))
    high = float(np.quantile(means, 1.0 - alpha))
    return float(finite.mean()), low, high


def win_rate(reference, challenger) -> float:
    """Fraction of windows where ``reference`` is strictly lower.

    Parameters
    ----------
    reference, challenger : array-like
        One score per window. Non-finite pairs are dropped.

    Returns
    -------
    float
        Strict win rate. ``NaN`` when no pair is finite.
    """
    left = np.asarray(reference, dtype=np.float64).reshape(-1)
    right = np.asarray(challenger, dtype=np.float64).reshape(-1)
    keep = np.isfinite(left) & np.isfinite(right)
    count = int(np.sum(keep))
    if count == 0:
        return float("nan")
    wins = left[keep] < right[keep]
    return float(np.sum(wins) / count)


def weighted_feature_mean(per_feature, counts, std) -> float:
    """Cell-weighted mean of per-feature scores divided by std.

    Parameters
    ----------
    per_feature : array-like
        One score per feature.
    counts : array-like
        Target counts, same length as ``per_feature``.
    std : array-like
        Per-feature scale, same length.

    Returns
    -------
    float
        ``sum(n * value / std) / sum(n)``.

    Raises
    ------
    ValueError
        When the count total is zero.
    """
    values = np.asarray(per_feature, dtype=np.float64)
    weights = np.asarray(counts, dtype=np.float64)
    scale = np.asarray(std, dtype=np.float64)
    total = float(np.sum(weights))
    if total == 0.0:
        raise ValueError("weighted feature mean has no target cells")
    return float(np.sum(weights * values / scale) / total)


def load_m2_std(repo: Path) -> np.ndarray:
    """Read the M2 scaler standard deviations.

    Parameters
    ----------
    repo : pathlib.Path
        Repository root. The file is
        ``artifacts/m2/checkpoints/feature_scaler.npz``.

    Returns
    -------
    numpy.ndarray
        ``std`` as float64, shaped ``(F,)``.

    Raises
    ------
    ValueError
        When the scaler file is missing.
    """
    path = Path(repo) / _M2_SCALER
    if not path.is_file():
        raise ValueError(f"M2 scaler missing: {path}")
    with np.load(path) as handle:
        return np.asarray(handle[_STD_KEY], dtype=np.float64).copy()


def write_paired_tables(pred_dir, out_dir, std, feature_names, settings) -> None:
    """Write the paired table, the headline, and the std metadata.

    Only ``*_s1.npz`` files are read. Difference is challenger minus the
    reference, after averaging mask seeds within each window.

    Parameters
    ----------
    pred_dir : path-like
        Directory of prediction npz files.
    out_dir : path-like
        Destination for the three output files.
    std : array-like
        Per-feature scale used for the normalized headline.
    feature_names : tuple of str
        Feature names, aligned with the last axis of the predictions.
    settings : PairedSettings
        Reference method and bootstrap settings.

    Raises
    ------
    ValueError
        When no sample-seed-1 file is present, or shapes disagree.
    """
    groups = _seed_one_groups(Path(pred_dir))
    if not groups:
        raise ValueError(f"no sample-seed-1 predictions in {pred_dir}")
    scale = _as_std(std, feature_names)
    paired_rows = []
    headline_rows = []
    for slug in sorted(groups):
        bundles = _load_group(groups[slug], feature_names, settings.reference)
        paired_rows.extend(_paired_rows(slug, bundles, feature_names, settings))
        headline_rows.extend(_headline_rows(slug, bundles, scale, settings))
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    _write_csv(destination / _PAIRED_CSV, _PAIRED_COLUMNS, paired_rows)
    _write_csv(destination / _HEADLINE_CSV, _HEADLINE_COLUMNS, headline_rows)
    _write_meta(destination / _HEADLINE_META, scale)


def _draws_for_scores(point, samples):
    """Use the stored point when the file has one draw per cell."""
    draws = np.asarray(samples, dtype=np.float64)
    if int(draws.shape[_SAMPLE_AXIS]) != _SINGLE_DRAW:
        return draws
    point_np = np.asarray(point, dtype=np.float64)
    return point_np[:, None, :, :]


def _slice_feature(truth, point, samples, mask, feature):
    """Keep one feature axis, or the whole array when ``feature`` is None."""
    if feature is None:
        return truth, point, samples, mask
    index = int(feature)
    return (
        truth[:, :, index:index + 1],
        point[:, :, index:index + 1],
        samples[:, :, :, index:index + 1],
        mask[:, :, index:index + 1],
    )


def _reduce_windows(truth, point, samples, mask):
    """Mean absolute error and mean CRPS inside each window."""
    target = np.abs(np.asarray(mask)) < _MASK_TARGET_TOL
    abs_err = np.abs(point - truth)
    crps = _per_cell_crps(samples, truth)
    return _window_mean(abs_err, target), _window_mean(crps, target)


def _per_cell_crps(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Ensemble CRPS per cell, same reduction as the normalized headline."""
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


def _window_mean(values: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Mean over target cells. ``NaN`` when a window has none."""
    weights = target.astype(np.float64)
    totals = weights.sum(axis=_REDUCE_AXES)
    safe = np.where(target, values, 0.0)
    sums = safe.sum(axis=_REDUCE_AXES)
    means = np.full(totals.shape, np.nan, dtype=np.float64)
    keep = totals > 0.0
    means[keep] = sums[keep] / totals[keep]
    return means


def _seed_one_groups(pred_dir: Path) -> dict:
    """Map a protocol slug to its sample-seed-1 files."""
    if not pred_dir.is_dir():
        raise ValueError(f"prediction directory missing: {pred_dir}")
    groups = {}
    for path in sorted(pred_dir.glob("*.npz")):
        parsed = _NAME_RE.fullmatch(path.name)
        if parsed is None:
            continue
        sample = int(parsed.group(3))
        if sample != _SAMPLE_SEED:
            continue
        groups.setdefault(parsed.group(1), []).append(path)
    return groups


def _load_group(paths, feature_names, reference: str) -> list:
    """Load one protocol and reject mismatched shapes."""
    bundles = [load_prediction(path) for path in paths]
    _check_group(bundles, feature_names, reference)
    return bundles


def _check_group(bundles, feature_names, reference: str) -> None:
    """Raise when files disagree or the reference point is missing."""
    first = bundles[0]["truth"]
    features = int(first.shape[_FEATURE_AXIS])
    if features != len(tuple(feature_names)):
        raise ValueError("feature_names length does not match predictions")
    point_key = f"{reference}{_POINT_SUFFIX}"
    batch = int(first.shape[0])
    for bundle in bundles:
        truth = bundle["truth"]
        if int(truth.shape[0]) != batch or int(truth.shape[_FEATURE_AXIS]) != features:
            raise ValueError("sample-seed-1 files disagree on shape")
        if not np.array_equal(truth, first):
            raise ValueError("sample-seed-1 files disagree on truth")
        if point_key not in bundle:
            raise ValueError(f"missing {point_key}")


def _as_std(std, feature_names) -> np.ndarray:
    """Return ``std`` as float64 and require one entry per feature name."""
    scale = np.asarray(std, dtype=np.float64).reshape(-1)
    if int(scale.shape[0]) != len(tuple(feature_names)):
        raise ValueError("std length does not match feature_names")
    return scale


def _paired_rows(slug, bundles, names, settings) -> list:
    """One paired row per challenger, feature slice, and metric."""
    rows = []
    for method in _challengers(bundles[0], settings.reference):
        rows.extend(_method_rows(slug, bundles, method, names, settings))
    return rows


def _method_rows(slug, bundles, method, names, settings) -> list:
    """MAE and CRPS rows for one challenger."""
    rows = []
    for feature, label in _feature_slices(names):
        reference = _averaged(bundles, settings.reference, feature)
        challenger = _averaged(bundles, method, feature)
        rows.append(_diff_row(
            _identity(slug, label, _MAE, method),
            reference[0],
            challenger[0],
            settings,
        ))
        rows.append(_diff_row(
            _identity(slug, label, _CRPS, method),
            reference[1],
            challenger[1],
            settings,
        ))
    return rows


def _feature_slices(names):
    """Yield ``(None, 'all')`` and then each feature index and name."""
    yield None, _ALL_FEATURES
    for index, name in enumerate(tuple(names)):
        yield index, name


def _identity(protocol: str, feature: str, metric: str, method: str) -> dict:
    """Return the four label columns of a paired row."""
    return {
        "protocol": protocol,
        "feature": feature,
        "metric": metric,
        "method": method,
    }


def _averaged(bundles, method: str, feature):
    """Mean per-window scores across mask seeds. Empty seeds are skipped."""
    _require_method(bundles, method)
    maes = []
    crps_rows = []
    point_key = f"{method}{_POINT_SUFFIX}"
    sample_key = f"{method}{_SAMPLE_SUFFIX}"
    for bundle in bundles:
        mae, crps_values = per_window_scores(
            bundle["truth"],
            bundle[point_key],
            bundle[sample_key],
            bundle["metric_mask"],
            feature,
        )
        maes.append(mae)
        crps_rows.append(crps_values)
    return _nanmean_stack(maes), _nanmean_stack(crps_rows)


def _require_method(bundles, method: str) -> None:
    """Raise when a sample-seed-1 file lacks this method."""
    point_key = f"{method}{_POINT_SUFFIX}"
    sample_key = f"{method}{_SAMPLE_SUFFIX}"
    for bundle in bundles:
        if point_key not in bundle or sample_key not in bundle:
            raise ValueError(f"missing {method} arrays in a sample-seed-1 file")


def _nanmean_stack(rows) -> np.ndarray:
    """Mean across mask seeds. A seed with no targets does not enter."""
    stacked = np.stack([np.asarray(row, dtype=np.float64) for row in rows], axis=0)
    valid = np.isfinite(stacked)
    counts = valid.sum(axis=0)
    filled = np.where(valid, stacked, 0.0)
    sums = filled.sum(axis=0)
    means = np.full(counts.shape, np.nan, dtype=np.float64)
    keep = counts > 0
    means[keep] = sums[keep] / counts[keep]
    return means


def _diff_row(identity, reference_values, challenger_values, settings) -> dict:
    """Bootstrap ``challenger - reference`` on windows that have targets."""
    keep = np.isfinite(reference_values) & np.isfinite(challenger_values)
    reference = reference_values[keep]
    challenger = challenger_values[keep]
    diff = challenger - reference
    n_boot, seed, ci = settings.bootstrap()
    mean, low, high = bootstrap_mean_ci(diff, n_boot, seed, ci)
    row = dict(identity)
    row["mean_diff"] = mean
    row["ci_lo"] = low
    row["ci_hi"] = high
    row["win_rate"] = win_rate(reference, challenger)
    row["n_windows"] = int(reference.shape[0])
    return row


def _challengers(bundle, reference: str) -> tuple:
    """Return point-fill methods other than the reference, in table order."""
    found = []
    for key in bundle:
        if str(key).endswith(_POINT_SUFFIX):
            name = str(key)[: -len(_POINT_SUFFIX)]
            if name != reference:
                found.append(name)
    ordered = [name for name in _METHOD_ORDER if name in found]
    extras = sorted(set(found) - set(ordered))
    return tuple(ordered + extras)


def _headline_rows(slug, bundles, std, settings) -> list:
    """One headline row per method, reference included."""
    merged = _concat_bundles(bundles)
    methods = _headline_methods(merged, settings.reference)
    return [_headline_row(slug, method, merged, std) for method in methods]


def _headline_methods(bundle, reference: str) -> tuple:
    """Reference first, then the challengers present in the file."""
    methods = []
    if f"{reference}{_POINT_SUFFIX}" in bundle:
        methods.append(reference)
    methods.extend(_challengers(bundle, reference))
    return tuple(methods)


def _concat_bundles(bundles) -> dict:
    """Concatenate sample-seed-1 files along the window axis."""
    keys = tuple(bundles[0])
    merged = {}
    for key in keys:
        parts = [bundle[key] for bundle in bundles]
        merged[key] = np.concatenate(parts, axis=0)
    return merged


def _headline_row(slug, method: str, merged, std) -> dict:
    """Normalized scores, coverage, and pooled MAE for one method."""
    truth = merged["truth"]
    point = merged[f"{method}{_POINT_SUFFIX}"]
    samples = _draws_for_scores(point, merged[f"{method}{_SAMPLE_SUFFIX}"])
    mask = merged["metric_mask"]
    target = np.abs(mask) < _MASK_TARGET_TOL
    nmae, ncrps = cell_weighted_normalized(truth, point, samples, target, std)
    tensors = EvalTensors(
        truth=truth,
        mean=point,
        samples=samples,
        mask=mask,
    )
    return {
        "protocol": slug,
        "method": method,
        "mae_norm": nmae,
        "crps_norm": ncrps,
        "coverage_90": float(interval_coverage(tensors, _COVERAGE_90)),
        "mae": float(masked_mae(tensors)),
    }


def _write_csv(path: Path, columns, rows) -> None:
    """Write rows with ``columns`` as the header order."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in columns})


def _write_meta(path: Path, std: np.ndarray) -> None:
    """Write the std vector used for the headline."""
    payload = {
        _STD_KEY: np.asarray(std, dtype=np.float64).tolist(),
        _PATH_KEY: _M2_SCALER.as_posix(),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
