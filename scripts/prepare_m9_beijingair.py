"""Prepare the TSI-Bench BeijingAir point-10% windows for M9 WP5.

Calls the current BenchPOTS loader (``rate=0.1``, ``n_steps=24``,
``pattern="point"``) and writes the repo window contract plus the
protocol's held-out masks. Subsequence and block are not built.

The scored setting is Table 2 of Du et al., arXiv:2406.12747v2.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# pylint: disable=wrong-import-position
from src.data.real.io import save_processed_dataset
from src.data.real.specs import RealDataPaths
from src.data.real.windows import RealWindowDataset
from src.data.schema import FEATURE_AXIS, N_AXES, TIME_AXIS
from src.eval.literature import hide_train_protocol_cells, windows_from_pypots
# pylint: enable=wrong-import-position

_RATE = 0.1
_N_STEPS = 24
_PATTERN = "point"
_SEED = 0
_N_FEATURES = 132
_N_STATIONS = 12
_N_NUMERIC = 11
_PROCESSED_REL = Path("data") / "processed" / "m9_beijingair"
_REVIEW_REL = Path("docs") / "m9_literature_protocol.json"
_MASKS_NAME = "protocol_masks.npz"
_PROTOCOL_NAME = "protocol.json"
_CONTEXT_MASKS = "context_masks"
_INDICATING = "indicating_mask"
_DROP_COLUMNS = ("year", "month", "day", "hour", "wd", "No", "station")
_PATTERNS = ("point", "subseq", "block")
_SCALER_NOTE = (
    "stock StandardScaler; native NaNs stay in X_ori. "
    "shortcut: sklearn keeps NaNs in the fit, so there is no nanmean fallback. "
    "If a future sklearn raises on NaN, restore that fallback."
)
_ORI_NAN_CEILING = 0.05
_CONTEXT_KEYS = ("train_X", "val_X", "test_X")
_TEST_ORI = "test_X_ori"
_SEED_PASSED = (
    "NumPy was seeded and random_state was passed to "
    "preprocess_beijing_air_quality."
)
_SEED_NUMPY = (
    "create_missingness rejected random_state. NumPy was seeded and the "
    "loader was called without random_state."
)
_SEED_MATCHED = " Two seeded calls produced the same context masks."
_VERSION_PACKAGES = (
    "pypots",
    "benchpots",
    "pygrinder",
    "tsdb",
    "scikit-learn",
    "numpy",
)
_RAW_DIR = Path("data") / "raw" / "beijing_multisite"
_FIRST_STATION = 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the prepare CLI.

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
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing processed directory",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load BeijingAir and write windows, masks, and the protocol note."""
    args = parse_args(argv)
    out_dir = _REPO_ROOT / _PROCESSED_REL
    _refuse_nonempty(out_dir, args.overwrite)
    data, seed_note, scaler_note = _load_splits(_SEED)
    bundle = windows_from_pypots(data)
    _require_shape(bundle.values)
    indicating = bundle.indicating_mask()
    bundle = hide_train_protocol_cells(bundle)
    _write_bundle(
        out_dir,
        bundle,
        data,
        {
            "seed_note": seed_note,
            "scaler_note": scaler_note,
            "indicating": indicating,
        },
    )
    print(f"wrote {out_dir}")


def _refuse_nonempty(out_dir: Path, overwrite: bool) -> None:
    """Raise when ``out_dir`` already holds files.

    Parameters
    ----------
    out_dir : pathlib.Path
        Processed directory.
    overwrite : bool
        When true, an existing directory is allowed.

    Raises
    ------
    FileExistsError
        When the directory is non-empty and ``overwrite`` is false.
    """
    if not out_dir.exists():
        return
    contents = [path for path in out_dir.iterdir()]
    if contents and not overwrite:
        raise FileExistsError(
            "refusing to write a non-empty directory without "
            f"--overwrite: {out_dir}"
        )


def _load_splits(seed: int) -> tuple[dict, str, str]:
    """Call BenchPOTS twice under the same seed and keep the first draw.

    NumPy is seeded before every call. The two context masks must match.

    Parameters
    ----------
    seed : int
        Seed forwarded to NumPy and, when accepted, to the loader.

    Returns
    -------
    data : dict
        First loader output.
    seed_note : str
        How the seed was applied, including that the two calls matched.
    scaler_note : str
        The stock scaler was used.

    Raises
    ------
    ValueError
        When the two calls disagree, or ``test_X_ori`` has no native NaNs
        or a NaN rate near the artificial rate.
    """
    try:
        first = _call_loader(seed, True)
        note = _SEED_PASSED
        second = _call_loader(seed, True)
    except TypeError as exc:
        if "random_state" not in str(exc):
            raise
        first = _call_loader(seed, False)
        note = _SEED_NUMPY
        second = _call_loader(seed, False)
    if not _same_context(first, second):
        raise ValueError(
            "two seeded loader calls produced different context masks"
        )
    _require_native_nans(first)
    return first, note + _SEED_MATCHED, _SCALER_NOTE


def _call_loader(seed: int, pass_seed: bool):
    """Seed NumPy, then run ``preprocess_beijing_air_quality``.

    Parameters
    ----------
    seed : int
        Seed applied to NumPy before the call.
    pass_seed : bool
        When true, also pass ``random_state=seed``.

    Returns
    -------
    dict
        Processed dataset.
    """
    import benchpots.datasets.beijing_multisite_air_quality as beijing

    np.random.seed(seed)
    random_state = seed if pass_seed else None
    return beijing.preprocess_beijing_air_quality(
        rate=_RATE,
        n_steps=_N_STEPS,
        pattern=_PATTERN,
        random_state=random_state,
    )


def _same_context(first: dict, second: dict) -> bool:
    """Return whether the two loader outputs hide the same cells.

    Parameters
    ----------
    first : dict
        First loader output.
    second : dict
        Second loader output.

    Returns
    -------
    bool
        True when every ``X`` array has NaNs in the same places.
    """
    for key in _CONTEXT_KEYS:
        left = np.isnan(np.asarray(first[key]))
        right = np.isnan(np.asarray(second[key]))
        if left.shape != right.shape or not np.array_equal(left, right):
            return False
    return True


def _require_native_nans(data: dict) -> float:
    """Raise unless ``test_X_ori`` still carries a small native-NaN rate.

    Parameters
    ----------
    data : dict
        Loader output.

    Returns
    -------
    float
        Fraction of NaNs in ``test_X_ori``.

    Raises
    ------
    ValueError
        When that fraction is 0 or at least ``_ORI_NAN_CEILING``.
    """
    ori = np.asarray(data[_TEST_ORI], dtype=np.float64)
    rate = float(np.isnan(ori).mean())
    if rate <= 0.0 or rate >= _ORI_NAN_CEILING:
        raise ValueError(
            f"test_X_ori NaN rate is {rate:.4f}; expected a native rate "
            f"above 0 and below {_ORI_NAN_CEILING}"
        )
    return rate


def _require_shape(values: np.ndarray) -> None:
    """Raise unless the stack is ``(N, 24, 132)``.

    Parameters
    ----------
    values : numpy.ndarray
        Stacked windows.

    Raises
    ------
    ValueError
        On a time or feature count other than the published protocol.
    """
    if values.ndim != N_AXES:
        raise ValueError(f"windows must be rank 3, got {values.shape}")
    time_steps = int(values.shape[TIME_AXIS])
    n_features = int(values.shape[FEATURE_AXIS])
    if time_steps != _N_STEPS or n_features != _N_FEATURES:
        raise ValueError(
            f"expected T={_N_STEPS} F={_N_FEATURES}, got {values.shape}"
        )


def _write_bundle(out_dir, bundle, data, notes) -> None:
    """Write windows, protocol masks, and both protocol notes.

    ``notes["indicating"]`` is the score mask from before train cells
    were stored as native missing. The saved windows use that training mask.

    Parameters
    ----------
    out_dir : pathlib.Path
        ``data/processed/m9_beijingair``.
    bundle : ProtocolWindows
        Stacked windows, train native mask already aligned.
    data : dict
        Loader output, used for the scaler stats.
    notes : dict
        ``seed_note``, ``scaler_note``, and ``indicating``.
    """
    seed_note = notes["seed_note"]
    scaler_note = notes["scaler_note"]
    indicating = notes["indicating"]
    dataset = RealWindowDataset(
        values=np.asarray(bundle.values, dtype=np.float32),
        native_masks=np.asarray(bundle.native_masks, dtype=np.float32),
        entity_ids=np.asarray(bundle.entity_ids, dtype=np.int64),
    )
    paths = RealDataPaths(
        raw_dir=_REPO_ROOT / _RAW_DIR,
        processed_dir=out_dir,
    )
    save_processed_dataset(dataset, bundle.split_indices(), paths)
    np.savez_compressed(
        out_dir / _MASKS_NAME,
        **{
            _CONTEXT_MASKS: np.asarray(bundle.context_masks, dtype=np.float32),
            _INDICATING: np.asarray(indicating, dtype=np.float32),
        },
    )
    payload = _protocol_payload(bundle, data, seed_note, scaler_note)
    _write_json(out_dir / _PROTOCOL_NAME, payload)
    _write_json(_REPO_ROOT / _REVIEW_REL, payload)


def _protocol_payload(bundle, data, seed_note, scaler_note) -> dict:
    """Build the reviewable protocol record.

    Parameters
    ----------
    bundle : ProtocolWindows
        Stacked windows.
    data : dict
        Loader output.
    seed_note : str
        How the seed was applied.
    scaler_note : str
        How the scaler was fit.

    Returns
    -------
    dict
        JSON-ready protocol note. Means and names are included so the
        note can be committed; the window arrays are not.
    """
    scaler = data["scaler"]
    names = _feature_names()
    return {
        "rate": _RATE,
        "n_steps": _N_STEPS,
        "pattern": _PATTERN,
        "patterns_in_loader": list(_PATTERNS),
        "patterns_trained": [_PATTERN],
        "seed": _SEED,
        "seed_note": seed_note,
        "scaler_note": scaler_note,
        "test_ori_nan_rate": _require_native_nans(data),
        "n_features": _N_FEATURES,
        "n_stations": _N_STATIONS,
        "n_numeric": _N_NUMERIC,
        "feature_names": names,
        "scaler_mean": np.asarray(scaler.mean_, dtype=np.float64).tolist(),
        "scaler_scale": np.asarray(scaler.scale_, dtype=np.float64).tolist(),
        "versions": _package_versions(),
        "n_train": int(bundle.train_idx.size),
        "n_val": int(bundle.val_idx.size),
        "n_test": int(bundle.test_idx.size),
        "source": "benchpots.datasets.preprocess_beijing_air_quality",
    }


def _feature_names() -> list[str]:
    """Return ``station_variable`` names in the loader's column order.

    Returns
    -------
    list of str
        132 names, 12 stations times 11 numeric columns.

    Raises
    ------
    ValueError
        When the frame is not 12 stations by 11 numeric columns.
    """
    import tsdb

    frame = tsdb.load("beijing_multisite_air_quality")["X"]
    stations = [str(station) for station in frame["station"].unique()]
    if len(stations) != _N_STATIONS:
        raise ValueError(
            f"expected {_N_STATIONS} stations, got {len(stations)}"
        )
    first = frame[frame["station"] == stations[_FIRST_STATION]]
    numeric = [col for col in first.columns if col not in _DROP_COLUMNS]
    if len(numeric) != _N_NUMERIC:
        raise ValueError(
            f"expected {_N_NUMERIC} numeric columns, got {len(numeric)}"
        )
    names = [
        station + "_" + column
        for station in stations
        for column in numeric
    ]
    if len(names) != _N_FEATURES:
        raise ValueError(f"expected {_N_FEATURES} names, got {len(names)}")
    return names


def _package_versions() -> dict[str, str]:
    """Return installed versions of the literature packages.

    Returns
    -------
    dict of str to str
        Package name to version, or ``not installed``.
    """
    import importlib.metadata as metadata

    found = {}
    for name in _VERSION_PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = "not installed"
    return found


def _write_json(path: Path, payload: dict) -> None:
    """Write ``payload`` as indented JSON.

    Parameters
    ----------
    path : pathlib.Path
        Destination. Parents are created.
    payload : dict
        JSON-ready mapping.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
