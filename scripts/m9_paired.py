"""Write paired CIs and the normalized headline from M9 predictions.

Reads ``artifacts/m9/bench/preds`` (or the bench file's ``artifact_dir``)
and does not rerun the benchmark. ``--overwrite`` is required when
``paired.csv``, ``headline.csv``, or ``headline_meta.json`` is already
present. Sample-seed-1 files must be exactly the config's protocols and
mask seeds.

Functions
---------
main
    Parse arguments and write the three tables.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# pylint: disable=wrong-import-position
from src.eval.m3_data import build_protocol_grid
from src.eval.m9_benchmark import prediction_slug
from src.eval.m9_config import BenchM9Config
from src.eval.paired import PairedSettings, load_m2_std, write_paired_tables

_DEFAULT_CONFIG = Path("configs/bench_m9.yaml")
_PREDS = "preds"
_PAIR_SAMPLE = 1
_PAIRED_CSV = "paired.csv"
_OUTPUT_NAMES = (_PAIRED_CSV, "headline.csv", "headline_meta.json")


def _parse(argv: list[str] | None) -> argparse.Namespace:
    """Parse the bench path and the overwrite flag.

    Parameters
    ----------
    argv : list of str or None
        Arguments after the program name. ``None`` reads ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        ``config`` and ``overwrite``.
    """
    parser = argparse.ArgumentParser(
        description="Paired window-bootstrap tables from M9 predictions.",
    )
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    """Resolve a relative path from the repository root."""
    if path.is_absolute():
        return path
    return _REPO_ROOT / path


def _read_config(path: Path) -> dict:
    """Validate an M9 bench file and return its mapping.

    Parameters
    ----------
    path : pathlib.Path
        ``configs/bench_m9.yaml`` or the thin file.

    Returns
    -------
    dict
        Parsed YAML root.
    """
    BenchM9Config.from_path(path).validate()
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("bench config root must be a mapping")
    return raw


def _expected_predictions(raw: dict) -> set[str]:
    """Return the sample-seed-1 filenames the bench grid must contain.

    Parameters
    ----------
    raw : dict
        Validated bench mapping.

    Returns
    -------
    set of str
        ``{slug}_m{mask}_s1.npz`` for every protocol and mask seed.
    """
    names = set()
    masks = tuple(int(seed) for seed in raw["seeds"]["mask"])
    for protocol in build_protocol_grid(raw["protocols"]):
        slug = prediction_slug(protocol)
        for mask in masks:
            names.add(f"{slug}_m{mask}_s{_PAIR_SAMPLE}.npz")
    return names


def _require_prediction_grid(pred_dir: Path, expected: set[str]) -> None:
    """Raise unless the sample-seed-1 files are exactly ``expected``.

    Parameters
    ----------
    pred_dir : pathlib.Path
        ``artifact_dir/preds``.
    expected : set of str
        Filenames from the bench protocols and ``seeds.mask``.

    Raises
    ------
    ValueError
        When a grid file is missing or an extra sample-seed-1 file is present.
    """
    pattern = f"*_s{_PAIR_SAMPLE}.npz"
    found = {path.name for path in pred_dir.glob(pattern)}
    missing = sorted(expected - found)
    extra = sorted(found - expected)
    if missing:
        raise ValueError(f"missing sample-seed-1 predictions: {missing}")
    if extra:
        raise ValueError(f"unexpected sample-seed-1 predictions: {extra}")


def _refuse_present(artifact: Path, overwrite: bool) -> None:
    """Require ``--overwrite`` when any output file is already there.

    Parameters
    ----------
    artifact : pathlib.Path
        Bench directory.
    overwrite : bool
        True when the user passed ``--overwrite``.

    Raises
    ------
    SystemExit
        When an output exists and ``overwrite`` is false.
    """
    if overwrite:
        return
    present = [name for name in _OUTPUT_NAMES if (artifact / name).is_file()]
    if not present:
        return
    listed = ", ".join(present)
    raise SystemExit(f"{listed} exists under {artifact}; pass --overwrite")


def main(argv: list[str] | None = None) -> None:
    """Write paired and headline tables for one bench file.

    Parameters
    ----------
    argv : list of str or None
        Arguments after the program name.

    Raises
    ------
    SystemExit
        When an output file exists and ``--overwrite`` was omitted.
    ValueError
        When the sample-seed-1 files are not the config grid.
    """
    args = _parse(argv)
    raw = _read_config(_resolve(Path(args.config)))
    artifact = _resolve(Path(str(raw["artifact_dir"])))
    _refuse_present(artifact, bool(args.overwrite))
    pred_dir = artifact / _PREDS
    _require_prediction_grid(pred_dir, _expected_predictions(raw))
    names = tuple(str(name) for name in raw["data"]["feature_names"])
    settings = PairedSettings.from_report(raw["report"])
    std = load_m2_std(_REPO_ROOT)
    write_paired_tables(pred_dir, artifact, std, names, settings)
    print(f"Wrote {artifact / _PAIRED_CSV}")


if __name__ == "__main__":
    main()
