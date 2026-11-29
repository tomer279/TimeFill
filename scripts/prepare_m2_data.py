"""Prepare M2 Beijing windows: raw CSVs → ``data/processed/m2/windows.npz``.

Reads ``configs/real_m2.yaml`` ``data`` knobs, loads site CSVs, builds
regular-grid windows (``data.stride``), writes values / native masks /
entity ids and deterministic train/val/test indices.

Does not download data (see ``docs/EVAL.md`` fetch steps).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.real import (
    BeijingCsvLoader,
    BeijingLoadSpec,
    EntityAwareSplitter,
    RealDataPaths,
    RealWindowBuilder,
    SplitFractions,
    WindowSpec,
    default_beijing_features,
    save_processed_dataset,
)

_DEFAULT_CONFIG = _REPO_ROOT / "configs" / "real_m2.yaml"
_MIN_ENTITIES_FOR_ENTITY_SPLIT = 3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for the M2 data-preparation script.

    Parameters
    ----------
    argv : list of str, optional
        Argument vector; defaults to ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed flags.
    """
    parser = argparse.ArgumentParser(
        description="Prepare M2 Beijing windows under data/processed/m2/",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG,
        help="Path to configs/real_m2.yaml",
    )
    parser.add_argument(
        "--split-mode",
        choices=("entity", "index"),
        default=None,
        help="Override data.split_mode from the YAML",
    )
    return parser.parse_args(argv)


def load_data_section(config_path: Path) -> Mapping[str, Any]:
    """Load the YAML ``data`` mapping from an M2 config file.

    Parameters
    ----------
    config_path : pathlib.Path
        Path to ``real_m2.yaml`` (or compatible).

    Returns
    -------
    Mapping of str to Any
        The ``data`` section.
    """
    with Path(config_path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, Mapping) or "data" not in raw:
        raise ValueError("config must be a mapping with a 'data' section")
    data = raw["data"]
    if not isinstance(data, Mapping):
        raise ValueError("config 'data' section must be a mapping")
    return data


def resolve_prepare_layout(
        data: Mapping[str, Any],
        split_mode_flag: str | None,
) -> tuple[WindowSpec, str]:
    """Return window geometry and the split mode for one prepare run.

    Parameters
    ----------
    data : Mapping of str to Any
        ``data`` section from the YAML.
    split_mode_flag : str or None
        CLI override. ``None`` uses ``data.split_mode``.

    Returns
    -------
    spec : WindowSpec
        ``seq_len`` and ``stride`` from the YAML.
    split_mode : str
        ``entity`` or ``index``.

    Raises
    ------
    ValueError
        When overlapping windows would be shuffled into train and test.
    """
    seq_len = int(data["seq_len"])
    stride = int(data.get("stride", seq_len))
    if split_mode_flag is None:
        split_mode = str(data.get("split_mode", "entity"))
    else:
        split_mode = str(split_mode_flag)
    if stride < seq_len and split_mode == "index":
        raise ValueError(
            "refusing overlapping windows with split_mode=index "
            f"(stride={stride}, seq_len={seq_len}); "
            "use split_mode=entity or stride=seq_len"
        )
    return WindowSpec(seq_len=seq_len, stride=stride), split_mode


def build_and_save(data: Mapping[str, Any], split_mode: str | None) -> Path:
    """Load raw CSVs, window, split, and write the processed NPZ.

    Parameters
    ----------
    data : Mapping of str to Any
        ``data`` section from ``real_m2.yaml``.
    split_mode : str or None
        CLI override, or ``None`` to use ``data.split_mode``.

    Returns
    -------
    pathlib.Path
        Processed output directory.
    """
    feature_names = tuple(
        data.get("feature_names", list(default_beijing_features()))
    )
    window_spec, split_mode = resolve_prepare_layout(data, split_mode)
    paths = RealDataPaths(
        raw_dir=_REPO_ROOT / str(data["raw_dir"]),
        processed_dir=_REPO_ROOT / str(data["processed_dir"]),
        raw_glob=str(data.get("raw_glob", "*.csv")),
    )
    loader = BeijingCsvLoader(BeijingLoadSpec(feature_names=feature_names))
    sites = loader.load_directory(paths)
    dataset = RealWindowBuilder(window_spec).build(sites)
    fractions = SplitFractions(
        train=float(data["train_fraction"]),
        val=float(data["val_fraction"]),
        test=float(data["test_fraction"]),
        seed=int(data["split_seed"]),
    )
    splitter = EntityAwareSplitter(fractions)
    n_entities = int(np.unique(np.asarray(dataset.entity_ids)).size)
    use_entity = (
        split_mode == "entity"
        and n_entities >= _MIN_ENTITIES_FOR_ENTITY_SPLIT
    )
    if use_entity:
        split = splitter.split_by_entity(dataset.entity_ids)
    else:
        if window_spec.stride < window_spec.seq_len:
            raise ValueError(
                "refusing overlapping windows with an index split "
                f"(stride={window_spec.stride}, "
                f"seq_len={window_spec.seq_len}, "
                f"n_entities={n_entities})"
            )
        split = splitter.split_by_index(dataset.shape()[0])
    out_dir = save_processed_dataset(dataset, split, paths)
    print(f"Wrote processed M2 windows to {out_dir}")
    print(f"shape={dataset.shape()} split_mode={split_mode}")
    print(
        "n_train/n_val/n_test="
        f"{split.train_idx.size}/{split.val_idx.size}/{split.test_idx.size}"
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint.

    Parameters
    ----------
    argv : list of str, optional
        Argument vector.

    Returns
    -------
    int
        Process exit code.
    """
    args = parse_args(argv)
    data = load_data_section(args.config)
    build_and_save(data, args.split_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
