"""Score linear_resid and gbm_resid on a thin M9 bench file.

Fits both banks on every val window and saves them under
``baselines.gbm.artifact_dir``. Scores ``smoke.max_windows`` of
``smoke.split`` (or ``--split``) with ``resid_bank.k_samples``.
``smoke.K_samples`` is the TimeFill cap and is not read. Does not call
``run_m3_benchmark.py``.

Functions
---------
main
    CLI entry. Prints MAE, CRPS, and coverage_90.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# pylint: disable=wrong-import-position
from src.baselines.gbm import GbmImputer
from src.baselines.linear import LinearImputer
from src.baselines.residual_bank import ResidualBankConfig, ResidualBankEnsemble, ResidualWindows
from src.data.normalize import FeatureScaler
from src.data.real.io import load_processed_dataset
from src.data.real.masks import MaskComposer
from src.eval.m2_val_impute import metric_observation_mask
from src.eval.m9_config import BenchM9Config
from src.eval.metrics import EvalTensors, ImputationEvaluator
from src.eval.split_pin import read_split_manifest

_MCAR = "mcar"
_BLOCK = "block"
_MCAR_STUB = 1
_BLOCK_RATE = 0.0
_POINT_MEAN = "mean"
_LINEAR_DIR = "linear_resid"
_GBM_DIR = "gbm"
_GBM_BANK = "gbm_resid"
_DEFAULT_CONFIG = Path("configs/bench_m9_thin.yaml")
_SPLIT_ATTR = {"train": "train_idx", "val": "val_idx", "test": "test_idx"}


def _parse(argv: list[str] | None) -> argparse.Namespace:
    """Parse the config path and the overwrite flag.

    Parameters
    ----------
    argv : list of str or None
        Arguments after the program name. ``None`` reads ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        ``config``, ``overwrite``, and ``split``.
    """
    parser = argparse.ArgumentParser(description="Thin residual-bank smoke.")
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--split", choices=tuple(_SPLIT_ATTR), default=None)
    return parser.parse_args(argv)


def _read_config(path: Path) -> dict:
    """Validate the bench file and return its mapping.

    Parameters
    ----------
    path : pathlib.Path
        ``configs/bench_m9_thin.yaml`` or another M9 bench file.

    Returns
    -------
    dict
        Parsed YAML root.
    """
    BenchM9Config.from_path(path).validate()
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("bench config root must be a mapping")
    return raw


def _paths(data: dict) -> tuple[Path, Path, Path]:
    """Return the processed dir, the checkpoint dir, and the scaler path.

    Parameters
    ----------
    data : dict
        The ``data`` block.

    Returns
    -------
    tuple of pathlib.Path
        Processed directory, checkpoint directory, scaler file.
    """
    return (
        Path(data["processed_dir"]),
        Path(data["checkpoint"]).parent,
        Path(data["scaler"]),
    )


def _split_rows(split, name: str) -> np.ndarray:
    """Return the index named by ``smoke.split``.

    Parameters
    ----------
    split : SplitIndices
        Loaded split.
    name : str
        ``train``, ``val``, or ``test``.

    Returns
    -------
    numpy.ndarray
        Window indices.

    Raises
    ------
    ValueError
        If ``name`` is not one of those three.
    """
    attr = _SPLIT_ATTR.get(name)
    if attr is None:
        raise ValueError(f"smoke.split must be train, val, or test; got {name}")
    return np.asarray(getattr(split, attr), dtype=np.int64)


def _take(dataset, index: np.ndarray, cap: object) -> tuple:
    """Slice windows. ``cap`` None keeps every row.

    Parameters
    ----------
    dataset : RealWindowDataset
        Processed windows.
    index : numpy.ndarray
        Rows to copy.
    cap : int or None
        Leading-row limit.

    Returns
    -------
    values, native, rows : numpy.ndarray
        Float32 windows and the indices actually used.
    """
    rows = np.asarray(index, dtype=np.int64)
    if cap is not None:
        rows = rows[:int(cap)]
    values = np.asarray(dataset.values[rows], dtype=np.float32)
    native = np.asarray(dataset.native_masks[rows], dtype=np.float32)
    return values, native, rows


def _load_frames(raw: dict, score_split: str) -> tuple:
    """Load the scaler, the val fit rows, and the score rows.

    Parameters
    ----------
    raw : dict
        Bench YAML root.
    score_split : str
        ``train``, ``val``, or ``test``. Fit rows stay val.

    Returns
    -------
    fit, score, manifest, scaler
        Fit is ``(values, native, rows, processed, checkpoint)``.
        Score is ``(values, native, rows)``.

    Raises
    ------
    ValueError
        If the split manifest is missing.
    """
    processed, checkpoint, scaler_path = _paths(raw["data"])
    dataset, split = load_processed_dataset(processed)
    manifest = read_split_manifest(checkpoint)
    if manifest is None:
        raise ValueError(f"split manifest missing under {checkpoint}")
    scaler = FeatureScaler.load(scaler_path)
    fit = _take(dataset, split.val_idx, None) + (processed, checkpoint)
    score_index = _split_rows(split, score_split)
    score = _take(dataset, score_index, raw["smoke"]["max_windows"])
    return fit, score, manifest, scaler


def _protocols(raw: dict) -> list:
    """List the MCAR rates and block lengths in the bench file.

    Parameters
    ----------
    raw : dict
        Bench YAML root.

    Returns
    -------
    list of tuple
        ``(kind, rate, block_len)``.
    """
    protocols = [(_MCAR, float(rate), _MCAR_STUB) for rate in raw["protocols"]["mcar_rates"]]
    block = raw["protocols"]["block"]
    if not block["enabled"]:
        return protocols
    lengths = [int(block["block_len"])]
    lengths.extend(int(length) for length in block["extra_lens"])
    protocols.extend((_BLOCK, _BLOCK_RATE, length) for length in lengths)
    return protocols


def _wrap(imputer, fit: tuple, model: tuple, dest: tuple):
    """Fit on val, save, and load the bank back with the same imputer.

    Parameters
    ----------
    imputer : object
        ``LinearImputer`` or a loaded ``GbmImputer``.
    fit : tuple
        ``(values, native, rows, processed, checkpoint)``.
    model : tuple
        ``(scaler, ResidualBankConfig)``.
    dest : tuple
        ``(directory, overwrite, manifest)``.

    Returns
    -------
    ResidualBankEnsemble
        The bank just written.
    """
    values, native, rows, processed, checkpoint = fit
    scaler, cfg = model
    directory, overwrite, manifest = dest
    windows = ResidualWindows(
        values=values,
        m_native=native,
        row_index=rows,
        processed_dir=processed,
        checkpoint_dir=checkpoint,
    )
    ResidualBankEnsemble(imputer).fit(windows, scaler, cfg).save(
        directory,
        overwrite=bool(overwrite),
    )
    return ResidualBankEnsemble.load(directory, manifest, imputer)


def _banks(loaded: tuple, cfg: ResidualBankConfig, root: Path, overwrite: bool) -> tuple:
    """Fit and reload linear_resid and gbm_resid.

    Parameters
    ----------
    loaded : tuple
        Output of ``_load_frames``.
    cfg : ResidualBankConfig
        ``baselines.resid_bank``, including ``k_samples``.
    root : pathlib.Path
        ``baselines.gbm.artifact_dir``.
    overwrite : bool
        Replace an existing bank meta file.

    Returns
    -------
    tuple
        ``(linear_resid, gbm_resid)``.
    """
    fit, _score, manifest, scaler = loaded
    model = (scaler, cfg)
    linear = LinearImputer(scaler.original_unit_means())
    gbm = GbmImputer.load(root / _GBM_DIR, manifest)
    linear_bank = _wrap(linear, fit, model, (root / _LINEAR_DIR, overwrite, manifest))
    gbm_bank = _wrap(gbm, fit, model, (root / _GBM_BANK, overwrite, manifest))
    return linear_bank, gbm_bank


def _draw(values: np.ndarray, native: np.ndarray, spec: tuple) -> tuple:
    """Draw one evaluation mask with ``seeds.mask``.

    Parameters
    ----------
    values, native : numpy.ndarray
        Score windows.
    spec : tuple
        ``(kind, rate, block_len, seed)``.

    Returns
    -------
    m_eval, m_artificial : numpy.ndarray
        Float32 masks.
    """
    kind, rate, block_len, seed = spec
    composer = MaskComposer(float(rate), int(block_len))
    key = jax.random.PRNGKey(int(seed))
    values_j = jnp.asarray(values)
    native_j = jnp.asarray(native)
    if kind == _BLOCK:
        _ignored, m_eval, m_art = composer.compose_block(key, values_j, native_j)
    else:
        _ignored, m_eval, m_art = composer.compose_random(key, values_j, native_j)
    return np.asarray(m_eval, dtype=np.float32), np.asarray(m_art, dtype=np.float32)


def _one_score(bank, values: np.ndarray, native: np.ndarray, spec: tuple):
    """Score one protocol. MAE uses the point fill.

    Parameters
    ----------
    bank : ResidualBankEnsemble
        Loaded bank.
    values, native : numpy.ndarray
        Original-unit score windows.
    spec : tuple
        ``(kind, rate, block_len, seed)``.

    Returns
    -------
    MetricsTable
        MAE, CRPS, and coverage from ``ImputationEvaluator``.
    """
    m_eval, m_art = _draw(values, native, spec)
    samples = np.asarray(bank.sample(values, m_eval))
    point = np.asarray(bank.point(values, m_eval))
    score_mask = np.asarray(metric_observation_mask(native, m_art), dtype=np.float32)
    tensors = EvalTensors(
        truth=jnp.asarray(values),
        mean=jnp.asarray(point),
        samples=jnp.asarray(samples),
        mask=jnp.asarray(score_mask),
    )
    return ImputationEvaluator(point_estimate=_POINT_MEAN).compute(tensors)


def _print_bank(name: str, bank, frame: tuple, protocols: list) -> None:
    """Print one method's metrics for every protocol.

    Parameters
    ----------
    name : str
        ``linear_resid`` or ``gbm_resid``.
    bank : ResidualBankEnsemble
        Loaded bank.
    frame : tuple
        ``(values, native, seed)``.
    protocols : list
        ``(kind, rate, block_len)``.
    """
    values, native, seed = frame
    for kind, rate, block_len in protocols:
        table = _one_score(bank, values, native, (kind, rate, block_len, seed))
        label = f"{name} {kind} rate={rate:g} block={block_len}"
        print(
            f"{label} mae={table.mae:.4f} crps={table.crps:.4f} "
            f"coverage_90={table.coverage_90:.4f}"
        )


def _report(raw: dict, score: tuple, banks: tuple, score_split: str) -> None:
    """Print the smoke header and both methods.

    Parameters
    ----------
    raw : dict
        Bench YAML root.
    score : tuple
        ``(values, native, rows)``.
    banks : tuple
        ``(linear_resid, gbm_resid)``.
    score_split : str
        Split the scores were drawn from. Fit is still val.
    """
    values, native, _rows = score
    k_samples = int(raw["baselines"]["resid_bank"]["k_samples"])
    n_windows = int(values.shape[0])
    print(f"k_samples={k_samples} score_split={score_split} score_windows={n_windows}")
    frame = (values, native, int(raw["seeds"]["mask"]))
    paired = zip((_LINEAR_DIR, _GBM_BANK), banks, strict=True)
    for name, bank in paired:
        _print_bank(name, bank, frame, _protocols(raw))


def _run(raw: dict, overwrite: bool, score_split: str | None) -> None:
    """Fit both banks and print the thin scores.

    Parameters
    ----------
    raw : dict
        Validated bench YAML.
    overwrite : bool
        Replace existing bank directories.
    score_split : str or None
        Score split. ``None`` uses ``smoke.split``. Fit stays val.
    """
    name = str(raw["smoke"]["split"]) if score_split is None else str(score_split)
    loaded = _load_frames(raw, name)
    cfg = ResidualBankConfig.from_mapping(raw["baselines"]["resid_bank"])
    root = Path(raw["baselines"]["gbm"]["artifact_dir"])
    banks = _banks(loaded, cfg, root, overwrite)
    _report(raw, loaded[1], banks, name)


def main(argv: list[str] | None = None) -> int:
    """Run the thin residual smoke.

    Parameters
    ----------
    argv : list of str or None
        Arguments after the program name.

    Returns
    -------
    int
        Process status. ``0`` means both methods scored.
    """
    args = _parse(argv)
    _run(_read_config(Path(args.config)), bool(args.overwrite), args.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
