"""Block-8 audit: repo linear vs the external reference on one mask.

``--mask-seeds 0-19`` and ``--reference-seeds 40`` print the seed summary
the walkthrough cites. Population sd (``numpy.std``).

Draws a ``MaskComposer`` block mask (default seed 0, length 8), fills with
``LinearImputer`` and ``scripts/external_eval/common.py`` ``linear`` on the
same original-unit context and the same train-feature mean, and prints MAE
on target cells. An edge cell sits in an ``m_eval`` gap that touches time 0
or the last time. Truth is the inverse transform under ``m_native``.

Functions
---------
main
    CLI entry. Prints the table and returns 0.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import jax
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# pylint: disable=wrong-import-position
from src.baselines.linear import LinearImputer
from src.data.normalize import FeatureScaler
from src.eval.m2_val_impute import OriginalScaleRestorer
from src.eval.m3_data import (
    DataBundle,
    ProtocolComposeRequest,
    SplitLoadRequest,
    compose_protocol_masks,
    load_split_window_bundle,
)
from src.eval.m3_table import ProtocolKey
# pylint: enable=wrong-import-position

_DEFAULT_MASK_SEED = 0
_DEFAULT_BLOCK_LEN = 8
_TIME_AXIS = 1
_OBS_CUT = 0.5


def _reference_module():
    """Load the read-only reference module (``linear`` and ``draw_mask``).

    Returns
    -------
    module
        ``scripts/external_eval/common.py``.
    """
    path = _REPO_ROOT / "scripts" / "external_eval" / "common.py"
    spec = importlib.util.spec_from_file_location("m9_reference_common", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _window_edge(missing: np.ndarray) -> np.ndarray:
    """Mark missing cells whose run touches time 0 or the last time.

    Parameters
    ----------
    missing : numpy.ndarray
        Boolean ``(B, T, F)``. True where ``m_eval`` is missing.

    Returns
    -------
    numpy.ndarray
        Boolean array, same shape. A native gap that reaches the border
        counts as part of that run.
    """
    observed = ~missing
    leading = missing & (np.cumsum(observed, axis=_TIME_AXIS) == 0)
    from_end = np.cumsum(observed[:, ::-1, :], axis=_TIME_AXIS)[:, ::-1, :]
    trailing = missing & (from_end == 0)
    return leading | trailing


def _mae(error: np.ndarray, selected: np.ndarray) -> float:
    """Mean absolute error on the selected cells.

    Parameters
    ----------
    error : numpy.ndarray
        Signed error, same shape as ``selected``.
    selected : numpy.ndarray
        Boolean cell mask.

    Returns
    -------
    float
        Mean absolute error, or ``nan`` when nothing is selected.
    """
    if not np.any(selected):
        return float("nan")
    return float(np.abs(error[selected]).mean())


def _load(repo: Path, raw: dict, max_windows: int | None):
    """Load the report split and the M7.5 scaler named in the bench file.

    Parameters
    ----------
    repo : pathlib.Path
        Repository root.
    raw : dict
        Parsed bench YAML.
    max_windows : int or None
        Leading-window cap.

    Returns
    -------
    tuple
        ``(windows, scaler, feature_names)``.
    """
    data = raw["data"]
    scaler_path = repo / str(data["scaler"])
    checkpoint = repo / str(data["checkpoint"])
    scaler = FeatureScaler.load(scaler_path)
    windows = load_split_window_bundle(
        SplitLoadRequest(
            processed_dir=repo / str(data["processed_dir"]),
            scaler=scaler,
            split_name=str(data["split"]),
            max_windows=max_windows,
            checkpoint_dir=checkpoint.parent,
        )
    )
    yaml_names = tuple(str(name) for name in (data.get("feature_names") or ()))
    names = DataBundle(windows, scaler, yaml_names).feature_names()
    return windows, scaler, names


def _fills(windows, scaler, mask_seed: int, block_len: int):
    """Fill one block mask with both linear implementations.

    Parameters
    ----------
    windows : SplitWindowBundle
        Normalized report-split windows.
    scaler : FeatureScaler
        Fitted scaler. Supplies original-unit means.
    mask_seed : int
        ``MaskComposer`` seed.
    block_len : int
        Contiguous block length.

    Returns
    -------
    dict
        Truth, both fills, ``m_eval``, and ``m_native`` as numpy arrays.
    """
    masks = compose_protocol_masks(
        ProtocolComposeRequest(
            protocol=ProtocolKey(
                name="block",
                mask_rate=None,
                block_len=block_len,
            ),
            windows=windows,
            key=jax.random.PRNGKey(mask_seed),
        )
    )
    restorer = OriginalScaleRestorer(scaler)
    truth = np.asarray(
        restorer.restore_windows(windows.values_n, masks.m_native),
        dtype=np.float64,
    )
    observed = np.asarray(
        restorer.restore_windows(masks.x_obs_n, masks.m_eval),
        dtype=np.float64,
    )
    means = np.asarray(scaler.original_unit_means(), dtype=np.float64)
    m_eval = np.asarray(masks.m_eval, dtype=np.float64)
    repo = np.asarray(
        LinearImputer(means).impute(observed, m_eval),
        dtype=np.float64,
    )
    reference = np.asarray(
        _reference_module().linear(observed, m_eval, means),
        dtype=np.float64,
    )
    return {
        "truth": truth,
        "repo": repo,
        "reference": reference,
        "m_eval": m_eval,
        "m_native": np.asarray(masks.m_native, dtype=np.float64),
    }


def _report(fills: dict, names: tuple[str, ...]) -> str:
    """Format overall, edge, and per-feature MAE.

    Parameters
    ----------
    fills : dict
        Arrays from ``_fills``.
    names : tuple of str
        Feature names, length ``F``.

    Returns
    -------
    str
        Multiline table.
    """
    target = (fills["m_native"] > _OBS_CUT) & (fills["m_eval"] < _OBS_CUT)
    edge = _window_edge(fills["m_eval"] < _OBS_CUT) & target
    interior = target & ~edge
    repo_err = fills["repo"] - fills["truth"]
    ref_err = fills["reference"] - fills["truth"]
    diff = np.abs(fills["repo"] - fills["reference"])
    n_target = int(target.sum())
    if n_target == 0:
        edge_frac = float("nan")
        max_abs = float("nan")
    else:
        edge_frac = float(edge.sum()) / float(n_target)
        max_abs = float(diff[target].max())
    lines = [
        f"n_target {n_target}",
        f"edge_target_frac {edge_frac}",
        f"max_abs_fill_diff {max_abs}",
        f"mean_abs_fill_diff {_mae(diff, target)}",
        (
            "overall "
            f"repo {_mae(repo_err, target)} ref {_mae(ref_err, target)}"
        ),
        (
            "interior "
            f"repo {_mae(repo_err, interior)} ref {_mae(ref_err, interior)}"
        ),
        f"edge repo {_mae(repo_err, edge)} ref {_mae(ref_err, edge)}",
    ]
    for index, name in enumerate(names):
        chosen = target[:, :, index]
        lines.append(
            f"{name} repo {_mae(repo_err[:, :, index], chosen)} "
            f"ref {_mae(ref_err[:, :, index], chosen)}"
        )
    return "\n".join(lines)


def _parse_seed_span(text: str) -> range:
    """Parse ``0-19`` or ``5`` as an inclusive seed range.

    Parameters
    ----------
    text : str
        ``start-end`` or a single seed.

    Returns
    -------
    range
        Inclusive on both ends.

    Raises
    ------
    ValueError
        If the text is not one integer or an ascending pair.
    """
    parts = text.split("-")
    if len(parts) == 1:
        seed = int(parts[0])
        return range(seed, seed + 1)
    if len(parts) != 2:
        raise ValueError(f"mask-seeds must look like 0-19, got {text}")
    start = int(parts[0])
    end = int(parts[1])
    if end < start:
        raise ValueError(f"mask-seeds end is before start: {text}")
    return range(start, end + 1)


def _overall(fills: dict) -> tuple[float, float]:
    """Return overall MAE of the repo fill and the edge-target fraction.

    Parameters
    ----------
    fills : dict
        Arrays from ``_fills``.

    Returns
    -------
    tuple of float
        ``(mae, edge_fraction)``.
    """
    target = (fills["m_native"] > _OBS_CUT) & (fills["m_eval"] < _OBS_CUT)
    edge = _window_edge(fills["m_eval"] < _OBS_CUT) & target
    n_target = int(target.sum())
    if n_target == 0:
        return float("nan"), float("nan")
    mae = _mae(fills["repo"] - fills["truth"], target)
    return mae, float(edge.sum()) / float(n_target)


def _format_span(label: str, rows: list[tuple[float, float]]) -> str:
    """Format mean, population sd, min, max, and mean edge fraction.

    Parameters
    ----------
    label : str
        Row name, for example ``jax 0-19``.
    rows : list of tuple of float
        ``(mae, edge_fraction)`` per seed.

    Returns
    -------
    str
        One summary line.
    """
    mae = np.asarray([item[0] for item in rows], dtype=np.float64)
    frac = np.asarray([item[1] for item in rows], dtype=np.float64)
    return (
        f"draw {label} mean {mae.mean():.2f} sd {mae.std():.2f} "
        f"min {mae.min():.2f} max {mae.max():.2f} "
        f"edge_frac {frac.mean():.4f}"
    )


def _numpy_rows(
        fills: dict,
        means: np.ndarray,
        n_seeds: int,
        block_len: int,
) -> list[tuple[float, float]]:
    """Score numpy block masks on the audit's truth and mean.

    Parameters
    ----------
    fills : dict
        One JAX fill. Supplies truth and ``m_native``.
    means : numpy.ndarray
        Original-unit train means, shape ``(F,)``.
    n_seeds : int
        Seeds ``0 .. n_seeds - 1``.
    block_len : int
        Contiguous block length.

    Returns
    -------
    list of tuple of float
        ``(mae, edge_fraction)`` per numpy seed.
    """
    module = _reference_module()
    pack = {
        "truth": fills["truth"],
        "native": fills["m_native"],
        "means": means,
    }
    rows: list[tuple[float, float]] = []
    for seed in range(n_seeds):
        rows.append(_numpy_one(module, pack, seed, block_len))
    return rows


def _numpy_one(module, pack: dict, seed: int, block_len: int):
    """Score one numpy block mask.

    Parameters
    ----------
    module : module
        Reference ``common`` module.
    pack : dict
        ``truth``, ``native``, and ``means`` arrays.
    seed : int
        Numpy mask seed.
    block_len : int
        Contiguous block length.

    Returns
    -------
    tuple of float
        ``(mae, edge_fraction)``.
    """
    truth = pack["truth"]
    native = pack["native"]
    mask = module.draw_mask(native, "block", block_len=block_len, seed=seed)
    observed = np.where(mask > _OBS_CUT, truth, 0.0)
    pred = module.linear(observed, mask, pack["means"])
    target = (native > _OBS_CUT) & (mask < _OBS_CUT)
    edge = _window_edge(mask < _OBS_CUT) & target
    n_target = int(target.sum())
    if n_target == 0:
        return float("nan"), float("nan")
    return _mae(pred - truth, target), float(edge.sum()) / float(n_target)


def main(argv: list[str] | None = None) -> int:
    """Print the block-linear audit table.

    Parameters
    ----------
    argv : list of str or None, optional
        CLI args. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process status. 0 when the table was printed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--mask-seed", type=int, default=_DEFAULT_MASK_SEED)
    parser.add_argument(
        "--mask-seeds",
        default=None,
        help="Inclusive JAX seed span, e.g. 0-19",
    )
    parser.add_argument(
        "--reference-seeds",
        type=int,
        default=None,
        help="Numpy seeds 0..N-1 on the same truth and mean",
    )
    parser.add_argument("--block-len", type=int, default=_DEFAULT_BLOCK_LEN)
    args = parser.parse_args(argv)
    with Path(args.config).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    windows, scaler, names = _load(_REPO_ROOT, raw, args.max_windows)
    fills = _fills(windows, scaler, args.mask_seed, args.block_len)
    print(_report(fills, names))
    _print_seed_spans(windows, scaler, fills, args)
    return 0


def _print_seed_spans(windows, scaler, fills: dict, args) -> None:
    """Print the JAX and numpy seed summaries when those flags are set.

    Parameters
    ----------
    windows : SplitWindowBundle
        Report-split windows.
    scaler : FeatureScaler
        Supplies the original-unit mean.
    fills : dict
        Seed ``--mask-seed`` arrays. Numpy scores reuse their truth.
    args : argparse.Namespace
        ``mask_seeds``, ``reference_seeds``, and ``block_len``.
    """
    if args.mask_seeds:
        span = _parse_seed_span(args.mask_seeds)
        rows = [
            _overall(_fills(windows, scaler, seed, args.block_len))
            for seed in span
        ]
        label = f"jax {span.start}-{span.stop - 1}"
        print(_format_span(label, rows))
    if args.reference_seeds:
        means = np.asarray(scaler.original_unit_means(), dtype=np.float64)
        rows = _numpy_rows(fills, means, args.reference_seeds, args.block_len)
        end = args.reference_seeds - 1
        print(_format_span(f"numpy 0-{end}", rows))


if __name__ == "__main__":
    raise SystemExit(main())
