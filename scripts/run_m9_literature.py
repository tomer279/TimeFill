"""Score linear, LOCF, CSDI, SAITS, BRITS, and TimeFill on one protocol.

The protocol is the saved BeijingAir point-10% masks. Every method reads
``context_from_truth`` and is scored on the same indicating mask.
Probabilistic MAE / MSE / MRE use the mean over ``K`` samples.

CSDI width is the CSDI paper appendix, not the TSI-Bench HPO file.
shortcut: those widths, swap in the Awesome_Imputation yaml when it is local.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# pylint: disable=wrong-import-position
from src.baselines.linear import LinearImputer
from src.baselines.locf import LocfImputer
from src.data.normalize import FeatureScaler, resolve_scaler_path
from src.data.real import load_processed_dataset
from src.data.real_config import load_real_m2_config
from src.data.schema import FEATURE_AXIS, MASK_MISSING, MASK_OBSERVED, TIME_AXIS
from src.eval.literature import (
    array_with_hidden_nan,
    context_from_truth,
    masked_mae,
    masked_mre,
    masked_mse,
)
from src.eval.m3_benchmark import ImputeContextRequest
from src.eval.metrics import EvalTensors, ImputationEvaluator
from src.sample.reverse_sde import (
    ImputeQuery,
    ReverseSDEImputer,
    grid_timestamps,
    resolve_sample_t_eps,
)
from src.train.artifacts import (
    load_checkpoint_with_config,
    resolve_artifact_paths,
)
# pylint: enable=wrong-import-position

_DEFAULT_CONFIG = _REPO_ROOT / "configs" / "real_m9_beijingair.yaml"
_DEFAULT_CSV = _REPO_ROOT / "artifacts" / "m9" / "literature" / "results.csv"
_DOCS_CSV = _REPO_ROOT / "docs" / "m9_literature_results.csv"
_DOCS_META = _REPO_ROOT / "docs" / "m9_literature_run.json"
_MASKS_NAME = "protocol_masks.npz"
_CONTEXT_MASKS = "context_masks"
_SEED = 0
_HASH_CHUNK = 1024 * 1024
_POINT_PARAM_COUNT = 0
_SAMPLE_AXIS = 1
_K_AXIS = 0
_N_AXIS = 1
_BATCH_AXIS = 0
_TIME_IN_SAMPLE = 2
_FEAT_IN_SAMPLE = 3
_METHODS = (
    "linear",
    "locf",
    "lerp",
    "locf_pypots",
    "csdi",
    "saits",
    "brits",
    "timefill",
)
_POINT_METHODS = frozenset({"linear", "locf"})
_PYPOTS_POINT = frozenset({"lerp", "locf_pypots"})
_PYPOTS_METHODS = frozenset({"csdi", "saits", "brits"})
_PROBABILISTIC = frozenset({"csdi", "timefill"})
_BANNED_PREFIXES = (
    "artifacts/m2",
    "artifacts/m3",
    "artifacts/m7",
    "artifacts/m7_5",
    "artifacts/m8",
)
_COLUMNS = (
    "method",
    "mae",
    "mse",
    "mre",
    "crps",
    "coverage_90",
    "n_target_cells",
    "seconds",
    "seed",
    "param_count",
    "protocol_sha",
    "checkpoint_sha",
    "device",
)
# shortcut: CSDI paper appendix E.2.1 plus the official embedding sizes.
# Upgrade when Awesome_Imputation/benchmark_code is in this repo.
_CSDI_WIDTH = {
    "n_layers": 4,
    "n_heads": 8,
    "n_channels": 64,
    "d_time_embedding": 128,
    "d_feature_embedding": 16,
    "d_diffusion_embedding": 128,
}
# shortcut: PyPOTS quick-start widths. Upgrade with the TSI-Bench HPO file.
_SAITS_WIDTH = {
    "n_layers": 2,
    "d_model": 256,
    "d_ffn": 128,
    "n_heads": 4,
    "d_k": 64,
    "d_v": 64,
    "dropout": 0.1,
}
# shortcut: no documented BeijingAir hidden size. Upgrade with the HPO file.
_BRITS_HIDDEN = 64
_CSDI_DEFAULTS = (
    "n_diffusion_steps=50, schedule=quad, beta_start=0.0001, "
    "beta_end=0.5, target_strategy=random, epochs=100, batch_size=32"
)
_VERSION_PACKAGES = ("pypots", "benchpots", "pygrinder", "tsdb", "numpy")


@dataclass(frozen=True)
class _TestView:
    """Test-split arrays a method may read, plus the shared score mask.

    Public methods
    --------------
    n_targets
        Count of scored cells.
    point_errors
        MAE, MSE, and MRE of one finite fill.

    Instance variables
    ------------------
    context : numpy.ndarray
        Sentinel on hidden cells.
    mask : numpy.ndarray
        Context mask. ``1`` is visible.
    truth : numpy.ndarray
        Stored ground truth.
    indicating : numpy.ndarray
        ``1`` on scored cells.
    """

    context: np.ndarray
    mask: np.ndarray
    truth: np.ndarray
    indicating: np.ndarray

    def n_targets(self) -> int:
        """Return the number of scored cells.

        Returns
        -------
        int
            Sum of the indicating mask.
        """
        return int(np.sum(self.indicating))

    def point_errors(
            self,
            filled: np.ndarray,
    ) -> tuple[float, float, float]:
        """Score one fill with the PyPOTS formulas.

        Parameters
        ----------
        filled : numpy.ndarray
            Finite imputation, same shape as ``truth``.

        Returns
        -------
        tuple of float
            MAE, MSE, MRE on the indicating mask.
        """
        return (
            masked_mae(filled, self.truth, self.indicating),
            masked_mse(filled, self.truth, self.indicating),
            masked_mre(filled, self.truth, self.indicating),
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the literature-run CLI.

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
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=_DEFAULT_CSV)
    parser.add_argument(
        "--methods",
        default=",".join(_METHODS),
        help="Comma-separated method names",
    )
    parser.add_argument("--seed", type=int, default=_SEED)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace rows for the named methods when those rows already exist",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Score the requested methods and write the results table."""
    args = parse_args(argv)
    methods = _parse_methods(args.methods)
    config = load_real_m2_config(args.config)
    out_csv = _resolve(args.out)
    _refuse_banned(out_csv)
    _require_ready(methods, config)
    processed = config.data.resolve_processed_dir(_REPO_ROOT)
    protocol_sha = _file_sha(processed / _MASKS_NAME)
    _refuse_protocol(out_csv, protocol_sha)
    _refuse_method_clash(out_csv, methods, args.seed, args.overwrite)
    if out_csv.resolve() == _DEFAULT_CSV.resolve():
        _refuse_protocol(_DOCS_CSV, protocol_sha)
        _refuse_method_clash(_DOCS_CSV, methods, args.seed, args.overwrite)
    bundle = _load_bundle(processed)
    view = _test_view(bundle)
    means = _feature_means(bundle)
    compute = _compute_note()
    run = {
        "means": means,
        "config": config,
        "seed": int(args.seed),
        "protocol_sha": protocol_sha,
        "compute": compute,
    }
    for name in methods:
        row = _score_one(name, bundle, view, run)
        _commit_row(out_csv, row, config, args.seed, methods, compute)
    print(f"wrote {out_csv}")


def _parse_methods(text: str) -> tuple[str, ...]:
    """Split and check a comma-separated method list.

    Parameters
    ----------
    text : str
        CLI value.

    Returns
    -------
    tuple of str
        Method names in the requested order.

    Raises
    ------
    ValueError
        On an empty list or an unknown name.
    """
    names = tuple(part.strip() for part in text.split(",") if part.strip())
    if not names:
        raise ValueError("methods must name at least one method")
    unknown = [name for name in names if name not in _METHODS]
    if unknown:
        raise ValueError(f"unknown methods {unknown}; choose from {_METHODS}")
    return names


def _resolve(path: Path) -> Path:
    """Resolve ``path`` against the repo root when it is relative.

    Parameters
    ----------
    path : pathlib.Path
        CLI path.

    Returns
    -------
    pathlib.Path
        Absolute path.
    """
    if path.is_absolute():
        return path
    return _REPO_ROOT / path


def _refuse_banned(path: Path) -> None:
    """Raise when ``path`` is under a frozen artifact directory.

    Parameters
    ----------
    path : pathlib.Path
        Destination file.

    Raises
    ------
    ValueError
        When the relative path starts with a banned prefix.
    """
    try:
        relative = path.resolve().relative_to(_REPO_ROOT.resolve())
    except ValueError:
        return
    text = relative.as_posix()
    for prefix in _BANNED_PREFIXES:
        if text == prefix or text.startswith(prefix + "/"):
            raise ValueError(f"refusing to write {text}")


def _refuse_protocol(path: Path, protocol_sha: str) -> None:
    """Raise when ``path`` already holds a different mask file.

    Parameters
    ----------
    path : pathlib.Path
        Results CSV. A missing file is allowed.
    protocol_sha : str
        SHA-256 of the current ``protocol_masks.npz``.

    Raises
    ------
    ValueError
        When an existing row names another protocol hash.
    """
    for row in _read_rows(path):
        previous = row.get("protocol_sha", "")
        if previous != protocol_sha:
            raise ValueError(
                f"{path} was scored on protocol {previous}, "
                f"not {protocol_sha}"
            )


def _refuse_method_clash(
        path: Path,
        methods: tuple[str, ...],
        seed: int,
        overwrite: bool,
) -> None:
    """Raise when this method and seed already have a row.

    A different seed of the same method is not a clash.

    Parameters
    ----------
    path : pathlib.Path
        Results CSV. A missing file is not a clash.
    methods : tuple of str
        Methods this run will score.
    seed : int
        Seed column this run will write.
    overwrite : bool
        When true, an existing row for this seed may be replaced.

    Raises
    ------
    FileExistsError
        When one of ``methods`` at ``seed`` is already in the file.
    """
    if overwrite or not path.is_file():
        return
    wanted = {(name, str(seed)) for name in methods}
    present = {
        (row["method"], str(row["seed"])) for row in _read_rows(path)
    }
    clash = sorted(wanted & present)
    if clash:
        raise FileExistsError(
            f"{path} already has {clash}; pass --overwrite to replace them"
        )


def _require_ready(methods: tuple[str, ...], config) -> None:
    """Fail before any fit if a requested dependency is missing.

    Parameters
    ----------
    methods : tuple of str
        Methods that will be scored.
    config : RealM2Config
        Train config, used for the TimeFill checkpoint path.

    Raises
    ------
    FileNotFoundError
        When TimeFill was requested and the checkpoint is absent.
    ModuleNotFoundError
        When a PyPOTS method was requested and ``pypots`` is absent.
    """
    if "timefill" in methods:
        paths = resolve_artifact_paths(config.train.protocol.artifact_dir)
        checkpoint = paths.best_checkpoint()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                "TimeFill checkpoint missing at "
                f"{checkpoint}. Train with scripts/train_m2_real.py "
                "--config configs/real_m9_beijingair.yaml"
            )
    needs_pypots = _PYPOTS_METHODS | _PYPOTS_POINT
    if any(name in needs_pypots for name in methods):
        import pypots  # noqa: F401


def _load_bundle(processed: Path):
    """Load saved windows and the protocol context masks.

    Parameters
    ----------
    processed : pathlib.Path
        ``data/processed/m9_beijingair``.

    Returns
    -------
    ProtocolWindows
        Windows whose context masks are the saved protocol masks.
    """
    from src.eval.literature import ProtocolWindows

    dataset, split = load_processed_dataset(processed)
    masks_path = processed / _MASKS_NAME
    with np.load(masks_path, allow_pickle=False) as handle:
        context = np.asarray(handle[_CONTEXT_MASKS], dtype=np.float64)
    if context.shape != dataset.values.shape:
        raise ValueError(
            f"context mask shape {context.shape} != "
            f"values shape {dataset.values.shape}"
        )
    return ProtocolWindows(
        values=np.asarray(dataset.values, dtype=np.float64),
        native_masks=np.asarray(dataset.native_masks, dtype=np.float64),
        context_masks=context,
        entity_ids=np.asarray(dataset.entity_ids),
        train_idx=np.asarray(split.train_idx, dtype=np.int64),
        val_idx=np.asarray(split.val_idx, dtype=np.int64),
        test_idx=np.asarray(split.test_idx, dtype=np.int64),
    )


def _test_view(bundle) -> _TestView:
    """Slice the test windows into the context a method may read.

    Parameters
    ----------
    bundle : ProtocolWindows
        Full stacked protocol.

    Returns
    -------
    _TestView
        Test context, mask, truth, and indicating mask.
    """
    idx = bundle.test_idx
    values = bundle.values[idx]
    context_masks = bundle.context_masks[idx]
    return _TestView(
        context=np.asarray(context_from_truth(values, context_masks)),
        mask=context_masks,
        truth=values,
        indicating=np.asarray(bundle.indicating_mask()[idx], dtype=np.float64),
    )


def _feature_means(bundle) -> np.ndarray:
    """Mean of natively observed train cells, per feature.

    Parameters
    ----------
    bundle : ProtocolWindows
        Full stack, in the stored (protocol z-score) units.

    Returns
    -------
    numpy.ndarray
        Vector shaped ``(F,)``.

    Raises
    ------
    ValueError
        When a feature has no observed train cell.
    """
    idx = bundle.train_idx
    observed = bundle.native_masks[idx] == MASK_OBSERVED
    chosen = np.asarray(bundle.values[idx], dtype=np.float64)
    totals = np.sum(np.where(observed, chosen, 0.0), axis=(0, TIME_AXIS))
    counts = np.sum(observed, axis=(0, TIME_AXIS))
    if np.any(counts == 0):
        raise ValueError("a feature has no observed train cell")
    return totals / counts


def _score_one(name, bundle, view, run) -> dict:
    """Score one method on the shared test view.

    Parameters
    ----------
    name : str
        Method name.
    bundle : ProtocolWindows
        Full stack, used by the neural fits.
    view : _TestView
        Test context and score mask.
    run : dict
        ``means``, ``config``, and ``seed``.

    Returns
    -------
    dict
        One results-table row.
    """
    if name in _POINT_METHODS:
        row = _score_point(name, view, run["means"], run["seed"])
    elif name in _PYPOTS_POINT:
        row = _score_pypots_point(name, view, run["seed"])
    elif name in _PYPOTS_METHODS:
        row = _score_pypots(name, bundle, view, run["config"], run["seed"])
    else:
        row = _score_timefill(view, run["config"], run["seed"])
    row["protocol_sha"] = run["protocol_sha"]
    row["device"] = _device_for(name, run["compute"])
    row.setdefault("checkpoint_sha", "")
    return row


def _score_point(name, view, means, seed) -> dict:
    """Fit nothing. Fill the test context with linear or LOCF.

    Parameters
    ----------
    name : str
        ``linear`` or ``locf``.
    view : _TestView
        Test context.
    means : numpy.ndarray
        Train-feature means.
    seed : int
        Recorded seed. These methods do not use it.

    Returns
    -------
    dict
        One row. CRPS and coverage are blank.
    """
    started = time.perf_counter()
    imputer = _point_imputer(name, means)
    filled = np.asarray(
        imputer.impute(jnp.asarray(view.context), jnp.asarray(view.mask))
    )
    return _row(
        name,
        view,
        filled,
        _meta(started, seed, _POINT_PARAM_COUNT, "", ""),
    )


def _point_imputer(name: str, means: np.ndarray):
    """Build the linear or LOCF imputer.

    Parameters
    ----------
    name : str
        ``linear`` or ``locf``.
    means : numpy.ndarray
        Train-feature means.

    Returns
    -------
    LinearImputer or LocfImputer
        Ready to impute.
    """
    vector = jnp.asarray(means, dtype=jnp.float32)
    if name == "linear":
        return LinearImputer(vector)
    return LocfImputer(vector)


def _score_pypots(name, bundle, view, config, seed) -> dict:
    """Fit one PyPOTS model on the masked train set and score the test set.

    Parameters
    ----------
    name : str
        ``csdi``, ``saits``, or ``brits``.
    bundle : ProtocolWindows
        Full stack.
    view : _TestView
        Test score mask. The model is given NaNs, not this truth.
    config : RealM2Config
        Supplies ``K`` for CSDI.
    seed : int
        Torch and NumPy seed.

    Returns
    -------
    dict
        One row. CRPS is filled for CSDI only.
    """
    started = time.perf_counter()
    k_samples = int(config.sample.k_samples) if name in _PROBABILISTIC else 1
    train_x, _train_ori = _split_arrays(bundle, bundle.train_idx)
    val_x, val_ori = _split_arrays(bundle, bundle.val_idx)
    test_x = array_with_hidden_nan(view.truth, view.mask)
    saving = _resolve(
        Path("artifacts") / "m9" / "literature" / name
    )
    saving.mkdir(parents=True, exist_ok=True)
    model = _make_pypots(
        name,
        int(train_x.shape[TIME_AXIS]),
        int(train_x.shape[FEATURE_AXIS]),
        str(saving),
    )
    samples = _fit_predict(
        model,
        {
            "train_x": train_x,
            "val_x": val_x,
            "val_ori": val_ori,
            "test_x": test_x,
        },
        k_samples,
        seed,
    )
    mean = np.mean(samples, axis=_SAMPLE_AXIS)
    crps, coverage = _maybe_prob(name, view, mean, samples)
    return _row(
        name,
        view,
        mean,
        _meta(started, seed, _torch_param_count(model), crps, coverage),
    )


def _make_pypots(name, n_steps, n_features, saving_path):
    """Construct one PyPOTS imputer at the documented fallback width.

    Parameters
    ----------
    name : str
        ``csdi``, ``saits``, or ``brits``.
    n_steps : int
        Window length.
    n_features : int
        Feature count.
    saving_path : str
        Checkpoint directory.

    Returns
    -------
    object
        An unfitted PyPOTS imputer.
    """
    if name == "csdi":
        from pypots.imputation import CSDI

        return CSDI(
            n_steps=n_steps,
            n_features=n_features,
            saving_path=saving_path,
            **_CSDI_WIDTH,
        )
    if name == "saits":
        from pypots.imputation import SAITS

        return SAITS(
            n_steps=n_steps,
            n_features=n_features,
            saving_path=saving_path,
            **_SAITS_WIDTH,
        )
    from pypots.imputation import BRITS

    return BRITS(
        n_steps=n_steps,
        n_features=n_features,
        rnn_hidden_size=_BRITS_HIDDEN,
        saving_path=saving_path,
    )


def _split_arrays(bundle, idx):
    """Return masked ``X`` and ``X_ori`` for one split.

    ``X`` is NaN on every hidden cell. ``X_ori`` is NaN only on native
    missing cells, so a validation metric can see the held-out truth.

    Parameters
    ----------
    bundle : ProtocolWindows
        Full stack.
    idx : numpy.ndarray
        Split indices.

    Returns
    -------
    visible : numpy.ndarray
        Model input.
    ori : numpy.ndarray
        Ground truth with native NaNs restored.
    """
    values = bundle.values[idx]
    ori = np.array(np.asarray(values), dtype=np.float64, copy=True)
    native_missing = np.asarray(bundle.native_masks[idx]) == MASK_MISSING
    ori[native_missing] = np.nan
    visible = array_with_hidden_nan(values, bundle.context_masks[idx])
    return visible, ori


def _score_pypots_point(name, view, seed) -> dict:
    """Score PyPOTS ``Lerp`` or ``LOCF`` on the masked test array.

    These are the paper's edge rules. The repo ``linear`` and ``locf``
    rows stay separate. Neither class is fit.

    Parameters
    ----------
    name : str
        ``lerp`` or ``locf_pypots``.
    view : _TestView
        Test context. The model receives NaNs, not the truth.
    seed : int
        Recorded seed. These methods do not use it.

    Returns
    -------
    dict
        One row. CRPS and coverage are blank.
    """
    started = time.perf_counter()
    test_x = array_with_hidden_nan(view.truth, view.mask)
    model = _pypots_point_model(name)
    filled = np.asarray(model.predict({"X": test_x})["imputation"])
    return _row(
        name,
        view,
        filled,
        _meta(started, seed, _POINT_PARAM_COUNT, "", ""),
    )


def _pypots_point_model(name: str):
    """Build a stateless PyPOTS interpolator.

    Parameters
    ----------
    name : str
        ``lerp`` or ``locf_pypots``.

    Returns
    -------
    object
        ``Lerp()`` or ``LOCF()`` at the installed defaults.
    """
    if name == "lerp":
        from pypots.imputation import Lerp

        return Lerp()
    from pypots.imputation import LOCF

    return LOCF()


def _saved_csdi(model) -> Path | None:
    """Return a finished CSDI checkpoint beside this run, if one exists.

    PyPOTS puts each fit in a new timestamped directory. A sibling
    ``CSDI.pypots`` is the train that already finished. Loading it skips
    another 100 epochs.

    Parameters
    ----------
    model : object
        Constructed imputer. ``saving_path`` is this run's directory.

    Returns
    -------
    pathlib.Path or None
        Newest checkpoint, or None when this model has no saved CSDI file.
    """
    saving = getattr(model, "saving_path", None)
    if not saving:
        return None
    found = [
        path
        for path in Path(saving).parent.glob("*/CSDI.pypots")
        if path.is_file()
    ]
    if not found:
        return None
    return max(found, key=lambda path: path.stat().st_mtime)


def _fit_predict(model, arrays, k_samples, seed):
    """Fit on masked train ``X`` with a val set, then predict test ``X``.

    Train ``X`` has no ``X_ori``. The val set has both, so the installed
    checkpoint rule can score the protocol's held-out cells. Those cells
    are not in the training input. An existing ``CSDI.pypots`` is loaded
    instead of calling ``fit``.

    Parameters
    ----------
    model : object
        PyPOTS imputer.
    arrays : dict
        ``train_x``, ``val_x``, ``val_ori``, and ``test_x``.
    k_samples : int
        Draws requested when the model accepts ``n_sampling_times``.
    seed : int
        Torch and NumPy seed, set before ``fit``.

    Returns
    -------
    numpy.ndarray
        Samples shaped ``(N, K, T, F)``.
    """
    import inspect

    np.random.seed(seed)
    saved = _saved_csdi(model)
    if saved is None:
        # Loading a checkpoint does not need torch. The CI stand-in has none.
        try:
            import torch
        except ModuleNotFoundError:
            torch = None
        if torch is not None:
            torch.manual_seed(seed)
        model.fit(
            {"X": np.asarray(arrays["train_x"], dtype=np.float32)},
            val_set={
                "X": np.asarray(arrays["val_x"], dtype=np.float32),
                "X_ori": np.asarray(arrays["val_ori"], dtype=np.float32),
            },
        )
    else:
        print(f"loading {saved} and skipping fit")
        model.load(str(saved))
    predict_kwargs = {}
    parameters = inspect.signature(model.predict).parameters
    if "n_sampling_times" in parameters:
        predict_kwargs["n_sampling_times"] = int(k_samples)
    result = model.predict(
        {"X": np.asarray(arrays["test_x"], dtype=np.float32)},
        **predict_kwargs,
    )
    return _as_samples(result["imputation"], int(k_samples))


def _as_samples(imputation, k_samples: int) -> np.ndarray:
    """Reshape a PyPOTS imputation array to ``(N, K, T, F)``.

    Parameters
    ----------
    imputation : array-like
        Rank 3 ``(N, T, F)`` or rank 4 with ``K`` on axis 0 or 1.
    k_samples : int
        Expected draw count when the array is rank 4.

    Returns
    -------
    numpy.ndarray
        Samples shaped ``(N, K, T, F)``.

    Raises
    ------
    ValueError
        When the rank or ``K`` axis is not recognized.
    """
    array = np.asarray(imputation)
    if array.ndim == 3:
        return np.expand_dims(array, _SAMPLE_AXIS)
    if array.ndim != 4:
        raise ValueError(f"imputation rank {array.ndim} is not 3 or 4")
    # PyPOTS puts K on axis 1. Check that before axis 0 so N == K stays put.
    if int(array.shape[_SAMPLE_AXIS]) == k_samples:
        return array
    if int(array.shape[_K_AXIS]) == k_samples:
        return np.transpose(
            array,
            (_N_AXIS, _K_AXIS, _TIME_IN_SAMPLE, _FEAT_IN_SAMPLE),
        )
    raise ValueError(
        f"imputation shape {array.shape} does not contain K={k_samples}"
    )


def _torch_param_count(model) -> int:
    """Count trainable tensors on a PyPOTS module.

    Parameters
    ----------
    model : object
        PyPOTS imputer with a ``.model``.

    Returns
    -------
    int
        Sum of parameter elements.
    """
    module = getattr(model, "model", model)
    return int(sum(int(param.numel()) for param in module.parameters()))


def _score_timefill(view, config, seed) -> dict:
    """Impute the test context with the saved TimeFill checkpoint.

    The context is scaled with the checkpoint scaler before sampling.
    Samples are inverse-transformed with an all-ones mask so imputed
    cells, which the scaler treats as missing, return to stored units.

    Parameters
    ----------
    view : _TestView
        Test context in stored units.
    config : RealM2Config
        Checkpoint directory and ``K``.
    seed : int
        Sampling seed.

    Returns
    -------
    dict
        One row with CRPS and coverage on the indicating mask.
    """
    started = time.perf_counter()
    context, scaler, param_count, checkpoint_sha = _load_timefill(config)
    observed = np.asarray(
        scaler.transform(view.context, view.mask),
        dtype=np.float64,
    )
    raw = _sample_chunks(
        context,
        observed,
        view.mask,
        {
            "k_samples": int(config.sample.k_samples),
            "seed": seed,
            "chunk": int(config.data.batch_size),
        },
    )
    samples = _to_stored_units(scaler, raw)
    mean = np.mean(samples, axis=_SAMPLE_AXIS)
    crps, coverage = _maybe_prob("timefill", view, mean, samples)
    row = _row(
        "timefill",
        view,
        mean,
        _meta(started, seed, param_count, crps, coverage),
    )
    row["checkpoint_sha"] = checkpoint_sha
    return row


def _load_timefill(config):
    """Load the checkpoint, scaler, and reverse-SDE context.

    Parameters
    ----------
    config : RealM2Config
        Literature train config.

    Returns
    -------
    context : ImputeContext
        Ready sampler.
    scaler : FeatureScaler
        Train scaler whose inverse returns stored units.
    param_count : int
        Number of array elements in the score net.
    checkpoint_sha : str
        SHA-256 of the best checkpoint file.
    """
    import equinox as eqx

    paths = resolve_artifact_paths(config.train.protocol.artifact_dir)
    key = jax.random.PRNGKey(int(config.train.protocol.seed))
    model = load_checkpoint_with_config(
        paths.best_checkpoint(),
        int(config.data.n_features),
        key,
    )
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
    param_count = int(sum(int(leaf.size) for leaf in leaves))
    checkpoint_sha = _file_sha(paths.best_checkpoint())
    protocol = config.train.protocol
    context = ImputeContextRequest(
        model=model,
        sde_cfg=config.sde,
        t_eps=resolve_sample_t_eps(config.sample.t_eps, protocol.t_eps),
        solver_steps=int(config.sample.solver_steps),
        diffusion_impl=str(config.sample.diffusion_impl),
        observed_mode=str(config.sample.observed_mode),
        parameterization=str(protocol.parameterization),
    ).build()
    scaler = FeatureScaler.load(resolve_scaler_path(paths.checkpoint_dir()))
    return context, scaler, param_count, checkpoint_sha


def _sample_chunks(context, observations, masks, plan):
    """Draw posterior samples in batches.

    Parameters
    ----------
    context : ImputeContext
        Reverse-SDE context.
    observations : numpy.ndarray
        Context values, sentinel on hidden cells.
    masks : numpy.ndarray
        Context mask.
    plan : dict
        ``k_samples``, ``seed``, and ``chunk``.

    Returns
    -------
    numpy.ndarray
        Samples shaped ``(N, K, T, F)`` in the model's normalized units.
    """
    timestamps = grid_timestamps(int(observations.shape[TIME_AXIS]))
    key = jax.random.PRNGKey(int(plan["seed"]))
    imputer = ReverseSDEImputer(context)
    pieces = []
    n_rows = int(observations.shape[_BATCH_AXIS])
    if n_rows == 0:
        raise ValueError("test split is empty")
    chunk = int(plan["chunk"])
    k_samples = int(plan["k_samples"])
    for start in range(0, n_rows, chunk):
        stop = min(start + chunk, n_rows)
        key, sub = jax.random.split(key)
        samples, _mean, _quantiles = imputer.impute(
            ImputeQuery(
                observations=jnp.asarray(observations[start:stop]),
                mask=jnp.asarray(masks[start:stop]),
                timestamps=timestamps,
                key=sub,
                k_samples=k_samples,
            )
        )
        pieces.append(np.asarray(samples))
    return np.concatenate(pieces, axis=_BATCH_AXIS)


def _to_stored_units(scaler: FeatureScaler, samples: np.ndarray) -> np.ndarray:
    """Inverse the train scaler on every cell, including imputations.

    ``FeatureScaler.inverse_transform`` writes the sentinel where the mask
    is 0. The imputed cells are those positions, so the mask is all ones.

    Parameters
    ----------
    scaler : FeatureScaler
        Scaler fitted on the stored windows.
    samples : numpy.ndarray
        Model-space samples ``(N, K, T, F)``.

    Returns
    -------
    numpy.ndarray
        Samples in the stored protocol units.
    """
    n_rows = int(samples.shape[_BATCH_AXIS])
    k_samples = int(samples.shape[_SAMPLE_AXIS])
    seq_len = int(samples.shape[_TIME_IN_SAMPLE])
    n_features = int(samples.shape[_FEAT_IN_SAMPLE])
    flat = samples.reshape(n_rows * k_samples, seq_len, n_features)
    ones = np.ones_like(flat)
    restored = np.asarray(scaler.inverse_transform(flat, ones))
    return restored.reshape(n_rows, k_samples, seq_len, n_features)


def _maybe_prob(name, view, mean, samples):
    """Return CRPS and coverage for a probabilistic method.

    Parameters
    ----------
    name : str
        Method name.
    view : _TestView
        Score mask. ``1`` on a target becomes ``0`` for the evaluator.
    mean : numpy.ndarray
        Mean over samples.
    samples : numpy.ndarray
        ``(N, K, T, F)`` in the same units as ``view.truth``.

    Returns
    -------
    crps : float or str
        CRPS, or ``""`` for a point method.
    coverage : float or str
        90% coverage, or ``""``.
    """
    if name not in _PROBABILISTIC:
        return "", ""
    eval_mask = np.where(
        view.indicating == MASK_OBSERVED,
        MASK_MISSING,
        MASK_OBSERVED,
    )
    table = ImputationEvaluator(point_estimate="mean").compute(
        EvalTensors(
            truth=jnp.asarray(view.truth),
            mean=jnp.asarray(mean),
            samples=jnp.asarray(samples),
            mask=jnp.asarray(eval_mask),
        )
    )
    return float(table.crps), float(table.coverage_90)


def _meta(started, seed, param_count, crps, coverage) -> dict:
    """Pack the fields that are not the imputation itself.

    Parameters
    ----------
    started : float
        ``perf_counter`` value from before the method ran.
    seed : int
        Recorded seed.
    param_count : int
        Parameter count. Zero for linear and LOCF.
    crps : float or str
        CRPS, or ``""`` when the method has no samples.
    coverage : float or str
        90% coverage, or ``""``.

    Returns
    -------
    dict
        Timing and bookkeeping fields for one row.
    """
    return {
        "started": started,
        "seed": seed,
        "param_count": param_count,
        "crps": crps,
        "coverage": coverage,
    }


def _row(name, view, filled, meta) -> dict:
    """Build one CSV row.

    Parameters
    ----------
    name : str
        Method name.
    view : _TestView
        Supplies the errors and the target count.
    filled : numpy.ndarray
        Point fill. For probabilistic methods this is the mean over ``K``.
    meta : dict
        Output of ``_meta``.

    Returns
    -------
    dict
        One results row.
    """
    mae, mse, mre = view.point_errors(np.asarray(filled))
    return {
        "method": name,
        "mae": mae,
        "mse": mse,
        "mre": mre,
        "crps": meta["crps"],
        "coverage_90": meta["coverage"],
        "n_target_cells": view.n_targets(),
        "seconds": float(time.perf_counter() - meta["started"]),
        "seed": int(meta["seed"]),
        "param_count": int(meta["param_count"]),
        "protocol_sha": "",
        "checkpoint_sha": "",
        "device": "",
    }


def _commit_row(out_csv, row, config, seed, methods, compute) -> None:
    """Upsert one finished row so a later crash keeps it.

    The docs copy is written only for the default results path, so a
    smoke run with ``--out`` elsewhere does not touch ``docs/``.

    Parameters
    ----------
    out_csv : pathlib.Path
        Artifact results path.
    row : dict
        The method that just finished.
    config : RealM2Config
        Recorded ``K``.
    seed : int
        Score seed.
    methods : tuple of str
        Methods this process was asked to score.
    compute : dict
        Hardware note taken at the start of the run.
    """
    _upsert_csv(out_csv, row)
    if out_csv.resolve() != _DEFAULT_CSV.resolve():
        return
    _upsert_csv(_DOCS_CSV, row)
    _write_meta(config, seed, methods, compute, _read_rows(out_csv))


def _read_rows(path: Path) -> list[dict]:
    """Return CSV rows, or an empty list when the file is absent.

    Parameters
    ----------
    path : pathlib.Path
        Results CSV.

    Returns
    -------
    list of dict
        Existing rows.
    """
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _upsert_csv(path: Path, row: dict) -> None:
    """Insert or replace ``row`` by method and seed.

    Parameters
    ----------
    path : pathlib.Path
        Results CSV.
    row : dict
        New row. Other method/seed pairs are kept.

    Raises
    ------
    ValueError
        When an existing row was scored on a different protocol hash.
    """
    kept = []
    replaced = False
    identity = (str(row["method"]), str(row["seed"]))
    for old in _read_rows(path):
        previous = old.get("protocol_sha", "")
        if previous != row["protocol_sha"]:
            raise ValueError(
                f"{path} was scored on protocol {previous}, "
                f"not {row['protocol_sha']}"
            )
        if (str(old["method"]), str(old["seed"])) == identity:
            kept.append(row)
            replaced = True
        else:
            kept.append(old)
    if not replaced:
        kept.append(row)
    _write_csv(path, kept)


def _file_sha(path: Path) -> str:
    """Return the SHA-256 hex digest of ``path``.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.

    Returns
    -------
    str
        Hex digest.
    """
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        chunk = handle.read(_HASH_CHUNK)
        while chunk:
            digest.update(chunk)
            chunk = handle.read(_HASH_CHUNK)
    return digest.hexdigest()


def _device_for(name: str, compute: dict) -> str:
    """Return the device string recorded on one result row.

    Parameters
    ----------
    name : str
        Method name.
    compute : dict
        Output of ``_compute_note``.

    Returns
    -------
    str
        ``cpu`` for the repo imputers, the JAX device for TimeFill,
        and the torch device for PyPOTS methods.
    """
    if name in _POINT_METHODS:
        return "cpu"
    if name == "timefill":
        return ",".join(compute["jax_devices"])
    return str(compute.get("torch_device", "cpu"))


def _compute_note() -> dict:
    """Record the machine and the JAX / torch devices.

    Returns
    -------
    dict
        Platform, JAX backend, and torch device when torch is installed.
    """
    import platform

    note = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
    }
    try:
        import torch
    except ImportError:
        note["torch_device"] = "torch not installed"
        return note
    note["torch_cuda"] = bool(torch.cuda.is_available())
    note["torch_device"] = "cuda" if torch.cuda.is_available() else "cpu"
    return note


def _write_meta(config, seed, methods, compute, rows) -> None:
    """Rewrite the committable run note from the rows saved so far.

    Parameters
    ----------
    config : RealM2Config
        Recorded ``K``.
    seed : int
        Score seed.
    methods : tuple of str
        Methods requested in this process.
    compute : dict
        Hardware note.
    rows : list of dict
        Rows currently in the results CSV.
    """
    payload = {
        "seed": int(seed),
        "k_samples": int(config.sample.k_samples),
        "point_reduction": "mean over K for csdi and timefill",
        "one_seed": (
            "The spec allows one seed only for CSDI and TimeFill, and "
            "asks for 3 seeds for the other methods when compute allows. "
            "Rows are keyed by method and seed. SAITS and BRITS should "
            "be run at seeds 0, 1, and 2. This process does not launch that."
        ),
        "csdi_width": _CSDI_WIDTH,
        "csdi_constructor_defaults": _CSDI_DEFAULTS,
        "saits_width": _SAITS_WIDTH,
        "brits_rnn_hidden_size": _BRITS_HIDDEN,
        "locf_pypots": "LOCF() with the installed first_step_imputation default",
        "lerp": "Lerp(), edges back-filled and forward-filled",
        "timefill_train_masks": (
            "Train windows store the protocol context mask as the native "
            "mask, with the sentinel on hidden cells. Val and test native "
            "masks stay the dataset's own missingness. The trainer still "
            "draws its mixed masks on top. Scoring uses the protocol masks."
        ),
        "methods_this_process": list(methods),
        "compute": compute,
        "versions": _package_versions(),
        "rows": rows,
        "no_win_claimed": True,
    }
    _DOCS_META.parent.mkdir(parents=True, exist_ok=True)
    _DOCS_META.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Write ``rows`` with the locked column order.

    Parameters
    ----------
    path : pathlib.Path
        Destination CSV.
    rows : list of dict
        Result rows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _package_versions() -> dict[str, str]:
    """Return installed versions of the packages this run used.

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


if __name__ == "__main__":
    main()
