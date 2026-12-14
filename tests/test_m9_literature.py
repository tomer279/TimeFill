"""WP5 tests for the BeijingAir literature-protocol contract.

Hermetic: no checkpoint and no network. The PyPOTS comparison skips when
``pypots`` is not installed.

Tests
-----
test_protocol_windows_shape_and_sentinel
    Toy PyPOTS splits become ``(N, 24, F)`` with mask 1 on finite cells,
    sentinel 0 on native NaNs, and an indicating mask equal to the NaN XOR.
test_heldout_truth_absent_from_context
    A held-out truth of 1e9 stays on the truth array and is 0 in the context.
test_observed_zero_stays_numeric_for_methods
    The PyPOTS array keeps an observed 0 and hides the planted 1e9 as NaN.
test_masked_metrics_match_pypots_docstring
    MAE, MSE, and MRE on the PyPOTS docstring vectors match those examples.
test_masked_metrics_match_pypots_functions
    MAE, MSE, and MRE match ``pypots`` on those vectors when it is installed.
test_pypots_samples_keep_k_on_axis_1
    A ``(N, K, T, F)`` array with ``N == K`` is not transposed.
test_prepare_seed_requires_matching_masks
    Two loader calls with different masks raise, and matching calls return.
test_runner_hides_heldout_from_linear_and_locf
    A temp-folder run of linear and LOCF never receives the planted truth.
test_results_csv_upserts_one_method
    Writing a second method keeps the first row.
test_results_csv_keeps_each_seed
    Two seeds of one method stay, and a different protocol hash is refused.
test_unscored_nan_is_ignored
    A NaN outside the score mask does not change MAE, and a scored NaN raises.
test_train_protocol_cells_are_stored_as_missing
    Train held-out cells become the sentinel; the test cell stays the truth.
test_existing_csdi_checkpoint_skips_fit
    A sibling ``CSDI.pypots`` is loaded, and ``fit`` is not called.
"""

from __future__ import annotations

import numpy as np

_SEQ_LEN = 24
_N_FEATURES = 2
_N_TRAIN = 2
_N_VAL = 1
_N_TEST = 1
_N_WINDOWS = _N_TRAIN + _N_VAL + _N_TEST
_VAL_START = _N_TRAIN
_TEST_START = _N_TRAIN + _N_VAL
_TIME_ZERO = 1
_FEAT_ZERO = 0
_TIME_NATIVE = 2
_FEAT_NATIVE = 1
_TIME_HELD = 3
_FEAT_HELD = 1
_OBSERVED = 1.5
_OBSERVED_ZERO = 0.0
_HELD_OUT_VALUE = 1.0e9
_SENTINEL = 0.0
_MASK_OBSERVED = 1.0
_MASK_MISSING = 0.0
_ENTITY_ID = 0
_WINDOW_AXIS = 0
_TARGETS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
_PREDICTIONS = np.array([1.0, 2.0, 1.0, 4.0, 6.0])
_METRIC_MASK = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
_ABS_ERR_SUM = 3.0
_SQ_ERR_SUM = 5.0
_UNMASKED_COUNT = 5.0
_MASKED_ABS_ERR = 1.0
_MASKED_SQ_ERR = 1.0
_MASKED_COUNT = 2.0
_TARGET_ABS_SUM = 15.0
_MASKED_TARGET_ABS_SUM = 9.0
_MAE_UNMASKED = _ABS_ERR_SUM / _UNMASKED_COUNT
_MAE_MASKED = _MASKED_ABS_ERR / _MASKED_COUNT
_MSE_UNMASKED = _SQ_ERR_SUM / _UNMASKED_COUNT
_MSE_MASKED = _MASKED_SQ_ERR / _MASKED_COUNT
_MRE_UNMASKED = _ABS_ERR_SUM / _TARGET_ABS_SUM
_MRE_MASKED = _MASKED_ABS_ERR / _MASKED_TARGET_ABS_SUM
_METRIC_RTOL = 1.0e-6
_METRIC_ATOL = 1.0e-6
_TRAIN_X = "train_X"
_TRAIN_ORI = "train_X_ori"
_VAL_X = "val_X"
_VAL_ORI = "val_X_ori"
_TEST_X = "test_X"
_TEST_ORI = "test_X_ori"


def _toy_splits() -> dict[str, np.ndarray]:
    """Return one train/val/test PyPOTS split with known NaNs.

    Each array is ``(n, 24, F)``. One cell is an observed zero, one is
    native-missing, and one is held out with a planted truth.

    Returns
    -------
    dict of str to numpy.ndarray
        Keys ``train_X``, ``train_X_ori``, ``val_X``, ``val_X_ori``,
        ``test_X``, and ``test_X_ori``.
    """
    n_windows = _N_WINDOWS
    ori = np.full(
        (n_windows, _SEQ_LEN, _N_FEATURES),
        _OBSERVED,
        dtype=np.float64,
    )
    visible = ori.copy()
    ori[:, _TIME_ZERO, _FEAT_ZERO] = _OBSERVED_ZERO
    visible[:, _TIME_ZERO, _FEAT_ZERO] = _OBSERVED_ZERO
    ori[:, _TIME_NATIVE, _FEAT_NATIVE] = np.nan
    visible[:, _TIME_NATIVE, _FEAT_NATIVE] = np.nan
    ori[:, _TIME_HELD, _FEAT_HELD] = _HELD_OUT_VALUE
    visible[:, _TIME_HELD, _FEAT_HELD] = np.nan
    return {
        _TRAIN_X: visible[:_VAL_START],
        _TRAIN_ORI: ori[:_VAL_START],
        _VAL_X: visible[_VAL_START:_TEST_START],
        _VAL_ORI: ori[_VAL_START:_TEST_START],
        _TEST_X: visible[_TEST_START:],
        _TEST_ORI: ori[_TEST_START:],
    }


def _stack_pair(
        splits: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate train, val, and test along the window axis.

    Parameters
    ----------
    splits : dict of str to numpy.ndarray
        Output of ``_toy_splits``.

    Returns
    -------
    x : numpy.ndarray
        Stacked model inputs, shape ``(N, 24, F)``.
    ori : numpy.ndarray
        Stacked ground truth, same shape.
    """
    x = np.concatenate(
        [splits[_TRAIN_X], splits[_VAL_X], splits[_TEST_X]],
        axis=_WINDOW_AXIS,
    )
    ori = np.concatenate(
        [splits[_TRAIN_ORI], splits[_VAL_ORI], splits[_TEST_ORI]],
        axis=_WINDOW_AXIS,
    )
    return x, ori


def test_protocol_windows_shape_and_sentinel() -> None:
    """Stacked windows keep the PyPOTS NaN contract.

    Shape is ``(N, 24, F)``. Masks are 1 on finite cells. Native NaNs
    in the stored values are the sentinel, an observed zero stays zero,
    and the indicating mask is the XOR of the input NaNs.
    """
    from src.eval.literature import windows_from_pypots

    splits = _toy_splits()
    x_visible, x_ori = _stack_pair(splits)
    bundle = windows_from_pypots(splits)
    native_missing = np.isnan(x_ori)
    context_hidden = np.isnan(x_visible)
    indicating = context_hidden ^ native_missing
    derived = (bundle.native_masks == _MASK_OBSERVED) & (
        bundle.context_masks == _MASK_MISSING
    )
    zero_cell = (slice(None), _TIME_ZERO, _FEAT_ZERO)
    assert bundle.values.shape == (_N_WINDOWS, _SEQ_LEN, _N_FEATURES)
    assert np.all(bundle.native_masks[native_missing] == _MASK_MISSING)
    assert np.all(bundle.native_masks[~native_missing] == _MASK_OBSERVED)
    assert np.all(bundle.values[native_missing] == _SENTINEL)
    np.testing.assert_allclose(
        bundle.values[~native_missing],
        x_ori[~native_missing],
    )
    assert np.all(bundle.values[zero_cell] == _OBSERVED_ZERO)
    assert np.all(bundle.native_masks[zero_cell] == _MASK_OBSERVED)
    assert np.all(bundle.context_masks[zero_cell] == _MASK_OBSERVED)
    assert np.all(bundle.context_masks[context_hidden] == _MASK_MISSING)
    assert np.all(bundle.context_masks[~context_hidden] == _MASK_OBSERVED)
    np.testing.assert_array_equal(derived, indicating)
    assert bundle.entity_ids.shape == (_N_WINDOWS,)
    assert np.all(bundle.entity_ids == _ENTITY_ID)
    np.testing.assert_array_equal(bundle.train_idx, np.arange(_N_TRAIN))
    np.testing.assert_array_equal(
        bundle.val_idx,
        np.arange(_VAL_START, _TEST_START),
    )
    np.testing.assert_array_equal(
        bundle.test_idx,
        np.arange(_TEST_START, _N_WINDOWS),
    )


def test_heldout_truth_absent_from_context() -> None:
    """Held-out truth stays off the array a method is allowed to read.

    The planted cell is the sentinel in the context. It remains on the
    truth array, and the context matches the truth on visible cells,
    including the observed zero.
    """
    from src.eval.literature import context_from_truth, windows_from_pypots

    splits = _toy_splits()
    x_visible, x_ori = _stack_pair(splits)
    bundle = windows_from_pypots(splits)
    context = context_from_truth(bundle.values, bundle.context_masks)
    held = np.isnan(x_visible) & ~np.isnan(x_ori)
    visible = ~np.isnan(x_visible)
    assert np.all(context[held] == _SENTINEL)
    assert np.all(bundle.values[held] == _HELD_OUT_VALUE)
    assert not np.any(context == _HELD_OUT_VALUE)
    np.testing.assert_allclose(context[visible], bundle.values[visible])


def test_observed_zero_stays_numeric_for_methods() -> None:
    """The array handed to a method keeps an observed zero.

    Hidden cells, including the planted truth, are NaN. The observed
    zero is finite and equal to 0.
    """
    from src.eval.literature import array_with_hidden_nan, windows_from_pypots

    bundle = windows_from_pypots(_toy_splits())
    visible = array_with_hidden_nan(bundle.values, bundle.context_masks)
    zero_cell = (slice(None), _TIME_ZERO, _FEAT_ZERO)
    held = (slice(None), _TIME_HELD, _FEAT_HELD)
    assert np.all(np.isfinite(visible[zero_cell]))
    assert np.all(visible[zero_cell] == _OBSERVED_ZERO)
    assert np.all(bundle.context_masks[zero_cell] == _MASK_OBSERVED)
    assert np.all(np.isnan(visible[held]))
    assert not np.any(visible == _HELD_OUT_VALUE)


def test_masked_metrics_match_pypots_docstring() -> None:
    """Docstring vectors match the published MAE, MSE, and MRE.

    Unmasked and masked calls both use the PyPOTS example
    ``[1, 2, 3, 4, 5]`` against ``[1, 2, 1, 4, 6]``.
    """
    from src.eval.literature import masked_mae, masked_mre, masked_mse

    np.testing.assert_allclose(
        masked_mae(_PREDICTIONS, _TARGETS),
        _MAE_UNMASKED,
        rtol=_METRIC_RTOL,
        atol=_METRIC_ATOL,
    )
    np.testing.assert_allclose(
        masked_mae(_PREDICTIONS, _TARGETS, _METRIC_MASK),
        _MAE_MASKED,
        rtol=_METRIC_RTOL,
        atol=_METRIC_ATOL,
    )
    np.testing.assert_allclose(
        masked_mse(_PREDICTIONS, _TARGETS),
        _MSE_UNMASKED,
        rtol=_METRIC_RTOL,
        atol=_METRIC_ATOL,
    )
    np.testing.assert_allclose(
        masked_mse(_PREDICTIONS, _TARGETS, _METRIC_MASK),
        _MSE_MASKED,
        rtol=_METRIC_RTOL,
        atol=_METRIC_ATOL,
    )
    np.testing.assert_allclose(
        masked_mre(_PREDICTIONS, _TARGETS),
        _MRE_UNMASKED,
        rtol=_METRIC_RTOL,
        atol=_METRIC_ATOL,
    )
    np.testing.assert_allclose(
        masked_mre(_PREDICTIONS, _TARGETS, _METRIC_MASK),
        _MRE_MASKED,
        rtol=_METRIC_RTOL,
        atol=_METRIC_ATOL,
    )


def test_masked_metrics_match_pypots_functions() -> None:
    """Installed PyPOTS agrees on the docstring vectors.

    Skips when ``pypots`` is absent. Compares unmasked and masked MAE,
    MSE, and MRE.
    """
    import pytest

    pytest.importorskip("pypots")
    from pypots.nn.functional import calc_mae, calc_mre, calc_mse

    from src.eval.literature import masked_mae, masked_mre, masked_mse

    pairs = (
        (masked_mae, calc_mae),
        (masked_mse, calc_mse),
        (masked_mre, calc_mre),
    )
    for ours, theirs in pairs:
        np.testing.assert_allclose(
            ours(_PREDICTIONS, _TARGETS),
            float(theirs(_PREDICTIONS, _TARGETS)),
            rtol=_METRIC_RTOL,
            atol=_METRIC_ATOL,
        )
        np.testing.assert_allclose(
            ours(_PREDICTIONS, _TARGETS, _METRIC_MASK),
            float(theirs(_PREDICTIONS, _TARGETS, _METRIC_MASK)),
            rtol=_METRIC_RTOL,
            atol=_METRIC_ATOL,
        )


def _loader_toy(extra_hidden: bool) -> dict[str, np.ndarray]:
    """Return a tiny BenchPOTS dict with one native NaN.

    Parameters
    ----------
    extra_hidden : bool
        When true, one more input cell is NaN, so two calls disagree.

    Returns
    -------
    dict of str to numpy.ndarray
        ``train`` / ``val`` / ``test`` ``X`` and ``X_ori``.
    """
    ori = np.ones((_N_TRAIN, _SEQ_LEN, _N_FEATURES))
    ori[_FIRST_WINDOW, _TIME_ZERO, _FEAT_ZERO] = np.nan
    visible = ori.copy()
    visible[_FIRST_WINDOW, _TIME_NATIVE, _FEAT_NATIVE] = np.nan
    if extra_hidden:
        visible[_FIRST_WINDOW, _TIME_HELD, _FEAT_HELD] = np.nan
    packed = {}
    for name in ("train", "val", "test"):
        packed[name + "_X"] = visible.copy()
        packed[name + "_X_ori"] = ori.copy()
    return packed


_FIRST_WINDOW = 0
_SAMPLE_K = 2
_SAMPLE_N_OTHER = 3
_MARKER = 7.0
_K_AXIS_ON_SAMPLES = 1
_TIME_SLOT = 0
_FEAT_SLOT = 0


def test_pypots_samples_keep_k_on_axis_1() -> None:
    """``K`` on axis 1 stays there, including when ``N == K``.

    A leading ``K`` axis is still moved to axis 1 when the batch size
    is different from ``K``.
    """
    from scripts.run_m9_literature import _as_samples

    paired = np.zeros((_SAMPLE_K, _SAMPLE_K, 1, 1))
    paired[:, _K_AXIS_ON_SAMPLES, _TIME_SLOT, _FEAT_SLOT] = _MARKER
    kept = _as_samples(paired, _SAMPLE_K)
    assert kept.shape == (_SAMPLE_K, _SAMPLE_K, 1, 1)
    assert kept[_TIME_SLOT, _K_AXIS_ON_SAMPLES, _TIME_SLOT, _FEAT_SLOT] == (
        _MARKER
    )
    leading = np.zeros((_SAMPLE_K, _SAMPLE_N_OTHER, 1, 1))
    leading[_K_AXIS_ON_SAMPLES, _TIME_SLOT, _TIME_SLOT, _FEAT_SLOT] = _MARKER
    moved = _as_samples(leading, _SAMPLE_K)
    assert moved.shape == (_SAMPLE_N_OTHER, _SAMPLE_K, 1, 1)
    assert moved[_TIME_SLOT, _K_AXIS_ON_SAMPLES, _TIME_SLOT, _FEAT_SLOT] == (
        _MARKER
    )


def test_prepare_seed_requires_matching_masks(monkeypatch) -> None:
    """The prepare loader must be called twice and the masks must match.

    A second call that hides an extra cell raises. A matching pair
    returns a note that says the masks matched.
    """
    import pytest

    import scripts.prepare_m9_beijingair as prepare

    calls = {"n": 0}

    def matching(seed: int, pass_seed: bool) -> dict:
        calls["n"] += 1
        assert seed == _ENTITY_ID
        assert pass_seed is True
        return _loader_toy(False)

    monkeypatch.setattr(prepare, "_call_loader", matching)
    _data, note, _scaler_note = prepare._load_splits(_ENTITY_ID)
    assert calls["n"] == _SAMPLE_K
    assert "same context masks" in note

    def mismatch(seed: int, pass_seed: bool) -> dict:
        del seed, pass_seed
        calls["n"] += 1
        return _loader_toy(calls["n"] == _SAMPLE_K)

    calls["n"] = 0
    monkeypatch.setattr(prepare, "_call_loader", mismatch)
    with pytest.raises(ValueError, match="different context masks"):
        prepare._load_splits(_ENTITY_ID)
    assert calls["n"] == _SAMPLE_K


def test_runner_hides_heldout_from_linear_and_locf(tmp_path, monkeypatch) -> None:
    """Linear and LOCF receive the sentinel, not the planted truth.

    Builds a fake ``windows.npz`` and ``protocol_masks.npz``, then runs
    the literature script for those two methods.
    """
    from pathlib import Path

    import src.baselines.linear as linear_mod
    import src.baselines.locf as locf_mod
    from scripts.run_m9_literature import main
    from src.data.real.io import save_processed_dataset
    from src.data.real.specs import RealDataPaths
    from src.data.real.splits import SplitIndices
    from src.data.real.windows import RealWindowDataset

    values = np.full(
        (_N_WINDOWS, _SEQ_LEN, _N_FEATURES),
        _OBSERVED,
        dtype=np.float32,
    )
    native = np.ones_like(values)
    context = np.ones_like(values)
    values[_TEST_START, _TIME_HELD, _FEAT_HELD] = np.float32(_HELD_OUT_VALUE)
    context[_TEST_START, _TIME_HELD, _FEAT_HELD] = np.float32(_MASK_MISSING)
    processed = tmp_path / "processed"
    save_processed_dataset(
        RealWindowDataset(
            values=values,
            native_masks=native,
            entity_ids=np.zeros(_N_WINDOWS, dtype=np.int64),
        ),
        SplitIndices(
            train_idx=np.arange(_N_TRAIN, dtype=np.int64),
            val_idx=np.arange(_VAL_START, _TEST_START, dtype=np.int64),
            test_idx=np.arange(_TEST_START, _N_WINDOWS, dtype=np.int64),
        ),
        RealDataPaths(raw_dir=tmp_path / "raw", processed_dir=processed),
    )
    np.savez_compressed(processed / "protocol_masks.npz", context_masks=context)
    config_text = Path("configs/real_m9_beijingair.yaml").read_text(
        encoding="utf-8",
    )
    config_text = config_text.replace(
        "processed_dir: data/processed/m9_beijingair",
        'processed_dir: "' + processed.as_posix() + '"',
    )
    config_path = tmp_path / "real_m9_beijingair.yaml"
    config_path.write_text(config_text, encoding="utf-8")
    seen = []

    def _spy(original):
        def impute(self, values_in, mask):
            seen.append(np.asarray(values_in).copy())
            return original(self, values_in, mask)

        return impute

    monkeypatch.setattr(
        linear_mod.LinearImputer,
        "impute",
        _spy(linear_mod.LinearImputer.impute),
    )
    monkeypatch.setattr(
        locf_mod.LocfImputer,
        "impute",
        _spy(locf_mod.LocfImputer.impute),
    )
    out_csv = tmp_path / "results.csv"
    main(
        [
            "--config",
            str(config_path),
            "--out",
            str(out_csv),
            "--methods",
            "linear,locf",
            "--overwrite",
        ]
    )
    assert len(seen) == _SAMPLE_K
    held = (0, _TIME_HELD, _FEAT_HELD)
    for received in seen:
        assert received[held] == _SENTINEL
        assert not np.any(received == _HELD_OUT_VALUE)
    text = out_csv.read_text(encoding="utf-8")
    assert "linear" in text
    assert "locf" in text


def test_results_csv_upserts_one_method(tmp_path) -> None:
    """A second method is appended, and a repeat replaces only that row."""
    from scripts.run_m9_literature import _COLUMNS, _read_rows, _upsert_csv

    path = tmp_path / "results.csv"
    linear = {name: "1" for name in _COLUMNS}
    linear["method"] = "linear"
    linear["protocol_sha"] = "aaa"
    locf = {name: "2" for name in _COLUMNS}
    locf["method"] = "locf"
    locf["protocol_sha"] = "aaa"
    _upsert_csv(path, linear)
    _upsert_csv(path, locf)
    replaced = dict(locf)
    replaced["mae"] = "9"
    _upsert_csv(path, replaced)
    rows = _read_rows(path)
    assert [row["method"] for row in rows] == ["linear", "locf"]
    assert rows[1]["mae"] == "9"
    assert rows[0]["mae"] == "1"


def test_results_csv_keeps_each_seed(tmp_path) -> None:
    """Two seeds of one method stay, and a different protocol hash is refused."""
    import pytest

    from scripts.run_m9_literature import _COLUMNS, _read_rows, _upsert_csv

    path = tmp_path / "results.csv"
    seed_zero = {name: "1" for name in _COLUMNS}
    seed_zero["method"] = "saits"
    seed_zero["seed"] = "0"
    seed_zero["protocol_sha"] = "aaa"
    seed_one = dict(seed_zero)
    seed_one["seed"] = "1"
    seed_one["mae"] = "3"
    _upsert_csv(path, seed_zero)
    _upsert_csv(path, seed_one)
    rows = _read_rows(path)
    assert [(row["method"], row["seed"]) for row in rows] == [
        ("saits", "0"),
        ("saits", "1"),
    ]
    other = dict(seed_zero)
    other["protocol_sha"] = "bbb"
    with pytest.raises(ValueError, match="protocol"):
        _upsert_csv(path, other)


def test_unscored_nan_is_ignored() -> None:
    """A NaN outside the score mask does not change MAE, and a scored NaN raises."""
    import pytest

    from src.eval.literature import masked_mae

    pred = np.array([1.0, np.nan])
    targets = np.array([1.0, 5.0])
    mask = np.array([1.0, 0.0])
    assert masked_mae(pred, targets, mask) == pytest.approx(0.0)
    scored_nan = np.array([np.nan, 1.0])
    with pytest.raises(ValueError, match="scored"):
        masked_mae(scored_nan, targets, mask)


def test_train_protocol_cells_are_stored_as_missing() -> None:
    """Train held-out cells become the sentinel; the test cell stays the truth."""
    from src.eval.literature import hide_train_protocol_cells, windows_from_pypots

    bundle = windows_from_pypots(_toy_splits())
    aligned = hide_train_protocol_cells(bundle)
    train_held = (aligned.train_idx, _TIME_HELD, _FEAT_HELD)
    assert np.all(aligned.values[train_held] == _SENTINEL)
    assert np.all(aligned.native_masks[train_held] == _MASK_MISSING)
    test_held = (aligned.test_idx, _TIME_HELD, _FEAT_HELD)
    assert np.all(aligned.values[test_held] == _HELD_OUT_VALUE)
    assert np.all(aligned.native_masks[test_held] == _MASK_OBSERVED)


def test_existing_csdi_checkpoint_skips_fit(tmp_path) -> None:
    """A sibling ``CSDI.pypots`` is loaded, and ``fit`` is not called."""
    from scripts.run_m9_literature import _fit_predict

    class _Model:
        """Stand-in imputer with the two calls ``_fit_predict`` makes."""

        def __init__(self, saving_path):
            self.saving_path = saving_path
            self.loaded = ""
            self.fitted = False

        def load(self, path):
            """Record the checkpoint path."""
            self.loaded = path

        def fit(self, train_set, val_set):
            """Record that training was asked for."""
            del train_set, val_set
            self.fitted = True

        def predict(self, test_set):
            """Return one rank-3 imputation."""
            del test_set
            return {"imputation": np.zeros((_N_VAL, _N_FEATURES, _N_FEATURES))}

    saved_dir = tmp_path / "20261209_T121259"
    saved_dir.mkdir()
    checkpoint = saved_dir / "CSDI.pypots"
    checkpoint.write_bytes(b"weights")
    arrays = {
        "train_x": np.zeros((_N_VAL, _N_FEATURES, _N_FEATURES)),
        "val_x": np.zeros((_N_VAL, _N_FEATURES, _N_FEATURES)),
        "val_ori": np.zeros((_N_VAL, _N_FEATURES, _N_FEATURES)),
        "test_x": np.zeros((_N_VAL, _N_FEATURES, _N_FEATURES)),
    }
    model = _Model(str(tmp_path / "newrun"))
    _fit_predict(model, arrays, 1, 0)
    assert model.loaded == str(checkpoint)
    assert model.fitted is False
    bare = _Model(str(tmp_path / "empty" / "newrun"))
    _fit_predict(bare, arrays, 1, 0)
    assert bare.fitted is True
    assert bare.loaded == ""
