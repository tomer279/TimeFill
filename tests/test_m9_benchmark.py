"""WP3 tests for the M9 benchmark runner. Hermetic: no checkpoint and no network.

Tests
-----
test_gbm_row_is_degenerate_k1
    A GBM metrics row flattens to ``K = 1`` and ``degenerate_k1``.
test_timefill_pairs_keep_sample_seed_1
    TimeFill keeps mask seeds 0, 1, and 2 at sample seed 1.
test_prediction_slugs_do_not_collide
    The five M9 protocols get the slugs ``mcar10`` .. ``block16``.
test_prediction_npz_keys_and_float16
    Prediction NPZ stores the mask, truth, point, and float16 samples.
test_normalized_matches_cell_weighted_std
    Normalized MAE and CRPS are target-cell ``|error| / std``.
test_consistency_rejects_mae_drift
    A 0.01 MAE miss, or a different target count, raises ``ValueError``.
test_consistency_accepts_close_partner
    A row inside tolerance passes, a sample-seed-2 decoy is ignored, and
    a missing partner raises.
test_complete_grid_counts_timefill
    A short protocol raises, and a full one returns the TimeFill count.
test_session_timefill_point_is_median
    The stored point and normalized MAE follow the sample median.
test_prediction_npz_keeps_wide_samples_as_float32
    A sample above the float16 range is stored as float32.
test_claim_check_stops_at_first_protocol
    A claim mismatch raises before the next protocol runs.
test_skip_timefill_does_not_call_imputer
    A linear-only grid does not call the TimeFill imputer.
test_load_or_fit_uses_saved_gbm
    A saved GBM whose manifest hash differs raises, and fit is not called.
"""

from __future__ import annotations

_GBM_METHOD = "gbm"
_LINEAR_METHOD = "linear"
_TIMEFILL_METHOD = "timefill"
_ENSEMBLE = "ensemble"
_DEGENERATE_K1 = "degenerate_k1"
_POINT_MEDIAN = "median"
_SPLIT_NAME = "test"
_K_SAMPLES = 50
_POINT_K = 1

_MASK_SEEDS = (0, 1, 2)
_SAMPLE_SEEDS = (1, 2, 3)
_TIMEFILL_SAMPLE = 1
_DECOY_SAMPLE = 2
_MASK_SEED = 0
_TIMEFILL_PAIRS = 3

_MCAR_10 = 0.10
_MCAR_30 = 0.30
_MCAR_50 = 0.50
_BLOCK_8 = 8
_BLOCK_16 = 16
_PROTOCOL_SLUGS = ("mcar10", "mcar30", "mcar50", "block8", "block16")

_ROW = 0
_SCORED_TIME = 0
_HIDDEN_TIME = 1
_FEAT_A = 0
_FEAT_B = 1
_DRAW_LO = 0
_DRAW_HI = 1
_N_DRAWS = 2
_N_TIMES = 2
_N_FEATURES = 2
_DRAW_LOW = 0.0
_DRAW_HIGH = 2.0
_POINT_A = 2.0
_TRUTH_LEVEL = 0.0
_STD_A = 2.0
_STD_B = 4.0
_POISON = 100.0
_N_TARGETS = 2
_NORM_ATOL = 1.0e-6
_PAIR_FACTOR = 2.0

_SCORE = 0.0
_KEEP = 1.0
_NPZ_POINT = 1.5

_BASE_MAE = 1.0
_MAE_DRIFT = 0.01
_RMSE = 2.0
_CRPS = 1.5
_COVERAGE_50 = 0.5
_COVERAGE_90 = 0.9
_N_CELLS = 8
_N_CELLS_OFF = 9
_DECOY_MAE = 80.0
_CONSISTENCY_ATOL = 1.0e-3

_MAE_ATOL = 1.0e-5
_ALL_METHODS = (
    "timefill",
    "locf",
    "linear",
    "gbm",
    "linear_resid",
    "gbm_resid",
)
_LINEAR_RESID = "linear_resid"
_GBM_RESID = "gbm_resid"
_THIN_K = 8
_N_PAIRS = 9
_N_STUB_DRAWS = 3
_HIGH_DRAW_INDEX = 2
_HIGH_DRAW = 6.0
_MEDIAN_LEVEL = 0.0
_POSTERIOR_MEAN = 2.0
_STUB_POINT = 4.0
_STUB_QUANTILE = 9.0
_NORM_STD = 2.0
_QUANTILE_ENDS = 2
_SAMPLE_SEED_3 = 3
_CLOSE_GAP = 5.0e-4
_FLOAT16_OVERFLOW = 1.0e5
_BATCH_AXIS = 0
_SAMPLE_AXIS = 1
_TIME_AXIS = 1
_FEAT_AXIS = 2

_RUN_BATCH = 1
_RUN_TIME = 4
_RUN_FEATURES = 1
_RUN_LEVEL = 3.0
_RUN_RATE = 0.5
_RUN_K = 2
_FEATURE_NAME = "f0"
_SCALER_EPS = 1.0e-6

_GBM_DIR = "gbm"
_HASH_CHARS = 64
_SAVED_INDEX_HASH = "1" * _HASH_CHARS
_SAVED_WINDOWS_HASH = "2" * _HASH_CHARS
_OTHER_INDEX_HASH = "3" * _HASH_CHARS
_OTHER_WINDOWS_HASH = "4" * _HASH_CHARS
_META_NAME = "fit_meta.json"
_INDEX_KEY = "index_sha256"
_WINDOWS_KEY = "windows_sha256"


def _two_draw_crps(low: float, high: float, truth: float) -> float:
    """CRPS of two draws, matching ``_sorted_pairwise_mean`` in metrics.

    Parameters
    ----------
    low, high : float
        The two draws. Order does not matter.
    truth : float
        Target value.

    Returns
    -------
    float
        Empirical CRPS for ``K = 2``.
    """
    mean_abs = (abs(low - truth) + abs(high - truth)) / _N_DRAWS
    low_coeff = _DRAW_LO * _PAIR_FACTOR - _N_DRAWS + 1
    high_coeff = _DRAW_HI * _PAIR_FACTOR - _N_DRAWS + 1
    weighted = low_coeff * low + high_coeff * high
    pairwise = (_PAIR_FACTOR / (_N_DRAWS * _N_DRAWS)) * weighted
    return mean_abs - pairwise / _PAIR_FACTOR


def _normalized_case() -> tuple:
    """Two target cells plus a poisoned non-target, and the hand totals.

    Returns
    -------
    tuple
        ``truth, point, samples, target, std, nmae, ncrps``.
    """
    import numpy as np

    shape = (_RUN_BATCH, _N_TIMES, _N_FEATURES)
    truth = np.full(shape, _TRUTH_LEVEL, dtype=np.float64)
    point = np.zeros(shape, dtype=np.float64)
    samples = np.zeros((_RUN_BATCH, _N_DRAWS, _N_TIMES, _N_FEATURES))
    target = np.zeros(shape, dtype=bool)
    point[_ROW, _SCORED_TIME, _FEAT_A] = _POINT_A
    samples[_ROW, _DRAW_LO, _SCORED_TIME, _FEAT_A] = _DRAW_LOW
    samples[_ROW, _DRAW_HI, _SCORED_TIME, _FEAT_A] = _DRAW_HIGH
    target[_ROW, _SCORED_TIME, _FEAT_A] = True
    target[_ROW, _SCORED_TIME, _FEAT_B] = True
    point[_ROW, _HIDDEN_TIME, :] = _POISON
    samples[_ROW, :, _HIDDEN_TIME, :] = _POISON
    std = np.array([_STD_A, _STD_B], dtype=np.float64)
    cell_crps = _two_draw_crps(_DRAW_LOW, _DRAW_HIGH, _TRUTH_LEVEL)
    nmae = abs(_POINT_A - _TRUTH_LEVEL) / _STD_A / _N_TARGETS
    ncrps = (cell_crps / _STD_A) / _N_TARGETS
    return truth, point, samples, target, std, nmae, ncrps


def _timefill_record(mae: float, n_cells: int, sample: int):
    """One TimeFill MCAR row with the shared non-MAE scores.

    Parameters
    ----------
    mae : float
        Original-unit MAE.
    n_cells : int
        ``n_target_cells``.
    sample : int
        Sample seed.

    Returns
    -------
    MetricRecord
        Row whose other scores match ``_RMSE`` and the coverages.
    """
    from src.eval.m3_benchmark import (
        MetricRecord,
        ProtocolKey,
        RunMeta,
        ScoreBlock,
        SeedPair,
    )

    scores = ScoreBlock(
        mae=mae,
        rmse=_RMSE,
        crps=_CRPS,
        coverage_50=_COVERAGE_50,
        coverage_90=_COVERAGE_90,
    )
    meta = RunMeta(
        seeds=SeedPair(mask=_MASK_SEED, sample=sample),
        split=_SPLIT_NAME,
        k_samples=_K_SAMPLES,
        point_metrics=_ENSEMBLE,
    )
    return MetricRecord(
        method=_TIMEFILL_METHOD,
        protocol=ProtocolKey(name="mcar", mask_rate=_MCAR_10, block_len=None),
        scores=scores,
        meta=meta,
        n_target_cells=n_cells,
    )


def _write_rows(path, records) -> None:
    """Write ``records`` with the benchmark CSV assembler.

    Parameters
    ----------
    path : pathlib.Path
        Destination CSV.
    records : sequence of MetricRecord
        Rows in file order.
    """
    from src.eval.m3_benchmark import MetricsTableAssembler

    assembler = MetricsTableAssembler()
    for record in records:
        assembler.append(record)
    assembler.write_csv(path)


def _runner(tmp_path, runner_cls, methods: tuple[str, ...], point_estimate: str):
    """Tiny fitted scaler and one MCAR protocol, no checkpoint.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Unused artifact directory.
    runner_cls : type
        ``M3BenchmarkRunner`` or the M9 session subclass.
    methods : tuple of str
        Enabled method names.
    point_estimate : str
        ``mean`` or ``median`` stored on the grid.

    Returns
    -------
    runner_cls
        Constructed runner. The impute closure is the real one until replaced.
    """
    import jax.numpy as jnp

    from src.data.normalize import FeatureScaler, FeatureScalerOptions
    from src.eval.m3_benchmark import ProtocolKey, RunGrid, SeedPair
    from src.eval.m3_data import DataBundle, SplitWindowBundle

    raw = jnp.full(
        (_RUN_BATCH, _RUN_TIME, _RUN_FEATURES),
        _RUN_LEVEL,
        dtype=jnp.float32,
    )
    observed = jnp.ones_like(raw)
    scaler = FeatureScaler(
        eps=_SCALER_EPS,
        options=FeatureScalerOptions(feature_names=(_FEATURE_NAME,)),
    )
    scaler.fit(raw, observed)
    windows = SplitWindowBundle(
        values_n=scaler.transform(raw, observed),
        m_native=observed,
        split_name=_SPLIT_NAME,
    )
    data = DataBundle(
        windows=windows,
        scaler=scaler,
        config_feature_names=(_FEATURE_NAME,),
    )
    grid = RunGrid(
        protocols=(
            ProtocolKey(name="mcar", mask_rate=_RUN_RATE, block_len=None),
        ),
        methods=methods,
        seeds=SeedPair(mask=_MASK_SEED, sample=_TIMEFILL_SAMPLE),
        k_samples=_RUN_K,
        artifact_dir=tmp_path,
        point_estimate=point_estimate,
    )
    return runner_cls(data, object(), grid)


class _StubBaselines:
    """Constant point fill and a quantile bank shifted off that fill.

    Public methods
    --------------
    fill
        ``gbm`` repeats the point. Residual names return the shifted bank.
    describe
        Short label.

    Instance variables
    ------------------
    resid_k : int
        Ensemble size recorded on residual rows.
    """

    def __init__(self) -> None:
        """Store the residual ensemble size."""
        self.resid_k = _K_SAMPLES

    def fill(self, method: str, observations, mask):
        """Return a constant point and, for banks, a shifted sample stack.

        Parameters
        ----------
        method : str
            ``gbm``, ``linear_resid``, or ``gbm_resid``.
        observations, mask : array-like
            Original-unit context. ``mask`` is unused.

        Returns
        -------
        point, samples : numpy.ndarray
            Point ``(B, T, F)`` and samples ``(B, K, T, F)``.
        """
        del mask
        import numpy as np

        obs = np.asarray(observations)
        point = np.full(obs.shape, _STUB_POINT, dtype=np.float32)
        if method == _GBM_METHOD:
            return point, point[:, None, :, :]
        bank_shape = (
            obs.shape[_BATCH_AXIS],
            _N_STUB_DRAWS,
            obs.shape[_TIME_AXIS],
            obs.shape[_FEAT_AXIS],
        )
        bank = np.full(bank_shape, _STUB_QUANTILE, dtype=np.float32)
        return point, bank

    def describe(self) -> str:
        """Return a short label."""
        return "stub baselines"


def _punch_native_gap(session) -> None:
    """Mark one natively observed cell as missing."""
    from dataclasses import replace

    native = session.data.windows.m_native
    gapped = native.at[_ROW, _SCORED_TIME, _FEAT_A].set(_SCORE)
    session.data = replace(
        session.data,
        windows=replace(session.data.windows, m_native=gapped),
    )


def _install_timefill(session) -> None:
    """Replace TimeFill with draws whose median is not their mean."""
    import jax.numpy as jnp

    from src.eval.m3_benchmark import TimeFillResult

    shape = session.data.windows.m_native.shape
    draws = jnp.zeros((
        shape[_BATCH_AXIS],
        _N_STUB_DRAWS,
        shape[_TIME_AXIS],
        shape[_FEAT_AXIS],
    ))
    draws = draws.at[:, _HIGH_DRAW_INDEX].set(_HIGH_DRAW)
    mean = jnp.mean(draws, axis=_SAMPLE_AXIS)

    def _stub(_masks) -> TimeFillResult:
        return TimeFillResult(
            mean=mean,
            samples=draws,
            quantiles=jnp.zeros(shape + (_QUANTILE_ENDS,)),
            mean_n=mean,
            samples_n=draws,
        )

    session._timefill = _stub


def _refuse_fit(*_args, **_kwargs) -> None:
    """Raise when a baseline fit runs during a mismatch load."""
    raise AssertionError("fit was called")


def test_gbm_row_is_degenerate_k1() -> None:
    """GBM flattens to ``K = 1`` even when the stored ensemble size is 50."""
    from src.eval.m3_benchmark import (
        MetricRecord,
        ProtocolKey,
        RunMeta,
        ScoreBlock,
        SeedPair,
    )

    record = MetricRecord(
        method=_GBM_METHOD,
        protocol=ProtocolKey(name="mcar", mask_rate=_MCAR_10, block_len=None),
        scores=ScoreBlock(
            mae=_BASE_MAE,
            rmse=_RMSE,
            crps=_CRPS,
            coverage_50=_COVERAGE_50,
            coverage_90=_COVERAGE_90,
        ),
        meta=RunMeta(
            seeds=SeedPair(mask=_MASK_SEED, sample=_TIMEFILL_SAMPLE),
            split=_SPLIT_NAME,
            k_samples=_K_SAMPLES,
            point_metrics=_ENSEMBLE,
        ),
        n_target_cells=_N_CELLS,
    )
    payload = record.as_dict()
    assert payload["k_samples"] == _POINT_K
    assert payload["point_metrics"] == _DEGENERATE_K1


def test_timefill_pairs_keep_sample_seed_1() -> None:
    """Mask seeds 0, 1, 2 stay, and only sample seed 1 stays."""
    from src.eval.m3_benchmark import SeedPair
    from src.eval.m9_benchmark import timefill_pairs

    pairs = tuple(
        SeedPair(mask=mask, sample=sample)
        for mask in _MASK_SEEDS
        for sample in _SAMPLE_SEEDS
    )
    kept = timefill_pairs(pairs)
    found = {(pair.mask, pair.sample) for pair in kept}
    expected = {(mask, _TIMEFILL_SAMPLE) for mask in _MASK_SEEDS}
    assert len(kept) == _TIMEFILL_PAIRS
    assert found == expected


def test_prediction_slugs_do_not_collide() -> None:
    """MCAR rates and the two block lengths do not share a slug."""
    from src.eval.m3_benchmark import ProtocolKey
    from src.eval.m9_benchmark import prediction_slug

    protocols = (
        ProtocolKey(name="mcar", mask_rate=_MCAR_10, block_len=None),
        ProtocolKey(name="mcar", mask_rate=_MCAR_30, block_len=None),
        ProtocolKey(name="mcar", mask_rate=_MCAR_50, block_len=None),
        ProtocolKey(name="block", mask_rate=None, block_len=_BLOCK_8),
        ProtocolKey(name="block", mask_rate=None, block_len=_BLOCK_16),
    )
    slugs = tuple(prediction_slug(protocol) for protocol in protocols)
    assert slugs == _PROTOCOL_SLUGS
    assert len(set(slugs)) == len(_PROTOCOL_SLUGS)


def test_prediction_npz_keys_and_float16(tmp_path) -> None:
    """Two methods are stored. Samples are float16. TimeFill is absent."""
    import numpy as np

    from src.eval.m9_benchmark import write_prediction_npz

    shape = (_RUN_BATCH, _N_TIMES, _N_FEATURES)
    mask = np.full(shape, _KEEP, dtype=np.float32)
    mask[_ROW, _SCORED_TIME, _FEAT_A] = _SCORE
    truth = np.zeros(shape, dtype=np.float32)
    point = np.full(shape, _NPZ_POINT, dtype=np.float32)
    samples = np.zeros((_RUN_BATCH, _N_DRAWS, _N_TIMES, _N_FEATURES))
    arrays = {
        "metric_mask": mask,
        "truth": truth,
        "linear_point": point,
        "linear_samples": samples,
        "gbm_point": point,
        "gbm_samples": samples,
    }
    path = write_prediction_npz(tmp_path / "mcar10_m0_s1.npz", arrays)
    with np.load(path) as handle:
        assert float(handle["metric_mask"][_ROW, _SCORED_TIME, _FEAT_A]) == _SCORE
        assert handle["linear_samples"].dtype == np.float16
        assert handle["gbm_samples"].dtype == np.float16
        assert "linear_point" in handle.files
        assert "gbm_point" in handle.files
        assert "truth" in handle.files
        assert "timefill_point" not in handle.files
        assert "timefill_samples" not in handle.files


def test_normalized_matches_cell_weighted_std() -> None:
    """Target cells match ``|point - truth| / std`` and per-cell CRPS / std."""
    from src.eval.m9_benchmark import cell_weighted_normalized

    truth, point, samples, target, std, nmae, ncrps = _normalized_case()
    got_mae, got_crps = cell_weighted_normalized(
        truth,
        point,
        samples,
        target,
        std,
    )
    assert abs(got_mae - nmae) < _NORM_ATOL
    assert abs(got_crps - ncrps) < _NORM_ATOL


def test_consistency_rejects_mae_drift(tmp_path) -> None:
    """MAE off by 0.01 raises, and a different ``n_target_cells`` raises."""
    import pytest

    from src.eval.m9_benchmark import match_timefill_rows

    got = [_timefill_record(_BASE_MAE, _N_CELLS, _TIMEFILL_SAMPLE)]
    drifted = tmp_path / "drifted.csv"
    _write_rows(
        drifted,
        [
            _timefill_record(_BASE_MAE + _MAE_DRIFT, _N_CELLS, _TIMEFILL_SAMPLE),
            _timefill_record(_DECOY_MAE, _N_CELLS, _DECOY_SAMPLE),
        ],
    )
    counted = tmp_path / "counted.csv"
    _write_rows(
        counted,
        [_timefill_record(_BASE_MAE, _N_CELLS_OFF, _TIMEFILL_SAMPLE)],
    )
    with pytest.raises(ValueError):
        match_timefill_rows(got, drifted, atol=_CONSISTENCY_ATOL)
    with pytest.raises(ValueError):
        match_timefill_rows(got, counted, atol=_CONSISTENCY_ATOL)


def test_consistency_accepts_close_partner(tmp_path) -> None:
    """Tolerance passes, a sample-seed-2 decoy is ignored, a gap raises."""
    import pytest

    from src.eval.m9_benchmark import match_timefill_rows

    got = [_timefill_record(_BASE_MAE, _N_CELLS, _TIMEFILL_SAMPLE)]
    close = tmp_path / "close.csv"
    _write_rows(
        close,
        [
            _timefill_record(
                _BASE_MAE + _CLOSE_GAP,
                _N_CELLS,
                _TIMEFILL_SAMPLE,
            ),
            _timefill_record(_DECOY_MAE, _N_CELLS, _DECOY_SAMPLE),
        ],
    )
    match_timefill_rows(got, close, atol=_CONSISTENCY_ATOL)
    missing = tmp_path / "missing.csv"
    _write_rows(
        missing,
        [_timefill_record(_BASE_MAE, _N_CELLS, _DECOY_SAMPLE)],
    )
    with pytest.raises(ValueError):
        match_timefill_rows(got, missing, atol=_CONSISTENCY_ATOL)


def test_complete_grid_counts_timefill(tmp_path) -> None:
    """A short TimeFill count raises. A full grid returns that count."""
    from dataclasses import replace

    import pytest

    from src.eval.m3_benchmark import RunGrid, SeedPair
    from src.eval.m3_table import ProtocolKey
    from src.eval.m9_benchmark import _assert_complete

    protocol = ProtocolKey(name="mcar", mask_rate=_MCAR_10, block_len=None)
    pairs = tuple(
        SeedPair(mask=mask, sample=sample)
        for mask in _MASK_SEEDS
        for sample in _SAMPLE_SEEDS
    )
    grid = RunGrid(
        protocols=(protocol,),
        methods=(_TIMEFILL_METHOD, _GBM_METHOD),
        seeds=SeedPair(mask=_MASK_SEED, sample=_TIMEFILL_SAMPLE),
        k_samples=_K_SAMPLES,
        artifact_dir=tmp_path,
        point_estimate=_POINT_MEDIAN,
    )

    class _Plan:
        """Minimal plan with the two methods ``_assert_complete`` reads.

        Public methods
        --------------
        to_run_grid
            Return the stored grid.
        describe
            Short label.
        """

        def __init__(self, chosen) -> None:
            """Store seed pairs and one grid."""
            self.seed_pairs = pairs
            self._grid = chosen

        def to_run_grid(self):
            """Return the stored grid."""
            return self._grid

        def describe(self) -> str:
            """Return a short label."""
            return "complete-grid plan"

    class _Row:
        """One method × protocol counter row.

        Public methods
        --------------
        same
            Whether this row matches a method name.
        label
            Short method name.
        """

        def __init__(self, method: str) -> None:
            """Store the method on the shared protocol."""
            self.method = method
            self.protocol = protocol

        def same(self, method: str) -> bool:
            """Return whether ``method`` is this row's method."""
            return self.method == method

        def label(self) -> str:
            """Return the method name."""
            return self.method

    def _rows(timefill_n: int) -> list:
        counted = [_Row(_GBM_METHOD) for _ in range(_N_PAIRS)]
        counted.extend(_Row(_TIMEFILL_METHOD) for _ in range(timefill_n))
        return counted

    plan = _Plan(grid)
    with pytest.raises(ValueError):
        _assert_complete(plan, _rows(_TIMEFILL_PAIRS - 1))
    assert _assert_complete(plan, _rows(_TIMEFILL_PAIRS)) == _TIMEFILL_PAIRS
    bare = _Plan(replace(grid, methods=(_GBM_METHOD,)))
    with pytest.raises(ValueError, match="no TimeFill"):
        _assert_complete(bare, _rows(0))


def _assert_mask_and_files(session, tmp_path) -> None:
    """Native gaps stay unscored, and later pairs omit TimeFill arrays."""
    from dataclasses import replace

    import numpy as np

    from src.eval.m3_benchmark import SeedPair
    from src.eval.m9_benchmark import _methods_for_pair, prediction_slug

    mask = np.asarray(session._last_mask)
    assert float(mask[_ROW, _SCORED_TIME, _FEAT_A]) == _KEEP
    assert float(np.min(mask)) == _SCORE
    protocol = next(iter(session.grid.protocols))
    slug = prediction_slug(protocol)
    first = tmp_path / "preds" / f"{slug}_m{_MASK_SEED}_s{_TIMEFILL_SAMPLE}.npz"
    with np.load(first) as handle:
        stored = handle["timefill_point"][_ROW, _HIDDEN_TIME, _FEAT_A]
        sample_mean = float(np.mean(handle["timefill_samples"]))
        assert abs(float(stored) - _MEDIAN_LEVEL) < _MAE_ATOL
        assert abs(sample_mean - _POSTERIOR_MEAN) < _MAE_ATOL
        assert handle["timefill_point"].dtype == np.float32
    for sample in (_DECOY_SAMPLE, _SAMPLE_SEED_3):
        pair = SeedPair(mask=_MASK_SEED, sample=sample)
        session.grid = replace(
            session.grid,
            methods=_methods_for_pair(_ALL_METHODS, pair),
            seeds=pair,
        )
        session.collect()
        path = tmp_path / "preds" / f"{slug}_m{_MASK_SEED}_s{sample}.npz"
        with np.load(path) as handle:
            assert "timefill_point" not in handle.files
            assert "timefill_samples" not in handle.files
            assert "gbm_point" in handle.files


def test_session_timefill_point_is_median(tmp_path) -> None:
    """Stored point and normalized MAE follow the sample median."""
    from dataclasses import replace

    import numpy as np

    from src.eval.m9_benchmark import M9BenchmarkSession

    session = _runner(
        tmp_path,
        M9BenchmarkSession,
        _ALL_METHODS,
        _POINT_MEDIAN,
    )
    session.grid = replace(session.grid, k_samples=_THIN_K)
    session.baselines = _StubBaselines()
    session.std = np.array([_NORM_STD])
    session.pred_dir = tmp_path / "preds"
    _punch_native_gap(session)
    _install_timefill(session)
    rows, features = session.collect()[:2]
    by_method = {row.method: row for row in rows}
    median_mae = abs(_MEDIAN_LEVEL - _RUN_LEVEL)
    point_mae = abs(_STUB_POINT - _RUN_LEVEL)
    quantile_mae = abs(_STUB_QUANTILE - _RUN_LEVEL)
    assert set(by_method) == set(_ALL_METHODS)
    assert by_method[_TIMEFILL_METHOD].n_target_cells > 0
    assert abs(by_method[_TIMEFILL_METHOD].scores.mae - median_mae) < _MAE_ATOL
    assert abs(by_method[_GBM_METHOD].scores.mae - point_mae) < _MAE_ATOL
    assert abs(by_method[_GBM_RESID].scores.mae - point_mae) < _MAE_ATOL
    assert abs(by_method[_LINEAR_RESID].scores.mae - quantile_mae) > _MAE_ATOL
    assert by_method[_LINEAR_RESID].as_dict()["k_samples"] == _K_SAMPLES
    assert by_method[_GBM_RESID].as_dict()["k_samples"] == _K_SAMPLES
    assert by_method[_GBM_METHOD].as_dict()["k_samples"] == _POINT_K
    feature_mae = {row["method"]: row["mae"] for row in features}
    assert abs(feature_mae[_TIMEFILL_METHOD] - median_mae) < _MAE_ATOL
    assert abs(feature_mae[_GBM_METHOD] - point_mae) < _MAE_ATOL
    norm = next(
        row for row in session.normalized_rows
        if row["method"] == _TIMEFILL_METHOD
    )
    assert abs(norm["mae"] * _NORM_STD - median_mae) < _MAE_ATOL
    _assert_mask_and_files(session, tmp_path)


def test_prediction_npz_keeps_wide_samples_as_float32(tmp_path) -> None:
    """A sample past the float16 range is stored as float32."""
    import numpy as np

    from src.eval.m9_benchmark import write_prediction_npz

    shape = (_RUN_BATCH, _N_TIMES, _N_FEATURES)
    samples = np.full(
        (_RUN_BATCH, _N_DRAWS, _N_TIMES, _N_FEATURES),
        _FLOAT16_OVERFLOW,
        dtype=np.float32,
    )
    arrays = {
        "metric_mask": np.zeros(shape, dtype=np.float32),
        "truth": np.zeros(shape, dtype=np.float32),
        "gbm_point": np.zeros(shape, dtype=np.float32),
        "gbm_samples": samples,
    }
    path = write_prediction_npz(tmp_path / "over.npz", arrays)
    with np.load(path) as handle:
        assert handle["gbm_samples"].dtype == np.float32
        assert float(handle["gbm_samples"][_ROW, _DRAW_LO, _SCORED_TIME, _FEAT_A]) == (
            _FLOAT16_OVERFLOW
        )
        assert handle["gbm_point"].dtype == np.float32


def test_claim_check_stops_at_first_protocol(tmp_path) -> None:
    """A mismatched TimeFill row raises before the next protocol starts."""
    from dataclasses import replace

    import pytest

    from src.eval.m3_table import ProtocolKey
    from src.eval.m9_benchmark import M9BenchmarkSession

    session = _runner(
        tmp_path,
        M9BenchmarkSession,
        (_TIMEFILL_METHOD, _LINEAR_METHOD),
        _POINT_MEDIAN,
    )
    first = ProtocolKey(name="mcar", mask_rate=_MCAR_10, block_len=None)
    second = ProtocolKey(name="mcar", mask_rate=_MCAR_30, block_len=None)
    session.grid = replace(session.grid, protocols=(first, second))
    _install_timefill(session)
    calls = {"n": 0}
    score_one = session._timefill

    def _count(masks):
        calls["n"] += 1
        return score_one(masks)

    session._timefill = _count
    reference = tmp_path / "reference.csv"
    _write_rows(
        reference,
        [_timefill_record(_DECOY_MAE, _N_CELLS, _TIMEFILL_SAMPLE)],
    )
    session.reference_csv = reference
    with pytest.raises(ValueError):
        session.collect()
    assert calls["n"] == 1


def test_skip_timefill_does_not_call_imputer(tmp_path) -> None:
    """``methods=("linear",)`` never calls the TimeFill impute closure."""
    from src.eval.m3_benchmark import M3BenchmarkRunner

    def _refuse_impute(*_args, **_kwargs):
        raise RuntimeError("timefill impute was called")

    runner = _runner(
        tmp_path,
        M3BenchmarkRunner,
        (_LINEAR_METHOD,),
        _POINT_MEDIAN,
    )
    runner._impute_run = _refuse_impute
    rows, _features, _view = runner.collect()
    assert [row.method for row in rows] == [_LINEAR_METHOD]


def test_load_or_fit_uses_saved_gbm(tmp_path, monkeypatch) -> None:
    """A mismatched saved GBM raises ``ValueError`` and does not fit again."""
    import json

    import pytest

    from src.eval.m9_benchmark import FittedBaselines

    monkeypatch.setattr("src.baselines.gbm.GbmImputer.fit", _refuse_fit)
    monkeypatch.setattr(
        "src.baselines.residual_bank.ResidualBankEnsemble.fit",
        _refuse_fit,
    )
    root = tmp_path / "baselines"
    saved = root / _GBM_DIR
    saved.mkdir(parents=True)
    meta = {
        _INDEX_KEY: _SAVED_INDEX_HASH,
        _WINDOWS_KEY: _SAVED_WINDOWS_HASH,
    }
    (saved / _META_NAME).write_text(json.dumps(meta), encoding="utf-8")
    spec = {
        "artifact_dir": root,
        "manifest": {
            _INDEX_KEY: _OTHER_INDEX_HASH,
            _WINDOWS_KEY: _OTHER_WINDOWS_HASH,
        },
    }
    with pytest.raises(ValueError):
        FittedBaselines.load_or_fit(spec)
