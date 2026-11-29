"""Charts drop right-pad steps on a series that is not a multiple of T."""

from __future__ import annotations

import numpy as np
import pytest

from app.plot_impute import SeriesPlotRequest, visible_plot_request
from app.schema_validate import ValidatedFrame
from app.window_adapter import WindowAdaptRequest, adapt_validated_frame
from src.data.schema import MASK_OBSERVED

_SEQ_LEN = 64
_N_ROWS = 70
_PAD_FILL = 99.0
_FEATURE = "PM2.5"


def _last_window_request() -> tuple[SeriesPlotRequest, int]:
    """Build the padded last window of a 70-row series."""
    values = np.arange(_N_ROWS, dtype=np.float32).reshape(_N_ROWS, 1)
    mask = np.full((_N_ROWS, 1), MASK_OBSERVED, dtype=np.float32)
    adapted = adapt_validated_frame(
        ValidatedFrame(
            values=values,
            native_mask=mask,
            feature_names=(_FEATURE,),
            timestamps=None,
            entity_id=None,
        ),
        WindowAdaptRequest(seq_len=_SEQ_LEN, max_windows=None),
    )
    win = adapted.n_windows() - 1
    real_len = int(adapted.valid_len[win])
    mean = np.full(_SEQ_LEN, _PAD_FILL, dtype=np.float32)
    mean[:real_len] = adapted.values[win, :real_len, 0]
    request = SeriesPlotRequest(
        observations=adapted.values[win, :, 0],
        mask=adapted.native_mask[win, :, 0],
        mean=mean,
        quantile_low=mean,
        quantile_high=mean,
        samples=None,
        feature_name=_FEATURE,
        real_len=real_len,
    )
    return request, real_len


def test_seventy_rows_drop_pad_before_plot() -> None:
    """70 rows / T=64: the last window plots 6 steps, not a 58-step pad tail."""
    request, real_len = _last_window_request()
    assert real_len == _N_ROWS - _SEQ_LEN
    visible = visible_plot_request(request)
    assert int(visible.mean.shape[0]) == real_len
    assert float(np.max(visible.mean)) != _PAD_FILL
    assert not np.any(np.isnan(visible.observations))


def test_seventy_rows_both_charts_stop_at_real_len() -> None:
    """Gap chart and fill chart both end on the last real hour."""
    pytest.importorskip("plotly")
    from app.plot_impute import (
        figure_imputed_mean_bands,
        figure_original_with_gaps,
    )

    request, real_len = _last_window_request()
    gap = figure_original_with_gaps(request)
    filled = figure_imputed_mean_bands(request)
    assert len(gap.data[0].y) == real_len
    best = [trace for trace in filled.data if trace.name == "Best estimate"]
    assert len(best) == 1
    assert len(best[0].y) == real_len
    assert _PAD_FILL not in list(best[0].y)
