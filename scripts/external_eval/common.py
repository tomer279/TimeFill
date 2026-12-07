"""Independent re-implementation of the TimeFill M3 protocol (numpy only).

Reference code from the external evaluation (Dec 2026). Not part of the
claim pipeline: M9 ports these baselines into src/baselines/ with tests.
See docs/milestone_9_plan.md.
"""
import numpy as np

FEATS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
import os
from pathlib import Path
# Repo root: scripts/external_eval/ -> repo. Override with TIMEFILL_ROOT.
DATA = os.environ.get("TIMEFILL_ROOT", str(Path(__file__).resolve().parents[2]))


def load():
    d = np.load(f"{DATA}/data/processed/m2/windows.npz")
    s = np.load(f"{DATA}/artifacts/m2/checkpoints/feature_scaler.npz")
    v = d["values"].astype(np.float64)
    m = d["native_masks"].astype(np.float64)
    split = {k: d[f"{k}_idx"] for k in ("train", "val", "test")}
    return v, m, split, s["mean"].astype(np.float64), s["std"].astype(np.float64)


def draw_mask(m_native, protocol, rate=None, block_len=8, seed=0):
    """Return m_eval (1=context available). Targets: m_native==1 & m_eval==0."""
    rng = np.random.default_rng(seed)
    B, T, F = m_native.shape
    if protocol == "mcar":
        art = (rng.random(m_native.shape) >= rate).astype(np.float64)
    else:
        starts = rng.integers(0, T - block_len + 1, size=(B, F))
        t = np.arange(T)[None, :, None]
        miss = (t >= starts[:, None, :]) & (t < starts[:, None, :] + block_len)
        art = (~miss).astype(np.float64)
    return m_native * art


def neighbors(x, m):
    """prev/next observed value and index along time for every cell. (B,T,F)."""
    B, T, F = x.shape
    t = np.arange(T)[None, :, None] * np.ones((B, 1, F), dtype=int)
    obs = m > 0.5
    prev_idx = np.where(obs, t, -1)
    prev_idx = np.maximum.accumulate(prev_idx, axis=1)
    nxt = np.where(obs, t, T)
    next_idx = np.flip(np.minimum.accumulate(np.flip(nxt, 1), axis=1), 1)
    bi = np.arange(B)[:, None, None]
    fi = np.arange(F)[None, None, :]
    prev_val = x[bi, np.clip(prev_idx, 0, T - 1), fi]
    next_val = x[bi, np.clip(next_idx, 0, T - 1), fi]
    return prev_idx, prev_val, next_idx, next_val, t


def locf(x, m, means):
    p_i, p_v, _, _, _ = neighbors(x, m)
    out = np.where(p_i >= 0, p_v, means[None, None, :])
    return np.where(m > 0.5, x, out)


def linear(x, m, means):
    p_i, p_v, n_i, n_v, t = neighbors(x, m)
    T = x.shape[1]
    ok = (p_i >= 0) & (n_i < T)
    w = np.where(ok, (t - p_i) / np.maximum(n_i - p_i, 1), 0.0)
    out = np.where(ok, p_v + w * (n_v - p_v), means[None, None, :])
    return np.where(m > 0.5, x, out)


def gap_distance(m):
    """Distance (steps) to the nearest observed cell of the same feature; 99 if none."""
    B, T, F = m.shape
    p_i, _, n_i, _, t = neighbors(np.zeros_like(m), m)
    dp = np.where(p_i >= 0, t - p_i, 99)
    dn = np.where(n_i < T, n_i - t, 99)
    return np.minimum(dp, dn)


def crps_ens(samples, y):
    """samples (N,K), y (N,) -> per-cell CRPS (same estimator as src/eval/metrics.py)."""
    a = np.mean(np.abs(samples - y[:, None]), axis=1)
    s = np.sort(samples, axis=1)
    K = s.shape[1]
    # mean_{k,j}|x_k-x_j| via sorted formula
    coef = (2 * np.arange(1, K + 1) - K - 1)
    pair = 2 * np.sum(s * coef[None, :], axis=1) / (K * K)
    return a - 0.5 * pair


def score(truth, mean, target, std, samples=None):
    """Aggregate + per-feature metrics. target: bool (B,T,F). samples (B,K,T,F) or None."""
    res = {}
    e = (mean - truth)
    res["mae"] = float(np.abs(e[target]).mean())
    res["rmse"] = float(np.sqrt((e[target] ** 2).mean()))
    res["nmae"] = float((np.abs(e) / std[None, None, :])[target].mean())
    res["per_feat_mae"] = [float(np.abs(e[..., f][target[..., f]]).mean()) for f in range(truth.shape[-1])]
    res["per_feat_nmae"] = [res["per_feat_mae"][f] / std[f] for f in range(truth.shape[-1])]
    if samples is None:
        res["crps"] = res["mae"]
        res["cov50"] = res["cov90"] = float(np.mean(np.isclose(mean[target], truth[target])))
    else:
        S = np.moveaxis(samples, 1, -1)[target]  # (N,K)
        y = truth[target]
        res["crps"] = float(crps_ens(S, y).mean())
        for lvl, name in ((0.5, "cov50"), (0.9, "cov90")):
            lo = np.quantile(S, (1 - lvl) / 2, axis=1)
            hi = np.quantile(S, 1 - (1 - lvl) / 2, axis=1)
            res[name] = float(np.mean((y >= lo) & (y <= hi)))
    return res
