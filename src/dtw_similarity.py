"""
Well-to-well similarity of INPEFA curves by Sakoe-Chiba banded DTW, on
measured depth.

Every well's INPEFA is block-averaged onto one depth grid (NaN where the well
has no data). A pair is compared over the depths both wells cover, each
curve z-scored over those depths, with the warping held within +/- band of
the diagonal. The DTW cost is scored against pairs of independently
integrated noise curves of the same length: INPEFA of white noise is close
to a random walk, which is the fair reference for integrated curves (a
shuffled real curve is not -- shuffling destroys the smoothness that
integration produces). Result per pair: distance, z-score (negative = more
alike than unrelated curves), p-value and Benjamini-Hochberg q.
"""

import numpy as np
import pandas as pd
from dtaidistance import dtw

from inpefa import pefa_inpefa


def depth_grid(top, base, step):
    """Grid from top to base inclusive, every `step` ft."""
    return np.linspace(top, base, int(round((base - top) / step)) + 1)


def to_grid(depth, curve, grid):
    """Block-average a curve onto the grid: each node is the mean of the
    samples within half a step of it; nodes the well does not reach are NaN."""
    step = grid[1] - grid[0]
    idx = np.floor((np.asarray(depth, float) - grid[0]) / step + 0.5).astype(int)
    ok = (idx >= 0) & (idx < len(grid))
    sums = np.bincount(idx[ok], weights=np.asarray(curve, float)[ok], minlength=len(grid))
    counts = np.bincount(idx[ok], minlength=len(grid))
    out = np.full(len(grid), np.nan)
    out[counts > 0] = sums[counts > 0] / counts[counts > 0]
    return out


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def dtw_distance(a, b, radius):
    """
    Banded DTW of two z-scored series as RMS cost per sample. dtaidistance
    returns sqrt(sum of squared costs); its window w admits |i - j| <= w - 1,
    hence radius + 1.
    """
    d = dtw.distance_fast(np.ascontiguousarray(a, dtype=np.double),
                          np.ascontiguousarray(b, dtype=np.double), window=radius + 1)
    return d / np.sqrt(len(a))


def shared_part(a, b):
    """The two grid curves over the depths both cover, and the first index."""
    both = np.flatnonzero(np.isfinite(a) & np.isfinite(b))
    if not len(both):
        return None, None, None
    lo, hi = both[0], both[-1] + 1
    return a[lo:hi], b[lo:hi], lo


def noise_curves(n_curves, n_samples, raw_depth, grid, seed=0):
    """INPEFA of independent white-noise logs, put on the grid like the wells."""
    rng = np.random.default_rng(seed)
    return np.array([to_grid(raw_depth, pefa_inpefa(rng.standard_normal(n_samples))[1], grid)
                     for _ in range(n_curves)])


def null_distances(pool, n, radius, trials, seed=0):
    """DTW distance of `trials` pairs of noise curves, each a random window of
    n grid samples from the pool."""
    rng = np.random.default_rng(seed)
    out = np.empty(trials)
    for t in range(trials):
        i, j = rng.choice(len(pool), 2, replace=False)
        s, u = rng.integers(0, pool.shape[1] - n + 1, 2)
        out[t] = dtw_distance(zscore(pool[i, s:s + n]), zscore(pool[j, u:u + n]), radius)
    return out


def bh_qvalues(p):
    """Benjamini-Hochberg q-values; NaN stays NaN."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]
        order = np.argsort(pv)
        ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        q_ok = np.empty_like(pv)
        q_ok[order] = np.minimum(ranked, 1.0)
        q[ok] = q_ok
    return q


def pairwise_similarity(on_grid, grid, pool, radius, min_samples, trials, seed=0):
    """
    DTW distance, z-score vs noise, p and q for every pair of wells.
    on_grid: {well: INPEFA on the grid}. Pairs sharing fewer than
    min_samples grid samples are listed with NaN.
    """
    wells = list(on_grid)
    step = grid[1] - grid[0]
    rows, nulls = [], {}
    for i, w1 in enumerate(wells):
        for w2 in wells[i + 1:]:
            a, b, lo = shared_part(on_grid[w1], on_grid[w2])
            n = 0 if a is None else len(a)
            row = {"well_a": w1, "well_b": w2,
                   "shared_top_ft": grid[lo] if n else np.nan,
                   "shared_base_ft": grid[lo + n - 1] if n else np.nan,
                   "shared_ft": (n - 1) * step if n else 0.0,
                   "dtw_distance": np.nan, "z_vs_noise": np.nan, "p": np.nan}
            if n >= min_samples:
                if n not in nulls:
                    nulls[n] = null_distances(pool, n, radius, trials, seed + n)
                null = nulls[n]
                d = dtw_distance(zscore(a), zscore(b), radius)
                row.update(dtw_distance=d, z_vs_noise=(d - null.mean()) / null.std(),
                           p=(1 + np.sum(null <= d)) / (trials + 1))
            rows.append(row)
    pairs = pd.DataFrame(rows)
    pairs["q"] = bh_qvalues(pairs["p"])
    return pairs
