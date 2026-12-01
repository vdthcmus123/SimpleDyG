"""Paired statistics used in the protocol (pre-registered in reports/preregistration.md)."""
from __future__ import annotations

import math

import numpy as np

# two-sided 97.5% t quantiles for small df (no scipy dependency)
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
         10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 19: 2.093, 24: 2.064, 29: 2.045}


def t975(df: int) -> float:
    if df in _T975:
        return _T975[df]
    keys = sorted(_T975)
    for k in keys:
        if k > df:
            return _T975[k]
    return 1.96


def mean_ci(x) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    h = t975(n - 1) * x.std(ddof=1) / math.sqrt(n)
    return m, m - h, m + h


def sign_test(d, eps: float = 1e-12) -> float:
    d = np.asarray(d, dtype=float)
    w, l = int((d > eps).sum()), int((d < -eps).sum())
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_summary(a, b) -> dict:
    """Seed-paired comparison a - b."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    m, lo, hi = mean_ci(d)
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else float("nan")
    return dict(n_pairs=len(d), delta=m, ci_low=lo, ci_high=hi,
                wins=int((d > 1e-12).sum()), losses=int((d < -1e-12).sum()),
                sign_p=sign_test(d), cohen_dz=m / sd if sd and sd == sd and sd > 0 else float("nan"))


def bootstrap_query_delta(a, b, n_boot: int = 10000, seed: int = 0) -> dict:
    """Bootstrap over queries of mean(a - b); a, b are per-query arrays (e.g. seed-averaged)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(axis=1)
    return dict(delta=float(d.mean()), ci_low=float(np.quantile(bs, .025)),
                ci_high=float(np.quantile(bs, .975)), p_two_sided=float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))


def holm(pvalues) -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
