"""Run-level degeneracy diagnostics.

``mode_share`` uses the exact definition of tools/completion_analysis.py (share of queries whose
de-duplicated predicted *set* equals the most frequent set), so old collapse labels reproduce.
"""
from __future__ import annotations

import collections
import json
import math

import numpy as np


def _key(pred) -> str:
    return json.dumps(sorted(set(map(str, pred))))


def collapse_stats(pred_sets: list[list[str]], rankings: list[list[str]] | None = None,
                   k: int = 5, n_items: int | None = None, threshold: float = 0.7) -> dict:
    n = len(pred_sets)
    if n == 0:
        return {}
    keys = collections.Counter(_key(p) for p in pred_sets)
    top, count = keys.most_common(1)[0]
    empty = sum(not p for p in pred_sets) / n
    rankings = rankings if rankings is not None else pred_sets
    freq = collections.Counter(x for r in rankings for x in list(dict.fromkeys(r))[:k])
    total = sum(freq.values())
    if total:
        p = np.array(sorted(freq.values()), dtype=float)
        # Gini over predicted items (items never predicted are excluded unless n_items given)
        if n_items and n_items > len(p):
            p = np.concatenate([np.zeros(n_items - len(p)), p])
        cum = np.cumsum(p)
        gini = float((len(p) + 1 - 2 * (cum / cum[-1]).sum()) / len(p))
        q = np.array(list(freq.values()), dtype=float) / total
        entropy = float(-(q * np.log2(q)).sum())
    else:
        gini, entropy = float("nan"), 0.0
    share = count / n
    if empty >= threshold:
        status = "collapsed:empty"
    elif share >= threshold:
        status = "collapsed:constant"
    else:
        status = "personalised"
    return dict(n_queries=n, distinct_sets=len(keys), mode_share=share, mode_set=top,
                empty_share=empty, coverage_at_k=len(freq), coverage_ratio=len(freq) / n_items if n_items else float("nan"),
                gini_at_k=gini, entropy_at_k=entropy,
                entropy_norm=entropy / math.log2(max(len(freq), 2)) if freq else 0.0,
                status=status)
