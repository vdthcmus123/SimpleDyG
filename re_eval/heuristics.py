"""Non-oracle heuristic predictors for ego set prediction.

Every heuristic produces a *ranking*. The predicted *set* is the top-k of the ranking, where the
size policy is chosen on the validation split only (``select_size_policy``). Test labels are never
used for any choice.

Heuristics
----------
last_slot           repeat the last non-empty history slot (natural size = that slot)
recency_frequency   seen nodes ranked by (latest slot desc, count desc)
ego_pop             seen nodes ranked by (count desc, latest slot desc)
global_pop          most frequent training targets
repeat_then_pop     recency_frequency, then global_pop for unseen nodes (repeat first, explore by popularity)
edgebank_set        all seen nodes (EdgeBank, infinite window, adapted to sets)
co_occur            explore-only: unseen nodes that co-occur with the last slot in training baskets
repeat_then_cooccur recency_frequency, then co_occur
"""
from __future__ import annotations

import collections
from typing import Callable

import numpy as np

from .data import Query, unique
from .metrics import jaccard

SIZE_GRID = (1, 2, 3, 5, 10, 20)


class HeuristicContext:
    """Statistics computed from the *training* split only."""

    def __init__(self, train: list[Query], popularity: collections.Counter,
                 basket_cap: int = 50, baskets_per_node_cap: int = 2000):
        self.popularity_ranked = [x for x, _ in popularity.most_common()]
        self.baskets: list[list[str]] = []
        for q in train:
            for s in q.slots + [q.truth]:
                b = unique(x for x in s if x != q.ego)
                if 1 < len(b) <= basket_cap:
                    self.baskets.append(b)
        occ = collections.defaultdict(list)
        for i, b in enumerate(self.baskets):
            for x in b:
                occ[x].append(i)
        self.occ = {x: v[-baskets_per_node_cap:] for x, v in occ.items()}


def _seen_stats(q: Query):
    last, count = {}, collections.Counter()
    for t, s in enumerate(q.slots):
        for x in s:
            if x != q.ego:
                last[x] = t
                count[x] += 1
    return last, count


def last_slot(q: Query, ctx: HeuristicContext) -> list[str]:
    return q.last_active_slot


def recency_frequency(q: Query, ctx: HeuristicContext) -> list[str]:
    last, count = _seen_stats(q)
    return sorted(last, key=lambda x: (-last[x], -count[x], x))


def ego_pop(q: Query, ctx: HeuristicContext) -> list[str]:
    last, count = _seen_stats(q)
    return sorted(last, key=lambda x: (-count[x], -last[x], x))


def global_pop(q: Query, ctx: HeuristicContext, limit: int = 50) -> list[str]:
    return [x for x in ctx.popularity_ranked[:limit + 1] if x != q.ego][:limit]


def repeat_then_pop(q: Query, ctx: HeuristicContext, limit: int = 50) -> list[str]:
    rep = recency_frequency(q, ctx)
    seen = set(rep) | {q.ego}
    return (rep + [x for x in ctx.popularity_ranked[:limit + len(seen)] if x not in seen])[:max(limit, len(rep))]


def co_occur(q: Query, ctx: HeuristicContext, limit: int = 50) -> list[str]:
    score = collections.Counter()
    excluded = q.seen | {q.ego}
    for s in q.last_active_slot:
        for i in ctx.occ.get(s, ()):
            for w in ctx.baskets[i]:
                if w not in excluded:
                    score[w] += 1
    return [x for x, _ in score.most_common(limit)]


def repeat_then_cooccur(q: Query, ctx: HeuristicContext, limit: int = 50) -> list[str]:
    rep = recency_frequency(q, ctx)
    return rep + co_occur(q, ctx, limit)


HEURISTICS: dict[str, Callable] = {
    "last_slot": last_slot,
    "recency_frequency": recency_frequency,
    "ego_pop": ego_pop,
    "global_pop": global_pop,
    "repeat_then_pop": repeat_then_pop,
    "edgebank_set": recency_frequency,
    "co_occur": co_occur,
    "repeat_then_cooccur": repeat_then_cooccur,
}

# Size policies allowed per heuristic. 'natural' = whole ranking (last slot / all seen nodes),
# 'last' = size of the ego's last active slot, int = fixed k.
POLICIES: dict[str, tuple] = {
    "last_slot": ("natural",) + SIZE_GRID,
    "recency_frequency": ("last",) + SIZE_GRID,
    "ego_pop": ("last",) + SIZE_GRID,
    "global_pop": SIZE_GRID,
    "repeat_then_pop": ("last",) + SIZE_GRID,
    "edgebank_set": ("natural",),
    "co_occur": SIZE_GRID,
    "repeat_then_cooccur": ("last",) + SIZE_GRID,
}


def apply_policy(q: Query, ranking: list[str], policy) -> list[str]:
    if policy == "natural":
        return list(ranking)
    if policy == "last":
        return list(ranking[:max(1, len(q.last_active_slot))])
    return list(ranking[:int(policy)])


def select_size_policy(name: str, val: list[Query], ctx: HeuristicContext) -> tuple:
    """Choose the size policy maximising mean validation Jaccard (ties -> earlier/smaller)."""
    fn = HEURISTICS[name]
    rankings = [fn(q, ctx) for q in val]
    scores = {}
    for pol in POLICIES[name]:
        scores[pol] = float(np.mean([jaccard(apply_policy(q, r, pol), q.truth) for q, r in zip(val, rankings)]))
    best = max(scores, key=lambda p: scores[p])   # dict order preserves tie-break
    return best, scores


def predict(name: str, queries: list[Query], ctx: HeuristicContext, policy) -> list[dict]:
    fn = HEURISTICS[name]
    out = []
    for q in queries:
        r = fn(q, ctx)
        out.append(dict(ego=q.ego, ranking=list(r), pred_set=apply_policy(q, r, policy)))
    return out
