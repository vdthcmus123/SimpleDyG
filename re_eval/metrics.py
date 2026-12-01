"""Per-query metrics.

Every method is represented by two objects per query:
* ``ranking`` - an ordered list of candidate nodes (generation order for generative models);
* ``pred_set`` - the set actually predicted (top-k of the ranking for heuristics/baselines,
  the de-duplicated generated sequence for generative models).

NDCG@k is computed on the de-duplicated ranking; Jaccard on the predicted set.
``ndcg_author`` reproduces the original SimpleDyG code (duplicates kept, can exceed 1) and is
reported only for comparison with the paper.

Repeat/explore decomposition (after Li et al., TOIS 2023, adapted to ego set prediction):
    N_u   = nodes seen in the ego's history,  Y_rep = Y ∩ N_u,  Y_exp = Y \\ N_u.
    ndcg  = ndcg_rep_part + ndcg_exp_part   (gains split by membership, same normaliser)
so ``sum(ndcg_rep_part) / sum(ndcg)`` is the share of NDCG that comes from repeat targets.
"""
from __future__ import annotations

import math

from .data import Query, unique


def _dcg_norm(n_rel: int, k: int) -> float:
    return sum(1 / math.log2(i + 2) for i in range(min(k, n_rel)))


def ndcg_at_k(ranking: list[str], truth: list[str], k: int = 5) -> float:
    r, y = unique(ranking), set(truth)
    if not y:
        return 0.0
    return sum(1 / math.log2(i + 2) for i, x in enumerate(r[:k]) if x in y) / _dcg_norm(len(y), k)


def ndcg_author(ranking: list[str], truth: list[str], k: int = 5) -> float:
    """Original SimpleDyG utils/Evaluation.py: duplicates are kept in BOTH the prediction
    (each copy rewarded, so the value can exceed 1) and the ground truth (longer ideal DCG).
    Pass the raw, non-de-duplicated target list. (log base cancels in the ratio.)"""
    if not truth:
        return 0.0
    y = set(truth)
    return sum(1 / math.log2(i + 2) for i, x in enumerate(ranking[:k]) if x in y) / _dcg_norm(len(truth), k)


def jaccard(pred_set, truth) -> float:
    a, b = set(pred_set), set(truth)
    return len(a & b) / len(a | b) if (a | b) else 0.0


def recall_at_k(ranking: list[str], truth, k: int) -> float:
    y = set(truth)
    return len(set(unique(ranking)[:k]) & y) / len(y) if y else float("nan")


def query_metrics(q: Query, ranking: list[str], pred_set=None, k: int = 5) -> dict:
    """All per-query metrics. NaN marks 'not defined for this query' (e.g. explore recall
    when the query has no explore targets); aggregate with nanmean."""
    raw_ranking = [x for x in ranking]
    ranking = [x for x in unique(ranking) if x != q.ego]
    pred_set = unique(ranking if pred_set is None else [x for x in pred_set if x != q.ego])
    y, rep, exp = q.truth, q.repeat_truth, q.explore_truth
    rep_s, y_s = set(rep), set(y)
    norm = _dcg_norm(len(y), k)
    g_rep = sum(1 / math.log2(i + 2) for i, x in enumerate(ranking[:k]) if x in rep_s) / norm
    g_all = sum(1 / math.log2(i + 2) for i, x in enumerate(ranking[:k]) if x in y_s) / norm
    top = ranking[:k]
    n_top = len(top)
    exp_ranking = [x for x in ranking if x not in q.seen]
    return {
        f"ndcg{k}": g_all,
        f"ndcg{k}_author": ndcg_author(raw_ranking, q.truth_raw, k),
        # conservative variant: only the predicted set counts (no credit for ranked-but-not-predicted)
        f"ndcg{k}_set": ndcg_at_k([x for x in ranking if x in set(pred_set)], y, k),
        f"ndcg{k}_rep_part": g_rep,
        f"ndcg{k}_exp_part": g_all - g_rep,
        "jaccard": jaccard(pred_set, y),
        f"recall{k}": recall_at_k(ranking, y, k),
        f"rep_recall{k}": recall_at_k(ranking, rep, k) if rep else float("nan"),
        # explore recall counts only explore predictions, i.e. novelty must be predicted as novelty
        f"exp_recall{k}": recall_at_k(exp_ranking, exp, k) if exp else float("nan"),
        f"exp_recall{k}_any": recall_at_k(ranking, exp, k) if exp else float("nan"),
        f"pred_repeat_ratio{k}": (sum(x in q.seen for x in top) / n_top) if n_top else float("nan"),
        "target_repeat_ratio": len(rep) / len(y) if y else float("nan"),
        "has_explore": float(bool(exp)),
        "pred_size": len(pred_set),
        "true_size": len(y),
        "abs_size_error": abs(len(pred_set) - len(y)),
        "empty_pred": float(len(pred_set) == 0),
        "dup_in_raw": float(len(raw_ranking) != len(unique(raw_ranking))),
    }
