"""Parse SimpleDyG sequence files into evaluation queries.

Input line (history):
    <|endoftext|> <|history|> EGO <|time0|> a b <|time1|> ... <|endofhistory|>
Ground-truth line:
    <|pre|> <|timeT|> y1 y2 ... <|endofpre|> <|endoftext|>
Train lines contain both parts on one line.

Conventions (identical to tools/completion_analysis.py so old numbers are reproducible):
* the ego is removed from its own target set;
* targets are de-duplicated, order preserved;
* empty time slots are kept as empty lists (slot index == time token index).
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

SPECIAL_PREFIX = "<|"


def unique(xs: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(xs))


@dataclass
class Query:
    ego: str
    slots: list[list[str]]                 # history, one list per time slot
    truth: list[str]                       # de-duplicated target set (ego removed)
    seen: set[str] = field(default_factory=set)   # N_u: all history nodes except ego
    truth_raw: list[str] = field(default_factory=list)  # targets with duplicates (author metric only)

    def __post_init__(self):
        if not self.seen:
            self.seen = {x for s in self.slots for x in s if x != self.ego}
        if not self.truth_raw:
            self.truth_raw = list(self.truth)

    @property
    def repeat_truth(self) -> list[str]:
        return [y for y in self.truth if y in self.seen]

    @property
    def explore_truth(self) -> list[str]:
        return [y for y in self.truth if y not in self.seen]

    @property
    def last_active_slot(self) -> list[str]:
        for s in reversed(self.slots):
            if s:
                return unique(x for x in s if x != self.ego)
        return []


def read_lines(path: str | Path) -> list[list[str]]:
    return [x.split() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def parse_targets(tokens: list[str]) -> list[str]:
    if "<|pre|>" not in tokens:
        return []
    i = tokens.index("<|pre|>")
    j = tokens.index("<|endofpre|>") if "<|endofpre|>" in tokens else len(tokens)
    return [x for x in tokens[i + 1:j] if not x.startswith(SPECIAL_PREFIX)]


def parse_history(tokens: list[str]) -> tuple[str, list[list[str]]]:
    """Return (ego, slots). The ego is the first non-special token after <|history|>."""
    start = tokens.index("<|history|>") + 1
    ego = tokens[start]
    end = tokens.index("<|endofhistory|>") if "<|endofhistory|>" in tokens else len(tokens)
    slots: list[list[str]] = []
    current: list[str] | None = None
    for x in tokens[start + 1:end]:
        if x.startswith("<|time"):
            if current is not None:
                slots.append(current)
            current = []
        elif not x.startswith(SPECIAL_PREFIX):
            if current is None:
                current = []
            current.append(x)
    if current is not None:
        slots.append(current)
    return ego, slots


def load_split(folder: str | Path, split: str, keep_empty: bool = False) -> list[Query]:
    """Load ``{split}.link_prediction`` + ``{split}_gt.link_prediction`` (val/test)
    or the single-file ``train.link_prediction``.

    Queries whose target set is empty after removing the ego are dropped unless
    ``keep_empty`` (the old pipeline drops them too)."""
    folder = Path(folder)
    if split == "train":
        rows = [(t, t) for t in read_lines(folder / "train.link_prediction")]
    else:
        rows = list(zip(read_lines(folder / f"{split}.link_prediction"),
                        read_lines(folder / f"{split}_gt.link_prediction")))
    out = []
    for inp, gt in rows:
        ego, slots = parse_history(inp)
        raw = [x for x in parse_targets(gt) if x != ego]
        truth = unique(raw)
        if truth or keep_empty:
            out.append(Query(ego=ego, slots=slots, truth=truth, truth_raw=raw))
    return out


def train_target_popularity(folder: str | Path) -> collections.Counter:
    """Popularity of nodes as *targets* in the training file (same as old pipeline)."""
    return collections.Counter(x for line in read_lines(Path(folder) / "train.link_prediction")
                               for x in parse_targets(line))


def dataset_profile(queries: list[Query]) -> dict:
    """Repeat/explore profile of a split (used for the dataset map, Phase 1)."""
    import numpy as np
    n = len(queries)
    rep_ratio = [len(q.repeat_truth) / len(q.truth) for q in queries if q.truth]
    rep_total = sum(len(q.repeat_truth) for q in queries)
    tot = sum(len(q.truth) for q in queries)
    last = [q.last_active_slot for q in queries]
    last_hit = [len(set(l) & set(q.truth)) / len(q.truth) for l, q in zip(last, queries) if q.truth]
    return dict(
        n_queries=n,
        mean_target_size=float(np.mean([len(q.truth) for q in queries])) if n else 0.0,
        median_target_size=float(np.median([len(q.truth) for q in queries])) if n else 0.0,
        target_repeat_ratio_micro=rep_total / tot if tot else 0.0,
        target_repeat_ratio_macro=float(np.mean(rep_ratio)) if rep_ratio else 0.0,
        share_queries_with_explore=float(np.mean([bool(q.explore_truth) for q in queries])) if n else 0.0,
        share_queries_all_repeat=float(np.mean([not q.explore_truth for q in queries])) if n else 0.0,
        mean_history_slots_active=float(np.mean([sum(bool(s) for s in q.slots) for q in queries])) if n else 0.0,
        mean_seen_nodes=float(np.mean([len(q.seen) for q in queries])) if n else 0.0,
        last_slot_recall_macro=float(np.mean(last_hit)) if last_hit else 0.0,
    )
