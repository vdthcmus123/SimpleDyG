"""Standard prediction format and converters.

Standard record (one JSON object per line, file ``<run>.<split>.jsonl``)::

    {"ego": "2", "ranking": [...], "pred_set": [...]}

plus a run descriptor ``{dataset, method, variant, protocol, seed, split}`` kept in the file name
or in an index CSV. Records must be in the same order as the queries of the split file; the ego
is checked on load.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

RUN_TAIL = re.compile(r"^_(?P<model>[A-Za-z0-9]+)_(?P<variant>[a-z_]+)_s(?P<seed>\d+)_[0-9a-f]+$")


def parse_run_id(run_id: str, datasets=("UCI_13", "ML_10M_13")) -> dict:
    """Run ids look like ``<dataset>_<model>_<variant>_s<seed>_<hash>``."""
    for ds in sorted(datasets, key=len, reverse=True):
        if run_id.startswith(ds + "_"):
            m = RUN_TAIL.match(run_id[len(ds):])
            if m:
                d = dict(dataset=ds, **m.groupdict())
                break
    else:
        return dict(dataset=None, model=None, variant=None, seed=-1)
    d = dict(d)
    d["seed"] = int(d["seed"])
    return d


def convert_pipeline_record(r: dict) -> dict:
    """tools/kaggle_pipeline_dual.py writes ``pred`` (generated sequence or top-k) and, for
    discriminative baselines, ``ranking`` (top-20). Generative models: ranking = generation order."""
    pred = [str(x) for x in r.get("pred", [])]
    ranking = [str(x) for x in r["ranking"]] if "ranking" in r else pred
    return dict(ego=str(r["ego"]), ranking=ranking, pred_set=pred,
                truth=[str(x) for x in r.get("truth", [])])


def load_pipeline_run(run_dir: str | Path, split: str = "test") -> list[dict]:
    path = Path(run_dir) / f"{split}_predictions.jsonl"
    return [convert_pipeline_record(json.loads(x)) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def align(records: list[dict], queries) -> list[dict]:
    """Align records to queries by ego (old files skip queries with empty targets)."""
    by_ego = {}
    for r in records:
        by_ego.setdefault(r["ego"], []).append(r)
    out = []
    for q in queries:
        lst = by_ego.get(q.ego)
        if not lst:
            raise KeyError(f"no prediction for ego {q.ego}")
        r = lst.pop(0)
        if r.get("truth") and set(r["truth"]) - {q.ego} != set(q.truth):
            raise ValueError(f"truth mismatch for ego {q.ego}")
        out.append(r)
    return out


def write_jsonl(path: str | Path, records: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({k: r[k] for k in ("ego", "ranking", "pred_set")}, ensure_ascii=False) + "\n")
