"""Extract the data behind the UCI link-prediction demo slides.

Uses the real test split of UCI (author preprocessing, 13 time steps) and the saved test
predictions of one SimpleDyG run (full, author_compat, seed 9: NDCG@5 = .100, the seed closest to
the 10-seed mean .104). Writes data/demo_uci.json (small, committed) so slides rebuild offline.

    python demo_data.py <UCI_13/12 folder> <run folder with test_predictions.jsonl>
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

split_dir, run_dir = Path(sys.argv[1]), Path(sys.argv[2])
CASES = ['1302', '835', '109', '1468']     # chosen to show: model wins, heuristic wins, partial hit, both right


def lines(p):
    return [l.split() for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]


def uniq(xs):
    return list(dict.fromkeys(xs))


def ndcg5(rank, truth):
    t = set(truth)
    dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(rank[:5]) if x in t)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(5, len(t))))
    return dcg / idcg if idcg else 0.0


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


inp, gt = lines(split_dir / 'test.link_prediction'), lines(split_dir / 'test_gt.link_prediction')
pred = {}
for l in (run_dir / 'test_predictions.jsonl').read_text().splitlines():
    r = json.loads(l)
    pred[r['ego']] = r
queries = []
for a, g in zip(inp, gt):
    ego = a[2]
    slots, cur = {}, None
    for tok in a[3:]:
        if tok.startswith('<|time'):
            cur = int(tok[6:-2])
            slots[cur] = []
        elif not tok.startswith('<|'):
            slots[cur].append(tok)
    truth = uniq(x for x in g if not x.startswith('<|') and x != ego)
    if not truth:
        continue
    active = [t for t in sorted(slots) if slots[t]]
    last = uniq(slots[active[-1]]) if active else []
    p = [x for x in uniq(pred[ego]['pred']) if x != ego]
    queries.append(dict(ego=ego, slots={str(k): v for k, v in sorted(slots.items())}, truth=truth,
                        pred=p[:5], pred_raw_len=len(pred[ego]['pred']), last=last,
                        ndcg5=ndcg5(p, truth), jaccard=jac(p, truth),
                        heur_ndcg5=ndcg5(last, truth), heur_jaccard=jac(last, truth),
                        model_hit=bool(set(p) & set(truth)), heur_hit=bool(set(last) & set(truth))))

n = len(queries)
c = Counter((q['model_hit'], q['heur_hit']) for q in queries)
summary = dict(n=n, seed=9, ndcg5=sum(q['ndcg5'] for q in queries) / n, jaccard=sum(q['jaccard'] for q in queries) / n,
               heur_ndcg5=sum(q['heur_ndcg5'] for q in queries) / n,
               model_hits=sum(q['model_hit'] for q in queries), heur_hits=sum(q['heur_hit'] for q in queries),
               both=c[(True, True)], model_only=c[(True, False)], heur_only=c[(False, True)], neither=c[(False, False)],
               model_pred_in_history=sum(all(any(x in v for v in q['slots'].values()) for x in q['pred']) and bool(q['pred']) for q in queries),
               single_pred=sum(len(q['pred']) == 1 for q in queries))
out = dict(summary=summary, cases=[q for e in CASES for q in queries if q['ego'] == e], queries=queries)
Path('data').mkdir(exist_ok=True)
Path('data/demo_uci.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps(summary, indent=1))
for q in out['cases']:
    print(q['ego'], q['pred'], q['truth'], q['last'], round(q['ndcg5'], 3))
