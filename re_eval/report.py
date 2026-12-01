"""RE-Eval report.

Example (repo root)::

    python -m re_eval.report \
        --data-root work/inputs/SimpleDyG/resources \
        --runs work/prev/previous_results/runs \
        --reference-table work/prev/previous_results/results_per_seed.csv \
        --out reports/phase0

Everything selectable (heuristic set size) is chosen on the validation split. Test is read only
for the final numbers.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import heuristics as H
from .collapse import collapse_stats
from .data import dataset_profile, load_split, train_target_popularity
from .metrics import query_metrics
from .predictions import align, load_pipeline_run, parse_run_id, write_jsonl
from .stats import bootstrap_query_delta, holm, mean_ci, paired_summary

def split_folder(data_root: Path, ds: str) -> Path:
    """SimpleDyG keeps data under <dataset>/<last time index>/ (UCI_13/12, hepth/11, dialog/15)."""
    subs = [p for p in (data_root / ds).iterdir() if p.is_dir() and (p / "train.link_prediction").exists()]
    if len(subs) != 1:
        raise ValueError(f"expected exactly one split folder under {data_root / ds}, found {subs}")
    return subs[0]

K = 5


def aggregate(per_query: pd.DataFrame) -> dict:
    out = {c: float(np.nanmean(per_query[c])) if per_query[c].notna().any() else float("nan")
           for c in per_query.columns}
    tot = per_query[f"ndcg{K}"].sum()
    out[f"ndcg{K}_rep_share"] = float(per_query[f"ndcg{K}_rep_part"].sum() / tot) if tot > 0 else float("nan")
    out["n_queries"] = len(per_query)
    return out


def evaluate(queries, records, n_items=None) -> tuple[pd.DataFrame, dict]:
    pq = pd.DataFrame([query_metrics(q, r["ranking"], r["pred_set"], K) for q, r in zip(queries, records)])
    agg = aggregate(pq)
    agg.update({f"collapse_{k}": v for k, v in
                collapse_stats([r["pred_set"] for r in records], [r["ranking"] for r in records],
                               k=K, n_items=n_items).items()})
    return pq, agg


def run(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data_root = Path(args.data_root)
    profiles, selection, heur_rows, run_rows, coll_rows = [], [], [], [], []
    per_query_store = {}        # (dataset, method, variant, protocol, seed) -> per-query frame (test)

    datasets = args.datasets
    splits = {}
    for ds in datasets:
        folder = split_folder(data_root, ds)
        train, val, test = (load_split(folder, s) for s in ("train", "val", "test"))
        pop = train_target_popularity(folder)
        n_items = len({x for q in train + val + test for s in q.slots for x in s} | set(pop))
        splits[ds] = (train, val, test, pop, n_items)
        for name, qs in (("train", train), ("val", val), ("test", test)):
            profiles.append(dict(dataset=ds, split=name, n_items=n_items, **dataset_profile(qs)))

        ctx = H.HeuristicContext(train, pop)
        for name in H.HEURISTICS:
            policy, scores = H.select_size_policy(name, val, ctx)
            selection.append(dict(dataset=ds, heuristic=name, selected_policy=str(policy),
                                  **{f"val_jaccard@{p}": v for p, v in scores.items()}))
            for split, qs in (("val", val), ("test", test)):
                recs = H.predict(name, qs, ctx, policy)
                pq, agg = evaluate(qs, recs, n_items)
                heur_rows.append(dict(dataset=ds, method=name, split=split, size_policy=str(policy), **agg))
                write_jsonl(out / "predictions" / "heuristics" / f"{ds}.{name}.{split}.jsonl", recs)
                if split == "test":
                    per_query_store[(ds, name, "-", "heuristic", -1)] = pq
            # also the natural (untuned) last-slot used in the earlier report, for the G0 check
        for kk in range(1, 6):   # constant predictor: the same k most popular training targets for everyone
            recs = H.predict("global_pop", test, ctx, kk)
            for r in recs:
                r["ranking"] = r["pred_set"]
            _, agg = evaluate(test, recs, n_items)
            heur_rows.append(dict(dataset=ds, method=f"constant_popular_top{kk}", split="test",
                                  size_policy=str(kk), **agg))
        recs = H.predict("last_slot", test, ctx, "natural")
        _, agg = evaluate(test, recs, n_items)
        heur_rows.append(dict(dataset=ds, method="last_slot[natural,G0]", split="test", size_policy="natural", **agg))

    # ---------------- saved model runs ----------------
    for runs_root in args.runs or []:
        for run_dir in sorted(Path(runs_root).iterdir()):
            if not (run_dir / "test_predictions.jsonl").exists():
                continue
            meta = parse_run_id(run_dir.name, list(splits))
            if meta["dataset"] not in splits:
                continue
            protocol = args.protocol
            cfg = run_dir / "config.json"
            if cfg.exists():
                protocol = json.loads(cfg.read_text()).get("protocol", protocol)
            train, val, test, pop, n_items = splits[meta["dataset"]]
            recs = align(load_pipeline_run(run_dir, "test"), test)
            pq, agg = evaluate(test, recs, n_items)
            key = (meta["dataset"], meta["model"], meta["variant"], protocol, meta["seed"])
            per_query_store[key] = pq
            run_rows.append(dict(run_id=run_dir.name, dataset=meta["dataset"], model=meta["model"],
                                 variant=meta["variant"], protocol=protocol, seed=meta["seed"], **agg))

    prof = pd.DataFrame(profiles)
    sel = pd.DataFrame(selection)
    heur = pd.DataFrame(heur_rows)
    runs = pd.DataFrame(run_rows)
    prof.to_csv(out / "dataset_profile.csv", index=False)
    sel.to_csv(out / "heuristic_size_selection.csv", index=False)
    heur.to_csv(out / "heuristics.csv", index=False)
    if len(runs):
        runs.to_csv(out / "runs_per_seed.csv", index=False)

    # ---------------- summaries ----------------
    metrics = [f"ndcg{K}", f"ndcg{K}_set", "jaccard", f"ndcg{K}_rep_share", f"rep_recall{K}", f"exp_recall{K}",
               f"pred_repeat_ratio{K}", "abs_size_error", "empty_pred", "collapse_mode_share",
               "collapse_coverage_at_k", "collapse_gini_at_k"]
    summ = []
    if len(runs):
        for (ds, model, var, prot), g in runs.groupby(["dataset", "model", "variant", "protocol"]):
            row = dict(dataset=ds, method=f"{model}/{var}", protocol=prot, n_seeds=len(g),
                       n_collapsed=int(g["collapse_status"].str.startswith("collapsed").sum()))
            for m in metrics:
                mu, lo, hi = mean_ci(g[m])
                row[m] = mu
                row[m + "_ci"] = f"[{lo:.4f}, {hi:.4f}]" if lo == lo else ""
            summ.append(row)
    ht = heur[heur.split == "test"]
    for _, r in ht.iterrows():
        summ.append(dict(dataset=r.dataset, method=f"heuristic/{r.method}", protocol=f"size={r.size_policy}",
                         n_seeds=0, n_collapsed=int(str(r.collapse_status).startswith("collapsed")),
                         **{m: r[m] for m in metrics}))
    summary = pd.DataFrame(summ).sort_values(["dataset", f"ndcg{K}"], ascending=[True, False])
    summary.to_csv(out / "summary_test.csv", index=False)

    # ---------------- model vs best heuristic (chosen on VALIDATION ndcg5) ----------------
    cmp_rows = []
    if len(runs):
        hv = heur[(heur.split == "val") & ~heur.method.str.contains("G0")]
        for ds, g in runs.groupby("dataset"):
            best_h = hv[hv.dataset == ds].sort_values(f"ndcg{K}", ascending=False).iloc[0].method
            h_pq = per_query_store[(ds, best_h, "-", "heuristic", -1)]
            for (model, var, prot), gg in g.groupby(["model", "variant", "protocol"]):
                for m in (f"ndcg{K}", f"ndcg{K}_set", "jaccard"):
                    h_val = float(h_pq[m].mean())
                    ps = paired_summary(gg[m].to_numpy(), np.full(len(gg), h_val))
                    seeds = [per_query_store[(ds, model, var, prot, s)][m].to_numpy() for s in gg.seed]
                    bq = bootstrap_query_delta(np.mean(seeds, axis=0), h_pq[m].to_numpy(), n_boot=args.n_boot)
                    cmp_rows.append(dict(dataset=ds, method=f"{model}/{var}", protocol=prot,
                                         reference=f"heuristic/{best_h} (val-selected)", metric=m,
                                         model_mean=float(gg[m].mean()), heuristic=h_val,
                                         **{f"seed_{k}": v for k, v in ps.items()},
                                         **{f"boot_{k}": v for k, v in bq.items()}))
        cmp = pd.DataFrame(cmp_rows)
        cmp["boot_p_holm"] = np.nan
        for (ds, m), idx in cmp.groupby(["dataset", "metric"]).groups.items():
            cmp.loc[idx, "boot_p_holm"] = holm(cmp.loc[idx, "boot_p_two_sided"].to_numpy())
        cmp.to_csv(out / "model_vs_heuristic.csv", index=False)

    # ---------------- G0: reproduce previously reported numbers ----------------
    g0 = []
    expected_last = {"UCI_13": (0.2927621385924608, 0.25260281385281386),
                     "ML_10M_13": (0.11930223827207091, 0.10456962240166152)}
    for ds, (e_n, e_j) in expected_last.items():
        r = heur[(heur.dataset == ds) & (heur.method == "last_slot[natural,G0]")]
        if len(r):
            g0.append(dict(check=f"{ds} last-slot NDCG@5", expected=e_n, got=float(r[f"ndcg{K}"].iloc[0])))
            g0.append(dict(check=f"{ds} last-slot Jaccard", expected=e_j, got=float(r["jaccard"].iloc[0])))
    if args.reference_table and len(runs):
        ref = pd.read_csv(args.reference_table).set_index("run_id")
        for _, r in runs.iterrows():
            if r.run_id in ref.index:
                for m in ("ndcg5", "jaccard", "ndcg5_author"):
                    g0.append(dict(check=f"{r.run_id} {m}", expected=float(ref.loc[r.run_id, m]), got=float(r[m])))
    g0 = pd.DataFrame(g0)
    if len(g0):
        g0["abs_diff"] = (g0.expected - g0.got).abs()
        g0["pass"] = g0.abs_diff < 1e-9
        g0.to_csv(out / "g0_reproduction_check.csv", index=False)

    _write_markdown(out, prof, sel, summary, g0, cmp_rows, time.time() - t0)


def _fmt(x, nd=4):
    if isinstance(x, (float, np.floating)):
        return "" if x != x else f"{x:.{nd}f}"
    return str(x)


def _md_table(df: pd.DataFrame, cols) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _write_markdown(out, prof, sel, summary, g0, cmp_rows, seconds):
    md = ["# RE-Eval — Phase 0 report", "",
          f"Generated by `python -m re_eval.report` in {seconds:.0f}s. All size choices made on validation.", ""]
    if len(g0):
        md += ["## G0 — reproduction of earlier numbers", "",
               f"{int(g0['pass'].sum())}/{len(g0)} checks pass (|diff| < 1e-9).", ""]
        bad = g0[~g0["pass"]]
        if len(bad):
            md += [_md_table(bad.head(20), ["check", "expected", "got", "abs_diff"]), ""]
    md += ["## Dataset profile (repeat vs explore)", "",
           _md_table(prof, ["dataset", "split", "n_queries", "mean_target_size", "target_repeat_ratio_micro",
                            "share_queries_with_explore", "share_queries_all_repeat", "last_slot_recall_macro"]), ""]
    md += ["## Heuristic size policy (chosen on validation Jaccard)", "",
           _md_table(sel, ["dataset", "heuristic", "selected_policy"]), ""]
    cols = ["method", "protocol", "n_seeds", "n_collapsed", "ndcg5", "ndcg5_ci", "ndcg5_set", "jaccard", "ndcg5_rep_share",
            "rep_recall5", "exp_recall5", "pred_repeat_ratio5", "collapse_mode_share", "collapse_coverage_at_k"]
    for ds, g in summary.groupby("dataset"):
        g = g.copy()
        for c in cols:
            if c not in g:
                g[c] = ""
        md += [f"## Test — {ds}", "", _md_table(g, cols), ""]
    if cmp_rows:
        c = pd.DataFrame(cmp_rows)
        c = c[c.metric.isin(["ndcg5", "ndcg5_set"])]
        md += ["## Models vs. best heuristic (heuristic chosen on validation NDCG@5)", "",
               _md_table(c, ["dataset", "method", "protocol", "metric", "reference", "model_mean", "heuristic",
                             "seed_delta", "seed_ci_low", "seed_ci_high", "boot_ci_low", "boot_ci_high"]), ""]
    (Path(out) / "REPORT.md").write_text("\n".join(md), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True, help="folder containing <dataset>/12/*.link_prediction")
    p.add_argument("--datasets", nargs="+", default=["UCI_13", "ML_10M_13"])
    p.add_argument("--runs", nargs="*", help="folders containing <run_id>/test_predictions.jsonl")
    p.add_argument("--reference-table", help="results_per_seed.csv for the G0 check")
    p.add_argument("--protocol", default="author_compat", help="protocol label when config.json is absent")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--out", required=True)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
