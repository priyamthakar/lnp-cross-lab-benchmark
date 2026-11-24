"""Prespecified ranking test and shared-query absolute-size calibration."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import rank_metrics as M

METRICS = ("top1", "topq", "ndcg3", "regret3")
RAW_ARMS = ("GR", "TR-RF-def", "TR-RF-nst", "TR-LGB-def", "TR-LGB-nst")


def bh_adjust(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.clip(adjusted, 0, 1)
    return out


def ranking_orders(scores, rng, repeats=20):
    scores = np.asarray(scores)
    rows = [np.lexsort((rng.random(len(scores)), scores)) for _ in range(repeats)]
    return np.stack(rows)


def metrics_for_orders(y, orders):
    minimum = y.min()
    q_cut = np.quantile(y, 0.25)
    n = len(y)
    n_topq = max(1, int(np.ceil(0.25 * n)))
    discounts = np.log2(np.arange(2, min(3, n) + 2))
    relevance = M._ranks(-y) - 1
    ideal = (np.sort(relevance)[::-1][:len(discounts)] / discounts).sum()
    first = np.isclose(y[orders[..., 0]], minimum, rtol=0, atol=1e-12)
    topq = (y[orders[..., :n_topq]] <= q_cut + 1e-12).mean(axis=-1)
    top3 = orders[..., :len(discounts)]
    ndcg = (relevance[top3] / discounts).sum(axis=-1) / ideal if ideal else np.ones_like(topq)
    regret = (y[top3].min(axis=-1) - minimum) / np.ptp(y) if np.ptp(y) else np.zeros_like(topq)
    return np.stack((first, topq, ndcg, regret), axis=-1)


def tie_aware_ranking_metrics(y_true_nm, y_pred, rng, n_tie_draws=20):
    return metrics_for_orders(np.asarray(y_true_nm), ranking_orders(y_pred, rng, n_tie_draws)).mean(axis=0)


def load_p3_runs(dirs, arms):
    for directory in dirs:
        for file in sorted(Path(directory).glob("*__P3__f*.json")):
            metadata = json.loads(file.read_text(encoding="utf-8"))
            if metadata["arm"] in arms:
                with np.load(file.with_suffix(".npz")) as arrays:
                    yield metadata, dict(arrays)


def ranking_report(runs, sizes, n_perm, out):
    rng = np.random.default_rng(20261121)
    null = np.zeros((n_perm, len(METRICS)))
    records = []
    for fold in sorted({m["partition"] for m, _ in runs}):
        fold_runs = [(m, a) for m, a in runs if m["partition"] == fold]
        ids = fold_runs[0][1]["row_id"]
        y = sizes[ids]
        orders = []
        for m, a in fold_runs:
            assert np.array_equal(ids, a["row_id"])
            if m["failed"] or not np.isfinite(a["y_pred"]).all():
                pd.DataFrame(records, columns=["partition", "seed", *METRICS]).to_csv(out / "ranking_by_fold.csv", index=False)
                return ["Ranking inference unavailable because at least one G0c run failed or had nonfinite predictions.", ""]
            order = ranking_orders(a["y_pred"], rng)
            orders.append(order)
            records.append(dict(partition=fold, seed=m["seed"], **dict(zip(METRICS, metrics_for_orders(y, order).mean(axis=0)))))
        orders = np.concatenate(orders)
        for first in range(0, n_perm, 128):
            permutations = np.stack([rng.permutation(len(ids)) for _ in range(min(128, n_perm - first))])
            null[first:first + len(permutations)] += metrics_for_orders(y, permutations[:, orders]).mean(axis=1)
    by_fold = pd.DataFrame(records).groupby("partition")[list(METRICS)].mean()
    by_fold.to_csv(out / "ranking_by_fold.csv")
    null /= len(by_fold)
    observed = by_fold.mean().to_numpy()
    tail = null >= observed - 1e-12
    tail[:, -1] = null[:, -1] <= observed[-1] + 1e-12
    p = (1 + tail.sum(axis=0)) / (n_perm + 1)
    adjusted = bh_adjust(p)
    lines = ["## G0c within-study ranking", "",
             "| Metric | G0c | Null mean | One-sided p | BH p |", "|---|---:|---:|---:|---:|"]
    for metric, val, baseline, raw, adj in zip(METRICS, observed, null.mean(axis=0), p, adjusted):
        lines.append(f"| {metric} | {val:.4f} | {baseline:.4f} | {raw:.4f} | {adj:.4f} |")
    return lines + [""]


def kshot_report(runs, seed, out):
    rng = np.random.default_rng(seed)
    records = []
    for fold in sorted({m["partition"] for m, _ in runs}):
        fold_runs = [(m, a) for m, a in runs if m["partition"] == fold]
        ids = fold_runs[0][1]["row_id"]
        n = len(ids)
        if n < 10:
            continue
        draws = np.stack([rng.permutation(n) for _ in range(50)])
        query = draws[:, 5:]
        for m, a in fold_runs:
            assert np.array_equal(ids, a["row_id"])
            y, pred = a["nm_true"], a["nm_pred"]
            for k in (0, 2, 3, 5):
                if k == 0:
                    base, fit = m["absolute"]["base_nm"], pred[query]
                else:
                    support = draws[:, :k]
                    ys, ps = y[support], pred[support]
                    base, center = ys.mean(axis=1, keepdims=True), ps.mean(axis=1, keepdims=True)
                    var = ((ps - center)**2).sum(axis=1, keepdims=True)
                    cov = ((ps - center) * (ys - base)).sum(axis=1, keepdims=True)
                    slope = np.maximum(0, np.divide(cov, var, out=np.zeros_like(cov), where=var > 1e-12))
                    fit = base + slope * (pred[query] - center)
                true = y[query]
                rmse_base = np.sqrt(((true - base)**2).mean(axis=1)).mean()
                rmse_fit = np.sqrt(((true - fit)**2).mean(axis=1)).mean()
                if m["failed"] or not np.isfinite(pred).all():
                    rmse_fit = np.nan
                records.append(dict(arm=m["arm"], partition=fold, seed=m["seed"], k=k, baseline=rmse_base,
                                    rmse=rmse_fit, benefit=rmse_base - rmse_fit))
    frame = pd.DataFrame(records)
    frame.to_csv(out / "kshot_by_run.csv", index=False)
    lines = ["## Absolute-size calibration on shared query rows in P3 studies with n ≥ 10", "",
             "| Arm | Support k | Baseline RMSE (nm) | Model RMSE (nm) | Paired benefit (95% CI) |",
             "|---|---:|---:|---:|---:|"]
    fold_frame = frame.groupby(["arm", "k", "partition"])[["baseline", "rmse", "benefit"]].agg(
        lambda values: float(np.mean(values.to_numpy()))
    ).reset_index()
    fold_frame.to_csv(out / "kshot_by_fold.csv", index=False)
    for (arm, k), group in fold_frame.groupby(["arm", "k"]):
        d = group["benefit"].to_numpy()
        if not np.isfinite(d).all():
            lines.append(f"| {arm} | {k} | — | — | Unavailable for one or more runs |")
            continue
        lo, hi = np.quantile(d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1), [0.025, 0.975])
        lines.append(f"| {arm} | {k} | {group['baseline'].mean():.1f} | {group['rmse'].mean():.1f} | {d.mean():+.1f} ({lo:+.1f}, {hi:+.1f}) |")
    return lines + [""]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-perm", type=int, default=5000)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sizes = pd.read_csv(args.root / "manifest_v1.1" / "rows.csv")["size_nm_clean"].to_numpy()
    runs = list(load_p3_runs(args.dirs, ("G0c",) + RAW_ARMS))
    lines = ["# Ranking and calibration", ""]
    lines += ranking_report([(m, a) for m, a in runs if m["arm"] == "G0c"], sizes, args.n_perm, args.out_dir)
    lines += kshot_report([(m, a) for m, a in runs if m["arm"] in RAW_ARMS], 20261122, args.out_dir)
    (args.out_dir / "ANALYSES_v1.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
