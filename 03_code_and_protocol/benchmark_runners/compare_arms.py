"""Clean v1.1 paired comparison of arms against reference arm on P3 / P1 / P2a / P2b."""
import argparse
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PRIMARY = ["A1", "A2", "A3", "C1"]
REF = "G0c"


def load(dirs, protocol=None, arms=None):
    rec = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".json") and "__f" in f:
                r = json.load(open(os.path.join(d, f)))
                if (protocol and r["protocol"] != protocol) or (arms and r["arm"] not in arms and r["arm"] != REF):
                    continue
                m = r["metrics"]
                rec.append(dict(
                    arm=r["arm"], protocol=r["protocol"], partition=r["partition"], seed=r["seed"],
                    rho=0.0 if m["Spearman_rho"] is None else m["Spearman_rho"],
                    R2=np.nan if m["R2"] is None else m["R2"],
                    params=r["params"]["total"], diverged=r["diverged"], failed=r["failed"],
                    path=os.path.join(d, f[:-5] + ".npz"),
                ))
    return pd.DataFrame(rec)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def matched_sensitivity(df, arm, size):
    def score(y, p):
        if len(y) < 3 or not np.isfinite(p).all() or np.ptp(y) == 0 or np.ptp(p) == 0:
            return 0.0
        return float(spearmanr(y, p).statistic)

    pair = df[df["arm"] == REF].merge(df[df["arm"] == arm], on=["partition", "seed"], validate="one_to_one")
    assert len(pair) == len(df[df["arm"] == REF]) == len(df[df["arm"] == arm])
    differences = []
    for row in pair.itertuples():
        with np.load(row.path_x) as ref, np.load(row.path_y) as variant:
            ids = variant["row_id"]
            common, ri, vi = np.intersect1d(ref["row_id"], ids, return_indices=True)
            assert len(common) == len(ids)
            y = size.loc[common].to_numpy()
            differences.append(score(y, ref["y_pred"][ri]) - score(y, variant["y_pred"][vi]))
    return pair.assign(diff=differences).groupby("partition")["diff"].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--ref-arm", default="G0c")
    ap.add_argument("--size-rows", help="Score paired sensitivity predictions on common rows and clean sizes.")
    a = ap.parse_args()
    global REF
    REF = a.ref_arm
    df = load(list(dict.fromkeys([a.ref] + a.arms)), a.protocol, None if not a.only else set(a.only.split(",")))
    size = pd.read_csv(a.size_rows).set_index("row_id")["size_nm_clean"] if a.size_rows else None
    counts = df.groupby("arm").size()
    folds = df.groupby("arm")["partition"].nunique()
    n_fold = int(folds.iloc[0])
    parts = df.groupby("arm")["partition"].apply(frozenset)
    seeds = df.groupby("arm")["seed"].nunique()
    assert parts.nunique() == 1 and (counts == seeds * n_fold).all(), f"Inconsistent fold/seed counts: {counts.to_dict()}"

    fold = df.groupby(["arm", "partition"]).agg(rho=("rho", "mean"), R2=("R2", "mean")).reset_index()
    rho = fold.pivot(index="partition", columns="arm", values="rho")
    r2 = fold.pivot(index="partition", columns="arm", values="R2")
    rng = np.random.default_rng(2026)
    boot_idx = rng.integers(0, n_fold, size=(a.n_boot, n_fold))
    signs = rng.choice([-1.0, 1.0], size=(a.n_boot, n_fold))

    lines = [
        f"# Arms against {REF} on {', '.join(sorted(df['protocol'].unique()))} ({n_fold} partitions)", "",
        "Seeds per arm: " + ", ".join(f"{arm} {n}" for arm, n in sorted(seeds.items())) + ".", "",
        f"Difference = {REF} minus arm, in mean fold Spearman rho (seeds averaged within fold). R2 in P3 is an oracle-normalized diagnostic only.", "",
        "| arm | parameters | mean rho | median rho | mean R2 | median R2 | diverged runs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in [REF] + sorted(set(rho.columns) - {REF}):
        g = df[df["arm"] == arm]
        lines.append(
            f"| {arm} | {g['params'].iloc[0]} | {rho[arm].mean():+.4f} | {rho[arm].median():+.4f} | "
            f"{r2[arm].mean():+.4f} | {r2[arm].median():+.4f} | {int(g['diverged'].sum())} |"
        )
    lines.append("")
    if size is not None:
        lines += ["Arm summaries use native targets. Paired contrasts below use common rows and cleaned sizes.", ""]

    res = []
    for arm in sorted(set(rho.columns) - {REF}):
        d = (rho[REF] - rho[arm]).values if size is None else matched_sensitivity(df, arm, size).reindex(rho.index).values
        boot = d[boot_idx].mean(1)
        p_flip = float((1 + (np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-15).sum()) / (a.n_boot + 1))
        loo = np.array([np.delete(d, i).mean() for i in range(n_fold)])
        res.append(dict(
            arm=arm, diff=float(d.mean()), lo=float(np.quantile(boot, 0.025)), hi=float(np.quantile(boot, 0.975)),
            p=p_flip, loo_min=float(loo.min()), loo_max=float(loo.max()),
            wins=int((d > 0).sum()), losses=int((d < 0).sum()),
            family="primary" if arm in PRIMARY else ("D5, family of one" if arm == "NSE" else "exploratory"),
        ))
    prim = [r for r in res if r["family"] == "primary"]
    if prim:
        for r, ph in zip(prim, holm([r["p"] for r in prim])):
            r["p_holm"] = float(ph)

    lines += [
        f"| arm | family | {REF} minus arm | 95% bootstrap interval | sign-flip p | Holm p | leave-one-fold-out range | folds {REF} better / worse |",
        "|---|---|---:|---|---:|---:|---|---|",
    ]
    for r in res:
        ph_s = f"{r['p_holm']:.3f}" if "p_holm" in r else "n/a"
        lines.append(
            f"| {r['arm']} | {r['family']} | {r['diff']:+.4f} | {r['lo']:+.4f} to {r['hi']:+.4f} | "
            f"{r['p']:.3f} | {ph_s} | {r['loo_min']:+.4f} to {r['loo_max']:+.4f} | {r['wins']} / {r['losses']} |"
        )
    lines += ["", "Bootstrap intervals are unadjusted. See Gate G2 report for MDEs and equivalence SE bounds.", ""]
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
