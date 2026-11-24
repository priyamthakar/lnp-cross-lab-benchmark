"""Clean v1.1 Gate G2 (power) and D7 (attention shuffled-label control)."""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnn_runner_v1 as R
import rank_metrics as M

LIPIDS = ["ionizable", "helper", "sterol", "peg"]


def runs(dirs, arms=None):
    out = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".json") and "__f" in f:
                r = json.load(open(os.path.join(d, f)))
                if r["protocol"] != "P3" or (arms and r["arm"] not in arms):
                    continue
                z = np.load(os.path.join(d, f[:-5] + ".npz"))
                out.append(dict(
                    arm=r["arm"], partition=r["partition"], seed=r["seed"], row_id=z["row_id"],
                    y=z["y_true"], p=z["y_pred"], attn=z["attn"] if "attn" in z.files else None,
                ))
    return out


def fold_rho(rs):
    scores = [R.fold_metrics(r["y"], r["p"])["Spearman_rho"] for r in rs]
    df = pd.DataFrame([dict(arm=r["arm"], partition=r["partition"], seed=r["seed"], rho=score if score is not None else 0.0)
                       for r, score in zip(rs, scores)])
    return df.groupby(["arm", "partition"])["rho"].mean().unstack(0)


def boot(v, rng, n=10000):
    return np.quantile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)], [0.025, 0.975])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--real", nargs="+", required=True)
    ap.add_argument("--syn", nargs="+", required=True)
    ap.add_argument("--an", required=True)
    ap.add_argument("--g0c", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(16)
    z80 = norm.ppf(0.8)
    lines = ["# Gate G2 (power) and decision rule D7 (attention control) — Clean v1.1", ""]

    rho = fold_rho(runs(a.real, {"G0c", "A1", "A2", "A3", "C1", "NSE", "A4", "C2"}))
    assert len(rho) == 36
    lines += [
        "## G2, part 1: minimal detectable effects on real P3 benchmark", "",
        "| contrast | observed diff | SD | SE | MDE (80% power) | Absolute difference / MDE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    prim_ses = []
    for arm, alpha in (("A1", 0.0125), ("A2", 0.0125), ("A3", 0.0125), ("C1", 0.0125), ("NSE", 0.05), ("A4", 0.05), ("C2", 0.05)):
        if arm not in rho.columns:
            continue
        d = (rho["G0c"] - rho[arm]).values
        se = d.std(ddof=1) / np.sqrt(len(d))
        if arm in ("A1", "A2", "A3", "C1"):
            prim_ses.append(se)
        mde = (norm.ppf(1 - alpha / 2) + z80) * se
        relative = f"{abs(d.mean()) / mde:.2f}" if mde > 0 else "n/a"
        lines.append(f"| G0c minus {arm} | {d.mean():+.3f} | {d.std(ddof=1):.3f} | {se:.3f} | {mde:.3f} | {relative} |")
    lines += [
        "",
        f"An unadjusted normal 95% interval centered on zero can fit within ±0.05 only if SE < 0.0255; primary SE range here is {min(prim_ses):.3f} to {max(prim_ses):.3f}.",
        "",
    ]

    # Synthetic positive control
    data = R.Data(a.root, "cpu")
    syn = [r for r in runs(a.syn) if r["arm"].startswith("SYN")]
    if syn:
        srho = fold_rho(syn)
        perfect = pd.Series({
            part: M.spearman(data.z_syn[R.prepare_fold(data, "G0c", part)["te"]],
                             data.syn_signal[R.prepare_fold(data, "G0c", part)["te"]])[0]
            for part in data.partitions("P3")
        })
        ceiling_lo, ceiling_hi = boot(perfect.values, rng)
        lines += [
            "## G2, part 2: synthetic positive control", "",
            "| arm | mean fold rho | 95% interval | folds > 0 |", "|---|---:|---|---:|",
            f"| signal itself (ceiling) | {perfect.mean():+.3f} | {ceiling_lo:+.3f} to {ceiling_hi:+.3f} | {int((perfect > 0).sum())} |",
        ]
        for arm in srho.columns:
            v = srho[arm].values
            lo, hi = boot(v, rng)
            lines.append(f"| {arm} | {v.mean():+.3f} | {lo:+.3f} to {hi:+.3f} | {int((v > 0).sum())} |")
        lines.append("")

    # D7 attention control
    def colsum(rs):
        out = {}
        for part in sorted({r["partition"] for r in rs}):
            out[part] = np.mean([r["attn"].mean(0) for r in rs if r["partition"] == part], 0)
        return out

    g_rs = runs([a.g0c], {"G0c"})
    n_rs = runs([a.an], {"AN"})
    g = colsum(g_rs)
    n = colsum(n_rs)
    g_ion = np.array([m[:, 0].sum() for m in g.values()])
    n_ion = np.array([m[:, 0].sum() for m in n.values()])
    gm, nm_ = np.mean(list(g.values()), 0), np.mean(list(n.values()), 0)
    outside = not (n_ion.min() <= g_ion.mean() <= n_ion.max())
    paired = np.array([g[p][:, 0].sum() - n[p][:, 0].sum() for p in g if p in n])
    p_lo, p_hi = boot(paired, rng)

    n_seed_g = len({r["seed"] for r in g_rs})
    n_seed_a = len({r["seed"] for r in n_rs})
    lines += [
        f"## D7: attention control (G0c {n_seed_g} seeds vs AN {n_seed_a} seeds)", "",
        "| query \\ key | " + " | ".join(LIPIDS) + " |", "|---|" + "---:|" * 4,
    ]
    lines += [f"| G0c {LIPIDS[i]} | " + " | ".join(f"{v:.3f}" for v in gm[i]) + " |" for i in range(4)]
    lines += [f"| AN {LIPIDS[i]} | " + " | ".join(f"{v:.3f}" for v in nm_[i]) + " |" for i in range(4)]
    lines += [
        "",
        f"Ionizable column sum: G0c mean {g_ion.mean():.3f}; AN fold range {n_ion.min():.3f} to {n_ion.max():.3f} (mean {n_ion.mean():.3f}).",
        f"Paired G0c minus AN: {paired.mean():+.3f} (95% CI {p_lo:+.3f} to {p_hi:+.3f}).",
        f"D7 condition (G0c outside AN fold range): **{'MET' if outside else 'NOT MET'}**.", "",
    ]
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
