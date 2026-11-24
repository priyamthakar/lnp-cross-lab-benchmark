"""Clean v1.1 known-lab to new-lab ladder report."""
import argparse
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ORDER = ["G0c", "A1", "A2", "NSE", "A3", "A4", "C1", "C2", "B1", "B2", "B5", "E1"]


def load(dirs):
    runs = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".json") and "__f" in f:
                r = json.load(open(os.path.join(d, f)))
                z = np.load(os.path.join(d, f[:-5] + ".npz"))
                tn = z["test_study_train_n"] if "test_study_train_n" in z.files else np.full(len(z["row_id"]), 99)
                runs.append(pd.DataFrame(dict(
                    arm=r["arm"], protocol=r["protocol"], partition=r["partition"], seed=r["seed"],
                    row_id=z["row_id"], y=z["y_true"], p=z["y_pred"], train_n=tn,
                )))
    return pd.concat(runs, ignore_index=True)


def pooled(g):
    if len(g) < 3 or g["p"].std() == 0 or g["y"].std() == 0:
        return np.nan, np.nan
    r2 = 1 - ((g["y"] - g["p"]) ** 2).sum() / ((g["y"] - g["y"].mean()) ** 2).sum()
    return float(spearmanr(g["y"], g["p"])[0]), float(r2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = pd.read_csv(os.path.join(a.root, "manifest_v1.1", "rows.csv"))
    df = load(a.dirs)
    df = df[~df["arm"].str.startswith(("TR-", "SYN")) & ~df["arm"].str.endswith(("-strict", "-noratio"))]
    df = df.merge(rows[["row_id", "elig_p2a", "elig_p2b"]], on="row_id", how="left")

    rungs = [
        ("P1", "all rows", lambda g: g["train_n"] >= 0),
        ("P1", "known study (at least three training rows)", lambda g: g["train_n"] >= 3),
        ("P1", "P2a-eligible studies", lambda g: (g["train_n"] >= 3) & g["elig_p2a"]),
        ("P1", "P2b-eligible studies", lambda g: (g["train_n"] >= 3) & g["elig_p2b"]),
        ("P2a", "new four-lipid combination", lambda g: g["train_n"] >= 3),
        ("P2b", "new ionizable lipid", lambda g: g["train_n"] >= 3),
        ("P3", "new lab, pooled", lambda g: g["train_n"] >= 0),
    ]
    rec = []
    for arm, ga in df.groupby("arm"):
        for proto, label, sel in rungs:
            gp = ga[ga["protocol"] == proto]
            if gp.empty:
                continue
            vals = []
            partitions = [(None, gp)] if proto == "P3" else gp.groupby("partition")
            for _, gpart in partitions:
                per_seed = np.array([pooled(g[sel(g)]) for _, g in gpart.groupby("seed")], float)
                first = gpart[gpart["seed"] == gpart["seed"].min()]
                vals.append((np.nanmean(per_seed[:, 0]), np.nanmean(per_seed[:, 1]), int(sel(first).sum())))
            v = np.array([x[:2] for x in vals], float)
            rec.append(dict(
                arm=arm, protocol=proto, rung=label, rho=np.nanmean(v[:, 0]),
                rho_sd=np.nanstd(v[:, 0], ddof=1) if len(v) > 1 else np.nan,
                R2=np.nanmean(v[:, 1]), rows=sum(x[2] for x in vals), partitions=gp["partition"].nunique(),
            ))
        g3 = ga[ga["protocol"] == "P3"]
        if not g3.empty:
            fr = []
            for _, gpart in g3.groupby("partition"):
                s = [spearmanr(g["y"], g["p"])[0] if g["p"].std() > 0 else 0.0 for _, g in gpart.groupby("seed")]
                fr.append(np.mean(np.nan_to_num(np.array(s, float))))
            fr = np.array(fr)
            rec.append(dict(
                arm=arm, protocol="P3", rung="new lab, mean of per-fold rho",
                rho=fr.mean(), rho_sd=fr.std(ddof=1), R2=np.nan,
                rows=int((g3["seed"] == g3["seed"].min()).sum()), partitions=len(fr),
            ))
    lad = pd.DataFrame(rec)
    lad.to_csv(os.path.splitext(a.out)[0] + ".csv", index=False)

    arms = [x for x in ORDER if x in set(lad["arm"])] + sorted(set(lad["arm"]) - set(ORDER))
    lines = ["# Known-lab to new-lab ladder (Clean v1.1)", "", "| rung | " + " | ".join(arms) + " |", "|---|" + "---:|" * len(arms)]
    for proto, label, _ in rungs + [("P3", "new lab, mean of per-fold rho", None)]:
        cells = []
        for arm in arms:
            m = lad[(lad["arm"] == arm) & (lad["protocol"] == proto) & (lad["rung"] == label)]
            cells.append(f"{m['rho'].iloc[0]:+.3f}" if len(m) else "n/a")
        n = lad[(lad["protocol"] == proto) & (lad["rung"] == label)]["rows"]
        lines.append(f"| {proto} {label} ({int(n.iloc[0]) if len(n) else '?'} rows) | " + " | ".join(cells) + " |")
    lines.append("")
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
