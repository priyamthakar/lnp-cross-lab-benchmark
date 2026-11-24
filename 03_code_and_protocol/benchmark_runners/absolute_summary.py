"""Absolute-scale results of the raw-target arms (GR, TR-*): size in nm on new labs (P3) and known labs (P1),
against predicting the pooled training mean (decision rule D6). Reads the 'absolute' block of each run.

Usage: python absolute_summary.py --dirs <run dir> [...] --out <file.md>
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rec = []
    for d in a.dirs:
        for f in sorted(os.listdir(d)):
            if f.endswith(".json") and "__f" in f:
                r = json.load(open(os.path.join(d, f)))
                if "absolute" in r:
                    rec.append(dict(arm=r["arm"], protocol=r["protocol"], partition=r["partition"], seed=r["seed"], failed=bool(r["failed"]), **r["absolute"]))
    df = pd.DataFrame(rec)
    df.loc[df["failed"], ["RMSE_nm", "R2_vs_mean_log"]] = np.nan
    fold = df.groupby(["arm", "protocol", "partition"])[list(df.select_dtypes(include="number").columns)].agg(
        lambda values: float(np.mean(values.to_numpy()))
    ).reset_index()
    fold.to_csv(os.path.splitext(a.out)[0] + ".csv", index=False)
    rng = np.random.default_rng(15)
    lines = ["# Absolute size prediction (raw-target arms)", "",
             "Per fold or partition: errors of the arm and of a constant prediction of the pooled training mean (10^mean of training log10 size); seeds averaged within fold. "
             "R2 vs mean = 1 - SSE(arm) / SSE(constant) on log10 size; above 0 means better than the constant. Interval: bootstrap over folds.", "",
             "| arm | protocol | folds | RMSE nm (arm) | RMSE nm (constant) | median abs % error | mean R2 vs mean (log) | 95% interval | folds with R2 vs mean > 0 |",
             "|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for (arm, proto), g in fold.groupby(["arm", "protocol"]):
        v = g["R2_vs_mean_log"].values
        if not np.isfinite(v).all():
            lines.append(f"| {arm} | {proto} | {len(g)} | — | — | — | — | Incomplete run metrics | — |")
            continue
        b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(10000)]
        lines.append("| %s | %s | %d | %.1f | %.1f | %.1f | %+.3f | %+.3f to %+.3f | %d |" % (
            arm, proto, len(g), g["RMSE_nm"].mean(), g["RMSE_nm_base"].mean(), g["median_abs_pct_err"].mean(),
            v.mean(), *np.quantile(b, [0.025, 0.975]), int((v > 0).sum())))
    lines += ["", "For D6, use the P3 GR interval. The other rows are descriptive. See the shared-query calibration report for the separate k-shot analysis.", ""]
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
