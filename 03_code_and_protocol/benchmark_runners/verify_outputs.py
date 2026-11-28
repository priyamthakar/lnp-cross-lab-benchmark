"""Cross-check stored predictions and metrics against the v1.1 test inventory."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from run_inventory import expected


def verify(root, results, reports):
    rows = pd.read_csv(root / "manifest_v1.1" / "rows.csv")
    partitions = pd.read_csv(root / "manifest_v1.1" / "partitions.csv")
    test = {
        key: np.sort(group["row_id"].to_numpy())
        for key, group in partitions[partitions["role"] == "test"].groupby(["protocol", "partition"])
    }
    n_test = 0
    entries = []
    for stage in range(1, 7):
        for relative in sorted(p for p in expected(root, stage) if p.endswith(".json")):
            path = results / relative
            arm, protocol, fold, seed = path.stem.split("__")
            metadata = json.loads(path.read_text(encoding="utf-8"))
            partition = sorted(p for proto, p in test if proto == protocol)[int(fold[1:])]
            assert (arm, protocol, partition, int(seed[1:])) == tuple(metadata[x] for x in ("arm", "protocol", "partition", "seed")), relative
            ids = test[(protocol, partition)]
            if arm == "S_NORANGE":
                ids = ids[~rows.loc[ids, "size_is_range"].astype(bool).to_numpy()]
            with np.load(path.with_suffix(".npz")) as saved:
                assert np.array_equal(saved["row_id"], ids) and metadata["test_size"] == len(ids), relative
                y, pred = saved["y_true"], saved["y_pred"]
                assert y.shape == pred.shape == ids.shape and np.isfinite(y).all(), relative
                finite = bool(np.isfinite(pred).all())
                undefined = not finite or len(y) < 3 or np.ptp(y) == 0 or np.ptp(pred) == 0
                metric = metadata["metrics"]
                assert bool(metric["rho_undefined"]) == undefined, relative
                if undefined:
                    assert metric["Spearman_rho"] is None, relative
                else:
                    assert np.isclose(spearmanr(y, pred).statistic, metric["Spearman_rho"], atol=1e-10), relative
                if "y_scale" in metadata:
                    mu, sd = metadata["y_scale"]
                    assert np.allclose(saved["nm_pred"], 10 ** (pred * sd + mu), equal_nan=True), relative
                    assert np.allclose(saved["nm_true"], rows.loc[ids, "size_nm_clean"]), relative
            entries.append(dict(
                arm=arm, protocol=protocol, runs=1, rows=len(ids), failed=int(metadata["failed"]),
                divergent=int(metadata["diverged"]), undefined_rho=int(undefined), nonfinite=int(not finite),
            ))
            n_test += len(ids)
    frame = pd.DataFrame(entries)
    frame.groupby(["arm", "protocol"]).sum().reset_index().to_csv(reports / "run_review_by_arm.csv", index=False)
    (reports / "VERIFY_OUTPUTS.md").write_text(
        "# Prediction-level verification\n\n"
        f"Checked {len(frame):,} scheduled runs and {n_test:,} test predictions against the frozen row inventory. "
        f"Failed runs {frame['failed'].sum()}, divergence flags {frame['divergent'].sum()}, "
        f"undefined rho {frame['undefined_rho'].sum()}, and runs with nonfinite predictions {frame['nonfinite'].sum()}.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for argument in ("root", "results", "reports"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    verify(args.root, args.results, args.reports)
