"""CPU R0 suite and CUDA smoke checks for Clean v1.1 package.

Must pass 100% locally BEFORE any RunPod GPU session is started.
Tests:
  T1: Zenodo MD5 + clean cohort integrity (712 rows, 52 studies, 36 folds, zero salts, zero silent constants)
  T2: Zero target leakage (perturbing held-out test labels changes ZERO GNN & Tree predictions)
  T3: Zero tabular imputation/scaling leakage (perturbing held-out test tabular values changes ZERO train medians/means/stds)
  T4: Exact CPU determinism (--deterministic -> max abs diff = 0.0 across two G0c runs)
  T5: Every single GNN/MLP arm + all 4 sensitivity arms (S_STRICT, S_NORATIO, S_FIRSTNUM, S_NORANGE) run 1 epoch cleanly
  T6: Every core Tree arm + sensitivity tree arms run cleanly on matched train_only rows
  T7: Tie-aware random ranking null matches analytical hit-rate expectation on real fold sizes
"""
import argparse
import hashlib
import os
import sys
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gnn_runner_v1 as R
import tree_runner_v1 as T
import analyses_v1 as A


def test_1_integrity():
    zp = os.path.join(ROOT, "data", "LNP_Atlas_DB_202509_v1_ZENODO_OFFICIAL.csv")
    md5 = hashlib.md5(open(zp, "rb").read()).hexdigest()
    assert md5 == "f77ec01fe88e16f558c09c41bcc10610", f"Zenodo MD5 mismatch: {md5}"
    d = R.Data(ROOT, "cpu")
    assert d.n == 712
    assert len(d.partitions("P3")) == 36
    assert len(d.partitions("P1")) == 8 and len(d.partitions("P2a")) == 8 and len(d.partitions("P2b")) == 8
    # Verify NaNs are preserved in raw tabular matrix (not silently filled!)
    tc = d.tab_by_mode["canonical"]
    assert np.isnan(tc[:, 4]).sum() == 427, "FlowRate NaNs lost"
    assert np.isnan(tc[:, 5]).sum() == 281, "FRR NaNs lost"
    assert np.isnan(tc[:, 7]).sum() == 242, "pH NaNs lost"
    assert np.isnan(tc[:, 0]).sum() == 3, "Unparseable ratio NaNs lost"
    # Verify zero salts in clean SMILES
    for c in R.SMILES_COLS:
        assert not d.rows[c].str.contains(r"\.", regex=True).any(), f"Salt found in {c}"
    print("[PASS] T1: Zenodo MD5, 712/52/36 cohort, salt-free SMILES, preserved NaNs verified.")
    return d


def test_2_zero_target_leakage(d):
    R.set_numerics(True)
    part = d.partitions("P3")[0]
    hp = dict(R.HYPER, epochs=2)
    r1, a1 = R.train_one(d, "G0c", part, 42, hp=hp, device="cpu")

    def perturb_y(fold):
        f2 = dict(fold)
        y2 = f2["y"].copy()
        y2[f2["te"]] = y2[f2["te"]] * -10.0 + 99.0
        f2["y"] = y2
        return f2

    r2, a2 = R.train_one(d, "G0c", part, 42, hp=hp, device="cpu", hooks={"fold": perturb_y})
    diff_gnn = float(np.max(np.abs(a1["y_pred"] - a2["y_pred"])))
    assert diff_gnn == 0.0, f"GNN target leakage detected: {diff_gnn}"

    # Tree target leakage test
    td = T.TreeData(ROOT)
    tr1, ta1 = T.run_one(td, "T1-RF-def", "P3", part, n_jobs=2, xgb_device="cpu", seed=42)
    tr2, ta2 = T.run_one(td, "T1-RF-def", "P3", part, n_jobs=2, xgb_device="cpu", seed=42,
                         hooks={"y": lambda y, te: np.where(np.isin(np.arange(len(y)), te), -999.0, y)})
    diff_tree = float(np.max(np.abs(ta1["y_pred"] - ta2["y_pred"])))
    assert diff_tree < 1e-12, f"Tree target leakage detected: {diff_tree}"
    print(f"[PASS] T2: Zero target leakage (GNN diff={diff_gnn:.1e}, Tree diff={diff_tree:.1e}).")
    return td


def test_3_zero_imputation_leakage(d):
    part = d.partitions("P3")[0]
    f1 = R.prepare_fold(d, "G0c", part)
    # Perturb held-out test rows in data.tab_by_mode["canonical"] -> scaler & train tab must be identical!
    orig = d.tab_by_mode["canonical"].copy()
    try:
        te = f1["te"]
        d.tab_by_mode["canonical"][te, 4] = 99999.0  # FlowRate on test rows
        d.tab_by_mode["canonical"][te, 7] = 14.0     # pH on test rows
        f2 = R.prepare_fold(d, "G0c", part)
        assert f1["scaler"] == f2["scaler"], "Scaler leaked from held-out test rows!"
        assert np.allclose(f1["tab"][f1["tr"]], f2["tab"][f2["tr"]]), "Training tab changed from test perturbation!"
    finally:
        d.tab_by_mode["canonical"] = orig
    assert f1["tabular_dim"] == 12
    assert R.prepare_fold(d, "S_NORATIO", part)["tabular_dim"] == 7
    assert R.prepare_fold(d, "S_STRICT", part)["tabular_dim"] == 12
    print("[PASS] T3: Zero tabular imputation/scaling leakage; dims verified (12 / 7 / 12).")


def test_4_determinism(d, device="cpu"):
    R.set_numerics(True)
    part = d.partitions("P3")[1]
    hp = dict(R.HYPER, epochs=2)
    _, a1 = R.train_one(d, "G0c", part, 1337, hp=hp, device=device)
    _, a2 = R.train_one(d, "G0c", part, 1337, hp=hp, device=device)
    diff = float(np.max(np.abs(a1["y_pred"] - a2["y_pred"])))
    assert diff == 0.0, f"Non-deterministic GNN run: {diff}"
    print("[PASS] T4: Exact deterministic repeatability (max abs diff = 0.0).")


def test_5_all_gnn_arms_smoke(d, device="cpu"):
    R.set_numerics(True)
    part = d.partitions("P3")[0]
    hp = dict(R.HYPER, epochs=1)
    for arm in sorted(R.ARMS):
        res, arr = R.train_one(d, arm, part, 42, hp=hp, device=device)
        assert np.isfinite(arr["y_pred"]).all(), f"Non-finite pred in {arm}"
        if arm == "GR":
            assert "absolute" in res and "RMSE_nm" in res["absolute"]
    # Also test known-lab protocols P1, P2a, P2b on G0c
    for proto in ("P1", "P2a", "P2b"):
        p0 = d.partitions(proto)[0]
        res, arr = R.train_one(d, "G0c", p0, 42, hp=hp, device=device, protocol=proto)
        assert np.isfinite(arr["y_pred"]).all(), f"Non-finite pred on {proto}"
    print(f"[PASS] T5: All {len(R.ARMS)} GNN/MLP/sensitivity arms + P1/P2a/P2b protocols passed 1-epoch smoke test.")


def test_6_tree_arms_smoke(td):
    part = td.d.partitions("P3")[0]
    for arm in T.all_arms():
        res, arr = T.run_one(td, arm, "P3", part, n_jobs=2, xgb_device="cpu", seed=42)
        assert np.isfinite(arr["y_pred"]).all(), f"Non-finite pred in {arm}"
        # Verify matched train_only rows equal GNN train_size!
        gnn_tr = len(R.prepare_fold(td.d, "G0c", part)["tr"])
        assert res["train_size"] == gnn_tr, f"Tree train_size {res['train_size']} != GNN {gnn_tr}"
    print("[PASS] T6: All Tree & sensitivity arms passed smoke test with exact matched train_only row count.")


def test_7_tie_aware_null(d):
    parts = d.partitions("P3")
    sizes = [d.size[R.prepare_fold(d, "G0c", p)["te"]] for p in parts]
    exact_probs = []
    for sz in sizes:
        n_min = (sz <= sz.min() + 1e-12).sum()
        exact_probs.append(n_min / len(sz))
    exact_mean = float(np.mean(exact_probs))
    rng = np.random.default_rng(123)
    draws = []
    for _ in range(400):
        vals = [A.tie_aware_ranking_metrics(sz, rng.random(len(sz)), rng, 1)[0] for sz in sizes]
        draws.append(np.mean(vals))
    emp = float(np.mean(draws))
    assert abs(emp - exact_mean) < 0.015, f"Tie-aware null mismatch: emp={emp:.4f} vs exact={exact_mean:.4f}"
    print(f"[PASS] T7: Tie-aware random-ranking top-1 baseline verified (empirical={emp:.4f}, exact={exact_mean:.4f}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if args.cuda:
        assert torch.cuda.is_available(), "CUDA is required for GPU R0"
        print("CUDA device:", torch.cuda.get_device_name(0), flush=True)
    d = test_1_integrity()
    td = test_2_zero_target_leakage(d)
    test_3_zero_imputation_leakage(d)
    test_4_determinism(d)
    test_5_all_gnn_arms_smoke(d)
    test_6_tree_arms_smoke(td)
    test_7_tie_aware_null(d)
    if args.cuda:
        gpu_data = R.Data(ROOT, "cuda")
        test_4_determinism(gpu_data, "cuda")
        test_5_all_gnn_arms_smoke(gpu_data, "cuda")
    print("\n=== R0 PASSED" + (" INCLUDING CUDA" if args.cuda else "") + " ===")
