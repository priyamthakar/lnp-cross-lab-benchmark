"""Option A Comprehensive Local CPU & Prediction-Audit Suite (Clean v1.2).

Zero GPU compute. Reads strictly from:
  - Frozen v1.1.1 manifest (manifest_v1.1/rows.csv, partitions.csv)
  - Verified Stage 1..6 prediction archives (7,716 runs)
  - Existing v1.1.1 derived tables (v2_lab_exposure_v1_1_1.csv, same_chemistry_pairs_p3_v1_1_1.csv)
  - Existing manual ratio-order audit (RATIO_ORDER_CHECK_2026-11-20 / EVIDENCE_2026-11-20.csv)

Computes every Option A reviewer-requested analysis:
  1. Single-variable rules (-PEG%, -log10 flow, etc.) & ablated tabular / GAM /
     interaction / low-dimensional regularized chemical baselines on exact P3 folds
     + training-study learning curve + Fold 13 deduplication sensitivity.
  2. Cluster-aware inference (L1 30 last-author clusters; L2 21 any-author clusters)
     with unified cluster-bootstrap 95% CIs and concordant two-sided bootstrap p-values,
     co-primary drop-undefined-rho sensitivity, complete NSE P1-P3 ablation, and
     like-for-like P1->P3 pooled vs fold-mean ladder with CIs.
  3. Manual molar-ratio heuristic validation integration (11 studies, 177 audited rows),
     stratified P3 performance (verified vs unverified heuristic; excluding 39 Atlas-estimated),
     and random role-flip noise sensitivity (0% to 50% flips).
  4. Harmonized particle-size modality subset sensitivity (plain + mean_sd only; plain only;
     per-format breakdown) re-scoring existing v1.1.1 predictions.
  5. Robust raw-size metrics (pooled log10 RMSE, nm RMSE, nm MAE, MedAE, study median MAE,
     calibration slope/intercept, excluding pathological low-variance fold) with L1 cluster CIs,
     plus regularized few-shot calibration lambda grid, nested inner-LOO lambda selection, and
     support mean / median / trimmed-mean comparison.
  6. Decision-analytic ranking utility (95% L1-cluster CIs on top-1/top-Q/NDCG@3/regret@3,
     enrichment factors, expected synthesis experiments saved, target-window 60-100 nm &
     50-120 nm hit rates, stratification by study size & chemistry novelty) + same-chemistry
     ratio-pair per-study breakdown & leave-one-study-out (LOSO) sensitivity.
  7. Reconciled 30-test study-difficulty BH table (zero formatting glitches).
"""
from __future__ import annotations

import fnmatch
import io
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG = REPO_ROOT / "02_splits_and_clusters"
STAGE_ARCHIVES = REPO_ROOT / "04_predictions_and_metrics" / "stage_archives_7716_runs"
RES = Path(os.environ["LNP_RESULTS_DIR"]) if os.environ.get("LNP_RESULTS_DIR") else STAGE_ARCHIVES
DER111 = REPO_ROOT / "04_predictions_and_metrics"
EXPOSURE_CSV = REPO_ROOT / "02_splits_and_clusters" / "v2_lab_exposure_v1_1_1.csv"
LAB_CLUSTERS_CSV = REPO_ROOT / "02_splits_and_clusters" / "STEP7A_LAB_CLUSTERS.csv"
FOLLOW_ON = REPO_ROOT / "04_predictions_and_metrics"
EVIDENCE_CSV = REPO_ROOT / "01_data_and_curation" / "manual_ratio_audit" / "EVIDENCE_2026-11-20.csv"
OUT_DIR = Path(os.environ.get("LNP_ANALYSIS_OUT_DIR", str(REPO_ROOT / "reproduced_v12_outputs")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "03_code_and_protocol" / "benchmark_runners"))

NEURAL_ARMS = ["G0c", "A1", "A2", "A3", "C1", "NSE", "A4", "C2", "B1", "B2", "B5", "E1"]
TREE_P3_ARMS = ["T1-RF-def", "T1-RF-nst", "T1-LGB-def", "T1-LGB-nst", "T1-XGB-def", "T1-XGB-nst"]
SENS_ARMS = ["S_NORATIO", "S_STRICT", "S_NORANGE", "S_FIRSTNUM",
             "T1-RF-nst-noratio", "T1-RF-nst-strict", "T1-LGB-def-noratio", "T1-LGB-def-strict"]
RAW_ARMS = ["GR", "TR-RF-def", "TR-RF-nst", "TR-LGB-def", "TR-LGB-nst"]
TAB_COLS = [
    "can_ion", "can_help", "can_ster", "can_peg",
    "Process_FlowRate_clean", "Process_Ratio_AqOrg_clean", "Process_Is_Microfluidic_clean", "Process_pH_clean",
    "ratio_missing", "Process_FlowRate_missing", "Process_Ratio_AqOrg_missing", "Process_pH_missing",
]
TREE_INNER_FOLDS = 4
TREE_RF_DEFAULT = dict(n_estimators=500, max_depth=None, min_samples_leaf=3, max_features="sqrt")
TREE_GRID = {
    "RF": [dict(TREE_RF_DEFAULT, min_samples_leaf=l, max_features=f) for l in (1, 3, 5) for f in ("sqrt", 0.3)],
    "LGB": [
        dict(n_estimators=n, learning_rate=lr, num_leaves=nl, min_child_samples=10)
        for n in (200, 500) for lr in (0.03, 0.1) for nl in (15, 31)
    ],
    "XGB": [
        dict(n_estimators=n, learning_rate=lr, max_depth=md, subsample=0.8, colsample_bytree=0.8)
        for n in (200, 500) for lr in (0.03, 0.1) for md in (4, 6)
    ],
}


def _make_tree(model: str, params: dict, seed: int):
    if model == "RF":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**params, n_jobs=1, random_state=seed)
    if model == "LGB":
        import lightgbm as lgb
        return lgb.LGBMRegressor(**params, random_state=seed, verbose=-1, n_jobs=1)
    import xgboost as xgb
    return xgb.XGBRegressor(**params, tree_method="exact", device="cpu", random_state=seed, verbosity=0, n_jobs=1)


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray, tol: float = 1e-12) -> tuple[float, bool]:
    """Return (rho_zero_imputed, is_undefined), treating near-constant arrays (ptp <= tol) as constant
    and quantizing predictions to `tol` so IEEE-754 ULP noise on identical inputs cannot create spurious ranks."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if (
        len(y_true) < 2
        or not np.all(np.isfinite(y_true))
        or not np.all(np.isfinite(y_pred))
        or float(np.ptp(y_true)) <= tol
        or float(np.ptp(y_pred)) <= tol
    ):
        return 0.0, True
    y_pred_q = np.round(y_pred / tol) * tol
    if float(np.ptp(y_pred_q)) == 0.0:
        return 0.0, True
    r = float(spearmanr(y_true, y_pred_q).statistic)
    if not np.isfinite(r):
        return 0.0, True
    return r, False


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def bh_adjust(pvals: list[float] | np.ndarray) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        adj[i] = val
        prev = val
    out = np.empty(m, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return [float(x) for x in out]


def unified_cluster_bootstrap(
    values: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 20000,
    seed: int = 20261122,
    cluster_equal_weight: bool = False,
) -> dict:
    """Cluster-resampling bootstrap returning point estimate, 95% percentile CI, and concordant two-sided p."""
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    valid = np.isfinite(values)
    values = values[valid]
    clusters = clusters[valid]
    uniq = np.unique(clusters)
    C = len(uniq)
    if C == 0:
        return dict(mean=float("nan"), ci95_lo=float("nan"), ci95_hi=float("nan"), p_boot=float("nan"), n_units=0, n_clusters=0)
    cluster_idx = [np.where(clusters == u)[0] for u in uniq]
    cluster_means = np.array([values[idx].mean() for idx in cluster_idx], dtype=float)
    cluster_sizes = np.array([len(idx) for idx in cluster_idx], dtype=float)
    point = float(cluster_means.mean()) if cluster_equal_weight else float(values.mean())

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, C, size=(n_boot, C))
    if cluster_equal_weight:
        boot = cluster_means[draws].mean(axis=1)
    else:
        num = (cluster_means * cluster_sizes)[draws].sum(axis=1)
        den = cluster_sizes[draws].sum(axis=1)
        boot = num / den
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    # Two-sided bootstrap p-value strictly concordant with percentile CI
    p_pos = float((np.sum(boot <= 0.0) + 1.0) / (n_boot + 1.0))
    p_neg = float((np.sum(boot >= 0.0) + 1.0) / (n_boot + 1.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return dict(
        mean=point,
        ci95_lo=lo,
        ci95_hi=hi,
        p_boot=p_two,
        n_units=int(len(values)),
        n_clusters=int(C),
    )


def sign_flip_p(diffs: np.ndarray, n_draws: int = 20000, seed: int = 20261122) -> float:
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan")
    obs = abs(float(d.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_draws, len(d)))
    null = np.abs((signs * d[None, :]).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1.0) / (n_draws + 1.0))


def _iter_archive_runs(archive_path: Path, prefix: str, name_pattern: str):
    """Yield (meta, npz_bytes) for matching json/npz pairs inside a stage tar.gz archive."""
    if not archive_path.exists():
        return
    with tarfile.open(archive_path, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        matched = sorted(
            n for n in members
            if n.startswith(prefix) and fnmatch.fnmatch(n[len(prefix):], name_pattern) and "/" not in n[len(prefix):]
        )
        for jname in matched:
            nname = jname[:-5] + ".npz"
            if nname not in members:
                continue
            meta = json.loads(tf.extractfile(members[jname]).read().decode("utf-8"))
            npz_bytes = tf.extractfile(members[nname]).read()
            yield meta, npz_bytes


def load_saved_predictions() -> dict:
    """Load P3 predictions for all neural, tree, sensitivity, and raw arms, plus P1/P2a/P2b for ladder/NSE.

    Supports either an extracted results directory (LNP_RESULTS_DIR) or direct in-memory reading from
    the repository's 04_predictions_and_metrics/stage_archives_7716_runs/stage_*.tar.gz archives.
    """
    p3_preds: dict[str, dict[str, list[dict]]] = {}
    ladder_arms = {"G0c", "NSE", "A1", "C1", "C2", "T1-XGB-nst", "T1-LGB-def", "T1-RF-nst"}
    ladder_preds: dict[str, dict[str, dict[str, list[dict]]]] = {}

    if (RES / "s1_p3_neural").exists():
        p3_dirs = [RES / "s1_p3_neural", RES / "s5_sensitivity", RES / "s6_trees", RES / "s3_raw" / "P3"]
        for d in p3_dirs:
            if not d.exists():
                continue
            for jf in sorted(d.glob("*__P3__f*.json")):
                meta = json.loads(jf.read_text(encoding="utf-8"))
                arm = meta["arm"]
                part = meta["partition"]
                with np.load(jf.with_suffix(".npz")) as z:
                    rec = {
                        "seed": int(meta["seed"]),
                        "row_id": z["row_id"].astype(int),
                        "y_true": z["y_true"].astype(float),
                        "y_pred": z["y_pred"].astype(float),
                        "metrics": meta.get("metrics", {}),
                    }
                p3_preds.setdefault(arm, {}).setdefault(part, []).append(rec)

        for proto in ("P1", "P2a", "P2b"):
            for d in (RES / "s2_ladder" / proto, RES / "s6_trees"):
                if not d.exists():
                    continue
                for jf in sorted(d.glob(f"*__{proto}__*.json")):
                    meta = json.loads(jf.read_text(encoding="utf-8"))
                    arm = meta["arm"]
                    if arm not in ladder_arms:
                        continue
                    with np.load(jf.with_suffix(".npz")) as z:
                        rec = {
                            "seed": int(meta["seed"]),
                            "row_id": z["row_id"].astype(int),
                            "y_true": z["y_true"].astype(float),
                            "y_pred": z["y_pred"].astype(float),
                        }
                    ladder_preds.setdefault(proto, {}).setdefault(arm, {}).setdefault(meta["partition"], []).append(rec)
    else:
        p3_sources = [
            (RES / "stage_1.tar.gz", "s1_p3_neural/"),
            (RES / "stage_5.tar.gz", "s5_sensitivity/"),
            (RES / "stage_6.tar.gz", "s6_trees/"),
            (RES / "stage_3.tar.gz", "s3_raw/P3/"),
        ]
        for arch, prefix in p3_sources:
            for meta, npz_bytes in _iter_archive_runs(arch, prefix, "*__P3__f*.json"):
                arm = meta["arm"]
                part = meta["partition"]
                with np.load(io.BytesIO(npz_bytes)) as z:
                    rec = {
                        "seed": int(meta["seed"]),
                        "row_id": z["row_id"].astype(int),
                        "y_true": z["y_true"].astype(float),
                        "y_pred": z["y_pred"].astype(float),
                        "metrics": meta.get("metrics", {}),
                    }
                p3_preds.setdefault(arm, {}).setdefault(part, []).append(rec)

        for proto in ("P1", "P2a", "P2b"):
            for arch, prefix in ((RES / "stage_2.tar.gz", f"s2_ladder/{proto}/"), (RES / "stage_6.tar.gz", "s6_trees/")):
                for meta, npz_bytes in _iter_archive_runs(arch, prefix, f"*__{proto}__*.json"):
                    arm = meta["arm"]
                    if arm not in ladder_arms:
                        continue
                    with np.load(io.BytesIO(npz_bytes)) as z:
                        rec = {
                            "seed": int(meta["seed"]),
                            "row_id": z["row_id"].astype(int),
                            "y_true": z["y_true"].astype(float),
                            "y_pred": z["y_pred"].astype(float),
                        }
                    ladder_preds.setdefault(proto, {}).setdefault(arm, {}).setdefault(meta["partition"], []).append(rec)

    return {"P3": p3_preds, "ladder": ladder_preds}


def prep_tabular_matrix(rows_df: pd.DataFrame, tr_idx: np.ndarray, te_idx: np.ndarray, cols: list[str], log_flow: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Exact fold-wise training-only median imputation + standardization + +/-5 clip matching gnn_runner_v1."""
    X_raw = rows_df[cols].astype(float).to_numpy().copy()
    if log_flow and "Process_FlowRate_clean" in cols:
        j = cols.index("Process_FlowRate_clean")
        pos = np.isfinite(X_raw[:, j]) & (X_raw[:, j] > 0)
        X_raw[pos, j] = np.log10(X_raw[pos, j])
        X_raw[~pos, j] = np.nan

    X_tr = X_raw[tr_idx].copy()
    X_te = X_raw[te_idx].copy()
    for j in range(X_tr.shape[1]):
        col_tr = X_tr[:, j]
        fin = col_tr[np.isfinite(col_tr)]
        med = float(np.median(fin)) if len(fin) else 0.0
        X_tr[~np.isfinite(X_tr[:, j]), j] = med
        X_te[~np.isfinite(X_te[:, j]), j] = med
        mu = float(X_tr[:, j].mean())
        sd = float(X_tr[:, j].std(ddof=0))
        if sd > 1e-12:
            X_tr[:, j] = np.clip((X_tr[:, j] - mu) / sd, -5.0, 5.0)
            X_te[:, j] = np.clip((X_te[:, j] - mu) / sd, -5.0, 5.0)
        else:
            X_tr[:, j] = 0.0
            X_te[:, j] = 0.0
    return X_tr, X_te


def make_inner_study_folds(studies_tr: np.ndarray, n_splits: int = 4) -> np.ndarray:
    """Deterministic round-robin study-grouped inner fold assignment balanced by study size."""
    uniq = np.array(sorted(set(studies_tr)))
    sizes = {s: int(np.sum(studies_tr == s)) for s in uniq}
    ordered = sorted(uniq, key=lambda s: (-sizes[s], s))
    fold_of = {s: i % n_splits for i, s in enumerate(ordered)}
    return np.array([fold_of[s] for s in studies_tr])


def study_grouped_inner_cv_select_nested(
    tr_ids: np.ndarray,
    te_ids: np.ndarray,
    y_tr: np.ndarray,
    studies_tr: np.ndarray,
    prep_fn,
    make_model,
    grid: list,
    n_splits: int = 4,
):
    """Fully nested study-grouped inner CV: all preprocessing (imputation, scaling, splines, PCA)
    is fit strictly inside each inner training split before transforming its inner validation split."""
    f_arr = make_inner_study_folds(studies_tr, n_splits=n_splits)
    # Precompute leak-free inner (X_in_tr, y_in_tr, X_in_va, y_in_va, va_studies) once per split
    inner_splits = []
    for f in range(n_splits):
        va_m = f_arr == f
        tr_m = ~va_m
        X_in_tr, X_in_va = prep_fn(tr_ids[tr_m], tr_ids[va_m])
        inner_splits.append((X_in_tr, y_tr[tr_m], X_in_va, y_tr[va_m], studies_tr[va_m]))

    best_cfg, best_score = grid[0], -1e9
    for cfg in grid:
        scores = []
        for X_in_tr, y_in_tr, X_in_va, y_in_va, va_studies in inner_splits:
            m = make_model(cfg)
            m.fit(X_in_tr, y_in_tr)
            pred = m.predict(X_in_va)
            s_rhos = []
            for s in sorted(set(va_studies)):
                sm = va_studies == s
                if np.sum(sm) >= 3:
                    r, _ = safe_spearman(y_in_va[sm], pred[sm])
                    s_rhos.append(r)
            scores.append(float(np.mean(s_rhos)) if s_rhos else safe_spearman(y_in_va, pred)[0])
        sc = float(np.mean(scores))
        if sc > best_score:
            best_score = sc
            best_cfg = cfg

    X_out_tr, X_out_te = prep_fn(tr_ids, te_ids)
    final = make_model(best_cfg)
    final.fit(X_out_tr, y_tr)
    return final, best_cfg, final.predict(X_out_te)


def build_p3_targets_and_splits(rows_df: pd.DataFrame, parts_df: pd.DataFrame, fold_sum_df: pd.DataFrame) -> list[dict]:
    """Reconstruct exact P3 fold indices and z-standardized targets matching gnn_runner_v1 (ddof=1)."""
    p3 = parts_df[parts_df["protocol"] == "P3"]
    fidx_map = dict(zip(fold_sum_df["study"].astype(str), fold_sum_df["fold_idx"].astype(int)))
    folds = []
    for part in sorted(p3["partition"].unique(), key=lambda s: fidx_map[str(s)]):
        sub = p3[p3["partition"] == part]
        tr_ids = sub[sub["role"] == "train"]["row_id"].to_numpy(dtype=int)
        va_ids = sub[sub["role"] == "val"]["row_id"].to_numpy(dtype=int)
        te_ids = sub[sub["role"] == "test"]["row_id"].to_numpy(dtype=int)
        # Match gnn_runner_v1._within_study_z exactly: sample SD (ddof=1) over retained rows (train+val+test)
        retained = np.concatenate([tr_ids, va_ids, te_ids])
        ret_df = rows_df.loc[retained, ["study", "size_nm_clean"]]
        stats = ret_df.groupby("study")["size_nm_clean"].agg(
            ["mean", lambda s: float(s.std(ddof=1)) if len(s) > 1 else float("nan")]
        )
        stats.columns = ["mu", "sd"]
        # Map z-target
        def get_z(ids):
            st = rows_df.loc[ids, "study"].values
            sz = rows_df.loc[ids, "size_nm_clean"].to_numpy(dtype=float)
            mu = stats.loc[st, "mu"].to_numpy(dtype=float)
            sd = stats.loc[st, "sd"].to_numpy(dtype=float)
            return np.where(np.isfinite(sd) & (sd > 0.0), (sz - mu) / sd, 0.0)

        folds.append({
            "partition": str(part),
            "fold_idx": int(fidx_map[str(part)]),
            "study": str(rows_df.loc[te_ids[0], "study"]),
            "tr_ids": tr_ids,
            "va_ids": va_ids,
            "te_ids": te_ids,
            "y_tr_z": get_z(tr_ids),
            "y_te_z": get_z(te_ids),
            "y_tr_log": np.log10(rows_df.loc[tr_ids, "size_nm_clean"].to_numpy(dtype=float)),
            "y_te_log": np.log10(rows_df.loc[te_ids, "size_nm_clean"].to_numpy(dtype=float)),
            "y_te_nm": rows_df.loc[te_ids, "size_nm_clean"].to_numpy(dtype=float),
        })
    return folds


def run_tabular_and_lowdim_baselines(rows_df: pd.DataFrame, folds: list[dict], tree_data) -> dict:
    """Section 1: Single-variable rules, ablated Ridge/ElasticNet/Interactions/GAM, low-dim chem Ridge, learning curve, Fold 13 dedup."""
    ecfp4096 = tree_data.X4_static[:, :4096].astype(float)
    desc44 = tree_data.X4_static[:, 4096:].astype(float)

    ratio_cols = ["can_ion", "can_help", "can_ster", "can_peg"]
    proc_cols = ["Process_FlowRate_clean", "Process_Ratio_AqOrg_clean", "Process_Is_Microfluidic_clean", "Process_pH_clean"]
    miss_cols = ["ratio_missing", "Process_FlowRate_missing", "Process_Ratio_AqOrg_missing", "Process_pH_missing"]

    preds_by_model: dict[str, dict[str, dict]] = {}

    def record(name: str, fold: dict, y_pred: np.ndarray, is_raw: bool = False):
        y_true = fold["y_te_log"] if is_raw else fold["y_te_z"]
        rho, undef = safe_spearman(y_true, y_pred)
        preds_by_model.setdefault(name, {})[fold["partition"]] = {
            "row_id": fold["te_ids"],
            "y_true": y_true,
            "y_pred": np.asarray(y_pred, dtype=float),
            "rho": rho,
            "undefined": undef,
        }

    alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    enet_grid = [(a, l1) for a in (0.005, 0.02, 0.1, 0.5) for l1 in (0.1, 0.5, 0.9)]

    for f in folds:
        tr, te = f["tr_ids"], f["te_ids"]
        st_tr = rows_df.loc[tr, "study"].to_numpy()
        y_tr = f["y_tr_z"]

        # 1a. Zero-training single-variable directional rules (exact raw test feature values; missing -> fold train median)
        X12_tr, X12_te = prep_tabular_matrix(rows_df, tr, te, TAB_COLS)
        record("Rule-NegPEG", f, -X12_te[:, TAB_COLS.index("can_peg")])
        record("Rule-NegFlow", f, -X12_te[:, TAB_COLS.index("Process_FlowRate_clean")])
        record("Rule-PosIon", f, X12_te[:, TAB_COLS.index("can_ion")])
        record("Rule-PosHelp", f, X12_te[:, TAB_COLS.index("can_help")])
        record("Rule-PosSter", f, X12_te[:, TAB_COLS.index("can_ster")])
        record("Rule-NegFRR", f, -X12_te[:, TAB_COLS.index("Process_Ratio_AqOrg_clean")])

        # 1b. Ablated tabular models (fully nested study-grouped inner CV; zero inner preprocessing leakage)
        for name, cols in [
            ("Tab-RatioOnly-Ridge", ratio_cols),
            ("Tab-ProcessOnly-Ridge", proc_cols),
            ("Tab-MissingOnly-Ridge", miss_cols),
            ("Tab-RatioProc-Ridge", ratio_cols + proc_cols),
            ("Tab-12-Ridge", TAB_COLS),
        ]:
            _, _, pred = study_grouped_inner_cv_select_nested(
                tr, te, y_tr, st_tr,
                lambda i_tr, i_te, c=cols: prep_tabular_matrix(rows_df, i_tr, i_te, c),
                lambda a: Ridge(alpha=a),
                alphas,
            )
            record(name, f, pred)

        # Fixed alpha=10 check matching earlier diagnostic
        m_fix = Ridge(alpha=10.0).fit(X12_tr, y_tr)
        record("Tab-12-Ridge-Fixed10", f, m_fix.predict(X12_te))

        # ElasticNet on 12 features (fully nested)
        _, _, pred_en = study_grouped_inner_cv_select_nested(
            tr, te, y_tr, st_tr,
            lambda i_tr, i_te: prep_tabular_matrix(rows_df, i_tr, i_te, TAB_COLS),
            lambda cfg: ElasticNet(alpha=cfg[0], l1_ratio=cfg[1], max_iter=5000),
            enet_grid,
        )
        record("Tab-12-ElasticNet", f, pred_en)

        # Ratio x Process interaction terms (12 + 4x4 = 28 features, fully nested)
        def prep_interactions(i_tr, i_te):
            a_tr, a_te = prep_tabular_matrix(rows_df, i_tr, i_te, TAB_COLS)
            return (
                np.hstack([a_tr] + [a_tr[:, i:i+1] * a_tr[:, 4:8] for i in range(4)]),
                np.hstack([a_te] + [a_te[:, i:i+1] * a_te[:, 4:8] for i in range(4)]),
            )

        _, _, pred_int = study_grouped_inner_cv_select_nested(
            tr, te, y_tr, st_tr, prep_interactions, lambda a: Ridge(alpha=a), alphas
        )
        record("Tab-12-Interactions-Ridge", f, pred_int)

        # Generalized Additive Model (SplineGAM: degree-2 B-splines on 7 continuous cols + 5 binary cols, fully nested)
        cont_idx = [0, 1, 2, 3, 4, 5, 7]
        bin_idx = [6, 8, 9, 10, 11]

        def prep_gam(i_tr, i_te):
            a_tr, a_te = prep_tabular_matrix(rows_df, i_tr, i_te, TAB_COLS)
            sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
            return (
                np.hstack([sp.fit_transform(a_tr[:, cont_idx]), a_tr[:, bin_idx]]),
                np.hstack([sp.transform(a_te[:, cont_idx]), a_te[:, bin_idx]]),
            )

        _, _, pred_gam = study_grouped_inner_cv_select_nested(
            tr, te, y_tr, st_tr, prep_gam, lambda a: Ridge(alpha=a), alphas
        )
        record("Tab-12-SplineGAM-Ridge", f, pred_gam)

        # 1c. Low-dimensional regularized chemical baselines (fully nested + deterministic full SVD for PCA)
        def prep_desc44(i_tr, i_te):
            a_tr, a_te = prep_tabular_matrix(rows_df, i_tr, i_te, TAB_COLS)
            sc_d = StandardScaler()
            d_tr = np.clip(sc_d.fit_transform(desc44[i_tr]), -5.0, 5.0)
            d_te = np.clip(sc_d.transform(desc44[i_te]), -5.0, 5.0)
            return np.hstack([a_tr, d_tr]), np.hstack([a_te, d_te])

        _, _, pred_cd = study_grouped_inner_cv_select_nested(
            tr, te, y_tr, st_tr, prep_desc44, lambda a: Ridge(alpha=a), [1.0, 10.0, 100.0, 1000.0, 5000.0]
        )
        record("Chem-Desc44-Tab12-Ridge", f, pred_cd)

        def prep_pca32(i_tr, i_te):
            a_tr, a_te = prep_tabular_matrix(rows_df, i_tr, i_te, TAB_COLS)
            sc_d = StandardScaler()
            d_tr = np.clip(sc_d.fit_transform(desc44[i_tr]), -5.0, 5.0)
            d_te = np.clip(sc_d.transform(desc44[i_te]), -5.0, 5.0)
            pca = PCA(n_components=32, svd_solver="full")
            fp_tr = pca.fit_transform(ecfp4096[i_tr])
            fp_te = pca.transform(ecfp4096[i_te])
            sc_fp = StandardScaler()
            fp_tr = np.clip(sc_fp.fit_transform(fp_tr), -5.0, 5.0)
            fp_te = np.clip(sc_fp.transform(fp_te), -5.0, 5.0)
            return np.hstack([a_tr, d_tr, fp_tr]), np.hstack([a_te, d_te, fp_te])

        _, _, pred_cp = study_grouped_inner_cv_select_nested(
            tr, te, y_tr, st_tr, prep_pca32, lambda a: Ridge(alpha=a), [1.0, 10.0, 100.0, 1000.0, 5000.0]
        )
        record("Chem-PCA32-Desc44-Tab12-Ridge", f, pred_cp)

        # 1d. Raw-size Tab-12-Ridge (log10 nm, fully nested) for raw-size comparison
        y_tr_log = f["y_tr_log"]
        _, _, pred_raw = study_grouped_inner_cv_select_nested(
            tr, te, y_tr_log, st_tr,
            lambda i_tr, i_te: prep_tabular_matrix(rows_df, i_tr, i_te, TAB_COLS),
            lambda a: Ridge(alpha=a),
            alphas,
        )
        record("Tab-12-Ridge-Raw", f, pred_raw, is_raw=True)

    # 1d-ii. Exact z-target parity Nearest-Analog Retrieval (2,048-bit ECFP4 + ratios + process)
    _run_nearest_analog_z_p3(rows_df, folds, record)

    # 1d-iii. Matched low-dimensional nested tree ensembles (12-feature tabular & 56-feature Desc44+Tab12)
    # Uses exact 5 seeds, exact tree_runner_v1.py GRID, 4-fold study-grouped inner CV, unscaled median imputation
    _run_matched_lowdim_trees(rows_df, folds, desc44, preds_by_model)

    # 1e. Training-study learning curve on Tab-12-Ridge and Tab-RatioOnly-Ridge
    rng = np.random.default_rng(20261122)
    lc_ks = [5, 10, 15, 20, 25, 30, 40, 46]  # max train studies per fold is ~46-49
    lc_rows = []
    for k in lc_ks:
        rhos_12, rhos_rat = [], []
        for f in folds:
            tr, te = f["tr_ids"], f["te_ids"]
            st_tr = rows_df.loc[tr, "study"].to_numpy()
            uniq_st = np.array(sorted(set(st_tr)))
            k_eff = min(k, len(uniq_st))
            n_rep = 1 if k_eff == len(uniq_st) else 20
            f12, frat = [], []
            for _ in range(n_rep):
                chosen = set(rng.choice(uniq_st, size=k_eff, replace=False))
                sub_m = np.isin(st_tr, list(chosen))
                sub_tr = tr[sub_m]
                y_sub = f["y_tr_z"][sub_m]
                X12_s, X12_t = prep_tabular_matrix(rows_df, sub_tr, te, TAB_COLS)
                p12 = Ridge(alpha=10.0).fit(X12_s, y_sub).predict(X12_t)
                f12.append(safe_spearman(f["y_te_z"], p12)[0])
                Xr_s, Xr_t = prep_tabular_matrix(rows_df, sub_tr, te, ratio_cols)
                pr = Ridge(alpha=10.0).fit(Xr_s, y_sub).predict(Xr_t)
                frat.append(safe_spearman(f["y_te_z"], pr)[0])
            rhos_12.append(float(np.mean(f12)))
            rhos_rat.append(float(np.mean(frat)))
        lc_rows.append({
            "k_train_studies": k,
            "Tab12_Ridge_mean_rho": float(np.mean(rhos_12)),
            "Tab12_Ridge_sd_folds": float(np.std(rhos_12, ddof=1)),
            "TabRatio_Ridge_mean_rho": float(np.mean(rhos_rat)),
            "TabRatio_Ridge_sd_folds": float(np.std(rhos_rat, ddof=1)),
        })

    # 1f. Fold 13 outcome-informed deduplication sensitivity (1 excluded duplicate row)
    f13 = [f for f in folds if f["fold_idx"] == 13][0]
    all_ids = set(rows_df.index)
    used_f13 = set(f13["tr_ids"]) | set(f13["va_ids"]) | set(f13["te_ids"])
    dropped_f13 = sorted(all_ids - used_f13)
    tr_plus = np.sort(np.concatenate([f13["tr_ids"], np.array(dropped_f13, dtype=int)]))
    # Recompute z on train+dropped (ddof=1 matching gnn_runner_v1)
    ret_plus = np.concatenate([tr_plus, f13["va_ids"], f13["te_ids"]])
    st_plus = rows_df.loc[ret_plus, ["study", "size_nm_clean"]].groupby("study")["size_nm_clean"].agg(
        ["mean", lambda s: float(s.std(ddof=1)) if len(s) > 1 else float("nan")]
    )
    st_plus.columns = ["mu", "sd"]
    sd_p = st_plus.loc[rows_df.loc[tr_plus, "study"], "sd"].to_numpy(dtype=float)
    y_tr_plus = np.where(
        np.isfinite(sd_p) & (sd_p > 0.0),
        (rows_df.loc[tr_plus, "size_nm_clean"].to_numpy(dtype=float) - st_plus.loc[rows_df.loc[tr_plus, "study"], "mu"].to_numpy(dtype=float)) / sd_p,
        0.0,
    )
    _, _, pred_f13_dup = study_grouped_inner_cv_select_nested(
        tr_plus, f13["te_ids"], y_tr_plus, rows_df.loc[tr_plus, "study"].to_numpy(),
        lambda i_tr, i_te: prep_tabular_matrix(rows_df, i_tr, i_te, TAB_COLS),
        lambda a: Ridge(alpha=a),
        alphas,
    )
    rho_f13_with_dup, _ = safe_spearman(f13["y_te_z"], pred_f13_dup)
    rho_f13_dedup = preds_by_model["Tab-12-Ridge"][f13["partition"]]["rho"]
    dedup_sens = {
        "fold_idx": 13,
        "study": f13["study"],
        "dropped_row_ids": [int(x) for x in dropped_f13],
        "Tab12_Ridge_rho_dedup": float(rho_f13_dedup),
        "Tab12_Ridge_rho_with_duplicate": float(rho_f13_with_dup),
        "delta_fold13": float(rho_f13_dedup - rho_f13_with_dup),
        "delta_36fold_mean": float((rho_f13_dedup - rho_f13_with_dup) / 36.0),
    }

    return {"preds": preds_by_model, "learning_curve": lc_rows, "fold13_dedup_sensitivity": dedup_sens}


def _prep_unscaled_from_array(
    X_all: np.ndarray,
    tr_ids: np.ndarray,
    te_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Training-only median imputation on unscaled feature matrix for tree ensembles."""
    X_tr = X_all[tr_ids].copy()
    X_te = X_all[te_ids].copy()
    for j in range(X_tr.shape[1]):
        col = X_tr[:, j]
        med = float(np.nanmedian(col)) if np.isfinite(col).any() else 0.0
        X_tr[:, j] = np.where(np.isfinite(X_tr[:, j]), X_tr[:, j], med)
        X_te[:, j] = np.where(np.isfinite(X_te[:, j]), X_te[:, j], med)
    return X_tr, X_te


def _fit_nested_tree_fold_worker(args: tuple) -> tuple[str, dict]:
    """Picklable top-level worker for ProcessPoolExecutor: 4-fold study-grouped nested CV + 5 outer seeds."""
    part, X_all, studies_all, tr_ids, te_ids, y_tr, y_te, model_kind, seeds = args
    from sklearn.model_selection import GroupKFold

    st_tr = studies_all[tr_ids]
    n_groups = len(np.unique(st_tr))
    gkf = GroupKFold(n_splits=min(TREE_INNER_FOLDS, n_groups))
    inner_splits = []
    for a, b in gkf.split(tr_ids, groups=st_tr):
        ia, ib = tr_ids[a], tr_ids[b]
        Xa, Xb = _prep_unscaled_from_array(X_all, ia, ib)
        inner_splits.append((Xa, y_tr[a], Xb, y_tr[b], st_tr[b]))

    X_tr_full, X_te_full = _prep_unscaled_from_array(X_all, tr_ids, te_ids)
    grid = TREE_GRID[model_kind]

    # Select best hyperparameters via strictly nested 4-fold study-grouped inner CV (seed 42), then refit all 5 seeds
    scores = []
    for params in grid:
        f_scores = []
        for Xa, ya, Xb, yb, gb in inner_splits:
            mdl = _make_tree(model_kind, params, seeds[0]).fit(Xa, ya)
            pb = mdl.predict(Xb)
            rs = []
            for g in np.unique(gb):
                m = gb == g
                if m.sum() >= 5 and np.ptp(yb[m]) > 0:
                    rs.append(safe_spearman(yb[m], pb[m])[0])
            f_scores.append(float(np.mean(rs)) if rs else -np.inf)
        scores.append(float(np.mean(f_scores)))
    best_idx = int(np.argmax(np.where(np.isfinite(scores), scores, -np.inf)))
    best_params = grid[best_idx]

    seed_rhos, seed_def, preds_stack = [], [], []
    undef_cnt = 0
    for sd in seeds:
        mdl_full = _make_tree(model_kind, best_params, sd).fit(X_tr_full, y_tr)
        yp = mdl_full.predict(X_te_full).astype(np.float64)
        r_val, und = safe_spearman(y_te, yp)
        seed_rhos.append(r_val)
        if und:
            undef_cnt += 1
        else:
            seed_def.append(r_val)
        preds_stack.append(yp)

    return part, {
        "row_id": te_ids,
        "y_true": y_te,
        "y_pred": np.mean(preds_stack, axis=0),
        "rho": float(np.mean(seed_rhos)),
        "rho_drop": float(np.mean(seed_def)) if seed_def else float("nan"),
        "undefined": len(seed_def) == 0,
        "undef_runs": int(undef_cnt),
    }


def _run_matched_lowdim_trees(
    rows_df: pd.DataFrame,
    folds: list[dict],
    desc44: np.ndarray,
    preds_by_model: dict[str, dict[str, dict]],
) -> None:
    """Evaluate matched 12-feature tabular and 56-feature (Desc44+Tab12) nested tree ensembles on P3."""
    from concurrent.futures import ProcessPoolExecutor
    import time

    X_tab12 = rows_df[TAB_COLS].to_numpy(dtype=float)
    X_desc56 = np.hstack([desc44, X_tab12])
    studies_all = rows_df["study"].to_numpy()
    seeds = (42, 1337, 2026, 7, 13)
    specs = [
        ("Tab12-RF-nst", "RF", X_tab12),
        ("Tab12-LGB-nst", "LGB", X_tab12),
        ("Tab12-XGB-nst", "XGB", X_tab12),
        ("Desc44-Tab12-RF-nst", "RF", X_desc56),
        ("Desc44-Tab12-LGB-nst", "LGB", X_desc56),
        ("Desc44-Tab12-XGB-nst", "XGB", X_desc56),
    ]
    n_workers = min(6, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for name, mkind, X_mat in specs:
            t0 = time.time()
            print(f"    -> Matched low-dim tree: {name} (36 folds x 5 seeds, {n_workers} procs)...", flush=True)
            tasks = [
                (f["partition"], X_mat, studies_all, f["tr_ids"], f["te_ids"], f["y_tr_z"], f["y_te_z"], mkind, seeds)
                for f in folds
            ]
            preds_by_model[name] = {}
            for part, res in ex.map(_fit_nested_tree_fold_worker, tasks):
                preds_by_model[name][part] = res
            m_rho = float(np.mean([preds_by_model[name][f["partition"]]["rho"] for f in folds]))
            print(f"       done {name}: mean_rho={m_rho:+.4f} ({time.time() - t0:.1f}s)", flush=True)


def _run_nearest_analog_z_p3(
    rows_df: pd.DataFrame,
    folds: list[dict],
    record_fn,
) -> None:
    """Exact standalone z-target parity Nearest-Analog Retrieval (2,048-bit ECFP4 + ratios + process)."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    roles = ("ionizable", "helper", "sterol", "peg")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n = len(rows_df)
    tan_mats = {}
    for role in roles:
        fps = [gen.GetFingerprint(Chem.MolFromSmiles(str(s))) for s in rows_df[f"clean_{role}_smiles"]]
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            mat[i] = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        tan_mats[role] = mat

    ratios = rows_df[["can_ion", "can_help", "can_ster", "can_peg"]].to_numpy(dtype=np.float64)
    flow = np.log10(np.clip(rows_df["Process_FlowRate_clean"].to_numpy(dtype=np.float64), 1e-6, None))
    flow[rows_df["Process_FlowRate_clean"].isna().to_numpy()] = np.nan
    proc = np.column_stack([
        flow,
        rows_df["Process_Ratio_AqOrg_clean"].to_numpy(dtype=np.float64),
        rows_df["Process_pH_clean"].to_numpy(dtype=np.float64),
        rows_df["Process_Is_Microfluidic_clean"].to_numpy(dtype=np.float64),
    ])
    sizes = rows_df["size_nm_clean"].to_numpy(dtype=np.float64)
    studies = rows_df["study"].astype(str).to_numpy()
    presets = ("chem_equal", "chem_ion_heavy", "chem_comp", "chem_comp_proc")
    ks = (1, 3, 5)

    def within_study_z(idx_ref: np.ndarray, idx_tgt: np.ndarray) -> np.ndarray:
        ref_df = pd.DataFrame({"s": studies[idx_ref], "y": sizes[idx_ref]})
        st_mean = ref_df.groupby("s")["y"].mean().to_dict()
        st_sd = ref_df.groupby("s")["y"].std(ddof=1).to_dict()
        g_mean, g_sd = float(sizes[idx_ref].mean()), float(sizes[idx_ref].std(ddof=1))
        out = np.empty(len(idx_tgt), dtype=np.float64)
        for i, rid in enumerate(idx_tgt):
            s = studies[rid]
            mu = st_mean.get(s, g_mean)
            sd = st_sd.get(s, g_sd)
            if not np.isfinite(sd) or sd <= 1e-8:
                sd = g_sd
            out[i] = (sizes[rid] - mu) / sd
        return out

    def pw_dist(q_idx, tr_idx, med, sd, preset):
        d_ion = 1.0 - tan_mats["ionizable"][np.ix_(q_idx, tr_idx)]
        d_hlp = 1.0 - tan_mats["helper"][np.ix_(q_idx, tr_idx)]
        d_str = 1.0 - tan_mats["sterol"][np.ix_(q_idx, tr_idx)]
        d_peg = 1.0 - tan_mats["peg"][np.ix_(q_idx, tr_idx)]
        if preset == "chem_equal":
            return 0.25 * (d_ion + d_hlp + d_str + d_peg)
        if preset == "chem_ion_heavy":
            return 0.55 * d_ion + 0.15 * d_hlp + 0.15 * d_str + 0.15 * d_peg
        rq, rt = ratios[q_idx][:, None, :], ratios[tr_idx][None, :, :]
        valid_r = np.isfinite(rq).all(axis=2) & np.isfinite(rt).all(axis=2)
        d_comp = np.where(valid_r, 0.5 * np.nansum(np.abs(rq - rt), axis=2), 0.25)
        d_chem = 0.50 * d_ion + 0.17 * d_hlp + 0.16 * d_str + 0.17 * d_peg
        if preset == "chem_comp":
            return 0.70 * d_chem + 0.30 * d_comp
        pq = np.where(np.isfinite(proc[q_idx]), proc[q_idx], med)
        pt = np.where(np.isfinite(proc[tr_idx]), proc[tr_idx], med)
        pq_z, pt_z = (pq - med) / sd, (pt - med) / sd
        d_proc = np.mean(np.minimum(np.abs(pq_z[:, None, :] - pt_z[None, :, :]), 2.0), axis=2) / 2.0
        return 0.55 * d_chem + 0.25 * d_comp + 0.20 * d_proc

    def knn_pred(dmat, tr_y, tr_ids, k):
        preds = np.empty(dmat.shape[0], dtype=np.float64)
        for i in range(dmat.shape[0]):
            top = np.lexsort((tr_ids, dmat[i]))[:k]
            w = 1.0 / (dmat[i, top] + 1e-3)
            preds[i] = float(np.sum(w * tr_y[top]) / np.sum(w))
        return preds

    fold_rhos = []
    fold_rhos_raw = []
    for f in folds:
        tr, va, te = f["tr_ids"], f["va_ids"], f["te_ids"]
        tr_proc = proc[tr]
        med = np.where(np.isfinite(np.nanmedian(tr_proc, axis=0)), np.nanmedian(tr_proc, axis=0), 0.0)
        sd = np.nanstd(tr_proc, axis=0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
        tr_y = within_study_z(tr, tr)
        va_y = within_study_z(va, va)
        best_cfg, best_mse = None, float("inf")
        for preset in presets:
            d_val = pw_dist(va, tr, med, sd, preset)
            for k in ks:
                pv = knn_pred(d_val, tr_y, tr, k)
                mse = float(np.mean((va_y - pv) ** 2))
                if mse < best_mse - 1e-12:
                    best_mse = mse
                    best_cfg = (preset, k)
        d_te = pw_dist(te, tr, med, sd, best_cfg[0])
        pt = knn_pred(d_te, tr_y, tr, best_cfg[1])
        record_fn("Nearest-Analog-z", f, pt)
        fold_rhos.append(safe_spearman(f["y_te_z"], pt)[0])
        fold_rhos_raw.append(float(spearmanr(f["y_te_z"], pt).statistic) if np.ptp(pt) > 0 else 0.0)
    assert abs(float(np.mean(fold_rhos_raw)) - 0.1262510419288231) < 1e-6, "Nearest-Analog raw parity mismatch"
    assert abs(float(np.mean(fold_rhos)) - 0.11737699915919683) < 1e-6, "Nearest-Analog ULP-safe parity mismatch"


def compute_l1_loco_sensitivity(
    rows_df: pd.DataFrame,
    folds: list[dict],
    tree_data,
    tab_preds: dict,
    exposure_df: pd.DataFrame,
) -> dict:
    """Strict Leave-One-Author-Cluster-Out (L1-LOCO) sensitivity: exclude all training studies sharing
    the held-out publication's L1 last-author cluster before fitting each CPU model."""
    cl_df = pd.read_csv(LAB_CLUSTERS_CSV)
    study_to_l1 = dict(zip(cl_df["study_doi"].astype(str), cl_df["cluster_last_author_rule"].astype(int)))
    row_l1 = rows_df["study"].astype(str).map(study_to_l1).to_numpy()
    assert not pd.isna(row_l1).any(), "Unmapped study DOI in STEP7A_LAB_CLUSTERS.csv"

    desc44 = tree_data.X4_static[:, 4096:].astype(float)
    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    cont_idx = [0, 1, 2, 3, 4, 5, 7]
    bin_idx = [6, 8, 9, 10, 11]

    exp_map = exposure_df.set_index("fold_idx")
    parts = [f["partition"] for f in folds]
    fidxs = [f["fold_idx"] for f in folds]
    cl_L1 = np.array([exp_map.loc[i, "cluster_L1"] for i in fidxs])
    exposed_l1_mask = np.array([bool(exp_map.loc[i, "exposed_L1"]) for i in fidxs])

    # Identify per-fold strict L1-LOCO training indices (dropping any training row in held-out study's L1 cluster)
    loco_folds = []
    n_dropped_per_fold = []
    for f in folds:
        te_l1 = study_to_l1[str(f["study"])]
        tr = f["tr_ids"]
        keep_mask = row_l1[tr] != te_l1
        tr_loco = tr[keep_mask]
        y_tr_loco = f["y_tr_z"][keep_mask]
        n_dropped_per_fold.append(int((~keep_mask).sum()))
        loco_folds.append({**f, "tr_loco": tr_loco, "y_tr_loco": y_tr_loco, "n_dropped": int((~keep_mask).sum())})

    train_exposed_mask = np.array([d > 0 for d in n_dropped_per_fold], dtype=bool)
    models_to_eval = [
        "Tab-12-Ridge",
        "Tab-12-SplineGAM-Ridge",
        "Chem-Desc44-Tab12-Ridge",
        "Tab12-RF-nst",
        "Tab12-LGB-nst",
        "Tab12-XGB-nst",
        "Desc44-Tab12-RF-nst",
        "Desc44-Tab12-LGB-nst",
        "Desc44-Tab12-XGB-nst",
    ]
    from concurrent.futures import ProcessPoolExecutor
    import time

    X_tab12 = rows_df[TAB_COLS].to_numpy(dtype=float)
    X_desc56 = np.hstack([desc44, X_tab12])
    studies_all = rows_df["study"].to_numpy()
    seeds = (42, 1337, 2026, 7, 13)
    n_workers = min(6, os.cpu_count() or 4)
    loco_rhos: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for mname in models_to_eval:
            t0 = time.time()
            print(f"    -> L1-LOCO sensitivity: {mname}...", flush=True)
            if mname in ("Tab-12-Ridge", "Tab-12-SplineGAM-Ridge", "Chem-Desc44-Tab12-Ridge"):
                vals = []
                for lf in loco_folds:
                    if lf["n_dropped"] == 0:
                        vals.append(float(tab_preds[mname][lf["partition"]]["rho"]))
                        continue
                    tr_l, y_tr_l, te, y_te = lf["tr_loco"], lf["y_tr_loco"], lf["te_ids"], lf["y_te_z"]
                    st_tr_l = rows_df.loc[tr_l, "study"].to_numpy()
                    if mname == "Tab-12-Ridge":
                        _, _, pred = study_grouped_inner_cv_select_nested(
                            tr_l, te, y_tr_l, st_tr_l,
                            lambda i_tr, i_te: prep_tabular_matrix(rows_df, i_tr, i_te, TAB_COLS),
                            lambda a: Ridge(alpha=a),
                            alphas,
                        )
                    elif mname == "Tab-12-SplineGAM-Ridge":
                        def prep_gam(i_tr, i_te):
                            a_tr, a_te = prep_tabular_matrix(rows_df, i_tr, i_te, TAB_COLS)
                            sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
                            return (
                                np.hstack([sp.fit_transform(a_tr[:, cont_idx]), a_tr[:, bin_idx]]),
                                np.hstack([sp.transform(a_te[:, cont_idx]), a_te[:, bin_idx]]),
                            )
                        _, _, pred = study_grouped_inner_cv_select_nested(
                            tr_l, te, y_tr_l, st_tr_l, prep_gam, lambda a: Ridge(alpha=a), alphas
                        )
                    else:
                        def prep_desc44(i_tr, i_te):
                            a_tr, a_te = prep_tabular_matrix(rows_df, i_tr, i_te, TAB_COLS)
                            sc_d = StandardScaler()
                            d_tr = np.clip(sc_d.fit_transform(desc44[i_tr]), -5.0, 5.0)
                            d_te = np.clip(sc_d.transform(desc44[i_te]), -5.0, 5.0)
                            return np.hstack([a_tr, d_tr]), np.hstack([a_te, d_te])
                        _, _, pred = study_grouped_inner_cv_select_nested(
                            tr_l, te, y_tr_l, st_tr_l, prep_desc44, lambda a: Ridge(alpha=a), [1.0, 10.0, 100.0, 1000.0, 5000.0]
                        )
                    vals.append(safe_spearman(y_te, pred)[0])
            else:
                mkind = mname.split("-")[-2]
                X_mat = X_desc56 if mname.startswith("Desc44-") else X_tab12
                affected = [lf for lf in loco_folds if lf["n_dropped"] > 0]
                tasks = [
                    (lf["partition"], X_mat, studies_all, lf["tr_loco"], lf["te_ids"], lf["y_tr_loco"], lf["y_te_z"], mkind, seeds)
                    for lf in affected
                ]
                aff_map = {part: float(res["rho"]) for part, res in ex.map(_fit_nested_tree_fold_worker, tasks)}
                vals = [
                    aff_map[lf["partition"]] if lf["n_dropped"] > 0 else float(tab_preds[mname][lf["partition"]]["rho"])
                    for lf in loco_folds
                ]
            loco_rhos[mname] = np.array(vals, dtype=float)
            print(f"       done L1-LOCO {mname}: mean_rho={float(np.mean(vals)):+.4f} ({time.time() - t0:.1f}s)", flush=True)

    arm_results = {}
    raw_ps_all, raw_ps_tr_exp = [], []
    for mname in models_to_eval:
        p3_arr = np.array([tab_preds[mname][p]["rho"] for p in parts], dtype=float)
        lc_arr = loco_rhos[mname]
        diff_all = p3_arr - lc_arr
        b_loco = unified_cluster_bootstrap(lc_arr, cl_L1, seed=901, cluster_equal_weight=False)
        b_diff_all = unified_cluster_bootstrap(diff_all, cl_L1, seed=902, cluster_equal_weight=False)
        b_diff_exp = unified_cluster_bootstrap(diff_all[train_exposed_mask], cl_L1[train_exposed_mask], seed=903, cluster_equal_weight=False)
        raw_ps_all.append(b_diff_all["p_boot"])
        raw_ps_tr_exp.append(b_diff_exp["p_boot"])
        arm_results[mname] = {
            "p3_mean_rho_36": float(np.mean(p3_arr)),
            "l1_loco_mean_rho_36": float(np.mean(lc_arr)),
            "l1_loco_L1_ci95": [b_loco["ci95_lo"], b_loco["ci95_hi"]],
            "diff_p3_minus_loco_36": float(np.mean(diff_all)),
            "diff_36_L1_ci95": [b_diff_all["ci95_lo"], b_diff_all["ci95_hi"]],
            "diff_36_L1_p": b_diff_all["p_boot"],
            "train_exposed_p3_mean": float(np.mean(p3_arr[train_exposed_mask])),
            "train_exposed_loco_mean": float(np.mean(lc_arr[train_exposed_mask])),
            "diff_train_exposed": float(np.mean(diff_all[train_exposed_mask])),
            "diff_train_exposed_L1_ci95": [b_diff_exp["ci95_lo"], b_diff_exp["ci95_hi"]],
            "diff_train_exposed_L1_p": b_diff_exp["p_boot"],
            "all21_exposed_p3_mean": float(np.mean(p3_arr[exposed_l1_mask])),
            "all21_exposed_loco_mean": float(np.mean(lc_arr[exposed_l1_mask])),
        }
    bh_all = bh_adjust(np.array(raw_ps_all, dtype=float))
    bh_exp = bh_adjust(np.array(raw_ps_tr_exp, dtype=float))
    for i, mname in enumerate(models_to_eval):
        arm_results[mname]["diff_36_L1_p_bh9"] = float(bh_all[i])
        arm_results[mname]["diff_train_exposed_L1_p_bh9"] = float(bh_exp[i])

    return {
        "n_folds_total": int(len(folds)),
        "n_folds_exposed_L1_any": int(exposed_l1_mask.sum()),
        "n_folds_with_train_L1_siblings_dropped": int(train_exposed_mask.sum()),
        "mean_train_rows_dropped_on_affected_folds": float(np.mean([d for d in n_dropped_per_fold if d > 0])),
        "total_train_rows_dropped_across_36_folds": int(sum(n_dropped_per_fold)),
        "arms": arm_results,
    }


def summarize_p3_arms_and_clusters(
    saved_p3: dict,
    tab_preds: dict,
    folds: list[dict],
    exposure_df: pd.DataFrame,
    rows_df: pd.DataFrame,
) -> dict:
    """Section 2: Unified cluster-aware inference (L1 & L2), drop-undefined co-primary, and pooled/row-weighted metrics."""
    exp_map = exposure_df.set_index("fold_idx")
    parts = [f["partition"] for f in folds]
    fidxs = [f["fold_idx"] for f in folds]
    n_rows = np.array([len(f["te_ids"]) for f in folds], dtype=float)
    cl_L1 = np.array([exp_map.loc[i, "cluster_L1"] for i in fidxs])
    cl_L2 = np.array([exp_map.loc[i, "cluster_L2"] for i in fidxs])

    # Collect per-fold seed-averaged rho (zero-imputed AND drop-undefined) + pooled predictions for every arm
    arm_fold_rho: dict[str, np.ndarray] = {}
    arm_fold_rho_drop: dict[str, np.ndarray] = {}
    arm_pooled_rho: dict[str, float] = {}
    arm_undef_runs: dict[str, int] = {}

    all_saved_arms = NEURAL_ARMS + TREE_P3_ARMS + SENS_ARMS
    for arm in all_saved_arms:
        if arm not in saved_p3:
            continue
        r_zero, r_drop = [], []
        y_all, p_all = [], []
        u_cnt = 0
        for part in parts:
            runs = saved_p3[arm].get(part, [])
            seed_rhos, seed_def = [], []
            preds_stack = []
            for r in runs:
                val, und = safe_spearman(r["y_true"], r["y_pred"])
                seed_rhos.append(val)
                if und:
                    u_cnt += 1
                else:
                    seed_def.append(val)
                preds_stack.append(r["y_pred"])
            r_zero.append(float(np.mean(seed_rhos)) if seed_rhos else 0.0)
            r_drop.append(float(np.mean(seed_def)) if seed_def else float("nan"))
            if runs:
                y_all.append(runs[0]["y_true"])
                p_all.append(np.mean(preds_stack, axis=0))
        arm_fold_rho[arm] = np.array(r_zero, dtype=float)
        arm_fold_rho_drop[arm] = np.array(r_drop, dtype=float)
        arm_pooled_rho[arm] = safe_spearman(np.concatenate(y_all), np.concatenate(p_all))[0] if y_all else float("nan")
        arm_undef_runs[arm] = u_cnt

    for arm, pmap in tab_preds.items():
        if arm.endswith("-Raw"):
            continue
        r_zero = np.array([pmap[p]["rho"] for p in parts], dtype=float)
        r_drop = np.array([
            pmap[p]["rho_drop"] if "rho_drop" in pmap[p] else (np.nan if pmap[p]["undefined"] else pmap[p]["rho"])
            for p in parts
        ], dtype=float)
        y_all = np.concatenate([pmap[p]["y_true"] for p in parts])
        p_all = np.concatenate([pmap[p]["y_pred"] for p in parts])
        arm_fold_rho[arm] = r_zero
        arm_fold_rho_drop[arm] = r_drop
        arm_pooled_rho[arm] = safe_spearman(y_all, p_all)[0]
        arm_undef_runs[arm] = int(sum(pmap[p].get("undef_runs", int(pmap[p]["undefined"])) for p in parts))

    # Build arm summary table with fold-level, L1-cluster, L2-cluster, row-weighted, pooled, and drop-undefined
    arm_summaries = {}
    for arm, arr in arm_fold_rho.items():
        arr_d = arm_fold_rho_drop[arm]
        fb = unified_cluster_bootstrap(arr, np.arange(36), seed=101)
        l1_study = unified_cluster_bootstrap(arr, cl_L1, seed=102, cluster_equal_weight=False)
        l1_cl_eq = unified_cluster_bootstrap(arr, cl_L1, seed=103, cluster_equal_weight=True)
        l2_study = unified_cluster_bootstrap(arr, cl_L2, seed=104, cluster_equal_weight=False)
        l2_cl_eq = unified_cluster_bootstrap(arr, cl_L2, seed=105, cluster_equal_weight=True)
        drop_l1 = unified_cluster_bootstrap(arr_d, cl_L1, seed=106, cluster_equal_weight=False)
        arm_summaries[arm] = {
            "mean_rho_36": float(np.mean(arr)),
            "median_rho_36": float(np.median(arr)),
            "row_weighted_rho": float(np.sum(arr * n_rows) / np.sum(n_rows)),
            "pooled_rho": float(arm_pooled_rho[arm]),
            "fold_ci95": [fb["ci95_lo"], fb["ci95_hi"]],
            "L1_cluster_ci95": [l1_study["ci95_lo"], l1_study["ci95_hi"]],
            "L1_cluster_equal_mean": l1_cl_eq["mean"],
            "L1_cluster_equal_ci95": [l1_cl_eq["ci95_lo"], l1_cl_eq["ci95_hi"]],
            "L2_cluster_ci95": [l2_study["ci95_lo"], l2_study["ci95_hi"]],
            "L2_cluster_equal_mean": l2_cl_eq["mean"],
            "drop_undefined_mean": drop_l1["mean"],
            "drop_undefined_n_folds": drop_l1["n_units"],
            "drop_undefined_L1_ci95": [drop_l1["ci95_lo"], drop_l1["ci95_hi"]],
            "undefined_runs": arm_undef_runs[arm],
        }

    # Build paired contrasts vs G0c, vs Tab-12-Ridge, and vs Rule-NegPEG with unified cluster-bootstrap inference
    def make_contrasts(ref_arm: str, targets: list[str]) -> dict:
        out = {}
        ref_z = arm_fold_rho[ref_arm]
        ref_d = arm_fold_rho_drop[ref_arm]
        for t in targets:
            if t not in arm_fold_rho or t == ref_arm:
                continue
            diff_z = ref_z - arm_fold_rho[t]
            valid_d = np.isfinite(ref_d) & np.isfinite(arm_fold_rho_drop[t])
            diff_d = ref_d[valid_d] - arm_fold_rho_drop[t][valid_d]
            fold_b = unified_cluster_bootstrap(diff_z, np.arange(36), seed=201)
            l1_b = unified_cluster_bootstrap(diff_z, cl_L1, seed=202, cluster_equal_weight=False)
            l1_eq = unified_cluster_bootstrap(diff_z, cl_L1, seed=203, cluster_equal_weight=True)
            l2_b = unified_cluster_bootstrap(diff_z, cl_L2, seed=204, cluster_equal_weight=False)
            drop_l1 = unified_cluster_bootstrap(diff_d, cl_L1[valid_d], seed=205, cluster_equal_weight=False)
            out[t] = {
                "diff_mean_36": float(diff_z.mean()),
                "fold_boot_ci95": [fold_b["ci95_lo"], fold_b["ci95_hi"]],
                "fold_boot_p": fold_b["p_boot"],
                "fold_signflip_p": sign_flip_p(diff_z, seed=206),
                "L1_cluster_ci95": [l1_b["ci95_lo"], l1_b["ci95_hi"]],
                "L1_cluster_p": l1_b["p_boot"],
                "L1_cluster_eq_diff": l1_eq["mean"],
                "L1_cluster_eq_ci95": [l1_eq["ci95_lo"], l1_eq["ci95_hi"]],
                "L1_cluster_eq_p": l1_eq["p_boot"],
                "L2_cluster_ci95": [l2_b["ci95_lo"], l2_b["ci95_hi"]],
                "L2_cluster_p": l2_b["p_boot"],
                "drop_undefined_diff": drop_l1["mean"],
                "drop_undefined_n_folds": drop_l1["n_units"],
                "drop_undefined_L1_ci95": [drop_l1["ci95_lo"], drop_l1["ci95_hi"]],
                "drop_undefined_L1_p": drop_l1["p_boot"],
            }
        return out

    targets_all = [a for a in arm_fold_rho.keys() if a != "G0c"]
    contrasts_vs_g0c = make_contrasts("G0c", targets_all)
    contrasts_vs_ridge = make_contrasts("Tab-12-Ridge", ["G0c", "A1", "C1", "C2", "T1-XGB-nst", "Rule-NegPEG", "Tab-RatioOnly-Ridge", "Tab-ProcessOnly-Ridge", "Tab-MissingOnly-Ridge", "Tab-RatioProc-Ridge", "Tab-12-SplineGAM-Ridge", "Chem-Desc44-Tab12-Ridge"])
    contrasts_vs_peg = make_contrasts("Rule-NegPEG", ["G0c", "A1", "C2", "Tab-12-Ridge", "Tab-RatioOnly-Ridge", "T1-XGB-nst"])

    # Parent-matched 8-test curation sensitivity family (matching compare_arms.py: common rows + clean size_nm_clean)
    size_clean_map = rows_df["size_nm_clean"]
    parent_sens_pairs = [
        ("G0c", "S_NORATIO"),
        ("G0c", "S_STRICT"),
        ("G0c", "S_NORANGE"),
        ("G0c", "S_FIRSTNUM"),
        ("T1-RF-nst", "T1-RF-nst-noratio"),
        ("T1-RF-nst", "T1-RF-nst-strict"),
        ("T1-LGB-def", "T1-LGB-def-noratio"),
        ("T1-LGB-def", "T1-LGB-def-strict"),
    ]
    curation_parent_matched = {}
    pm_l1_ps, pm_sf_ps, pm_keys = [], [], []
    for parent_arm, sens_arm in parent_sens_pairs:
        if parent_arm not in saved_p3 or sens_arm not in saved_p3:
            continue
        fold_diffs = []
        for part in parts:
            p_runs = {r["seed"]: r for r in saved_p3[parent_arm][part]}
            s_runs = {r["seed"]: r for r in saved_p3[sens_arm][part]}
            common_seeds = sorted(set(p_runs.keys()) & set(s_runs.keys()))
            seed_diffs = []
            for sd_id in common_seeds:
                pr, sr = p_runs[sd_id], s_runs[sd_id]
                common_ids, pi, si = np.intersect1d(pr["row_id"], sr["row_id"], return_indices=True)
                y_clean = size_clean_map.loc[common_ids].to_numpy(dtype=float)
                r_p, _ = safe_spearman(y_clean, pr["y_pred"][pi]) if len(common_ids) >= 3 else (0.0, True)
                r_s, _ = safe_spearman(y_clean, sr["y_pred"][si]) if len(common_ids) >= 3 else (0.0, True)
                seed_diffs.append(r_p - r_s)
            fold_diffs.append(float(np.mean(seed_diffs)))
        d_arr = np.array(fold_diffs, dtype=float)
        l1_b = unified_cluster_bootstrap(d_arr, cl_L1, seed=202, cluster_equal_weight=False)
        l2_b = unified_cluster_bootstrap(d_arr, cl_L2, seed=204, cluster_equal_weight=False)
        sf_p = sign_flip_p(d_arr, seed=206)
        curation_parent_matched[sens_arm] = {
            "parent_arm": parent_arm,
            "sensitivity_arm": sens_arm,
            "parent_mean_rho_36": float(arm_fold_rho[parent_arm].mean()),
            "sensitivity_mean_rho_36": float(arm_fold_rho[sens_arm].mean()),
            "matched_diff_parent_minus_sens": float(d_arr.mean()),
            "L1_cluster_ci95": [l1_b["ci95_lo"], l1_b["ci95_hi"]],
            "L1_cluster_p": l1_b["p_boot"],
            "L2_cluster_p": l2_b["p_boot"],
            "fold_signflip_p": sf_p,
        }
        pm_keys.append(sens_arm)
        pm_l1_ps.append(l1_b["p_boot"])
        pm_sf_ps.append(sf_p)
    if pm_keys:
        bh_l1 = bh_adjust(pm_l1_ps)
        bh_sf = bh_adjust(pm_sf_ps)
        for k, p1, p2 in zip(pm_keys, bh_l1, bh_sf):
            curation_parent_matched[k]["L1_p_bh8"] = p1
            curation_parent_matched[k]["fold_signflip_p_bh8"] = p2

    return {
        "n_L1_clusters_heldout": int(len(np.unique(cl_L1))),
        "n_L2_clusters_heldout": int(len(np.unique(cl_L2))),
        "arm_summaries": arm_summaries,
        "contrasts_vs_G0c": contrasts_vs_g0c,
        "contrasts_vs_Tab12Ridge": contrasts_vs_ridge,
        "contrasts_vs_RuleNegPEG": contrasts_vs_peg,
        "curation_sensitivities_parent_matched": curation_parent_matched,
        "arm_fold_rho": {k: v.tolist() for k, v in arm_fold_rho.items()},
    }


def compute_nse_and_like_for_like_ladder(saved: dict, folds: list[dict], exposure_df: pd.DataFrame) -> dict:
    """Section 2b: Complete NSE study-embedding ablation across P1/P2a/P2b/P3 + like-for-like pooled ladder with CIs."""
    ladder_out = {}
    cl_L1 = exposure_df.set_index("fold_idx").loc[[f["fold_idx"] for f in folds], "cluster_L1"].to_numpy()
    parts_p3 = [f["partition"] for f in folds]

    arms = ["G0c", "NSE", "A1", "C1", "C2", "T1-XGB-nst", "T1-LGB-def", "T1-RF-nst"]
    for proto in ("P1", "P2a", "P2b"):
        ladder_out[proto] = {}
        for arm in arms:
            pmap = saved["ladder"].get(proto, {}).get(arm, {})
            if not pmap:
                continue
            part_rhos = []
            for part in sorted(pmap.keys()):
                seed_rhos = [safe_spearman(r["y_true"], r["y_pred"])[0] for r in pmap[part]]
                part_rhos.append(float(np.mean(seed_rhos)))
            arr = np.array(part_rhos, dtype=float)
            b = unified_cluster_bootstrap(arr, np.arange(len(arr)), seed=301)
            ladder_out[proto][arm] = {
                "mean_partition_rho": float(arr.mean()),
                "ci95": [b["ci95_lo"], b["ci95_hi"]],
                "n_partitions": len(arr),
            }

    # P3 pooled AND fold-mean with L1 cluster CIs
    ladder_out["P3"] = {}
    for arm in arms:
        pmap = saved["P3"].get(arm, {})
        if not pmap:
            continue
        f_rhos, y_all, p_all, cl_rows = [], [], [], []
        for idx, part in enumerate(parts_p3):
            runs = pmap[part]
            f_rhos.append(float(np.mean([safe_spearman(r["y_true"], r["y_pred"])[0] for r in runs])))
            y_all.append(runs[0]["y_true"])
            p_all.append(np.mean([r["y_pred"] for r in runs], axis=0))
            cl_rows.append(np.full(len(runs[0]["y_true"]), cl_L1[idx]))
        arr = np.array(f_rhos, dtype=float)
        b_fold = unified_cluster_bootstrap(arr, cl_L1, seed=302)
        y_cat, p_cat, cl_cat = np.concatenate(y_all), np.concatenate(p_all), np.concatenate(cl_rows)
        pooled_r = safe_spearman(y_cat, p_cat)[0]
        # L1-cluster bootstrap CI for pooled P3 rho
        uniq = np.unique(cl_L1)
        rng = np.random.default_rng(303)
        cl_blocks = [(y_cat[cl_cat == u], p_cat[cl_cat == u]) for u in uniq]
        boot_p = []
        for _ in range(5000):
            draw = rng.integers(0, len(uniq), size=len(uniq))
            yb = np.concatenate([cl_blocks[i][0] for i in draw])
            pb = np.concatenate([cl_blocks[i][1] for i in draw])
            boot_p.append(safe_spearman(yb, pb)[0])
        ladder_out["P3"][arm] = {
            "fold_mean_rho": float(arr.mean()),
            "fold_L1_ci95": [b_fold["ci95_lo"], b_fold["ci95_hi"]],
            "pooled_rho": float(pooled_r),
            "pooled_L1_ci95": [float(np.quantile(boot_p, 0.025)), float(np.quantile(boot_p, 0.975))],
        }

    # Explicit G0c minus NSE across all 4 protocols
    nse_ablation = {}
    for proto in ("P1", "P2a", "P2b"):
        g_map = saved["ladder"][proto]["G0c"]
        n_map = saved["ladder"][proto]["NSE"]
        diffs = []
        for part in sorted(g_map.keys()):
            rg = float(np.mean([safe_spearman(r["y_true"], r["y_pred"])[0] for r in g_map[part]]))
            rn = float(np.mean([safe_spearman(r["y_true"], r["y_pred"])[0] for r in n_map[part]]))
            diffs.append(rg - rn)
        arr = np.array(diffs)
        b = unified_cluster_bootstrap(arr, np.arange(len(arr)), seed=304)
        nse_ablation[proto] = {
            "G0c": ladder_out[proto]["G0c"]["mean_partition_rho"],
            "NSE": ladder_out[proto]["NSE"]["mean_partition_rho"],
            "diff_G0c_minus_NSE": float(arr.mean()),
            "ci95": [b["ci95_lo"], b["ci95_hi"]],
            "p_boot": b["p_boot"],
        }
    g3 = np.array([float(np.mean([safe_spearman(r["y_true"], r["y_pred"])[0] for r in saved["P3"]["G0c"][p]])) for p in parts_p3])
    n3 = np.array([float(np.mean([safe_spearman(r["y_true"], r["y_pred"])[0] for r in saved["P3"]["NSE"][p]])) for p in parts_p3])
    # Use seed=202 to match contrasts_vs_G0c["NSE"] identically (single Monte Carlo stream)
    b3 = unified_cluster_bootstrap(g3 - n3, cl_L1, seed=202)
    nse_ablation["P3"] = {
        "G0c": float(g3.mean()),
        "NSE": float(n3.mean()),
        "diff_G0c_minus_NSE": float((g3 - n3).mean()),
        "L1_ci95": [b3["ci95_lo"], b3["ci95_hi"]],
        "L1_p_boot": b3["p_boot"],
    }
    return {"ladder": ladder_out, "nse_ablation": nse_ablation}


def compute_ratio_heuristic_audit_and_sensitivity(
    rows_df: pd.DataFrame,
    folds: list[dict],
    saved_p3: dict,
    tab_preds: dict,
    exposure_df: pd.DataFrame,
) -> dict:
    """Section 3: Integrate 11-study manual audit, stratify P3 performance, exclude 39 Atlas-estimated, role-flip noise curve."""
    ev = pd.read_csv(EVIDENCE_CSV)
    # Count accuracy of our smaller-of-pos2-and-pos4 = PEG heuristic on all checked 4-number rows in EVIDENCE_2026-11-20.csv
    # Note: In EVIDENCE, 'swapped' means Atlas string had PEG in pos2 (flagged) -> our heuristic assigns pos2=PEG -> CORRECT!
    # 'right' means Atlas string had helper in pos2 (unflagged) -> our heuristic assigns pos4=PEG -> CORRECT!
    # 'other' includes: (1) explicit bracketed label (handled by explicit label rule, not heuristic), (2) non-4-number string (unparseable_nan),
    # (3) 10.1038/s41563-020-00886-0 60:0.4:30:40 (Atlas transcription error -> unresolved_source_conflict),
    # (4) 10.1021/acsnano.8b03640 50:29:11:10 (true 3rd order -> heuristic WRONG before source override, fixed by source_verified rule).
    checked = ev[ev["verdict"] != "unchecked"].copy()
    audited_studies = sorted(ev["study"].unique())
    n_audited_studies = len(audited_studies)

    # Row-level check on pure 4-number strings where heuristic applies
    is_plain4 = checked["atlas_string"].str.match(r"^\d+(\.\d+)?:\d+(\.\d+)?:\d+(\.\d+)?:\d+(\.\d+)?$")
    plain4 = checked[is_plain4]
    n_plain4_rows = int(plain4["records"].sum())
    n_heuristic_correct_rows = int(plain4[plain4["verdict"].isin(["swapped", "right"])]["records"].sum())
    n_heuristic_wrong_rows = n_plain4_rows - n_heuristic_correct_rows
    row_lo, row_hi = clopper_pearson(n_heuristic_correct_rows, n_plain4_rows)

    # Study-level: how many of 11 audited studies had 100% of checked plain-4 rows right under heuristic
    st_correct = 0
    for s in audited_studies:
        sub = plain4[plain4["study"] == s]
        if len(sub) > 0 and set(sub["verdict"]).issubset({"swapped", "right"}):
            st_correct += 1
    st_lo, st_hi = clopper_pearson(st_correct, n_audited_studies)

    # Stratified P3 performance: audited/verified studies vs unaudited heuristic-only studies
    exp_map = exposure_df.set_index("fold_idx")
    parts = [f["partition"] for f in folds]
    cl_L1 = np.array([exp_map.loc[f["fold_idx"], "cluster_L1"] for f in folds])
    is_audited_fold = np.array([f["study"] in set(audited_studies) for f in folds])

    strat_verified = {}
    for arm in ["G0c", "A1", "C2", "T1-XGB-nst", "Tab-12-Ridge", "Tab-12-SplineGAM-Ridge", "Rule-NegPEG"]:
        rhos = []
        for f in folds:
            part = f["partition"]
            if arm in saved_p3:
                rhos.append(float(np.mean([safe_spearman(r["y_true"], r["y_pred"])[0] for r in saved_p3[arm][part]])))
            else:
                rhos.append(tab_preds[arm][part]["rho"])
        arr = np.array(rhos)
        b_aud = unified_cluster_bootstrap(arr[is_audited_fold], cl_L1[is_audited_fold], seed=401)
        b_un = unified_cluster_bootstrap(arr[~is_audited_fold], cl_L1[~is_audited_fold], seed=402)
        strat_verified[arm] = {
            "audited_studies_n": int(is_audited_fold.sum()),
            "audited_mean_rho": b_aud["mean"],
            "audited_L1_ci95": [b_aud["ci95_lo"], b_aud["ci95_hi"]],
            "unaudited_studies_n": int((~is_audited_fold).sum()),
            "unaudited_mean_rho": b_un["mean"],
            "unaudited_L1_ci95": [b_un["ci95_lo"], b_un["ci95_hi"]],
            "diff_audited_minus_unaudited": float(b_aud["mean"] - b_un["mean"]),
        }

    # Sensitivity excluding the 39 Atlas-estimated molar-ratio rows (all 39 sit in how many studies?)
    est_rows = rows_df[rows_df["ratio_is_estimated"] == 1]
    est_studies = sorted(est_rows["study"].unique())
    no_est_mask = np.array([f["study"] not in set(est_studies) for f in folds])
    excl_est = {"n_estimated_rows": int(len(est_rows)), "estimated_studies": est_studies, "n_surviving_folds": int(no_est_mask.sum()), "arms": {}}
    for arm in ["G0c", "A1", "C2", "T1-XGB-nst", "Tab-12-Ridge", "Rule-NegPEG"]:
        rhos = []
        for f in folds:
            part = f["partition"]
            if arm in saved_p3:
                rhos.append(float(np.mean([safe_spearman(r["y_true"], r["y_pred"])[0] for r in saved_p3[arm][part]])))
            else:
                rhos.append(tab_preds[arm][part]["rho"])
        arr = np.array(rhos)[no_est_mask]
        b = unified_cluster_bootstrap(arr, cl_L1[no_est_mask], seed=403)
        excl_est["arms"][arm] = {"mean_rho": b["mean"], "L1_ci95": [b["ci95_lo"], b["ci95_hi"]]}

    # Random helper <-> PEG role-flip noise sensitivity on heuristic rows (664 rows)
    heur_rules = {"canonical_atlas_order_pos2_lt_pos4", "canonical_paper_order_pos2_gt_pos4", "canonical_tie_pos2_eq_pos4", "canonical_ion_ster_help_peg"}
    heur_mask_all = rows_df["ratio_rule"].isin(heur_rules).to_numpy()
    rng = np.random.default_rng(20261122)
    flip_rates = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
    flip_curve = []
    for rate in flip_rates:
        n_rep = 1 if rate == 0.0 else 40
        r_ridge, r_peg = [], []
        for _ in range(n_rep):
            df_pert = rows_df.copy()
            if rate > 0.0:
                # Flip at study level OR row level — test BOTH; study-level flip is the realistic misassignment mode!
                # Here we do row-level AND study-level separately
                flip_rows = heur_mask_all & (rng.random(len(rows_df)) < rate)
                tmp = df_pert.loc[flip_rows, "can_help"].copy()
                df_pert.loc[flip_rows, "can_help"] = df_pert.loc[flip_rows, "can_peg"]
                df_pert.loc[flip_rows, "can_peg"] = tmp
            fr_r, fr_p = [], []
            for f in folds:
                X_tr, X_te = prep_tabular_matrix(df_pert, f["tr_ids"], f["te_ids"], TAB_COLS)
                pred_r = Ridge(alpha=10.0).fit(X_tr, f["y_tr_z"]).predict(X_te)
                fr_r.append(safe_spearman(f["y_te_z"], pred_r)[0])
                fr_p.append(safe_spearman(f["y_te_z"], -X_te[:, TAB_COLS.index("can_peg")])[0])
            r_ridge.append(float(np.mean(fr_r)))
            r_peg.append(float(np.mean(fr_p)))
        # Also study-level flips
        st_heur = sorted(rows_df.loc[heur_mask_all, "study"].unique())
        sr_ridge, sr_peg = [], []
        for _ in range(n_rep):
            df_pert = rows_df.copy()
            if rate > 0.0:
                n_fl = max(1, int(round(rate * len(st_heur))))
                fl_st = set(rng.choice(st_heur, size=n_fl, replace=False))
                fl_m = heur_mask_all & rows_df["study"].isin(fl_st).to_numpy()
                tmp = df_pert.loc[fl_m, "can_help"].copy()
                df_pert.loc[fl_m, "can_help"] = df_pert.loc[fl_m, "can_peg"]
                df_pert.loc[fl_m, "can_peg"] = tmp
            fr_r, fr_p = [], []
            for f in folds:
                X_tr, X_te = prep_tabular_matrix(df_pert, f["tr_ids"], f["te_ids"], TAB_COLS)
                pred_r = Ridge(alpha=10.0).fit(X_tr, f["y_tr_z"]).predict(X_te)
                fr_r.append(safe_spearman(f["y_te_z"], pred_r)[0])
                fr_p.append(safe_spearman(f["y_te_z"], -X_te[:, TAB_COLS.index("can_peg")])[0])
            sr_ridge.append(float(np.mean(fr_r)))
            sr_peg.append(float(np.mean(fr_p)))

        flip_curve.append({
            "flip_rate": rate,
            "row_flip_Tab12_Ridge_mean": float(np.mean(r_ridge)),
            "row_flip_Tab12_Ridge_sd": float(np.std(r_ridge, ddof=1)) if len(r_ridge) > 1 else 0.0,
            "row_flip_RuleNegPEG_mean": float(np.mean(r_peg)),
            "study_flip_Tab12_Ridge_mean": float(np.mean(sr_ridge)),
            "study_flip_Tab12_Ridge_sd": float(np.std(sr_ridge, ddof=1)) if len(sr_ridge) > 1 else 0.0,
            "study_flip_RuleNegPEG_mean": float(np.mean(sr_peg)),
        })

    return {
        "manual_audit_summary": {
            "n_audited_studies": n_audited_studies,
            "n_audited_plain4_rows": n_plain4_rows,
            "n_heuristic_correct_rows": n_heuristic_correct_rows,
            "n_heuristic_wrong_rows": n_heuristic_wrong_rows,
            "row_accuracy": float(n_heuristic_correct_rows / n_plain4_rows),
            "row_accuracy_clopper_pearson_95ci": [row_lo, row_hi],
            "study_100pct_correct": st_correct,
            "study_accuracy": float(st_correct / n_audited_studies),
            "study_accuracy_clopper_pearson_95ci": [st_lo, st_hi],
            "total_heuristic_rows_in_cohort": int(heur_mask_all.sum()),
            "pct_heuristic_rows_in_cohort": float(100.0 * heur_mask_all.mean()),
            "audited_studies_in_p3": int(is_audited_fold.sum()),
        },
        "stratified_verified_vs_unaudited": strat_verified,
        "excluding_39_estimated_rows": excl_est,
        "role_flip_noise_sensitivity": flip_curve,
    }


def compute_harmonized_modality_subsets(
    rows_df: pd.DataFrame,
    folds: list[dict],
    saved_p3: dict,
    tab_preds: dict,
    exposure_df: pd.DataFrame,
) -> dict:
    """Section 4: Re-score existing P3 predictions on harmonized particle-size subsets."""
    exp_map = exposure_df.set_index("fold_idx")
    subsets = {
        "all_clean_36": set(rows_df["size_parse_rule"].unique()),
        "harmonized_plain_plus_meansd": {"plain", "mean_sd"},
        "harmonized_plain_only": {"plain"},
        "non_plain_or_meansd_only": {"approx_single", "range_midpoint", "microfluidic_range_midpoint", "ph74_preferred", "dls_preferred"},
    }
    arms = ["G0c", "A1", "C1", "C2", "T1-XGB-nst", "Tab-12-Ridge", "Tab-12-SplineGAM-Ridge", "Rule-NegPEG"]
    out = {}
    for sname, allowed in subsets.items():
        row_mask = rows_df["size_parse_rule"].isin(allowed)
        out[sname] = {"allowed_rules": sorted(allowed), "total_cohort_rows": int(row_mask.sum()), "arms": {}}
        for arm in arms:
            f_rhos, f_cls, n_kept_rows = [], [], 0
            for f in folds:
                part = f["partition"]
                te_ids = f["te_ids"]
                sub_m = row_mask.loc[te_ids].to_numpy()
                if int(sub_m.sum()) < 5:
                    continue
                if np.std(f["y_te_nm"][sub_m]) == 0.0:
                    continue
                n_kept_rows += int(sub_m.sum())
                if arm in saved_p3:
                    runs = saved_p3[arm][part]
                    s_r = [safe_spearman(r["y_true"][sub_m], r["y_pred"][sub_m])[0] for r in runs]
                    f_rhos.append(float(np.mean(s_r)))
                else:
                    rec = tab_preds[arm][part]
                    f_rhos.append(safe_spearman(rec["y_true"][sub_m], rec["y_pred"][sub_m])[0])
                f_cls.append(exp_map.loc[f["fold_idx"], "cluster_L1"])
            arr = np.array(f_rhos, dtype=float)
            cls = np.array(f_cls)
            b = unified_cluster_bootstrap(arr, cls, seed=501)
            out[sname]["arms"][arm] = {
                "n_studies": int(len(arr)),
                "n_test_rows": int(n_kept_rows),
                "mean_rho": b["mean"],
                "L1_ci95": [b["ci95_lo"], b["ci95_hi"]],
                "L1_p_boot": b["p_boot"],
            }
    return out


def compute_robust_raw_size_and_kshot(
    rows_df: pd.DataFrame,
    folds: list[dict],
    saved_p3: dict,
    tab_preds: dict,
    exposure_df: pd.DataFrame,
) -> dict:
    """Section 5: Robust raw-size metrics (pooled log10 RMSE, MAE, MedAE, calibration slope/intercept,
    excluding low-variance fold) + regularized k-shot lambda sweep, nested LOO lambda, & median/trimmed comparators."""
    exp_map = exposure_df.set_index("fold_idx")
    raw_models = RAW_ARMS + ["Tab-12-Ridge-Raw"]

    raw_summary = {}
    per_fold_raw_data = {}

    for arm in raw_models:
        y_true_log_all, y_pred_log_all, y_base_log_all = [], [], []
        y_true_nm_all, y_pred_nm_all, y_base_nm_all = [], [], []
        y_base_med_nm_all, y_base_arith_nm_all = [], []
        cl_row_all = []
        fold_maes, fold_base_maes, fold_rmses, fold_base_rmses, fold_r2s, fold_cls = [], [], [], [], [], []
        fold_names = []

        for f in folds:
            part = f["partition"]
            cl = exp_map.loc[f["fold_idx"], "cluster_L1"]
            base_log = float(f["y_tr_log"].mean())
            sd_tr_log = float(f["y_tr_log"].std(ddof=1))
            base_nm = float(10.0 ** base_log)
            y_tr_nm = rows_df.loc[f["tr_ids"], "size_nm_clean"].to_numpy(dtype=float)
            base_med_nm = float(np.median(y_tr_nm))
            base_arith_nm = float(np.mean(y_tr_nm))
            y_te_log = f["y_te_log"]
            y_te_nm = f["y_te_nm"]

            if arm in saved_p3:
                runs = saved_p3[arm][part]
                # Exact unscaling from standardized log10(nm) (ddof=1) verified to <1e-5
                assert float(np.max(np.abs((y_te_log - base_log) / sd_tr_log - runs[0]["y_true"]))) < 1e-4
                p_log_seeds = [base_log + sd_tr_log * r["y_pred"] for r in runs]
                p_log = np.mean(p_log_seeds, axis=0)
                seed_r2s = []
                for pl in p_log_seeds:
                    sse = np.sum((y_te_log - pl) ** 2)
                    sst = np.sum((y_te_log - base_log) ** 2)
                    seed_r2s.append(float(1.0 - sse / sst) if sst > 1e-12 else float("nan"))
                f_r2 = float(np.nanmean(seed_r2s))
            else:
                p_log = tab_preds[arm][part]["y_pred"]
                sse = np.sum((y_te_log - p_log) ** 2)
                sst = np.sum((y_te_log - base_log) ** 2)
                f_r2 = float(1.0 - sse / sst) if sst > 1e-12 else float("nan")

            p_nm = 10.0 ** np.clip(p_log, -1.0, 5.0)
            y_true_log_all.append(y_te_log)
            y_pred_log_all.append(p_log)
            y_base_log_all.append(np.full_like(y_te_log, base_log))
            y_true_nm_all.append(y_te_nm)
            y_pred_nm_all.append(p_nm)
            y_base_nm_all.append(np.full_like(y_te_nm, base_nm))
            y_base_med_nm_all.append(np.full_like(y_te_nm, base_med_nm))
            y_base_arith_nm_all.append(np.full_like(y_te_nm, base_arith_nm))
            cl_row_all.append(np.full(len(y_te_nm), cl))

            fold_maes.append(float(np.mean(np.abs(y_te_nm - p_nm))))
            fold_base_maes.append(float(np.mean(np.abs(y_te_nm - base_nm))))
            fold_rmses.append(float(np.sqrt(np.mean((y_te_nm - p_nm) ** 2))))
            fold_base_rmses.append(float(np.sqrt(np.mean((y_te_nm - base_nm) ** 2))))
            fold_r2s.append(f_r2)
            fold_cls.append(cl)
            fold_names.append(f["study"])

            per_fold_raw_data.setdefault(arm, {})[part] = (y_te_nm, p_nm, y_te_log, p_log, f["fold_idx"], cl)

        yt_l, yp_l, yb_l = np.concatenate(y_true_log_all), np.concatenate(y_pred_log_all), np.concatenate(y_base_log_all)
        yt_n, yp_n, yb_n = np.concatenate(y_true_nm_all), np.concatenate(y_pred_nm_all), np.concatenate(y_base_nm_all)
        yb_med_n, yb_arith_n = np.concatenate(y_base_med_nm_all), np.concatenate(y_base_arith_nm_all)
        cl_r = np.concatenate(cl_row_all)
        fold_maes, fold_base_maes = np.array(fold_maes), np.array(fold_base_maes)
        fold_rmses, fold_base_rmses = np.array(fold_rmses), np.array(fold_base_rmses)
        fold_r2s = np.array(fold_r2s)
        fold_cls = np.array(fold_cls)

        # Calibration slope & intercept on log10 scale: y_true_log ~ a + b * y_pred_log
        b_slope, a_int = np.polyfit(yp_l, yt_l, 1)
        base_pooled_slope = float(np.polyfit(yb_l, yt_l, 1)[0]) if float(np.std(yb_l)) > 1e-12 else float("nan")

        # L1-cluster bootstrap for pooled metrics (20,000 draws matching unified bootstrap count)
        uniq = np.unique(fold_cls)
        rng = np.random.default_rng(601)
        blocks = [(yt_l[cl_r == u], yp_l[cl_r == u], yt_n[cl_r == u], yp_n[cl_r == u]) for u in uniq]
        b_lrmse, b_nmae, b_nmedae, b_nrmse, b_slope_arr = [], [], [], [], []
        for _ in range(20000):
            dr = rng.integers(0, len(uniq), size=len(uniq))
            yl = np.concatenate([blocks[i][0] for i in dr])
            pl = np.concatenate([blocks[i][1] for i in dr])
            yn = np.concatenate([blocks[i][2] for i in dr])
            pn = np.concatenate([blocks[i][3] for i in dr])
            b_lrmse.append(float(np.sqrt(np.mean((yl - pl) ** 2))))
            b_nmae.append(float(np.mean(np.abs(yn - pn))))
            b_nmedae.append(float(np.median(np.abs(yn - pn))))
            b_nrmse.append(float(np.sqrt(np.mean((yn - pn) ** 2))))
            if np.std(pl) > 1e-12:
                b_slope_arr.append(float(np.polyfit(pl, yl, 1)[0]))

        # Identify worst log10 R2 fold (low-variance fold sensitivity)
        worst_idx = int(np.nanargmin(fold_r2s))
        keep_mask = np.ones(len(fold_r2s), dtype=bool)
        keep_mask[worst_idx] = False

        raw_summary[arm] = {
            "pooled_log10_rmse": float(np.sqrt(np.mean((yt_l - yp_l) ** 2))),
            "pooled_log10_rmse_L1_ci95": [float(np.quantile(b_lrmse, 0.025)), float(np.quantile(b_lrmse, 0.975))],
            "baseline_pooled_log10_rmse": float(np.sqrt(np.mean((yt_l - yb_l) ** 2))),
            "pooled_nm_rmse": float(np.sqrt(np.mean((yt_n - yp_n) ** 2))),
            "pooled_nm_rmse_L1_ci95": [float(np.quantile(b_nrmse, 0.025)), float(np.quantile(b_nrmse, 0.975))],
            "baseline_pooled_nm_rmse": float(np.sqrt(np.mean((yt_n - yb_n) ** 2))),
            "baseline_arith_mean_pooled_nm_rmse": float(np.sqrt(np.mean((yt_n - yb_arith_n) ** 2))),
            "pooled_nm_mae": float(np.mean(np.abs(yt_n - yp_n))),
            "pooled_nm_mae_L1_ci95": [float(np.quantile(b_nmae, 0.025)), float(np.quantile(b_nmae, 0.975))],
            "baseline_pooled_nm_mae": float(np.mean(np.abs(yt_n - yb_n))),
            "baseline_train_median_pooled_nm_mae": float(np.mean(np.abs(yt_n - yb_med_n))),
            "pooled_nm_medae": float(np.median(np.abs(yt_n - yp_n))),
            "pooled_nm_medae_L1_ci95": [float(np.quantile(b_nmedae, 0.025)), float(np.quantile(b_nmedae, 0.975))],
            "baseline_pooled_nm_medae": float(np.median(np.abs(yt_n - yb_n))),
            "baseline_train_median_pooled_nm_medae": float(np.median(np.abs(yt_n - yb_med_n))),
            "study_median_mae": float(np.median(fold_maes)),
            "study_median_mae_gain_vs_base": float(np.median(fold_base_maes - fold_maes)),
            "study_median_rmse_gain_vs_base": float(np.median(fold_base_rmses - fold_rmses)),
            "calibration_slope_log10": float(b_slope),
            "calibration_slope_L1_ci95": [float(np.quantile(b_slope_arr, 0.025)), float(np.quantile(b_slope_arr, 0.975))],
            "calibration_intercept_log10": float(a_int),
            "baseline_pooled_calibration_slope_log10": base_pooled_slope,
            "n_boot_raw": 20000,
            "mean_fold_log10_r2": float(np.mean(fold_r2s)),
            "median_fold_log10_r2": float(np.median(fold_r2s)),
            "worst_r2_fold_study": fold_names[worst_idx],
            "worst_r2_fold_value": float(fold_r2s[worst_idx]),
            "mean_fold_log10_r2_excl_worst": float(np.mean(fold_r2s[keep_mask])),
        }

    # Regularized few-shot calibration sweep (23 studies with n >= 10, 50 shared draws, k=5 primary + k=2,3)
    elig_folds = [f for f in folds if len(f["te_ids"]) >= 10]
    rng = np.random.default_rng(20261122)
    shared_draws = {}
    for f in elig_folds:
        n = len(f["te_ids"])
        shared_draws[f["partition"]] = [rng.permutation(n) for _ in range(50)]

    def fit_ridge_bounded(x_s: np.ndarray, y_s: np.ndarray, lam: float) -> tuple[float, float]:
        """Minimize sum((y - (a + b*x))^2) + lam*(b - 0)^2 subject to b in [0, 1]."""
        mx, my = float(x_s.mean()), float(y_s.mean())
        xc, yc = x_s - mx, y_s - my
        denom = float(np.dot(xc, xc)) + lam
        b = float(np.clip(np.dot(xc, yc) / denom if denom > 1e-12 else 0.0, 0.0, 1.0))
        a = my - b * mx
        return a, b

    lam_grid = [1.0, 10.0, 50.0, 100.0, 500.0, 1000.0]
    kshot_out = {"n_eligible_studies": len(elig_folds), "arms": {}}
    for arm in ["GR", "TR-LGB-def", "TR-RF-nst", "Tab-12-Ridge-Raw"]:
        kshot_out["arms"][arm] = {}
        for k in (2, 3, 5):
            # Evaluate per-study mean RMSE across 50 shared draws
            study_recs = {m: [] for m in ["support_mean", "support_median", "support_trimmed10", "offset_only", "nested_loo_ridge"] + [f"ridge_lam_{int(l)}" for l in lam_grid]}
            study_cls = []
            for f in elig_folds:
                part = f["partition"]
                y_nm, p_nm, _, _, fidx, cl = per_fold_raw_data[arm][part]
                study_cls.append(cl)
                draw_errs = {m: [] for m in study_recs}
                for perm in shared_draws[part]:
                    sup = perm[:k]
                    qry = perm[5:]  # identical n - 5 query rows across k
                    ys, ps = y_nm[sup], p_nm[sup]
                    yq, pq = y_nm[qry], p_nm[qry]

                    # Location-only baselines (zero model!)
                    mu_s = float(np.mean(ys))
                    med_s = float(np.median(ys))
                    if k >= 5:
                        trm_s = float(np.mean(np.sort(ys)[1:-1]))
                    else:
                        trm_s = med_s
                    draw_errs["support_mean"].append(float(np.sqrt(np.mean((yq - mu_s) ** 2))))
                    draw_errs["support_median"].append(float(np.sqrt(np.mean((yq - med_s) ** 2))))
                    draw_errs["support_trimmed10"].append(float(np.sqrt(np.mean((yq - trm_s) ** 2))))

                    # Offset-only (unit slope)
                    off = float(np.mean(ys - ps))
                    draw_errs["offset_only"].append(float(np.sqrt(np.mean((yq - (pq + off)) ** 2))))

                    # Ridge penalty sweep
                    for l in lam_grid:
                        a, b = fit_ridge_bounded(ps, ys, l * k)
                        draw_errs[f"ridge_lam_{int(l)}"].append(float(np.sqrt(np.mean((yq - (a + b * pq)) ** 2))))

                    # Nested inner-LOO lambda selection on support rows
                    best_l, best_loo = lam_grid[-1], 1e18
                    if k >= 3:
                        for l in lam_grid:
                            errs = []
                            for j in range(k):
                                idx_in = [i for i in range(k) if i != j]
                                a_j, b_j = fit_ridge_bounded(ps[idx_in], ys[idx_in], l * (k - 1))
                                errs.append((ys[j] - (a_j + b_j * ps[j])) ** 2)
                            mse_l = float(np.mean(errs))
                            if mse_l < best_loo:
                                best_loo, best_l = mse_l, l
                    a_n, b_n = fit_ridge_bounded(ps, ys, best_l * k)
                    draw_errs["nested_loo_ridge"].append(float(np.sqrt(np.mean((yq - (a_n + b_n * pq)) ** 2))))

                for m in study_recs:
                    study_recs[m].append(float(np.mean(draw_errs[m])))

            cl_arr = np.array(study_cls)
            base_arr = np.array(study_recs["support_mean"])
            res_k = {}
            for m, vals in study_recs.items():
                v = np.array(vals)
                b_abs = unified_cluster_bootstrap(v, cl_arr, seed=650)
                b_gain = unified_cluster_bootstrap(base_arr - v, cl_arr, seed=651)
                res_k[m] = {
                    "mean_rmse_nm": b_abs["mean"],
                    "L1_ci95_rmse": [b_abs["ci95_lo"], b_abs["ci95_hi"]],
                    "gain_vs_support_mean_nm": b_gain["mean"],
                    "gain_L1_ci95": [b_gain["ci95_lo"], b_gain["ci95_hi"]],
                    "gain_L1_p": b_gain["p_boot"],
                }
            kshot_out["arms"][arm][f"k={k}"] = res_k

    return {"raw_size_summary": raw_summary, "kshot_regularized_audit": kshot_out, "per_fold_raw_data_keys": list(per_fold_raw_data.keys())}


def compute_decision_ranking_and_samechem_loso(
    rows_df: pd.DataFrame,
    folds: list[dict],
    saved_p3: dict,
    tab_preds: dict,
    exposure_df: pd.DataFrame,
) -> dict:
    """Section 6: Decision-analytic ranking (95% CIs, enrichment, experiments saved, target-window 60-100 nm,
    study-size & novelty stratification) + same-chemistry ratio pairs per-study & LOSO sensitivity."""
    exp_map = exposure_df.set_index("fold_idx")
    cl_L1 = np.array([exp_map.loc[f["fold_idx"], "cluster_L1"] for f in folds])

    def tie_aware_metrics_for_fold(y_true: np.ndarray, y_pred: np.ndarray, rng: np.random.Generator, n_ties: int = 20) -> dict:
        n = len(y_true)
        min_val = float(np.min(y_true))
        is_min = np.isclose(y_true, min_val, atol=1e-9)
        q25 = float(np.quantile(y_true, 0.25))
        is_topq = y_true <= q25 + 1e-9
        k_q = max(1, int(math.ceil(0.25 * n)))
        # Null expectations for this fold
        null_top1 = float(is_min.mean())
        null_topq = float(is_topq.mean())
        # Expected random rank to find first true minimum (hypergeometric expectation: (n+1)/(m+1))
        m_min = int(is_min.sum())
        m_topq = int(is_topq.sum())
        null_exp_to_min = float((n + 1.0) / (m_min + 1.0))
        null_exp_to_topq = float((n + 1.0) / (m_topq + 1.0))

        # Relevance for NDCG@3 (higher = smaller size; range-normalized size relevance)
        span = float(np.max(y_true) - min_val)
        rel = (np.max(y_true) - y_true) / span if span > 1e-12 else np.ones(n)
        ideal_rel = np.sort(rel)[::-1][:min(3, n)]
        disc = 1.0 / np.log2(np.arange(2, len(ideal_rel) + 2))
        idcg = float(np.sum(ideal_rel * disc))
        # Exact analytic uniform-order expectation for NDCG@3 on this fold
        null_ndcg3 = float(np.mean(rel) * np.sum(disc) / idcg) if idcg > 1e-12 else 1.0

        # Quantize predictions to 1e-10 so IEEE-754 ULP noise (<1e-12) is broken uniformly at random
        y_pred_q = np.round(np.asarray(y_pred, dtype=float), 10)
        t1s, tqs, ndcgs, regs, exp_mins, exp_tqs = [], [], [], [], [], []
        for _ in range(n_ties):
            noise = rng.uniform(0.0, 1e-12, size=n)
            order = np.argsort(y_pred_q + noise)  # smallest predicted first
            t1s.append(float(is_min[order[0]]))
            tqs.append(float(is_topq[order[:k_q]].mean()))
            k3 = min(3, n)
            dcg = float(np.sum(rel[order[:k3]] * disc[:k3]))
            ndcgs.append(dcg / idcg if idcg > 1e-12 else 1.0)
            best3 = float(np.min(y_true[order[:k3]]))
            regs.append((best3 - min_val) / span if span > 1e-12 else 0.0)
            # 1-indexed position of first true min / topq
            pos_min = int(np.where(is_min[order])[0][0]) + 1
            pos_tq = int(np.where(is_topq[order])[0][0]) + 1
            exp_mins.append(pos_min)
            exp_tqs.append(pos_tq)

        return {
            "top1": float(np.mean(t1s)),
            "null_top1": null_top1,
            "topq": float(np.mean(tqs)),
            "null_topq": null_topq,
            "ndcg3": float(np.mean(ndcgs)),
            "null_ndcg3": null_ndcg3,
            "regret3": float(np.mean(regs)),
            "exp_to_min": float(np.mean(exp_mins)),
            "null_exp_to_min": null_exp_to_min,
            "exp_saved_min": float(null_exp_to_min - np.mean(exp_mins)),
            "pct_exp_saved_min": float(100.0 * (null_exp_to_min - np.mean(exp_mins)) / null_exp_to_min),
            "exp_to_topq": float(np.mean(exp_tqs)),
            "null_exp_to_topq": null_exp_to_topq,
            "exp_saved_topq": float(null_exp_to_topq - np.mean(exp_tqs)),
        }

    # Exact 5,000 study-stratified permutation null on the v1.2 Table 6 size-distance estimands
    n_perm_rank = 5000
    rng_perm = np.random.default_rng(705)
    perm_t1 = np.zeros(n_perm_rank, dtype=float)
    perm_tq = np.zeros(n_perm_rank, dtype=float)
    perm_ndcg = np.zeros(n_perm_rank, dtype=float)
    perm_reg = np.zeros(n_perm_rank, dtype=float)
    for f in folds:
        yt = f["y_te_z"]
        n = len(yt)
        min_v = float(np.min(yt))
        is_min = np.isclose(yt, min_v, atol=1e-9)
        q25 = float(np.quantile(yt, 0.25))
        is_topq = yt <= q25 + 1e-9
        k_q = max(1, int(math.ceil(0.25 * n)))
        span = float(np.max(yt) - min_v)
        rel = (np.max(yt) - yt) / span if span > 1e-12 else np.ones(n)
        k3 = min(3, n)
        disc = 1.0 / np.log2(np.arange(2, k3 + 2))
        idcg = float(np.sum(np.sort(rel)[::-1][:k3] * disc))
        # Generate n_perm_rank random orderings via argpartition/argsort of uniform noise
        u = rng_perm.random((n_perm_rank, n))
        orders = np.argsort(u, axis=1)
        perm_t1 += is_min[orders[:, 0]].astype(float)
        perm_tq += is_topq[orders[:, :k_q]].mean(axis=1)
        dcg_p = (rel[orders[:, :k3]] * disc[None, :]).sum(axis=1)
        perm_ndcg += dcg_p / idcg if idcg > 1e-12 else 1.0
        best3_p = yt[orders[:, :k3]].min(axis=1)
        perm_reg += (best3_p - min_v) / span if span > 1e-12 else 0.0
    perm_t1 /= len(folds)
    perm_tq /= len(folds)
    perm_ndcg /= len(folds)
    perm_reg /= len(folds)

    rng = np.random.default_rng(701)
    arms = ["G0c", "A1", "C1", "C2", "T1-XGB-nst", "Tab-12-Ridge", "Tab-12-SplineGAM-Ridge", "Chem-Desc44-Tab12-Ridge", "Rule-NegPEG"]
    ranking_out = {}
    strat_out = {}

    # Fold strata: study size and unseen ionizable fraction
    p3_sizes = np.array([len(f["te_ids"]) for f in folds])
    unseen_ion = exp_map.loc[[f["fold_idx"] for f in folds], "unseen_ionizable_frac"].to_numpy()
    size_bins = {
        "small_n_le_10": p3_sizes <= 10,
        "medium_11_to_28": (p3_sizes >= 11) & (p3_sizes <= 28),
        "large_n_ge_29": p3_sizes >= 29,
    }
    nov_bins = {
        "seen_ionizable_0pct_unseen": unseen_ion == 0.0,
        "partial_unseen": (unseen_ion > 0.0) & (unseen_ion < 1.0),
        "fully_unseen_100pct": unseen_ion == 1.0,
    }

    for arm in arms:
        fold_m = []
        for f in folds:
            part = f["partition"]
            if arm in saved_p3:
                runs = saved_p3[arm][part]
                ms = [tie_aware_metrics_for_fold(r["y_true"], r["y_pred"], rng) for r in runs]
                agg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
            else:
                rec = tab_preds[arm][part]
                agg = tie_aware_metrics_for_fold(rec["y_true"], rec["y_pred"], rng)
            fold_m.append(agg)

        res_a = {}
        for k in ("top1", "topq", "ndcg3", "regret3", "exp_to_min", "exp_saved_min", "pct_exp_saved_min", "exp_to_topq", "exp_saved_topq"):
            arr = np.array([m[k] for m in fold_m])
            b = unified_cluster_bootstrap(arr, cl_L1, seed=710)
            res_a[k] = {"mean": b["mean"], "L1_ci95": [b["ci95_lo"], b["ci95_hi"]]}
        null_t1 = float(np.mean([m["null_top1"] for m in fold_m]))
        null_tq = float(np.mean([m["null_topq"] for m in fold_m]))
        null_ndcg = float(np.mean([m["null_ndcg3"] for m in fold_m]))
        res_a["null_top1"] = null_t1
        res_a["null_topq"] = null_tq
        res_a["null_ndcg3"] = null_ndcg
        res_a["null_regret3_perm_mean"] = float(perm_reg.mean())
        res_a["enrichment_top1"] = float(res_a["top1"]["mean"] / null_t1)
        res_a["enrichment_topq"] = float(res_a["topq"]["mean"] / null_tq)
        # 5,000 study-stratified one-sided permutation p-values + BH-4 on the exact Table 6 estimands
        p_t1 = float((np.sum(perm_t1 >= res_a["top1"]["mean"] - 1e-12) + 1.0) / (n_perm_rank + 1.0))
        p_tq = float((np.sum(perm_tq >= res_a["topq"]["mean"] - 1e-12) + 1.0) / (n_perm_rank + 1.0))
        p_nd = float((np.sum(perm_ndcg >= res_a["ndcg3"]["mean"] - 1e-12) + 1.0) / (n_perm_rank + 1.0))
        p_rg = float((np.sum(perm_reg <= res_a["regret3"]["mean"] + 1e-12) + 1.0) / (n_perm_rank + 1.0))
        p_bh4 = bh_adjust([p_t1, p_tq, p_nd, p_rg])
        res_a["perm5000_onesided_p"] = {"top1": p_t1, "topq": p_tq, "ndcg3": p_nd, "regret3": p_rg}
        res_a["perm5000_bh4_p"] = {"top1": p_bh4[0], "topq": p_bh4[1], "ndcg3": p_bh4[2], "regret3": p_bh4[3]}
        ranking_out[arm] = res_a

        # Stratified top-1 and rho by study size and chemistry novelty
        strat_out[arm] = {"by_study_size": {}, "by_chemistry_novelty": {}}
        t1_arr = np.array([m["top1"] for m in fold_m])
        nt1_arr = np.array([m["null_top1"] for m in fold_m])
        for bname, mask in size_bins.items():
            strat_out[arm]["by_study_size"][bname] = {
                "n_studies": int(mask.sum()),
                "top1": float(t1_arr[mask].mean()),
                "null_top1": float(nt1_arr[mask].mean()),
                "enrichment_top1": float(t1_arr[mask].mean() / nt1_arr[mask].mean()),
            }
        for bname, mask in nov_bins.items():
            strat_out[arm]["by_chemistry_novelty"][bname] = {
                "n_studies": int(mask.sum()),
                "top1": float(t1_arr[mask].mean()),
                "null_top1": float(nt1_arr[mask].mean()),
                "enrichment_top1": float(t1_arr[mask].mean() / nt1_arr[mask].mean()),
            }

    # Target-window screening (60-100 nm and 50-120 nm delivery windows on ALL 6 raw-size models with uniform tie-averaging)
    all_raw_window_arms = ["GR", "TR-RF-def", "TR-RF-nst", "TR-LGB-def", "TR-LGB-nst", "Tab-12-Ridge-Raw"]
    window_out = {}
    all12_keys, all12_ps = [], []
    for wname, lo_w, hi_w in [("window_60_100nm", 60.0, 100.0), ("window_50_120nm", 50.0, 120.0)]:
        mid = 0.5 * (lo_w + hi_w)
        window_out[wname] = {}
        w6_arms, w6_ps = [], []
        for arm in all_raw_window_arms:
            hits, nulls, cl_elig = [], [], []
            for f in folds:
                y_nm = f["y_te_nm"]
                in_w = (y_nm >= lo_w) & (y_nm <= hi_w)
                # Only studies that contain at least one in-window AND one out-of-window formulation are non-trivial
                if in_w.sum() == 0 or in_w.sum() == len(y_nm):
                    continue
                part = f["partition"]
                if arm in saved_p3:
                    mu_tr = float(f["y_tr_log"].mean())
                    sd_tr = float(f["y_tr_log"].std(ddof=1))
                    p_log = np.mean([mu_tr + sd_tr * r["y_pred"] for r in saved_p3[arm][part]], axis=0)
                    p_nm = 10.0 ** np.clip(p_log, -1.0, 5.0)
                else:
                    p_nm = 10.0 ** np.clip(tab_preds[arm][part]["y_pred"], -1.0, 5.0)
                # Rank by predicted distance to window midpoint with exact uniform tie-averaging
                dist = np.abs(p_nm - mid)
                min_d = float(np.min(dist))
                tied = np.abs(dist - min_d) <= 1e-10
                hits.append(float(in_w[tied].mean()))
                nulls.append(float(in_w.mean()))
                cl_elig.append(exp_map.loc[f["fold_idx"], "cluster_L1"])
            h_arr, n_arr = np.array(hits), np.array(nulls)
            b_diff = unified_cluster_bootstrap(h_arr - n_arr, np.array(cl_elig), seed=720)
            window_out[wname][arm] = {
                "n_informative_studies": int(len(h_arr)),
                "top1_in_window_rate": float(h_arr.mean()),
                "random_in_window_rate": float(n_arr.mean()),
                "diff_vs_random": b_diff["mean"],
                "diff_L1_ci95": [b_diff["ci95_lo"], b_diff["ci95_hi"]],
                "diff_L1_p": b_diff["p_boot"],
            }
            w6_arms.append(arm)
            w6_ps.append(b_diff["p_boot"])
            all12_keys.append((wname, arm))
            all12_ps.append(b_diff["p_boot"])
        for arm, p_adj in zip(w6_arms, bh_adjust(w6_ps)):
            window_out[wname][arm]["diff_L1_p_bh6"] = p_adj
    for (wname, arm), p_adj12 in zip(all12_keys, bh_adjust(all12_ps)):
        window_out[wname][arm]["diff_L1_p_bh12"] = p_adj12

    # Same-chemistry multi-ratio pairs: per-study breakdown + leave-one-study-out (LOSO)
    sc_df = pd.read_csv(FOLLOW_ON / "same_chemistry_pairs_p3_v1_1_1.csv")
    sc_nontie = sc_df[sc_df["size_diff_nm"].abs() > 1e-9].copy()
    # Map study -> fold partition
    st_to_part = {f["study"]: f["partition"] for f in folds}
    same_chem_out = {"total_pairs": int(len(sc_df)), "nontie_pairs": int(len(sc_nontie)), "arms": {}}

    for arm in ["G0c", "A1", "C1", "C2", "T1-XGB-nst", "Tab-12-Ridge", "Rule-NegPEG"]:
        # Build row_id -> mean prediction map on P3
        pred_map = {}
        for f in folds:
            part = f["partition"]
            if arm in saved_p3:
                runs = saved_p3[arm][part]
                rids = runs[0]["row_id"]
                p_mean = np.mean([r["y_pred"] for r in runs], axis=0)
            else:
                rids = tab_preds[arm][part]["row_id"]
                p_mean = tab_preds[arm][part]["y_pred"]
            for rid, pv in zip(rids, p_mean):
                pred_map[int(rid)] = float(pv)

        pa = sc_nontie["row_id_a"].map(pred_map).to_numpy()
        pb = sc_nontie["row_id_b"].map(pred_map).to_numpy()
        true_sign = np.sign(sc_nontie["size_b_nm"].to_numpy() - sc_nontie["size_a_nm"].to_numpy())
        pred_diff = pb - pa
        # Count ties as 0.5
        correct = np.where(np.abs(pred_diff) < 1e-12, 0.5, (np.sign(pred_diff) == true_sign).astype(float))
        sc_tmp = sc_nontie[["study"]].copy()
        sc_tmp["correct"] = correct

        per_study = sc_tmp.groupby("study")["correct"].agg(["count", "mean"]).reset_index()
        per_study = per_study.sort_values("count", ascending=False)
        dom_study = str(per_study.iloc[0]["study"])
        excl_dom = sc_tmp[sc_tmp["study"] != dom_study]

        # LOSO range across dropping each of the 7 studies
        loso_pair_accs = []
        loso_study_accs = []
        for s in per_study["study"]:
            sub = sc_tmp[sc_tmp["study"] != s]
            loso_pair_accs.append(float(sub["correct"].mean()))
            loso_study_accs.append(float(sub.groupby("study")["correct"].mean().mean()))

        same_chem_out["arms"][arm] = {
            "pair_weighted_acc_all7": float(sc_tmp["correct"].mean()),
            "equal_study_acc_all7": float(per_study["mean"].mean()),
            "dominant_study": dom_study,
            "dominant_study_pairs": int(per_study.iloc[0]["count"]),
            "dominant_study_acc": float(per_study.iloc[0]["mean"]),
            "excl_dominant_pair_acc": float(excl_dom["correct"].mean()),
            "excl_dominant_study_acc": float(excl_dom.groupby("study")["correct"].mean().mean()),
            "loso_pair_acc_range": [float(min(loso_pair_accs)), float(max(loso_pair_accs))],
            "loso_study_acc_range": [float(min(loso_study_accs)), float(max(loso_study_accs))],
            "per_study": [
                {"study": str(r["study"]), "n_nontie_pairs": int(r["count"]), "acc": float(r["mean"])}
                for _, r in per_study.iterrows()
            ],
        }

    return {
        "decision_ranking": ranking_out,
        "ranking_stratified": strat_out,
        "target_window_screening": window_out,
        "same_chemistry_loso": same_chem_out,
    }


def reconcile_study_difficulty() -> dict:
    """Section 7: Reconcile 30-test study difficulty BH table (5 outcomes x 6 characteristics)."""
    df = pd.read_csv(DER111 / "study_difficulty_analysis_v1_1_1.csv")
    df["p_bh30"] = bh_adjust(df["p_value"].to_numpy())
    # Also compute exact 24-test subset (excluding GR_rmse_nm, 4 rho outcomes x 6 characteristics) for transparency
    rho_only = df[df["outcome"].str.startswith("rho_")].copy()
    rho_only["p_bh24"] = bh_adjust(rho_only["p_value"].to_numpy())
    return {
        "n_tests_total": int(len(df)),
        "outcomes": list(df["outcome"].unique()),
        "characteristics": list(df["study_characteristic"].unique()),
        "min_p_raw_30": float(df["p_value"].min()),
        "min_p_bh30": float(df["p_bh30"].min()),
        "min_p_bh24_rho_only": float(rho_only["p_bh24"].min()),
        "rows_30": df.to_dict(orient="records"),
    }


def main():
    print("Loading clean manifest, TreeData (RDKit descriptors + ECFP4), and saved v1.1.1 predictions...")
    rows_df = pd.read_csv(PKG / "manifest_v1.1" / "rows.csv")
    parts_df = pd.read_csv(PKG / "manifest_v1.1" / "partitions.csv")
    fold_sum_df = pd.read_csv(PKG / "manifest_v1.1" / "fold_summary.csv")
    exposure_df = pd.read_csv(EXPOSURE_CSV)

    folds = build_p3_targets_and_splits(rows_df, parts_df, fold_sum_df)
    import tree_runner_v1 as T
    if (PKG / "data" / "LNP_Atlas_Clean_Cohort_712.csv").exists():
        tree_data = T.TreeData(str(PKG))
    else:
        with tempfile.TemporaryDirectory(prefix="lnp_pkg_") as stage_dir:
            stage = Path(stage_dir)
            (stage / "data").mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                REPO_ROOT / "01_data_and_curation" / "LNP_Atlas_Clean_Cohort_712.csv",
                stage / "data" / "LNP_Atlas_Clean_Cohort_712.csv",
            )
            shutil.copytree(PKG / "manifest_v1.1", stage / "manifest_v1.1")
            tree_data = T.TreeData(str(stage))
    saved = load_saved_predictions()
    # Hard parity assertion: verify ddof=1 z-targets match archived G0c y_true to machine precision on all 36 P3 folds
    for f in folds:
        g_yt = saved["P3"]["G0c"][f["partition"]][0]["y_true"]
        max_err = float(np.max(np.abs(f["y_te_z"] - g_yt)))
        # Hard parity assertion: verify ddof=1 z-targets match archived float32 G0c y_true on all 36 P3 folds
        assert max_err < 1e-6, f"z-target parity mismatch on {f['partition']}: {max_err}"

    print("1/7 Running interpretable single-variable, ablated tabular, GAM, and low-dim chemical baselines...")
    sec1 = run_tabular_and_lowdim_baselines(rows_df, folds, tree_data)

    print("2/7 Computing L1/L2 cluster-aware inference, co-primary drop-undefined, and complete NSE ladder...")
    sec2 = summarize_p3_arms_and_clusters(saved["P3"], sec1["preds"], folds, exposure_df, rows_df)
    sec2b = compute_nse_and_like_for_like_ladder(saved, folds, exposure_df)

    print("3/7 Integrating manual ratio-heuristic audit, stratified performance, and role-flip noise curve...")
    sec3 = compute_ratio_heuristic_audit_and_sensitivity(rows_df, folds, saved["P3"], sec1["preds"], exposure_df)

    print("4/7 Re-scoring P3 predictions on harmonized particle-size modality subsets...")
    sec4 = compute_harmonized_modality_subsets(rows_df, folds, saved["P3"], sec1["preds"], exposure_df)

    print("5/7 Computing robust raw-size metrics and regularized few-shot calibration audit...")
    sec5 = compute_robust_raw_size_and_kshot(rows_df, folds, saved["P3"], sec1["preds"], exposure_df)

    print("6/7 Computing decision-analytic ranking, target-window screening, and same-chemistry LOSO...")
    sec6 = compute_decision_ranking_and_samechem_loso(rows_df, folds, saved["P3"], sec1["preds"], exposure_df)

    print("7/8 Reconciling 30-test study-difficulty BH table...")
    sec7 = reconcile_study_difficulty()

    print("8/8 Running strict Leave-One-Author-Cluster-Out (L1-LOCO) sensitivity audit...")
    sec8 = compute_l1_loco_sensitivity(rows_df, folds, tree_data, sec1["preds"], exposure_df)

    # Strip large raw prediction arrays before dumping JSON; save tabular P3 predictions to CSV for deposit
    tab_pred_rows = []
    for arm, pmap in sec1["preds"].items():
        for part, rec in pmap.items():
            for rid, yt, yp in zip(rec["row_id"], rec["y_true"], rec["y_pred"]):
                tab_pred_rows.append({"arm": arm, "partition": part, "row_id": int(rid), "y_true": float(yt), "y_pred": float(yp)})
    pd.DataFrame(tab_pred_rows).to_csv(OUT_DIR / "optionA_tabular_p3_predictions.csv", index=False)

    payload = {
        "release": "v1.2_optionA",
        "source_predictions": str(RES),
        "learning_curve": sec1["learning_curve"],
        "fold13_dedup_sensitivity": sec1["fold13_dedup_sensitivity"],
        "cluster_inference": sec2,
        "nse_and_ladder": sec2b,
        "ratio_heuristic_audit": sec3,
        "harmonized_modality_subsets": sec4,
        "raw_size_and_kshot": sec5,
        "decision_ranking_and_samechem": sec6,
        "study_difficulty_reconciled": sec7,
        "l1_loco_sensitivity": sec8,
    }
    out_json = OUT_DIR / "V12_OPTIONA_METRICS.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print crisp executive summary to stdout & write OPTIONA_SUMMARY_REPORT.md
    lines = ["# Clean v1.2 Option A CPU & Prediction-Audit Summary", ""]
    lines.append("## 1. Interpretable Single-Variable, Ablated Tabular, GAM & Low-Dim Chemical Baselines (P3)")
    lines.append("| Model | 36-Study Mean ρ | L1-Cluster 95% CI | L1-Cluster-Equal ρ | Row-Wt ρ | Pooled ρ | Drop-Undef ρ (k folds) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    show_order = [
        "G0c", "A1", "C1", "C2", "NSE", "T1-XGB-nst", "T1-LGB-nst", "T1-LGB-def", "T1-RF-nst",
        "Tab12-RF-nst", "Tab12-LGB-nst", "Tab12-XGB-nst",
        "Desc44-Tab12-RF-nst", "Desc44-Tab12-LGB-nst", "Desc44-Tab12-XGB-nst",
        "Nearest-Analog-z",
        "Rule-NegPEG", "Rule-NegFlow", "Rule-PosIon", "Rule-PosHelp", "Rule-PosSter", "Rule-NegFRR",
        "Tab-RatioOnly-Ridge", "Tab-ProcessOnly-Ridge", "Tab-MissingOnly-Ridge", "Tab-RatioProc-Ridge",
        "Tab-12-Ridge", "Tab-12-Ridge-Fixed10", "Tab-12-ElasticNet", "Tab-12-Interactions-Ridge",
        "Tab-12-SplineGAM-Ridge", "Chem-Desc44-Tab12-Ridge", "Chem-PCA32-Desc44-Tab12-Ridge",
    ]
    arms_s = sec2["arm_summaries"]
    for a in show_order:
        if a not in arms_s:
            continue
        r = arms_s[a]
        lines.append(
            f"| {a} | {r['mean_rho_36']:+.4f} | [{r['L1_cluster_ci95'][0]:+.4f}, {r['L1_cluster_ci95'][1]:+.4f}] | "
            f"{r['L1_cluster_equal_mean']:+.4f} | {r['row_weighted_rho']:+.4f} | {r['pooled_rho']:+.4f} | "
            f"{r['drop_undefined_mean']:+.4f} ({r['drop_undefined_n_folds']}) |"
        )

    lines.append("\n## 2. Key Paired Contrasts Under L1-Cluster Bootstrap (Unified CI + Concordant p)")
    lines.append("| Contrast | Δ (36-study) | L1-Cluster 95% CI | L1 p_boot | L2 p_boot | Drop-Undef Δ (L1 p) |")
    lines.append("|---|---:|---|---:|---:|---|")
    for ref_name, cdict in [("G0c", sec2["contrasts_vs_G0c"]), ("Tab-12-Ridge", sec2["contrasts_vs_Tab12Ridge"]), ("Rule-NegPEG", sec2["contrasts_vs_RuleNegPEG"])]:
        for t in ["A1", "A2", "A3", "C1", "C2", "NSE", "T1-XGB-nst", "T1-LGB-def", "T1-RF-nst", "S_NORATIO", "S_STRICT", "Tab-12-Ridge", "Rule-NegPEG", "Tab-RatioOnly-Ridge", "Chem-Desc44-Tab12-Ridge"]:
            if t in cdict:
                c = cdict[t]
                lines.append(
                    f"| {ref_name} − {t} | {c['diff_mean_36']:+.4f} | [{c['L1_cluster_ci95'][0]:+.4f}, {c['L1_cluster_ci95'][1]:+.4f}] | "
                    f"{c['L1_cluster_p']:.4f} | {c['L2_cluster_p']:.4f} | {c['drop_undefined_diff']:+.4f} (p={c['drop_undefined_L1_p']:.4f}) |"
                )

    lines.append("\n## 3. Complete NSE (No Study Embedding) Ablation Across P1, P2a, P2b, P3")
    for proto, v in sec2b["nse_ablation"].items():
        lines.append(f"- **{proto}**: G0c = {v['G0c']:+.4f}, NSE = {v['NSE']:+.4f}, Δ = {v['diff_G0c_minus_NSE']:+.4f}")

    lines.append("\n## 4. Ratio-Heuristic Manual Audit & Role-Flip Noise Sensitivity")
    ma = sec3["manual_audit_summary"]
    lines.append(f"- Audited: {ma['n_audited_studies']} open-access studies ({ma['audited_studies_in_p3']} in P3), {ma['n_audited_plain4_rows']} unlabelled 4-number rows.")
    lines.append(f"- Row accuracy of smaller-position PEG heuristic: **{ma['n_heuristic_correct_rows']}/{ma['n_audited_plain4_rows']} ({100*ma['row_accuracy']:.1f}%, 95% exact CI {100*ma['row_accuracy_clopper_pearson_95ci'][0]:.1f}%–{100*ma['row_accuracy_clopper_pearson_95ci'][1]:.1f}%)**.")
    lines.append(f"- Study-level 100% accuracy: **{ma['study_100pct_correct']}/{ma['n_audited_studies']} ({100*ma['study_accuracy']:.1f}%)**.")
    for arm, sv in sec3["stratified_verified_vs_unaudited"].items():
        lines.append(f"- Stratified {arm}: audited ({sv['audited_studies_n']} studies) = {sv['audited_mean_rho']:+.4f} vs unaudited ({sv['unaudited_studies_n']}) = {sv['unaudited_mean_rho']:+.4f}")
    lines.append("- Study-level role-flip curve (Tab-12-Ridge / Rule-NegPEG): " + "; ".join(
        f"{int(100*r['flip_rate'])}% -> {r['study_flip_Tab12_Ridge_mean']:+.3f} / {r['study_flip_RuleNegPEG_mean']:+.3f}" for r in sec3["role_flip_noise_sensitivity"]
    ))

    lines.append("\n## 5. Harmonized Particle-Size Modality Subsets")
    for sname, sv in sec4.items():
        g = sv["arms"]["G0c"]
        r = sv["arms"]["Tab-12-Ridge"]
        p = sv["arms"]["Rule-NegPEG"]
        lines.append(f"- **{sname}** ({g['n_studies']} studies, {g['n_test_rows']} rows): G0c={g['mean_rho']:+.4f}, Tab-12-Ridge={r['mean_rho']:+.4f}, Rule-NegPEG={p['mean_rho']:+.4f}")

    lines.append("\n## 6. Robust Raw-Size Metrics & Regularized Few-Shot Calibration (k=5)")
    for arm, rv in sec5["raw_size_summary"].items():
        lines.append(
            f"- **{arm}**: pooled log10 RMSE={rv['pooled_log10_rmse']:.4f} (base {rv['baseline_pooled_log10_rmse']:.4f}), "
            f"MAE={rv['pooled_nm_mae']:.1f} nm (base {rv['baseline_pooled_nm_mae']:.1f}), MedAE={rv['pooled_nm_medae']:.1f} nm, "
            f"cal slope={rv['calibration_slope_log10']:.3f}, mean log10 R2={rv['mean_fold_log10_r2']:+.3f} (excl worst fold: {rv['mean_fold_log10_r2_excl_worst']:+.3f})"
        )
    for arm in ("GR", "TR-LGB-def", "Tab-12-Ridge-Raw"):
        k5 = sec5["kshot_regularized_audit"]["arms"][arm]["k=5"]
        lines.append(
            f"- **k=5 {arm}**: support_mean={k5['support_mean']['mean_rmse_nm']:.2f} nm, support_median={k5['support_median']['mean_rmse_nm']:.2f} nm, "
            f"ridge_100={k5['ridge_lam_100']['mean_rmse_nm']:.2f} nm (gain {k5['ridge_lam_100']['gain_vs_support_mean_nm']:+.2f}), "
            f"nested_loo_ridge={k5['nested_loo_ridge']['mean_rmse_nm']:.2f} nm (gain {k5['nested_loo_ridge']['gain_vs_support_mean_nm']:+.2f})"
        )

    lines.append("\n## 7. Decision-Analytic Ranking, Target-Window (60-100 nm) & Same-Chemistry LOSO")
    for arm in ("G0c", "A1", "Tab-12-Ridge", "Rule-NegPEG"):
        rk = sec6["decision_ranking"][arm]
        lines.append(
            f"- **{arm}**: Top-1={100*rk['top1']['mean']:.1f}% [{100*rk['top1']['L1_ci95'][0]:.1f}–{100*rk['top1']['L1_ci95'][1]:.1f}%] "
            f"(enrichment {rk['enrichment_top1']:.2f}x), exp saved to min={rk['exp_saved_min']['mean']:+.2f} ({rk['pct_exp_saved_min']['mean']:+.1f}%)"
        )
    w60 = sec6["target_window_screening"]["window_60_100nm"]
    lines.append("- Target window 60-100 nm (top-1 in-window vs random): " + "; ".join(
        f"{a}: {100*v['top1_in_window_rate']:.1f}% vs {100*v['random_in_window_rate']:.1f}% (p={v['diff_L1_p']:.3f})" for a, v in w60.items()
    ))
    for arm in ("G0c", "Tab-12-Ridge", "Rule-NegPEG"):
        sc = sec6["same_chemistry_loso"]["arms"][arm]
        lines.append(
            f"- Same-chem pairs **{arm}**: all-7 pair acc={100*sc['pair_weighted_acc_all7']:.1f}%, study-eq={100*sc['equal_study_acc_all7']:.1f}%, "
            f"excl dominant study ({sc['dominant_study_pairs']} pairs)={100*sc['excl_dominant_pair_acc']:.1f}% (LOSO pair range {100*sc['loso_pair_acc_range'][0]:.1f}%–{100*sc['loso_pair_acc_range'][1]:.1f}%)"
        )
    lines.append("\n## 8. Learning Curve (Tab-12-Ridge)")
    lines.append("- " + ", ".join(f"k={r['k_train_studies']}: {r['Tab12_Ridge_mean_rho']:+.3f}" for r in sec1["learning_curve"]))
    lines.append(f"\n## 9. Fold 13 Dedup Sensitivity: Δfold13={sec1['fold13_dedup_sensitivity']['delta_fold13']:+.5f}, Δ36-mean={sec1['fold13_dedup_sensitivity']['delta_36fold_mean']:+.6f}")
    lines.append("\n## 10. Strict Leave-One-Author-Cluster-Out (L1-LOCO) Sensitivity Audit")
    lines.append(
        f"- Affected folds (training L1 siblings dropped): **{sec8['n_folds_with_train_L1_siblings_dropped']}/36** "
        f"(total exposed L1 folds: {sec8['n_folds_exposed_L1_any']}/36; mean rows dropped on affected folds: {sec8['mean_train_rows_dropped_on_affected_folds']:.1f})."
    )
    lines.append("| Model | P3 (36-Study ρ) | L1-LOCO (36-Study ρ, L1 CI) | Δ (P3 − LOCO) | L1 p (BH-9) | Affected-Folds P3 vs LOCO (Δ, L1 p) |")
    lines.append("|---|---:|---|---:|---:|---|")
    for mname, r in sec8["arms"].items():
        lines.append(
            f"| {mname} | {r['p3_mean_rho_36']:+.4f} | {r['l1_loco_mean_rho_36']:+.4f} [{r['l1_loco_L1_ci95'][0]:+.3f}, {r['l1_loco_L1_ci95'][1]:+.3f}] | "
            f"{r['diff_p3_minus_loco_36']:+.4f} | {r['diff_36_L1_p']:.4f} ({r['diff_36_L1_p_bh9']:.4f}) | "
            f"{r['train_exposed_p3_mean']:+.4f} vs {r['train_exposed_loco_mean']:+.4f} (Δ={r['diff_train_exposed']:+.4f}, p={r['diff_train_exposed_L1_p']:.4f}) |"
        )

    summary_md = "\n".join(lines) + "\n"
    (OUT_DIR / "OPTIONA_SUMMARY_REPORT.md").write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md)
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
