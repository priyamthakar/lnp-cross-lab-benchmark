"""Clean v1.1 Tree runner for the LNP cross-study benchmark.

Changes from legacy tree_runner.py:
  1. Zero dependency on undocumented LNP_Atlas_Bioactivity_Reextracted.csv.
     Reads strictly from gnn_runner_v1.Data (manifest_v1.1/rows.csv & partitions.csv).
  2. Uses matched train_only rows by default (exact same training rows as GNN arms — no 693 vs 626 unfairness!).
  3. Uses clean desalted SMILES for 4-component ECFP4 (4 x 1024) + 11 RDKit descriptors x 4 lipids (44) +
     12 clean tabular inputs (with strictly fold-wise training-only median imputation and log10 flow rate).
  4. Pre-specified 5 seeds by default: [42, 1337, 2026, 7, 13].
  5. Includes T1 (RF, LGB, XGB; default & nested study-grouped tuning), TR (raw log10 size),
     SYNT1 (Gate G2 synthetic positive control), and data-curation sensitivity arms (S_STRICT, S_NORATIO).

Usage:
  python tree_runner_v1.py run --root <pkg> --out <dir> --arms T1-RF-def,T1-RF-nst --protocols P3,P1,P2a,P2b
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnn_runner_v1 as R

DEFAULT_SEEDS = "42,1337,2026,7,13"
RF_DEFAULT = dict(n_estimators=500, max_depth=None, min_samples_leaf=3, max_features="sqrt")
LGB_DEFAULT = dict()
XGB_DEFAULT = dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8)

GRID = {
    "RF": [dict(RF_DEFAULT, min_samples_leaf=l, max_features=f) for l in (1, 3, 5) for f in ("sqrt", 0.3)],
    "LGB": [
        dict(n_estimators=n, learning_rate=lr, num_leaves=nl, min_child_samples=10)
        for n in (200, 500) for lr in (0.03, 0.1) for nl in (15, 31)
    ],
    "XGB": [
        dict(n_estimators=n, learning_rate=lr, max_depth=md, subsample=0.8, colsample_bytree=0.8)
        for n in (200, 500) for lr in (0.03, 0.1) for md in (4, 6)
    ],
}
INNER_FOLDS = 4


def arm_spec(arm):
    """Parse arm name like T1-RF-nst, TR-LGB-def, SYNT1-RF-def, T1-RF-nst-strict, T1-RF-nst-noratio."""
    parts = arm.split("-")
    tab_mode = "canonical"
    if parts[-1] in ("strict", "noratio"):
        tab_mode = parts[-1]
        parts = parts[:-1]
    fam, model, variant = parts[0], parts[1], parts[2]
    assert fam in ("T1", "TR", "SYNT1"), f"Unknown tree arm family: {arm}"
    assert model in ("RF", "LGB", "XGB"), f"Unknown tree model: {arm}"
    assert variant in ("def", "nst"), f"Unknown tree variant: {arm}"
    target = "synthetic" if fam == "SYNT1" else ("log_raw" if fam == "TR" else "protocol")
    return dict(family=fam, model=model, variant=variant, tab_mode=tab_mode, target=target, train_only=True)


def all_arms():
    out = [f"T1-{m}-{v}" for m in ("RF", "LGB", "XGB") for v in ("def", "nst")]
    out += [f"TR-{m}-{v}" for m in ("RF", "LGB") for v in ("def", "nst")]
    out += ["SYNT1-RF-def", "SYNT1-LGB-def"]
    out += ["T1-RF-nst-strict", "T1-RF-nst-noratio", "T1-LGB-def-strict", "T1-LGB-def-noratio"]
    return out


def protocols_for(arm):
    spec = arm_spec(arm)
    if spec["tab_mode"] != "canonical" or spec["family"] == "SYNT1":
        return ["P3"]
    if spec["family"] == "TR":
        return ["P3", "P1"]
    return ["P3", "P1", "P2a", "P2b"]


class TreeData:
    def __init__(self, root):
        self.d = R.Data(root, "cpu")
        d = self.d
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors

        desc = []
        for c in R.SMILES_COLS:
            cache = {}
            for s in d.rows[c].values:
                if s not in cache:
                    m = Chem.MolFromSmiles(s)
                    cache[s] = [
                        Descriptors.MolWt(m),
                        Descriptors.MolLogP(m),
                        rdMolDescriptors.CalcTPSA(m),
                        rdMolDescriptors.CalcNumHBD(m),
                        rdMolDescriptors.CalcNumHBA(m),
                        rdMolDescriptors.CalcNumRotatableBonds(m),
                        m.GetNumHeavyAtoms(),
                        rdMolDescriptors.CalcNumRings(m),
                        rdMolDescriptors.CalcNumAromaticRings(m),
                        rdMolDescriptors.CalcFractionCSP3(m),
                        sum(a.GetFormalCharge() for a in m.GetAtoms()),
                    ]
            desc.append(np.array([cache[s] for s in d.rows[c].values], float))
        fp = d.fp[d.mol_ids].reshape(d.n, -1).astype(np.float32)  # [712, 4 * 1024]
        self.X4_static = np.concatenate([fp, np.concatenate(desc, 1)], 1)
        self.n_4c_desc = sum(x.shape[1] for x in desc)


def four_component(td, tr, tab_mode="canonical"):
    tcols = R.tabular_cols_for(tab_mode)
    flow_col = tcols.index("Process_FlowRate_clean")
    tab = td.d.tab_by_mode[tab_mode].copy()
    assert np.nanmin(tab[:, flow_col]) > 0
    tab[:, flow_col] = np.log10(tab[:, flow_col])
    med = np.nan_to_num(np.nanmedian(tab[tr], axis=0), nan=0.0)
    tab = np.where(np.isnan(tab), med, tab)
    X = np.concatenate([td.X4_static, tab], 1)
    return X, dict(n_features=int(X.shape[1]), tab_mode=tab_mode)


def z_train(d, tr, idx):
    s_tr, st_tr = d.size[tr], d.study[tr]
    g = (s_tr.mean(), s_tr.std(ddof=1))
    stats = {}
    for s in np.unique(st_tr):
        v = s_tr[st_tr == s]
        if len(v) >= 2 and v.std(ddof=1) > 0:
            stats[s] = (v.mean(), v.std(ddof=1))
    ms = np.array([stats.get(s, g) for s in d.study[idx]])
    return (d.size[idx] - ms[:, 0]) / ms[:, 1]


def targets(td, spec, protocol, tr, te):
    d = td.d
    idx = np.concatenate([tr, te])
    y = np.full(d.n, np.nan)
    scale = None
    if spec["target"] == "synthetic":
        y[idx] = d.z_syn[idx]
    elif spec["target"] == "protocol" and protocol == "P3":
        y = d._within_study_z(d.size, idx)
    elif spec["target"] == "protocol":
        y[idx] = z_train(d, tr, idx)
    else:
        lg = np.log10(d.size)
        scale = (float(lg[tr].mean()), float(lg[tr].std(ddof=1)))
        y[idx] = (lg[idx] - scale[0]) / scale[1]
    return y, scale


def make(model, params, n_jobs, xgb_device, seed):
    if model == "RF":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**params, n_jobs=n_jobs, random_state=seed)
    if model == "LGB":
        import lightgbm as lgb
        return lgb.LGBMRegressor(**params, random_state=seed, verbose=-1, n_jobs=n_jobs)
    import xgboost as xgb
    return xgb.XGBRegressor(**params, device=xgb_device, random_state=seed, verbosity=0, n_jobs=n_jobs)


def inner_score(y, p, groups, kind):
    if not np.isfinite(p).all():
        return -np.inf
    if kind == "mse":
        return -float(((y - p) ** 2).mean())
    from scipy.stats import spearmanr
    rs = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= 5 and np.ptp(y[m]) > 0:
            rs.append(0.0 if np.ptp(p[m]) == 0 else spearmanr(y[m], p[m])[0])
    return float(np.mean(rs)) if rs else -np.inf


def select(td, spec, protocol, groups, train_idx, n_jobs, xgb_device, seed):
    from sklearn.model_selection import GroupKFold
    model = spec["model"]
    n_groups = len(np.unique(groups[train_idx]))
    gkf = GroupKFold(n_splits=min(INNER_FOLDS, n_groups))
    splits = []
    for a, b in gkf.split(train_idx, groups=groups[train_idx]):
        ia, ib = train_idx[a], train_idx[b]
        X, _ = four_component(td, ia, spec["tab_mode"])
        y, scale = targets(td, spec, protocol, ia, ib)
        splits.append((ia, ib, X, y, scale))
    scores = []
    for params in GRID[model]:
        fold_scores = []
        for ia, ib, X, y, scale in splits:
            m = make(model, params, n_jobs, xgb_device, seed).fit(X[ia], y[ia])
            score = inner_score(y[ib], m.predict(X[ib]), groups[ib], "mse" if scale else "rho")
            fold_scores.append(score * scale[1]**2 if scale else score)
        scores.append(float(np.mean(fold_scores)))
    best = int(np.argmax(np.where(np.isfinite(scores), scores, -np.inf)))
    return GRID[model][best], scores


def run_one(td, arm, protocol, partition, n_jobs, xgb_device, hooks=None, seed=42):
    d, spec = td.d, arm_spec(arm)
    role = d.roles(protocol, partition)
    te = np.where(role == "test")[0]
    tr = np.where(role == "train")[0]  # matched train_only rows!
    assert len(set(tr) & set(te)) == 0
    X, finfo = four_component(td, tr, spec["tab_mode"])
    y, scale = targets(td, spec, protocol, tr, te)
    if hooks and "y" in hooks:
        y = hooks["y"](y, te)
    if hooks and "X" in hooks:
        X = hooks["X"](X, te)
    t0 = time.time()
    sel_scores = None
    if spec["variant"] == "def":
        params = {"RF": RF_DEFAULT, "LGB": LGB_DEFAULT, "XGB": XGB_DEFAULT}[spec["model"]]
    else:
        params, sel_scores = select(td, spec, protocol, d.study, tr, n_jobs, xgb_device, seed)
    model = make(spec["model"], params, n_jobs, xgb_device, seed).fit(X[tr], y[tr])
    p = model.predict(X[te]).astype(np.float64)
    res = dict(
        arm=arm, protocol=protocol, partition=partition, seed=seed,
        metrics=R.fold_metrics(y[te], p), n_epochs=0,
        train_size=int(len(tr)), test_size=int(len(te)),
        params_selected=params, inner_scores=sel_scores, features=finfo,
        target=spec["target"], seconds=round(time.time() - t0, 2),
        max_abs_pred=float(np.abs(p).max()),
        diverged=bool(not np.isfinite(p).all() or (scale is None and np.abs(p).max() > R.DIVERGENCE_Z)),
        failed=False, params={"total": 0},
    )
    arrays = dict(
        row_id=te, y_true=y[te], y_pred=p,
        test_study_train_n=pd.Series(np.isin(np.arange(d.n), tr).astype(int))
        .groupby(d.study).transform("sum").values[te],
    )
    if scale:
        nm_true, nm_pred = d.size[te], 10 ** (p * scale[1] + scale[0])
        res["absolute"] = R.absolute_metrics(nm_true, nm_pred, 10 ** scale[0])
        res["y_scale"] = list(scale)
        arrays.update(nm_true=nm_true, nm_pred=nm_pred)
    return res, arrays


def cmd_run(a):
    td = TreeData(a.root)
    import sklearn
    import lightgbm
    import xgboost
    env = dict(
        sklearn=sklearn.__version__, lightgbm=lightgbm.__version__, xgboost=xgboost.__version__,
        numpy=np.__version__, pandas=pd.__version__,
        code_sha256=R.sha256_file(os.path.abspath(__file__)),
        runner_sha256=R.sha256_file(R.__file__),
    )
    os.makedirs(a.out, exist_ok=True)
    arms = all_arms() if a.arms == "all" else a.arms.split(",")
    jobs = []
    for arm in arms:
        for proto in protocols_for(arm):
            if a.protocols and proto not in a.protocols.split(","):
                continue
            for i, part in enumerate(td.d.partitions(proto)):
                for sd in a.seeds:
                    jobs.append((arm, proto, i, part, sd))
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
    for arm, proto, i, part, sd in jobs:
        cfg = dict(
            arm=arm, spec=arm_spec(arm), grid=GRID if arm_spec(arm)["variant"] == "nst" else None,
            inner_folds=INNER_FOLDS, inputs=td.d.hashes, seed=sd, protocol=proto,
            environment=env, n_jobs=a.n_jobs, xgb_device=a.xgb_device,
        )
        chash = hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
        name = f"{arm}__{proto}__f{i:02d}__s{sd}"
        jpath = os.path.join(a.out, name + ".json")
        if os.path.exists(jpath):
            if not os.path.isfile(jpath[:-5] + ".npz"):
                sys.exit(f"REFUSED: missing prediction artifact for {name}")
            if json.load(open(jpath))["config_hash"] != chash:
                sys.exit(f"REFUSED: {jpath} was written with a different config")
            continue
        res, arrays = run_one(td, arm, proto, part, a.n_jobs, a.xgb_device, seed=sd)
        res.update(fold_idx=i, config_hash=chash, env=env, name=name, config=cfg)
        R.write_atomic(os.path.join(a.out, name + ".npz"), lambda p: np.savez_compressed(open(p, "wb"), **arrays))
        R.write_atomic(jpath, lambda p: json.dump(res, open(p, "w"), indent=1, sort_keys=True, default=str))
        m = res["metrics"]
        r2_s = "nan" if m["R2"] is None else f"{m['R2']:+.4f}"
        rho_s = "nan" if m["Spearman_rho"] is None else f"{m['Spearman_rho']:+.3f}"
        print(f"{name}  N={m['N']}  R2={r2_s}  rho={rho_s}  {res['seconds']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arms", default="all")
    p.add_argument("--protocols", default=None)
    p.add_argument("--shard", default=None)
    p.add_argument("--seeds", default=DEFAULT_SEEDS, type=lambda s: [int(v) for v in s.split(",")])
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--xgb-device", default="cpu")
    a = ap.parse_args()
    cmd_run(a)


if __name__ == "__main__":
    main()
