"""Build deterministic manifest_v1.1 directly from LNP_Atlas_Clean_Cohort_712.csv.

Zero dependency on legacy LNP_Atlas_Bioactivity_Reextracted.csv.
Every partition (P1, P2a, P2b, P3) is built twice with SHA-1 deterministic seeds and asserted identical.
Pre-specified primary seeds: [42, 1337, 2026, 7, 13] (5 seeds from day 1).

Usage:
  python -I -X utf8 build_manifest_v1.py <clean_cohort_csv> <out_dir>
"""
import hashlib
import json
import os
import platform
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import rdkit

CLEAN_SMILES = [
    "clean_ionizable_smiles",
    "clean_helper_smiles",
    "clean_sterol_smiles",
    "clean_peg_smiles",
]
TABULAR_COLS_V1 = [
    "can_ion",
    "can_help",
    "can_ster",
    "can_peg",
    "Process_FlowRate_clean",
    "Process_Ratio_AqOrg_clean",
    "Process_Is_Microfluidic_clean",
    "Process_pH_clean",
    "ratio_missing",
    "Process_FlowRate_missing",
    "Process_Ratio_AqOrg_missing",
    "Process_pH_missing",
]
STRICT_RATIO_COLS = ["strict_ion", "strict_help", "strict_ster", "strict_peg"]

N_PARTS = {"P1": 8, "P2a": 8, "P2b": 8}
SEED_BASE = {"P1": 1000, "P2a": 2000, "P2b": 3000, "P3": 4000}
MODEL_SEEDS = [42, 1337, 2026, 7, 13]
MIN_TEST = 5
MIN_TRAIN_P2 = 3
COPY_TOL_NM = 0.5


def stable_int(text):
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)


def short_id(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_p1(n, i):
    rng = np.random.default_rng(SEED_BASE["P1"] + i)
    perm = rng.permutation(n)
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    role = np.empty(n, dtype=object)
    role[perm[:n_tr]] = "train"
    role[perm[n_tr:n_tr + n_va]] = "val"
    role[perm[n_tr + n_va:]] = "test"
    return role


def build_grouped(rows, key_col, seed, study_n):
    n = len(rows)
    target = int(round(0.10 * n))
    study, key = rows["study"].values, rows[key_col].values
    role = np.array(["train"] * n, dtype=object)
    train_count = rows.groupby("study").size().to_dict()
    eligible = {s for s, k in study_n.items() if k >= MIN_TEST}
    groups = defaultdict(list)
    for i, k in enumerate(key):
        groups[k].append(i)
    keys = sorted(groups)
    order = np.random.default_rng(seed).permutation(len(keys))
    n_test = n_val = 0
    for j in order:
        ids = groups[keys[j]]
        by_study = defaultdict(int)
        for i in ids:
            by_study[study[i]] += 1
        if any(s not in eligible for s in by_study):
            continue
        if any(train_count[s] - c < MIN_TRAIN_P2 for s, c in by_study.items()):
            continue
        if n_test < target and n_test + len(ids) <= 1.5 * target:
            dest = "test"
            n_test += len(ids)
        elif n_test >= target and n_val < target and n_val + len(ids) <= 1.5 * target:
            dest = "val"
            n_val += len(ids)
        elif n_test >= target and n_val >= target:
            break
        else:
            continue
        for i in ids:
            role[i] = dest
        for s, c in by_study.items():
            train_count[s] -= c
    assert (role == "test").sum() >= 30 and (role == "val").sum() >= 20, (
        f"grouped split too small: test={(role == 'test').sum()}, val={(role == 'val').sum()}"
    )
    return role


def build_p3(rows, held_study):
    study = rows["study"].values
    form = rows["form_id"].values
    size = rows["size_nm_clean"].values
    te_mask = study == held_study
    te_idx = np.where(te_mask)[0]

    # Identify cross-study copy candidates (same formulation + size within COPY_TOL_NM)
    te_pairs = [(form[i], size[i]) for i in te_idx]
    excl_mask = np.zeros(len(rows), dtype=bool)
    for i in range(len(rows)):
        if te_mask[i]:
            continue
        for f_te, s_te in te_pairs:
            if form[i] == f_te and abs(size[i] - s_te) <= COPY_TOL_NM:
                excl_mask[i] = True
                break

    pool_studies = sorted(set(study[~te_mask & ~excl_mask]))
    rng = np.random.default_rng(SEED_BASE["P3"] + stable_int(held_study))
    order = rng.permutation(len(pool_studies))
    pool_n = int((~te_mask & ~excl_mask).sum())
    val_target = max(1, int(round(0.08 * pool_n)))
    val_studies = set()
    val_n = 0
    for j in order:
        s = pool_studies[j]
        c = int(((study == s) & ~excl_mask).sum())
        if len(val_studies) < 2 or val_n + c <= val_target * 1.35:
            val_studies.add(s)
            val_n += c
        if len(val_studies) >= 2 and val_n >= val_target:
            break

    role = np.array(["train"] * len(rows), dtype=object)
    role[te_mask] = "test"
    role[excl_mask] = "excluded_copy"
    for i in range(len(rows)):
        if not te_mask[i] and not excl_mask[i] and study[i] in val_studies:
            role[i] = "val"
    assert (role == "test").sum() >= MIN_TEST
    assert (role == "val").sum() > 0 and (role == "train").sum() > 0
    return role


def build_all_partitions(rows):
    study_n = rows.groupby("study").size().to_dict()
    held_studies = sorted(s for s, k in study_n.items() if k >= MIN_TEST)
    assert len(held_studies) == 36, f"Expected 36 held-out studies, got {len(held_studies)}"

    recs = []
    # P1
    for i in range(N_PARTS["P1"]):
        role = build_p1(len(rows), i)
        for rid, r in enumerate(role):
            recs.append(("P1", f"p{i:02d}", rid, r))
    # P2a (new 4-lipid set)
    for i in range(N_PARTS["P2a"]):
        role = build_grouped(rows, "set_id", SEED_BASE["P2a"] + i, study_n)
        for rid, r in enumerate(role):
            recs.append(("P2a", f"p{i:02d}", rid, r))
    # P2b (new ionizable lipid)
    for i in range(N_PARTS["P2b"]):
        role = build_grouped(rows, "ion_id", SEED_BASE["P2b"] + i, study_n)
        for rid, r in enumerate(role):
            recs.append(("P2b", f"p{i:02d}", rid, r))
    # P3 (LOSO study holdout)
    for s in held_studies:
        role = build_p3(rows, s)
        for rid, r in enumerate(role):
            if r != "excluded_copy":
                recs.append(("P3", s, rid, r))
    return pd.DataFrame(recs, columns=["protocol", "partition", "row_id", "role"])


def main():
    clean_csv, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(clean_csv)
    assert len(df) == 712, f"Expected 712 rows, got {len(df)}"
    assert df[CLEAN_SMILES].notna().all().all()
    assert df["size_nm_clean"].notna().all()
    assert df["study"].nunique() == 52

    rows = df.copy().reset_index(drop=True)
    rows.insert(0, "row_id", np.arange(len(rows)))

    # Stable identifiers using clean desalted canonical SMILES and clean features
    rows["set_key"] = rows[CLEAN_SMILES].agg("|".join, axis=1)
    rows["ion_key"] = rows["clean_ionizable_smiles"]
    rows["form_key"] = (
        rows["set_key"]
        + "#"
        + rows[["can_ion", "can_help", "can_ster", "can_peg"]].fillna(-1).round(4).astype(str).agg(",".join, axis=1)
        + "#"
        + rows[["Process_FlowRate_clean", "Process_Ratio_AqOrg_clean", "Process_Is_Microfluidic_clean", "Process_pH_clean"]]
        .fillna(-1)
        .round(3)
        .astype(str)
        .agg(",".join, axis=1)
    )
    rows["set_id"] = rows["set_key"].map(short_id)
    rows["ion_id"] = rows["ion_key"].map(short_id)
    rows["form_id"] = rows["form_key"].map(short_id)
    rows["exact_id"] = (rows["study"] + "|" + rows["form_key"] + "|" + rows["size_nm_clean"].round(1).astype(str)).map(short_id)

    # Eligibility for P2a / P2b (>=5 rows and >=2 groups in the study)
    study_n = rows.groupby("study").size().to_dict()
    elig_p2a = {s for s, g in rows.groupby("study") if len(g) >= MIN_TEST and g["set_id"].nunique() >= 2}
    elig_p2b = {s for s, g in rows.groupby("study") if len(g) >= MIN_TEST and g["ion_id"].nunique() >= 2}
    rows["elig_p2a"] = rows["study"].isin(elig_p2a)
    rows["elig_p2b"] = rows["study"].isin(elig_p2b)

    # Determinism check: build twice and assert identical
    parts1 = build_all_partitions(rows)
    parts2 = build_all_partitions(rows)
    assert parts1.equals(parts2), "Non-deterministic partitions!"

    # Save rows.csv and partitions.csv
    keep_cols = [
        "row_id", "lnp_id", "study", "paper_doi", "paper_year", "paper_journal",
        "elig_p2a", "elig_p2b",
        "size_nm_clean", "size_nm_firstnum", "size_parse_rule", "size_is_range",
        "clean_ionizable_smiles", "clean_helper_smiles", "clean_sterol_smiles", "clean_peg_smiles",
        "can_raw_ionizable_smiles", "can_raw_helper_smiles", "can_raw_sterol_smiles", "can_raw_peg_smiles",
        "ionizable_lipid", "helper_lipid", "sterol_lipid", "peg_lipid",
        "can_ion", "can_help", "can_ster", "can_peg",
        "strict_ion", "strict_help", "strict_ster", "strict_peg",
        "ratio_rule", "ratio_missing", "ratio_is_estimated",
        "Process_FlowRate_clean", "Process_FlowRate_missing",
        "Process_Ratio_AqOrg_clean", "Process_Ratio_AqOrg_missing", "Process_Ratio_org_first_flagged",
        "Process_Is_Microfluidic_clean",
        "Process_pH_clean", "Process_pH_missing",
        "set_id", "ion_id", "form_id", "exact_id",
    ]
    rows_out = rows[keep_cols].copy()
    p_rows = os.path.join(out_dir, "rows.csv")
    p_parts = os.path.join(out_dir, "partitions.csv")
    rows_out.to_csv(p_rows, index=False, encoding="utf-8")
    parts1.to_csv(p_parts, index=False, encoding="utf-8")

    # Fold summary (P3)
    p3 = parts1[parts1["protocol"] == "P3"]
    fs_rows = []
    for fidx, (study, g) in enumerate(p3.groupby("partition", sort=True)):
        n_te = int((g["role"] == "test").sum())
        n_va = int((g["role"] == "val").sum())
        n_tr = int((g["role"] == "train").sum())
        n_excl = len(rows) - (n_te + n_va + n_tr)
        sub_te = rows.loc[g[g["role"] == "test"]["row_id"].values]
        fs_rows.append({
            "fold_idx": fidx, "study": study, "n_test": n_te, "n_val": n_va, "n_train": n_tr,
            "n_excl_copy": n_excl, "n_ion_test": int(sub_te["ion_id"].nunique()),
            "n_set_test": int(sub_te["set_id"].nunique()),
            "size_mean_nm": round(float(sub_te["size_nm_clean"].mean()), 2),
            "size_sd_nm": round(float(sub_te["size_nm_clean"].std(ddof=1)), 2),
        })
    fs_df = pd.DataFrame(fs_rows)
    fs_df.to_csv(os.path.join(out_dir, "fold_summary.csv"), index=False)

    # Partition summary
    ps_rows = []
    for (proto, part), g in parts1.groupby(["protocol", "partition"], sort=True):
        ps_rows.append({
            "protocol": proto, "partition": part,
            "n_train": int((g["role"] == "train").sum()),
            "n_val": int((g["role"] == "val").sum()),
            "n_test": int((g["role"] == "test").sum()),
            "n_excluded": len(rows) - len(g),
        })
    ps_df = pd.DataFrame(ps_rows)
    ps_df.to_csv(os.path.join(out_dir, "partition_summary.csv"), index=False)

    # Manifest JSON + Audit MD
    manifest_meta = {
        "version": "v1.1_clean",
        "source_clean_csv": os.path.basename(clean_csv),
        "source_clean_sha256": sha256_file(clean_csv),
        "rows_sha256": sha256_file(p_rows),
        "partitions_sha256": sha256_file(p_parts),
        "n_rows": int(len(rows)),
        "n_studies": int(rows["study"].nunique()),
        "n_held_out_studies": int(len(fs_df)),
        "n_test_rows_p3": int(fs_df["n_test"].sum()),
        "p3_primary_seeds": MODEL_SEEDS,
        "known_and_synthetic_seeds": MODEL_SEEDS[:3],
        "tabular_cols_v1": TABULAR_COLS_V1,
        "protocols": {p: int(parts1[parts1["protocol"] == p]["partition"].nunique()) for p in ["P1", "P2a", "P2b", "P3"]},
        "python": platform.python_version(),
        "rdkit": rdkit.__version__,
    }
    with open(os.path.join(out_dir, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest_meta, f, indent=2, sort_keys=True)

    audit_md = f"""# Manifest v1.1 Audit (Clean Cohort — 2026-11-21)

- **Clean cohort CSV SHA-256:** `{manifest_meta['source_clean_sha256']}`
- **rows.csv SHA-256:** `{manifest_meta['rows_sha256']}`
- **partitions.csv SHA-256:** `{manifest_meta['partitions_sha256']}`
- **Cohort:** {len(rows)} rows, {rows['study'].nunique()} studies, {len(fs_df)} held-out folds (n >= 5; {int(fs_df['n_test'].sum())} test rows, {len(rows)-int(fs_df['n_test'].sum())} train-only rows)
- **Pre-specified seeds:** `{MODEL_SEEDS}` (5 seeds primary from day 1)
- **Unique desalted structures:** ionizable={rows['ion_id'].nunique()}, helper={rows['clean_helper_smiles'].nunique()}, sterol={rows['clean_sterol_smiles'].nunique()}, peg={rows['clean_peg_smiles'].nunique()}, 4-lipid sets={rows['set_id'].nunique()}
- **Eligibility:** P2a-eligible studies={len(elig_p2a)}/36 ({int(rows['elig_p2a'].sum())} rows); P2b-eligible studies={len(elig_p2b)}/36 ({int(rows['elig_p2b'].sum())} rows)
- **P3 copy exclusions:** {int(fs_df['n_excl_copy'].sum())} rows across {int((fs_df['n_excl_copy']>0).sum())} folds
- **Determinism check:** All {sum(manifest_meta['protocols'].values())} partitions built twice and verified identical (OK).
"""
    with open(os.path.join(out_dir, "AUDIT_v1.1.md"), "w", encoding="utf-8") as f:
        f.write(audit_md)
    print(audit_md)


if __name__ == "__main__":
    main()
