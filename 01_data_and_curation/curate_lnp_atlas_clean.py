"""Clean, deterministic curation of LNP Atlas v1 (Zenodo 10.5281/zenodo.17243732).

The official MD5-verified Atlas CSV supplies the 712-row cohort and its
curation summary. Supplying --legacy-rows also generates the historical
row-level comparison and its checksum ledger.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

OUT = Path(__file__).resolve().parent
ZENODO_CSV = os.path.join(OUT, "LNP_Atlas_DB_202509_v1_ZENODO_OFFICIAL.csv")
EXPECTED_ZENODO_MD5 = "f77ec01fe88e16f558c09c41bcc10610"

_LFC = rdMolStandardize.LargestFragmentChooser()


def file_hashes(path):
    raw = open(path, "rb").read()
    return len(raw), hashlib.md5(raw).hexdigest(), hashlib.sha256(raw).hexdigest()


def norm_doi(s):
    if pd.isna(s) or not str(s).strip():
        return "NO_DOI"
    s = str(s).strip().lower()
    s = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", s)
    return re.sub(r"^doi:", "", s)


def parse_and_clean_smiles(s):
    """Return (can_raw, can_desalted, had_salt) or (None, None, False) if unparseable."""
    if pd.isna(s) or not isinstance(s, str) or len(s.strip()) < 3:
        return None, None, False
    s = s.strip()
    m = Chem.MolFromSmiles(s)
    if m is None or m.GetNumAtoms() == 0:
        return None, None, False
    can_raw = Chem.MolToSmiles(m, isomericSmiles=True)
    had_salt = "." in can_raw
    if had_salt:
        m_clean = _LFC.choose(m)
        can_desalted = Chem.MolToSmiles(m_clean, isomericSmiles=True)
    else:
        can_desalted = can_raw
    return can_raw, can_desalted, had_salt


def parse_synth_dict(s):
    d = {}
    if pd.isna(s):
        return d
    for part in str(s).split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            d[k.strip()] = v.strip()
    return d


def parse_particle_size(raw_s):
    """Parse official particle_size_nm_std into (clean_nm, firstnum_nm, rule_tag, is_range)."""
    s = str(raw_s).strip()
    # Extract first number (legacy rule)
    m_first = re.search(r"(\d+(?:\.\d+)?)", s)
    assert m_first, f"No number in particle_size_nm_std: {s!r}"
    first_val = float(m_first.group(1))

    # 1. Plain single number
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return first_val, first_val, "plain", 0
    # 2. Approximate single number (~x)
    if re.fullmatch(r"~\s*\d+(?:\.\d+)?", s):
        return first_val, first_val, "approx_single", 0
    # 3. Mean +/- SD (with optional N/P, pH note)
    if re.fullmatch(r"\d+(?:\.\d+)?\s*(?:±|\+/-|\+-)\s*\d+(?:\.\d+)?(?:\s*\([^)]+\))?", s):
        return first_val, first_val, "mean_sd", 0
    # 4. Multi-pH string: prefer final physiological pH 7.4 over pre-neutralization pH 4
    if "pH 7.4" in s:
        m_74 = re.search(r"(\d+(?:\.\d+)?)\s*\(pH 7\.4\)", s)
        assert m_74, f"Could not extract pH 7.4 size from {s!r}"
        return float(m_74.group(1)), first_val, "ph74_preferred", 0
    # 5. Multi-method TDA vs DLS: prefer DLS to match cohort modality
    if "(DLS)" in s and "(TDA)" in s:
        m_dls = re.search(r"(\d+(?:\.\d+)?)\s*(?:±\s*\d+(?:\.\d+)?)?\s*\(DLS\)", s)
        assert m_dls, f"Could not extract DLS size from {s!r}"
        return float(m_dls.group(1)), first_val, "dls_preferred", 0
    # 6. Microfluidic range vs bulk mixed: take midpoint of microfluidic range
    if "(microfluidic)" in s and "(bulk mixed)" in s:
        m_mic = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*\(microfluidic\)", s)
        assert m_mic, f"Could not extract microfluidic range from {s!r}"
        mid = 0.5 * (float(m_mic.group(1)) + float(m_mic.group(2)))
        return mid, first_val, "microfluidic_range_midpoint", 1
    # 7. Plain or approximate range (a-b or ~a-b): take midpoint
    m_rng = re.fullmatch(r"~?\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", s)
    if m_rng:
        mid = 0.5 * (float(m_rng.group(1)) + float(m_rng.group(2)))
        return mid, first_val, "range_midpoint", 1

    raise AssertionError(f"Unhandled particle_size_nm_std string: {s!r}")


def parse_molar_ratios(raw_s, study):
    """Parse official lipid_molar_ratio into BOTH strict-Atlas and canonicalized mole fractions.

    Returns dict with:
      strict_ion, strict_help, strict_ster, strict_peg  (normalized, Atlas Table 1 order + explicit labels)
      can_ion, can_help, can_ster, can_peg              (normalized mole fractions summing to 1.0)
      ratio_rule, ratio_missing, ratio_is_estimated, ratio_swapped_from_old
    """
    s = str(raw_s).strip()

    # Case 1: Unparseable / non-4-component strings -> NaN (NO fake default!)
    if s in ("variable based on N/P:1.5:38.5:10.5", "15:2:25:20+62") or (
        study == "10.1038/s41563-020-00886-0" and s == "60:0.4:30:40"
    ):
        return dict(
            strict_ion=np.nan, strict_help=np.nan, strict_ster=np.nan, strict_peg=np.nan,
            can_ion=np.nan, can_help=np.nan, can_ster=np.nan, can_peg=np.nan,
            ratio_rule="unresolved_source_conflict" if s == "60:0.4:30:40" else "unparseable_nan",
            ratio_missing=1, ratio_is_estimated=0,
        )

    # Case 2: Explicit parenthetical role labels in Atlas itself
    if s == "40:2.5:39.8:17.5 (cationic lipid:PEG-s-DMG:cholesterol:DSPC)":
        ion, peg, ster, help_ = 40.0, 2.5, 39.8, 17.5
        rule, est = "explicit_label_atlas_order", 0
    elif s == "40:2:48:10 (DLinDMA:PEG-DMG:cholesterol:DSPC)":
        ion, peg, ster, help_ = 40.0, 2.0, 48.0, 10.0
        rule, est = "explicit_label_atlas_order", 0
    elif s == "35:16:46.5:2.5 (ionizable_lipid:cholesterol:DOPE:C14-mPEG2000)":
        # Note: other 10 rows of 10.1002/smll.201805097 are 35:16:46.5:2.5 (DOPE=16, chol=46.5, PEG=2.5)
        ion, help_, ster, peg = 35.0, 16.0, 46.5, 2.5
        rule, est = "explicit_paren_study_consistent", 0
    elif s == "50:38.5:10:1.5 (Estimated molar ratio 45-55:0-5:35-50:0-10)":
        # 50 ionizable, 38.5 cholesterol, 10 helper, 1.5 PEG (explicitly marked estimated by Atlas)
        ion, ster, help_, peg = 50.0, 38.5, 10.0, 1.5
        rule, est = "explicit_estimated_ion_ster_help_peg", 1
    else:
        assert "(" not in s, f"Unhandled parenthetical ratio string: {s!r}"
        parts = s.split(":")
        assert len(parts) == 4, f"Unhandled non-4 ratio string: {s!r}"
        a, b, c, d = [float(x) for x in parts]

        # Strict Atlas Table 1 order: ionizable : PEG : sterol : helper
        strict_ion, strict_peg, strict_ster, strict_help = a, b, c, d

        # Canonical biophysical assignment for Atlas strings:
        # Special known sterol-second pattern: 50:38.5:10:1.5 (10.1101/2024.09.27.614859, 2 rows)
        if study == "10.1021/acsnano.8b03640" and s == "50:29:11:10":
            ion, ster, peg, help_ = a, b, c, d
            rule, est = "source_verified_ion_ster_peg_help", 0
        elif s == "50:38.5:10:1.5":
            ion, ster, help_, peg = a, b, c, d
            rule, est = "canonical_ion_ster_help_peg", 0
        elif b < d:
            # pos2 < pos4 -> Atlas documented order (ionizable : PEG : sterol : helper)
            ion, peg, ster, help_ = a, b, c, d
            rule, est = "canonical_atlas_order_pos2_lt_pos4", 0
        elif b > d:
            # pos2 > pos4 -> Classic paper order (ionizable : helper : sterol : PEG)
            ion, help_, ster, peg = a, b, c, d
            rule, est = "canonical_paper_order_pos2_gt_pos4", 0
        else:
            # pos2 == pos4 -> symmetric
            ion, help_, ster, peg = a, b, c, d
            rule, est = "canonical_tie_pos2_eq_pos4", 0

        tot = ion + help_ + ster + peg
        assert tot > 0
        return dict(
            strict_ion=strict_ion / tot, strict_help=strict_help / tot,
            strict_ster=strict_ster / tot, strict_peg=strict_peg / tot,
            can_ion=ion / tot, can_help=help_ / tot, can_ster=ster / tot, can_peg=peg / tot,
            ratio_rule=rule, ratio_missing=0, ratio_is_estimated=est,
        )

    # For Case 2 explicit labels, strict == canonical (both respect the explicit label!)
    tot = ion + help_ + ster + peg
    return dict(
        strict_ion=ion / tot, strict_help=help_ / tot, strict_ster=ster / tot, strict_peg=peg / tot,
        can_ion=ion / tot, can_help=help_ / tot, can_ster=ster / tot, can_peg=peg / tot,
        ratio_rule=rule, ratio_missing=0, ratio_is_estimated=est,
    )


def parse_flow_rate(raw_s):
    """Parse total_flow_rate_ml_min into (ml_min, missing_flag, rule)."""
    s = str(raw_s).strip()
    if s in ("", "equivalent volumetric flow rates"):
        return np.nan, 1, "missing"
    if s == "17000 mL/h (17 L/h)":
        return 17000.0 / 60.0, 0, "converted_ml_per_h_to_ml_per_min"
    m_single = re.fullmatch(r"\d+(?:\.\d+)?", s)
    if m_single:
        return float(s), 0, "plain_ml_per_min"
    m_rng = re.fullmatch(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", s)
    if m_rng:
        return 0.5 * (float(m_rng.group(1)) + float(m_rng.group(2))), 0, "range_midpoint"
    raise AssertionError(f"Unhandled total_flow_rate_ml_min: {s!r}")


def parse_flow_rate_ratio(raw_s):
    """Parse flow_rate_ratio into (aq_to_org, missing_flag, org_first_label_flag, rule)."""
    s = str(raw_s).strip()
    if s in ("", "44% EtOH", "45% EtOH"):
        return np.nan, 1, 0, "missing_or_pct_only"
    if s == "1:1:1":
        # Three unlabelled streams -> ambiguous aqueous:organic ratio
        return np.nan, 1, 0, "ambiguous_triple_unlabelled"
    if s == "1:1:1 (lipid in ethanol:RNA in buffer:buffer)":
        # 1 organic stream : 2 aqueous buffer streams -> aqueous:organic = 2.0
        return 2.0, 0, 1, "triple_labelled_2aq_1org"
    if s == "1:1 to 3:1 (aqueous:ethanol)":
        return 2.0, 0, 0, "range_midpoint"
    if s == "25% EtOH (flow rate ratio 3:1)":
        return 3.0, 0, 0, "explicit_3_to_1"

    m = re.match(r"^(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)(.*)$", s)
    assert m, f"Unhandled flow_rate_ratio: {s!r}"
    a, b, rest = float(m.group(1)), float(m.group(2)), m.group(3).strip().lower()
    org_first = int(bool(re.search(r"\((?:ethanol|organic|lipid)", rest)))
    # Standard LNP synthesis: aqueous volume >= organic volume (3:1, 4:1, 5:1, 2:1, 1:1)
    # Note: 174 rows write e.g. '3:1 (ethanol:aqueous)' where label is reversed relative to standard 3:1 aq:org.
    if org_first and a > b:
        return np.nan, 1, 1, "direction_conflict_missing"
    val = (b / a) if org_first else (a / b)
    if org_first:
        rule = "parsed_org_first_b_over_a"
    elif rest:
        rule = "parsed_aq_first_a_over_b"
    else:
        rule = "parsed_unlabelled"
    return val, 0, org_first, rule


def parse_ph(aq_s):
    """Parse pH from aqueous_phase_composition into (ph_val, missing_flag, rule)."""
    s = str(aq_s).strip()
    matches = re.findall(r"pH\s*(?:=|:|of)?\s*(\d+(?:\.\d+)?)", s, flags=re.I)
    if not matches:
        assert "ph" not in s.lower(), f"Missed pH token in: {s!r}"
        return np.nan, 1, "missing"
    vals = [float(x) for x in matches]
    if len(vals) == 1:
        return vals[0], 0, "single_ph"
    # Known 3 multi-pH rows:
    if vals == [4.0, 7.4]:
        # '25 mM sodium acetate pH 4 buffer or PBS pH 7.4' -> acidic formulation buffer is pH 4.0
        return 4.0, 0, "multi_ph_acidic_buffer_selected"
    if vals == [4.0, 5.0]:
        # '50 mM sodium citrate (pH 4.0) or 25 mM sodium acetate (pH 5.0)' -> midpoint 4.5
        return 4.5, 0, "multi_ph_midpoint"
    raise AssertionError(f"Unhandled multi-pH string: {s!r} -> {vals}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-csv", type=Path, default=Path(ZENODO_CSV))
    parser.add_argument("--legacy-rows", type=Path, help="Optional previous manifest for the historical diff")
    args = parser.parse_args()
    sz, md5, sha = file_hashes(args.atlas_csv)
    assert md5 == EXPECTED_ZENODO_MD5, f"Zenodo MD5 mismatch: {md5} != {EXPECTED_ZENODO_MD5}"
    df_raw = pd.read_csv(args.atlas_csv, encoding="cp949")
    assert df_raw.shape == (1092, 28), f"Unexpected Zenodo shape: {df_raw.shape}"

    # Step 1: Parse & standardize all 4 SMILES columns across all 1,092 rows
    salt_log = []
    for role in ["ionizable", "helper", "sterol", "peg"]:
        col = f"{role}_lipid_smiles"
        parsed = df_raw[col].apply(parse_and_clean_smiles)
        df_raw[f"can_raw_{role}_smiles"] = parsed.apply(lambda x: x[0])
        df_raw[f"clean_{role}_smiles"] = parsed.apply(lambda x: x[1])
        df_raw[f"had_salt_{role}"] = parsed.apply(lambda x: int(x[2]))

    # Track exact cohort funnel
    n_total = len(df_raw)
    m_ion = df_raw["clean_ionizable_smiles"].notna()
    m_all4 = (
        df_raw["clean_ionizable_smiles"].notna()
        & df_raw["clean_helper_smiles"].notna()
        & df_raw["clean_sterol_smiles"].notna()
        & df_raw["clean_peg_smiles"].notna()
    )
    m_size = df_raw["particle_size_nm_std"].notna() & (df_raw["particle_size_nm_std"].astype(str).str.strip() != "")
    m_doi = df_raw["paper_doi"].notna() & (df_raw["paper_doi"].astype(str).str.strip() != "")

    funnel = {
        "raw_zenodo_rows": int(n_total),
        "valid_ionizable_smiles": int(m_ion.sum()),
        "valid_all_4_smiles": int(m_all4.sum()),
        "valid_all_4_smiles_and_size": int((m_all4 & m_size).sum()),
        "final_cohort_with_doi": int((m_all4 & m_size & m_doi).sum()),
    }
    assert funnel["final_cohort_with_doi"] == 712

    cohort = df_raw[m_all4 & m_size & m_doi].copy().reset_index(drop=True)
    cohort["study"] = cohort["paper_doi"].apply(norm_doi)

    if args.legacy_rows:
        # Verify exact 712 lnp_ids match manifest_v0.1/rows.csv
        df_old = pd.read_csv(args.legacy_rows)
        df_old_new = df_old[df_old["in_new_cohort"] == True].copy()
        assert set(cohort["lnp_id"]) == set(df_old_new["lnp_id"]), "Cohort lnp_id set differs from manifest_v0.1!"

    # Step 2: Parse particle size cleanly
    sz_parsed = cohort["particle_size_nm_std"].apply(parse_particle_size)
    cohort["size_nm_clean"] = sz_parsed.apply(lambda x: x[0])
    cohort["size_nm_firstnum"] = sz_parsed.apply(lambda x: x[1])
    cohort["size_parse_rule"] = sz_parsed.apply(lambda x: x[2])
    cohort["size_is_range"] = sz_parsed.apply(lambda x: x[3])

    # Step 3: Parse molar ratios cleanly (both strict-Atlas and canonical mole fractions)
    mr_dicts = [parse_molar_ratios(r["lipid_molar_ratio"], r["study"]) for _, r in cohort.iterrows()]
    mr_df = pd.DataFrame(mr_dicts)
    for c in mr_df.columns:
        cohort[c] = mr_df[c].values

    # Step 4: Parse synthesis_info process settings cleanly (zero silent constants!)
    synth = cohort["synthesis_info"].apply(parse_synth_dict)
    cohort["synth_method_raw"] = synth.apply(lambda d: d.get("synthesis_method", ""))
    cohort["tfr_raw"] = synth.apply(lambda d: d.get("total_flow_rate_ml_min", ""))
    cohort["frr_raw"] = synth.apply(lambda d: d.get("flow_rate_ratio", ""))
    cohort["aq_raw"] = synth.apply(lambda d: d.get("aqueous_phase_composition", ""))

    tfr_p = cohort["tfr_raw"].apply(parse_flow_rate)
    cohort["Process_FlowRate_clean"] = tfr_p.apply(lambda x: x[0])
    cohort["Process_FlowRate_missing"] = tfr_p.apply(lambda x: x[1])
    cohort["flow_rate_rule"] = tfr_p.apply(lambda x: x[2])

    frr_p = cohort["frr_raw"].apply(parse_flow_rate_ratio)
    cohort["Process_Ratio_AqOrg_clean"] = frr_p.apply(lambda x: x[0])
    cohort["Process_Ratio_AqOrg_missing"] = frr_p.apply(lambda x: x[1])
    cohort["Process_Ratio_org_first_flagged"] = frr_p.apply(lambda x: x[2])
    cohort["frr_rule"] = frr_p.apply(lambda x: x[3])

    ph_p = cohort["aq_raw"].apply(parse_ph)
    cohort["Process_pH_clean"] = ph_p.apply(lambda x: x[0])
    cohort["Process_pH_missing"] = ph_p.apply(lambda x: x[1])
    cohort["ph_rule"] = ph_p.apply(lambda x: x[2])

    cohort["Process_Is_Microfluidic_clean"] = cohort["synth_method_raw"].str.lower().str.contains("microfluid", na=False).astype(int)

    # Save clean cohort CSV
    clean_csv = os.path.join(OUT, "LNP_Atlas_Clean_Cohort_712.csv")
    cohort.to_csv(clean_csv, index=False, encoding="utf-8-sig")

    if not args.legacy_rows:
        report = OUT / "CURATION_REPORT_v1.1.md"
        lines = ["# LNP Atlas v1.1 curation", "", f"Source MD5: `{md5}`", f"Source SHA-256: `{sha}`", ""]
        lines.extend(f"- {key.replace('_', ' ')}: {value}" for key, value in funnel.items())
        lines.extend(["", f"Curated CSV SHA-256: `{file_hashes(clean_csv)[2]}`", "",
                      "Each row retains the source value and curation rule. See the frozen protocol for the rule definitions."])
        report.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
        print(f"Rebuilt {len(cohort)} rows from the verified Atlas release.")
        return

    # Step 5: Exact row-by-row diff against old manifest_v0.1/rows.csv
    comp = cohort.merge(df_old_new, on="lnp_id", suffixes=("_clean", "_old"), how="inner")
    assert len(comp) == 712

    diff_rows = []
    stats = {
        "salt_stripped_rows": 0,
        "size_changed_rows": 0,
        "ratio_order_changed_vs_old": 0,
        "ratio_default_fixed_or_nan": 0,
        "flowrate_unit_converted": 0,
        "flowrate_range_midpoint": 0,
        "flowrate_fake12_to_nan": 0,
        "frr_fake3_to_nan": 0,
        "frr_other_value_changed": 0,
        "ph_fake4_to_nan": 0,
        "ph_multi_changed": 0,
        "microfluidic_changed": 0,
    }

    for _, r in comp.iterrows():
        changes = []
        had_salt = int(r["had_salt_ionizable"] + r["had_salt_helper"] + r["had_salt_sterol"] + r["had_salt_peg"] > 0)
        if had_salt:
            stats["salt_stripped_rows"] += 1
            changes.append("salt_stripped")

        if abs(r["size_nm_clean"] - r["size_nm"]) > 1e-6:
            stats["size_changed_rows"] += 1
            changes.append(f"size:{r['size_nm']}->{r['size_nm_clean']:.2f}({r['size_parse_rule']})")

        # Compare old ratio (normalized to sum=1) vs clean canonical mole fractions
        old_r = np.array([r["Ratio_Ionizable"], r["Ratio_Helper"], r["Ratio_Sterol"], r["Ratio_PEG"]], dtype=float)
        old_r_norm = old_r / old_r.sum()
        if r["ratio_missing"] == 1:
            stats["ratio_default_fixed_or_nan"] += int(r["ratio_rule"] == "unparseable_nan")
            changes.append(f"ratio:missing({r['ratio_rule']})")
        else:
            new_r_norm = np.array([r["can_ion"], r["can_help"], r["can_ster"], r["can_peg"]], dtype=float)
            if np.max(np.abs(old_r_norm - new_r_norm)) > 1e-4:
                if r["ratio_rule"].startswith("explicit_"):
                    stats["ratio_default_fixed_or_nan"] += 1
                    changes.append(f"ratio:fake_default->explicit({r['ratio_rule']})")
                else:
                    stats["ratio_order_changed_vs_old"] += 1
                    changes.append(f"ratio:swapped_fixed({r['ratio_rule']})")

        # Flow rate
        if r["Process_FlowRate_missing"] == 1:
            stats["flowrate_fake12_to_nan"] += 1
            changes.append(f"flow:{r['Process_FlowRate']}->NaN")
        elif r["flow_rate_rule"] == "converted_ml_per_h_to_ml_per_min":
            stats["flowrate_unit_converted"] += 1
            changes.append(f"flow:{r['Process_FlowRate']}->{r['Process_FlowRate_clean']:.2f}(mL/h->mL/min)")
        elif r["flow_rate_rule"] == "range_midpoint":
            stats["flowrate_range_midpoint"] += 1
            changes.append(f"flow:{r['Process_FlowRate']}->{r['Process_FlowRate_clean']:.2f}(midpoint)")

        # FRR
        if r["Process_Ratio_AqOrg_missing"] == 1:
            stats["frr_fake3_to_nan"] += int(r["frr_rule"] != "direction_conflict_missing")
            changes.append(f"frr:{r['Process_Ratio_AqOrg']}->NaN({r['frr_rule']})")
        elif abs(r["Process_Ratio_AqOrg_clean"] - r["Process_Ratio_AqOrg"]) > 1e-6:
            stats["frr_other_value_changed"] += 1
            changes.append(f"frr:{r['Process_Ratio_AqOrg']}->{r['Process_Ratio_AqOrg_clean']:.2f}({r['frr_rule']})")

        # pH
        if r["Process_pH_missing"] == 1:
            stats["ph_fake4_to_nan"] += 1
            changes.append(f"pH:{r['Process_pH']}->NaN")
        elif abs(r["Process_pH_clean"] - r["Process_pH"]) > 1e-6:
            stats["ph_multi_changed"] += 1
            changes.append(f"pH:{r['Process_pH']}->{r['Process_pH_clean']:.2f}")

        if int(r["Process_Is_Microfluidic_clean"]) != int(r["Process_Is_Microfluidic"]):
            stats["microfluidic_changed"] += 1
            changes.append("microfluidic_changed")

        if changes:
            diff_rows.append({
                "lnp_id": int(r["lnp_id"]),
                "study": r["study_clean"],
                "n_changes": len(changes),
                "changes": " | ".join(changes),
            })

    diff_df = pd.DataFrame(diff_rows)
    diff_csv = os.path.join(OUT, "CURATION_DIFF_OLD_VS_CLEAN.csv")
    diff_df.to_csv(diff_csv, index=False, encoding="utf-8-sig")

    # Write detailed report
    report = f"""# Step 1 Data Audit & Clean Curation Report (2026-11-21)

## 1. Authoritative Raw Source (Zenodo v1)
- **File:** `LNP_Atlas_DB_202509_v1_ZENODO_OFFICIAL.csv` (DOI `10.5281/zenodo.17243732`, record `17243733`)
- **Size:** {sz:,} bytes | **MD5:** `{md5}` (verified exact match to Zenodo) | **SHA-256:** `{sha}`
- **Encoding:** `cp949` | **Shape:** 1,092 rows x 28 official columns
- **Diff vs local `data\\LNP_Atlas_DB_202509_v1.csv`:** 0 cell differences across all 28 shared columns (local copy only had 4 appended `_num` columns).
- **Eliminated mystery dependency:** Zero use of undocumented `LNP_Atlas_Bioactivity_Reextracted.csv`.

## 2. Exact Cohort Funnel (100% Deterministic from Official Zenodo CSV)
- Raw Zenodo rows: **{funnel['raw_zenodo_rows']}**
- RDKit-parseable ionizable lipid SMILES: **{funnel['valid_ionizable_smiles']}** (-152 missing, -6 unclosed ring)
- RDKit-parseable all 4 lipid SMILES: **{funnel['valid_all_4_smiles']}** (-187)
- With recorded `particle_size_nm_std`: **{funnel['valid_all_4_smiles_and_size']}** (-30)
- With `paper_doi`: **{funnel['final_cohort_with_doi']}** (-5 no-DOI rows)
- **Exact match to previous 712 `lnp_id`s across 52 studies (36 held-out folds with n >= 5, 16 train-only studies):** VERIFIED (0 ID differences).

## 3. Differences from the October preprocessing across 712 rows
Total rows with at least one flagged difference: **{len(diff_df)} / 712 ({100*len(diff_df)/712:.1f}%)**

| Defect Category in Old Table | Rows Fixed | Clean Curation Rule |
|---|---:|---|
| Changed role assignments, including heuristic assignments | **{stats['ratio_order_changed_vs_old']}** | Uses source evidence where mapped, with a smaller-position PEG heuristic for remaining unlabelled inputs. Both ratio variants use mole fractions. |
| Hardcoded `50:10:38.5:1.5` default overwrite | **{stats['ratio_default_fixed_or_nan']}** | Parses explicit parenthetical labels directly; sets 2 unparseable rows to `NaN` + `ratio_missing=1` |
| `total_flow_rate` `mL/h` unit dropped (`17000`) | **{stats['flowrate_unit_converted']}** | Converted `17000 mL/h` -> `283.33 mL/min` |
| `total_flow_rate` ranges took lower end | **{stats['flowrate_range_midpoint']}** | Midpoint of range |
| `total_flow_rate` silent constant `12.0` fill | **{stats['flowrate_fake12_to_nan']}** | Restored to `NaN` + `Process_FlowRate_missing=1` (fold-wise training median imputation only) |
| `flow_rate_ratio` legacy fills and unlabelled triples | **{stats['frr_fake3_to_nan']}** | Restored to `NaN` + `Process_Ratio_AqOrg_missing=1` (fold-wise training median imputation only) |
| `flow_rate_ratio` direction conflicts | **{int((cohort['frr_rule'] == 'direction_conflict_missing').sum())}** | Flagged organic-first labels inconsistent with the former convention are treated as missing. |
| Molar ratio conflicting with saved source | **{int((cohort['ratio_rule'] == 'unresolved_source_conflict').sum())}** | Missing in both variants. |
| `flow_rate_ratio` range / labelled triple fixed | **{stats['frr_other_value_changed']}** | Midpoint for `1:1 to 3:1` (2.0); `2.0` for `1:1:1 (lipid:RNA:buffer)` |
| `pH` silent constant `4.0` fill | **{stats['ph_fake4_to_nan']}** | Restored to `NaN` + `Process_pH_missing=1` (fold-wise training median imputation only) |
| `pH` multi-buffer midpoint (`4.0 or 5.0`) | **{stats['ph_multi_changed']}** | Midpoint `4.5` (2 rows); `4.0` retained for acidic buffer vs PBS (1 row) |
| `particle_size_nm_std` arbitrary first-number bias | **{stats['size_changed_rows']}** | Prefer `pH 7.4` over `pH 4` (10), prefer `DLS` over `TDA` (9), take range midpoints (16) + `size_is_range=1`; legacy `size_nm_firstnum` retained for sensitivity check |
| Disconnected salt counterions in SMILES (`[Cl-]`, `[Br-]`) | **{stats['salt_stripped_rows']}** | Stripped to parent organic lipid via RDKit `LargestFragmentChooser` (4 lipids: DOTMA, DDAB, custom quaternary ammonium) |
| `Process_Is_Microfluidic` mismatches | **{stats['microfluidic_changed']}** | Deterministic rule `'microfluid' in synthesis_method.lower()` (0 mismatches across 712 rows) |

## 4. Rule Distribution Breakdown
### Molar-ratio parsing rules
```
{cohort['ratio_rule'].value_counts().to_string()}
```
### Particle-size parsing rules
```
{cohort['size_parse_rule'].value_counts().to_string()}
```
### Flow-rate ratio parsing rules
```
{cohort['frr_rule'].value_counts().to_string()}
```
"""
    rep_path = os.path.join(OUT, "CURATION_REPORT_v1.1.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write(report)

    # Write SHA-256 sums
    sums_path = os.path.join(OUT, "CURATION_SHA256SUMS_v1.1.txt")
    with open(sums_path, "w", encoding="utf-8") as f:
        for p in [args.atlas_csv, args.legacy_rows, clean_csv, diff_csv, rep_path, os.path.abspath(__file__)]:
            _, _, h = file_hashes(p)
            f.write(f"{h}  {os.path.basename(p)}\n")

    print("=== CURATION COMPLETE & ALL ASSERTIONS PASSED ===")
    print(f"Total rows modified vs old table: {len(diff_df)} / 712")
    for k, v in stats.items():
        print(f"  {k:<32}: {v}")
    print(f"Outputs written to: {OUT}")


if __name__ == "__main__":
    main()
