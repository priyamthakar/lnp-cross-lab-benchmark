"""Build publication-grade Clean v1.2 Figures (Figures 1-4) from verified JSON ledgers.

Generates publication-ready Figures 1-4 from verified Clean v1.2 metric ledgers:
  - Figure 1: Unified z-target P3 comparison including interpretable single-variable rules
    (-PEG%), ablated linear/GAM/low-dim chemical Ridge models, neural arms, trees, and
    z-target parity Nearest-Analog (no raw-nm mixing!), with L1-cluster 95% CIs & concordant p.
  - Figure 2: Like-for-like pooled P1->P2a->P2b->P3 ladder (showing honest pooled drops),
    complete NSE study-embedding ablation across all 4 splits, and Tab-12-Ridge learning curve.
  - Figure 3: Robust raw-size metrics (pooled log10 RMSE & nm MAE vs constant baseline, L1 CIs),
    regularized k-shot calibration (nested LOO ridge vs support mean/median), and decision-analytic
    ranking (Top-1 with L1 CIs + enrichment + 60-100 nm target-window zero-shot failure).
  - Figure 4: Harmonized modality & source-verified ratio-audit stratification, study-level
    role-flip noise curve + curation sensitivities, and D7 attention diff (explicitly annotating
    null ionizable column +0.016 AND positive PEG column +0.103).

Exports 600 DPI PNG + vector PDF + SVG to v1.2_optionA/figures/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parents[2]
DER111 = REPO_ROOT / "04_predictions_and_metrics"
V12 = REPO_ROOT / "04_predictions_and_metrics"
FIG_DIR = Path(os.environ.get("LNP_FIG_OUT_DIR", str(REPO_ROOT / "reproduced_figures")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_VERM = "#D55E00"
C_ORANGE = "#E69F00"
C_TEAL = "#009E73"
C_PURP = "#7A5195"
C_GREY = "#595959"
C_INK = "#111111"


def apply_theme() -> None:
    sns.set_theme(
        style="ticks",
        context="paper",
        font="Arial",
        rc={
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.6,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.default": "regular",
        },
    )


def save_pub(fig: plt.Figure, name: str) -> None:
    png_path = FIG_DIR / f"{name}.png"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight", facecolor="white")
    # Also export 500 DPI RGB TIFF (LZW compressed) meeting Elsevier >=500 DPI combination-art guidance
    from PIL import Image
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(FIG_DIR / f"{name}_500dpi.tif", format="TIFF", compression="tiff_lzw", dpi=(500, 500))
    plt.close(fig)
    print(f"Wrote {name} (+ 500 DPI TIFF)", flush=True)


def build_fig1(opt: dict, v2: dict) -> None:
    """Figure 1: P3 unseen-publication performance across all model classes + L1-cluster paired contrasts."""
    arms = opt["cluster_inference"]["arm_summaries"]
    contr = opt["cluster_inference"]["contrasts_vs_G0c"]

    C_LOWTREE = "#B45309"  # warm amber-brown for matched low-dim trees (12 / 56 feats)
    spec = [
        ("Tab-12-SplineGAM-Ridge", "Tab-12 Spline GAM", "Tabular / Rule", C_TEAL),
        ("A1", "A1 (4-GIN, Attn off)", "Neural (Graph/MLP)", C_BLUE),
        ("B1", "B1 (GCN backbone)", "Neural (Graph/MLP)", C_BLUE),
        ("B2", "B2 (GraphSAGE backbone)", "Neural (Graph/MLP)", C_BLUE),
        ("E1", "E1 (Bond-aware GINE)", "Neural (Graph/MLP)", C_BLUE),
        ("A4", "A4 (Flat ECFP4 + Tab MLP)", "Neural (Graph/MLP)", C_BLUE),
        ("Chem-Desc44-Tab12-Ridge", "Chem-Desc44 + Tab12 Ridge", "Low-Dim Chem Linear", C_PURP),
        ("G0c", "G0c (Ref. 4-GIN + Attn)", "Reference GNN", C_VERM),
        ("B5", "B5 (4×3-layer GIN + MLP mixer)", "Neural (Graph/MLP)", C_BLUE),
        ("A2", "A2 (Shared GIN encoder)", "Neural (Graph/MLP)", C_BLUE),
        ("NSE", "NSE (No study embedding)", "Neural (Graph/MLP)", C_BLUE),
        ("C1", "C1 (Lipid-ID one-hot MLP)", "Neural (Graph/MLP)", C_BLUE),
        ("Tab-12-ElasticNet", "Tab-12 ElasticNet", "Tabular / Rule", C_TEAL),
        ("A3", "A3 (4-ECFP4 + Attn)", "Neural (Graph/MLP)", C_BLUE),
        ("C2", "C2 (Tab-12 + Study Emb. MLP)", "Tabular / Rule", C_TEAL),
        ("Tab-12-Ridge", "Tab-12 Ridge (nested CV)", "Tabular / Rule", C_TEAL),
        ("Tab12-RF-nst", "Tab12-RF-nst (12 feats)", "Low-Dim Tree", C_LOWTREE),
        ("T1-XGB-nst", "T1-XGB-nst (4,152 feats)", "High-Dim Tree", C_ORANGE),
        ("Tab-RatioOnly-Ridge", "Ratio-Only Ridge (4 feats)", "Tabular / Rule", C_TEAL),
        ("Tab12-XGB-nst", "Tab12-XGB-nst (12 feats)", "Low-Dim Tree", C_LOWTREE),
        ("Rule-NegPEG", "Rule: -PEG mol% (0 params)", "Zero-Train Rule", "#166534"),
        ("Desc44-Tab12-LGB-nst", "Desc44+Tab12-LGB-nst (56)", "Low-Dim Tree", C_LOWTREE),
        ("T1-LGB-nst", "T1-LGB-nst (4,152 feats)", "High-Dim Tree", C_ORANGE),
        ("T1-RF-nst", "T1-RF-nst (4,152 feats)", "High-Dim Tree", C_ORANGE),
        ("T1-LGB-def", "T1-LGB-def (4,152 feats)", "High-Dim Tree", C_ORANGE),
        ("Nearest-Analog-z", "Nearest-Analog (z-target)", "Retrieval", C_GREY),
        ("Tab-MissingOnly-Ridge", "Missingness-Only Ridge (4)", "Tabular / Rule", C_GREY),
        ("Tab-ProcessOnly-Ridge", "Process-Only Ridge (4)", "Tabular / Rule", C_GREY),
    ]
    # Sort dynamically by exact mean_rho_36 descending so ordering always matches the verified ledger
    spec.sort(key=lambda s: arms[s[0]]["mean_rho_36"], reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 7.1), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.44})

    y_pos = np.arange(len(spec))[::-1]
    for y, (key, label, grp, col) in zip(y_pos, spec):
        r = arms[key]
        m, lo, hi = r["mean_rho_36"], r["L1_cluster_ci95"][0], r["L1_cluster_ci95"][1]
        ax1.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col,
                     elinewidth=1.3, capsize=2.2, markersize=4.6 if key != "G0c" else 5.8,
                     markeredgecolor="white" if key != "G0c" else C_INK, markeredgewidth=0.6)
        ax1.text(hi + 0.012, y, f"{m:+.3f}", va="center", ha="left", fontsize=6.5,
                 fontweight="bold" if key in ("G0c", "Tab-12-SplineGAM-Ridge", "Rule-NegPEG", "Chem-Desc44-Tab12-Ridge", "Tab12-RF-nst") else "normal")

    ax1.axvline(0.0, color="#666666", lw=0.8, ls="--")
    ax1.axvline(arms["G0c"]["mean_rho_36"], color=C_VERM, lw=0.8, ls=":", alpha=0.75)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([s[1] for s in spec], fontsize=6.8)
    ax1.set_xlabel("Unseen-Publication (P3) Equal-Weight Mean Spearman ρ (95% L1-Cluster CI)")
    ax1.set_title("(a) P3 Performance Across All Model Classes (Matched z-Target Scale)", loc="left")
    ax1.set_xlim(-0.14, 0.53)
    ax1.grid(axis="x", alpha=0.4)
    sns.despine(ax=ax1)

    # Panel b: Key paired contrasts (G0c minus comparator) with unified L1-cluster CI & p_boot
    c_spec = [
        ("A1", "G0c − A1 (Attn off)"),
        ("Tab-12-SplineGAM-Ridge", "G0c − Tab-12 Spline GAM"),
        ("Chem-Desc44-Tab12-Ridge", "G0c − Chem-Desc44 Ridge"),
        ("A2", "G0c − A2 (Shared GIN)"),
        ("NSE", "G0c − NSE (No study emb.)"),
        ("C1", "G0c − C1 (Lipid-ID MLP)"),
        ("A3", "G0c − A3 (4-ECFP4+Attn)"),
        ("C2", "G0c − C2 (Tab-12 + Study Emb.)"),
        ("Tab-12-Ridge", "G0c − Tab-12 Ridge"),
        ("Tab12-RF-nst", "G0c − Tab12-RF-nst (12)"),
        ("T1-XGB-nst", "G0c − T1-XGB-nst (4,152)"),
        ("Tab-RatioOnly-Ridge", "G0c − Ratio-Only Ridge"),
        ("Rule-NegPEG", "G0c − Rule (-PEG mol%)"),
        ("T1-LGB-nst", "G0c − T1-LGB-nst (4,152)"),
        ("T1-RF-nst", "G0c − T1-RF-nst (4,152)"),
        ("T1-LGB-def", "G0c − T1-LGB-def (4,152)"),
        ("Nearest-Analog-z", "G0c − Nearest-Analog (z)"),
        ("S_NORATIO", "G0c − S_NORATIO"),
        ("S_STRICT", "G0c − S_STRICT"),
    ]
    yc = np.arange(len(c_spec))[::-1]
    for y, (key, label) in zip(yc, c_spec):
        c = contr[key]
        d, lo, hi, p = c["diff_mean_36"], c["L1_cluster_ci95"][0], c["L1_cluster_ci95"][1], c["L1_cluster_p"]
        sig = (lo > 0) or (hi < 0)
        col = C_VERM if (sig and d > 0) else (C_TEAL if (sig and d < 0) else C_GREY)
        ax2.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="s" if sig else "o", color=col,
                     ecolor=col, elinewidth=1.35, capsize=2.4, markersize=4.8)
        p_txt = f"p={p:.3f}" if p >= 0.001 else "p<0.001"
        ax2.text(hi + 0.012, y, f"{d:+.3f} ({p_txt})", va="center", ha="left", fontsize=6.4,
                 fontweight="bold" if sig else "normal", color=C_INK if sig else "#444444")

    ax2.axvline(0.0, color=C_INK, lw=0.9, ls="--")
    ax2.axvspan(-0.05, 0.05, color="#E2E8F0", alpha=0.45, zorder=0, label="±0.05 precision reference")
    ax2.set_yticks(yc)
    ax2.set_yticklabels([s[1] for s in c_spec], fontsize=7.0)
    ax2.set_xlabel("Paired Δρ (G0c − Comparator; 95% L1-Cluster CI, unadjusted)")
    ax2.set_title("(b) Exploratory Paired Contrasts (Frozen Holm A1 p=0.475)", loc="left")
    ax2.set_xlim(-0.22, 0.45)
    ax2.grid(axis="x", alpha=0.4)
    sns.despine(ax=ax2)

    save_pub(fig, "Figure_1_P3_Comparison_v1.2")


def build_fig2(opt: dict) -> None:
    """Figure 2: Like-for-like pooled split ladder, complete NSE ablation, and training-study learning curve."""
    lad = opt["nse_and_ladder"]["ladder"]
    nse = opt["nse_and_ladder"]["nse_ablation"]
    lc = opt["learning_curve"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.6, 3.6), gridspec_kw={"wspace": 0.30})

    # Panel a: Like-for-like POOLED ladder across P1 -> P2a -> P2b -> P3
    protos = ["P1", "P2a", "P2b", "P3"]
    x = np.arange(len(protos))
    arms_plot = [
        ("G0c", "G0c (4-GIN+Attn)", C_VERM, "-o"),
        ("A1", "A1 (Attn off)", C_BLUE, "-s"),
        ("NSE", "NSE (No study emb.)", C_PURP, "--^"),
        ("T1-XGB-nst", "T1-XGB-nst", C_ORANGE, "-D"),
        ("T1-LGB-def", "T1-LGB-def", C_GREY, ":v"),
    ]
    for arm, lbl, col, sty in arms_plot:
        ys, ylo, yhi = [], [], []
        for p in protos:
            if p == "P3":
                r = lad[p][arm]
                ys.append(r["pooled_rho"])
                ylo.append(r["pooled_rho"] - r["pooled_L1_ci95"][0])
                yhi.append(r["pooled_L1_ci95"][1] - r["pooled_rho"])
            else:
                r = lad[p][arm]
                ys.append(r["mean_partition_rho"])
                ylo.append(r["mean_partition_rho"] - r["ci95"][0])
                yhi.append(r["ci95"][1] - r["mean_partition_rho"])
        ax1.plot(x, ys, sty, color=col, lw=1.5, markersize=4.8, label=lbl)
    ax1.axhline(0.0, color="#888888", lw=0.7, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["P1\nRandom", "P2a\nNew 4-Lipid", "P2b\nNew Ion.", "P3\nUnseen Pub.\n(Pooled)"])
    ax1.set_ylabel("Spearman ρ (Partition Mean P1–P2b; Pooled P3)")
    ax1.set_title("(a) Generalization Across Split Protocols", loc="left")
    ax1.set_ylim(0.0, 0.45)
    ax1.legend(frameon=False, loc="lower left", fontsize=6.3)
    ax1.grid(axis="y", alpha=0.4)
    sns.despine(ax=ax1)

    # Panel b: Complete NSE study-embedding ablation across all 4 protocols (pooled P1-P3 + separated P3 fold mean)
    xp = np.arange(5)
    w = 0.34
    g_vals = [nse["P1"]["G0c"], nse["P2a"]["G0c"], nse["P2b"]["G0c"], lad["P3"]["G0c"]["pooled_rho"], nse["P3"]["G0c"]]
    n_vals = [nse["P1"]["NSE"], nse["P2a"]["NSE"], nse["P2b"]["NSE"], lad["P3"]["NSE"]["pooled_rho"], nse["P3"]["NSE"]]
    d_vals = [
        nse["P1"]["diff_G0c_minus_NSE"],
        nse["P2a"]["diff_G0c_minus_NSE"],
        nse["P2b"]["diff_G0c_minus_NSE"],
        lad["P3"]["G0c"]["pooled_rho"] - lad["P3"]["NSE"]["pooled_rho"],
        nse["P3"]["diff_G0c_minus_NSE"],
    ]
    ax2.bar(xp - w / 2, g_vals, width=w, color=C_VERM, label="G0c (with study emb.)")
    ax2.bar(xp + w / 2, n_vals, width=w, color=C_PURP, label="NSE (no study emb.)")
    for i, d in enumerate(d_vals):
        top = max(g_vals[i], n_vals[i])
        ax2.text(i, top + 0.013, f"Δ={d:+.3f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold")
    ax2.axvline(3.5, color="#666666", lw=0.85, ls="--", alpha=0.8, zorder=1)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(["P1", "P2a", "P2b", "P3\n(Pooled)", "P3\n(Fold Mean)"], fontsize=6.8)
    ax2.set_ylabel("Spearman ρ (z-target)")
    ax2.set_title("(b) Study-Embedding Ablation (G0c vs. NSE)", loc="left")
    ax2.set_ylim(0.0, 0.43)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="none", loc="upper right", fontsize=6.0)
    ax2.grid(axis="y", alpha=0.4)
    sns.despine(ax=ax2)

    # Panel c: Training-study learning curve (Tab-12-Ridge & Tab-RatioOnly-Ridge)
    ks = [r["k_train_studies"] for r in lc]
    r12 = [r["Tab12_Ridge_mean_rho"] for r in lc]
    rr = [r["TabRatio_Ridge_mean_rho"] for r in lc]
    ax3.plot(ks, r12, "-o", color=C_TEAL, lw=1.7, markersize=5.0, label="Tab-12 Ridge (fixed α=10)")
    ax3.plot(ks, rr, "--s", color=C_BLUE, lw=1.4, markersize=4.5, label="Ratio-Only Ridge (fixed α=10)")
    g0c_m = opt["cluster_inference"]["arm_summaries"]["G0c"]["mean_rho_36"]
    ax3.axhline(g0c_m, color=C_VERM, ls=":", lw=1.0, label=f"G0c (full train, {g0c_m:+.3f})")
    ax3.set_xlabel("Number of Training Publications (k)")
    ax3.set_ylabel("P3 Mean Fold Spearman ρ")
    ax3.set_title("(c) Training-Publication Learning Curve", loc="left")
    ax3.set_ylim(0.08, 0.31)
    ax3.legend(frameon=False, loc="lower right", fontsize=6.4)
    ax3.grid(alpha=0.4)
    sns.despine(ax=ax3)

    save_pub(fig, "Figure_2_Ladder_NSE_Learning_v1.2")


def build_fig3(opt: dict) -> None:
    """Figure 3: Robust raw-size errors, regularized k-shot calibration, and decision-analytic ranking + target-window failure."""
    raw = opt["raw_size_and_kshot"]["raw_size_summary"]
    ks = opt["raw_size_and_kshot"]["kshot_regularized_audit"]["arms"]
    rk = opt["decision_ranking_and_samechem"]["decision_ranking"]
    win = opt["decision_ranking_and_samechem"]["target_window_screening"]["window_60_100nm"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 3.8), gridspec_kw={"wspace": 0.33})

    # Panel a: Robust Raw-Size Pooled MAE (nm) across all 6 raw arms vs geometric train-mean baseline
    raw_arms = [
        ("GR", "GR (4-GIN raw)", C_VERM),
        ("TR-RF-def", "TR-RF-def", "#B45309"),
        ("TR-RF-nst", "TR-RF-nst", C_ORANGE),
        ("TR-LGB-def", "TR-LGB-def", C_SKY),
        ("TR-LGB-nst", "TR-LGB-nst", C_BLUE),
        ("Tab-12-Ridge-Raw", "Tab-12 Ridge", C_TEAL),
    ]
    base_mae = raw["GR"]["baseline_pooled_nm_mae"]
    ya = np.arange(len(raw_arms))[::-1]
    for y, (k, lbl, col) in zip(ya, raw_arms):
        m = raw[k]["pooled_nm_mae"]
        lo, hi = raw[k]["pooled_nm_mae_L1_ci95"]
        ax1.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=2.5, markersize=5.2)
        ax1.text(hi + 0.8, y, f"{m:.1f} nm", va="center", ha="left", fontsize=6.6)
    ax1.axvline(base_mae, color=C_INK, lw=1.1, ls="--", label=f"Geom. train-mean baseline\n(MAE = {base_mae:.1f} nm)")
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[1] for r in raw_arms])
    ax1.set_xlabel("Pooled P3 MAE (nm; 95% L1-Cluster CI)")
    ax1.set_title("(a) Zero-Shot Raw Size MAE vs. Constant Baseline", loc="left")
    ax1.set_xlim(25, 76)
    ax1.set_ylim(-0.6, 5.75)
    ax1.legend(frameon=False, loc="upper right", fontsize=6.0)
    ax1.grid(axis="x", alpha=0.4)
    sns.despine(ax=ax1)

    # Panel b: Regularized k-shot calibration RMSE across k=2,3,5 (23 studies)
    k_vals = [2, 3, 5]
    sup_mean = [ks["GR"][f"k={k}"]["support_mean"]["mean_rmse_nm"] for k in k_vals]
    sup_med = [ks["GR"][f"k={k}"]["support_median"]["mean_rmse_nm"] for k in k_vals]
    gr_nest = [ks["GR"][f"k={k}"]["nested_loo_ridge"]["mean_rmse_nm"] for k in k_vals]
    lgb_nest = [ks["TR-LGB-def"][f"k={k}"]["nested_loo_ridge"]["mean_rmse_nm"] for k in k_vals]
    tab_nest = [ks["Tab-12-Ridge-Raw"][f"k={k}"]["nested_loo_ridge"]["mean_rmse_nm"] for k in k_vals]

    ax2.plot(k_vals, sup_mean, "-o", color=C_INK, lw=1.8, markersize=5.2, label="Support mean (no model)")
    ax2.plot(k_vals, sup_med, "--^", color=C_GREY, lw=1.3, markersize=4.5, label="Support median (no model)")
    ax2.plot(k_vals, gr_nest, "-s", color=C_VERM, lw=1.4, markersize=4.8, label="GR + nested-LOO ridge")
    ax2.plot(k_vals, lgb_nest, "-D", color=C_BLUE, lw=1.4, markersize=4.5, label="TR-LGB-def + nested ridge")
    ax2.plot(k_vals, tab_nest, "-v", color=C_TEAL, lw=1.4, markersize=4.8, label="Tab-12 Ridge + nested ridge")
    ax2.set_xticks(k_vals)
    ax2.set_xticklabels(["k = 2", "k = 3", "k = 5"])
    ax2.set_ylabel("Query RMSE across 23 Studies (nm)")
    ax2.set_xlabel("Labeled Calibration Formulations (k)")
    ax2.set_title("(b) Few-Shot Calibration vs. Support Mean", loc="left")
    ax2.set_ylim(28, 40)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.1)
    ax2.grid(alpha=0.4)
    sns.despine(ax=ax2)

    # Panel c: Decision-analytic Top-1 hit rate (smallest) + target-window (60-100 nm) contrast
    r_arms = [
        ("Chem-Desc44-Tab12-Ridge", "Desc44+Tab12", C_PURP),
        ("Tab-12-SplineGAM-Ridge", "Tab-12 GAM", C_TEAL),
        ("A1", "A1 (Attn off)", C_BLUE),
        ("Rule-NegPEG", "-PEG mol%", "#166534"),
        ("G0c", "G0c (4-GIN)", C_VERM),
        ("Tab-12-Ridge", "Tab-12 Ridge", C_SKY),
        ("T1-XGB-nst", "T1-XGB-nst", C_ORANGE),
    ]
    r_arms.sort(key=lambda x: rk[x[0]]["top1"]["mean"], reverse=True)
    xr = np.arange(len(r_arms))
    means = [100.0 * rk[a]["top1"]["mean"] for a, _, _ in r_arms]
    los = [100.0 * (rk[a]["top1"]["mean"] - rk[a]["top1"]["L1_ci95"][0]) for a, _, _ in r_arms]
    his = [100.0 * (rk[a]["top1"]["L1_ci95"][1] - rk[a]["top1"]["mean"]) for a, _, _ in r_arms]
    cols = [c for _, _, c in r_arms]
    ax3.bar(xr, means, yerr=[los, his], color=cols, alpha=0.88, capsize=2.8, error_kw={"lw": 1.1})
    null_t1 = 100.0 * rk["G0c"]["null_top1"]
    ax3.axhline(null_t1, color=C_INK, lw=1.0, ls="--", label=f"Random null ({null_t1:.1f}%)")
    for i, (a, _, _) in enumerate(r_arms):
        enr = rk[a]["enrichment_top1"]
        ax3.text(i, means[i] + his[i] + 1.2, f"{enr:.1f}×", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax3.set_xticks(xr)
    ax3.set_xticklabels([lbl for _, lbl, _ in r_arms], rotation=28, ha="right", fontsize=6.3)
    ax3.set_ylabel("Within-Study Top-1 Smallest Hit Rate (%)")
    ax3.set_title("(c) Screening Ranking (Smallest) & Enrichment", loc="left")
    ax3.set_ylim(0, 60)
    ax3.legend(frameon=False, loc="upper right", fontsize=6.0)
    # Compact text annotation for 60-100 nm target-window screening across all 6 raw arms
    gr_w = 100.0 * win["GR"]["top1_in_window_rate"]
    rnd_w = 100.0 * win["GR"]["random_in_window_rate"]
    best_a = max(win.keys(), key=lambda a: win[a]["top1_in_window_rate"])
    best_w = 100.0 * win[best_a]["top1_in_window_rate"]
    best_bh = win[best_a].get("diff_L1_p_bh6", win[best_a]["diff_L1_p"])
    ax3.text(0.03, 0.96,
             f"60–100 nm window (27 studies):\nGR (raw G0c): {gr_w:.1f}% vs {rnd_w:.1f}% rnd (n.s.)\nBest ({best_a}): {best_w:.1f}% (BH-6 p={best_bh:.2f})",
             transform=ax3.transAxes, va="top", ha="left", fontsize=5.3,
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C_ORANGE, lw=0.7))
    ax3.grid(axis="y", alpha=0.4)
    sns.despine(ax=ax3)

    save_pub(fig, "Figure_3_RawSize_Calibration_Ranking_v1.2")


def build_fig4(opt: dict, v2: dict) -> None:
    """Figure 4: Harmonized modality & verified-ratio subsets, role-flip noise curve, and D7 attention diff."""
    mod = opt["harmonized_modality_subsets"]
    rat = opt["ratio_heuristic_audit"]
    attn_df = pd.read_csv(DER111 / "attention_matrices_v1_1_1.csv")
    d7 = v2["complete_tables_and_ladder"]["d7_all_columns"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 3.8), gridspec_kw={"wspace": 0.34})

    # Panel a: Harmonized modality & source-verified ratio audit stratification
    strata = [
        ("All 36 studies\n(n=672)", mod["all_clean_36"]["arms"]["G0c"]["mean_rho"],
         mod["all_clean_36"]["arms"]["Tab-12-Ridge"]["mean_rho"], mod["all_clean_36"]["arms"]["Rule-NegPEG"]["mean_rho"]),
        ("Plain+Mean±SD\n(31 studies)", mod["harmonized_plain_plus_meansd"]["arms"]["G0c"]["mean_rho"],
         mod["harmonized_plain_plus_meansd"]["arms"]["Tab-12-Ridge"]["mean_rho"], mod["harmonized_plain_plus_meansd"]["arms"]["Rule-NegPEG"]["mean_rho"]),
        ("Plain only\n(23 studies)", mod["harmonized_plain_only"]["arms"]["G0c"]["mean_rho"],
         mod["harmonized_plain_only"]["arms"]["Tab-12-Ridge"]["mean_rho"], mod["harmonized_plain_only"]["arms"]["Rule-NegPEG"]["mean_rho"]),
        ("Source-verified\n(9 P3 studies)", rat["stratified_verified_vs_unaudited"]["G0c"]["audited_mean_rho"],
         rat["stratified_verified_vs_unaudited"]["Tab-12-Ridge"]["audited_mean_rho"], rat["stratified_verified_vs_unaudited"]["Rule-NegPEG"]["audited_mean_rho"]),
        ("Excl. 39 est.\n(35-fold rescore)", rat["excluding_39_estimated_rows"]["arms"]["G0c"]["mean_rho"],
         rat["excluding_39_estimated_rows"]["arms"]["Tab-12-Ridge"]["mean_rho"], rat["excluding_39_estimated_rows"]["arms"]["Rule-NegPEG"]["mean_rho"]),
    ]
    xs = np.arange(len(strata))
    w = 0.25
    ax1.bar(xs - w, [s[1] for s in strata], width=w, color=C_VERM, label="G0c")
    ax1.bar(xs, [s[2] for s in strata], width=w, color=C_TEAL, label="Tab-12 Ridge")
    ax1.bar(xs + w, [s[3] for s in strata], width=w, color="#166534", label="-PEG mol%")
    ax1.axhline(0.0, color="#666666", lw=0.7, ls="--")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([s[0] for s in strata], fontsize=5.9, rotation=26, ha="right")
    ax1.set_ylabel("P3 Mean Fold Spearman ρ")
    ax1.set_title("(a) Modality & Source-Verified Ratio Subsets", loc="left")
    ax1.set_ylim(0.0, 0.38)
    ax1.legend(frameon=False, loc="upper right", fontsize=6.2)
    ax1.grid(axis="y", alpha=0.4)
    sns.despine(ax=ax1)

    # Panel b: Study-level role-flip noise sensitivity curve (unit-matched study-level audit marker!)
    fc = rat["role_flip_noise_sensitivity"]
    rates = [100 * r["flip_rate"] for r in fc]
    r_m = [r["study_flip_Tab12_Ridge_mean"] for r in fc]
    r_sd = [r["study_flip_Tab12_Ridge_sd"] for r in fc]
    p_m = [r["study_flip_RuleNegPEG_mean"] for r in fc]
    ax2.errorbar(rates, r_m, yerr=r_sd, fmt="-o", color=C_TEAL, lw=1.6, capsize=2.5, markersize=4.8, label="Tab-12 Ridge (study flips)")
    ax2.plot(rates, p_m, "--s", color="#166534", lw=1.4, markersize=4.5, label="Rule -PEG% (study flips)")
    # Mark unit-matched study-level audit imperfection rate (2/11 = 18.2% of audited studies; row error = 2/177 = 1.1%)
    obs_study_err = 100.0 * (1.0 - rat["manual_audit_summary"]["study_accuracy"])
    obs_row_err = 100.0 * (1.0 - rat["manual_audit_summary"]["row_accuracy"])
    ax2.axvline(obs_study_err, color=C_VERM, lw=1.1, ls=":", label=f"Audited studies w/ conflict ({obs_study_err:.1f}%, 2/11)")
    ax2.text(0.97, 0.94, f"Row-level discrepancy:\n2/177 ({obs_row_err:.1f}%)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=5.8, color="#444444",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.6))
    ax2.set_xlabel("Simulated Helper↔PEG Role-Flip Rate (% of Heuristic Studies)")
    ax2.set_ylabel("P3 Mean Fold Spearman ρ")
    ax2.set_title("(b) Robustness to Helper↔PEG Misassignment", loc="left")
    ax2.set_ylim(0.10, 0.30)
    ax2.legend(frameon=False, loc="lower left", fontsize=6.2)
    ax2.grid(alpha=0.4)
    sns.despine(ax=ax2)

    # Panel c: D7 attention difference matrix (G0c - AN) explicitly showing BOTH ionizable null & PEG shift
    diff_sub = attn_df[attn_df["matrix"] == "Difference (G0c minus AN)"]
    lipids = ["ionizable", "helper", "sterol", "peg"]
    mat = np.zeros((4, 4))
    for i, q in enumerate(lipids):
        row = diff_sub[diff_sub["query_lipid"] == q].iloc[0]
        for j, k in enumerate(lipids):
            mat[i, j] = float(row[f"key_{k}_mean"])
    im = ax3.imshow(mat, cmap="RdBu_r", vmin=-0.06, vmax=0.06, aspect="equal")
    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            ax3.text(j, i, f"{val:+.3f}", ha="center", va="center", fontsize=6.8,
                     color="white" if abs(val) > 0.035 else C_INK, fontweight="bold" if j == 3 else "normal")
    ax3.set_xticks(range(4))
    ax3.set_xticklabels(["Ion.", "Helper", "Sterol", "PEG"], fontsize=7.0)
    ax3.set_yticks(range(4))
    ax3.set_yticklabels(["Ion.", "Helper", "Sterol", "PEG"], fontsize=7.0)
    ax3.set_xlabel("Attended Key Lipid (Column Sums Δ below)")
    ax3.set_ylabel("Query Lipid")
    ax3.set_title("(c) Model-Internal Attention Δ (G0c − Shuffled AN)", loc="left")
    ion_d = d7["ionizable"]["paired_diff"]
    peg_d = d7["peg"]["paired_diff"]
    ax3.text(0.5, -0.22, f"Ionizable col Δ = {ion_d:+.3f} (CI spans 0, null)\nPEG col Δ = {peg_d:+.3f} (CI +0.051 to +0.157)",
             transform=ax3.transAxes, ha="center", va="top", fontsize=6.2, fontweight="bold", color=C_INK, linespacing=1.25)
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6.4)

    save_pub(fig, "Figure_4_Audits_Modality_Sensitivity_v1.2")


def main() -> None:
    apply_theme()
    opt = json.loads((V12 / "V12_OPTIONA_METRICS.json").read_text(encoding="utf-8"))
    v2 = json.loads((DER111 / "V2_FOLLOWUP_METRICS.json").read_text(encoding="utf-8"))
    build_fig1(opt, v2)
    build_fig2(opt)
    build_fig3(opt)
    build_fig4(opt, v2)
    print("All Clean v1.2 figures generated successfully.")


if __name__ == "__main__":
    main()
