"""Build Clean v1.2 vector Graphical Abstract (TOC figure).

Generates the Clean v1.2 Graphical Abstract from verified metric ledgers:
  - Uses matched z-target parity Nearest-Analog (+0.126, NOT raw-nm +0.030).
  - Highlights Tab-12 Spline GAM (+0.323), Tab-12 Ridge (+0.228), and zero-training -PEG% rule (+0.188).
  - Replaces pathological raw-size mean log10 R^2 with robust Pooled nm MAE vs. constant baseline.
  - Accurately distinguishes null ionizable attention (+0.016) from shifted PEG attention (+0.103).
  - Removes overconfident "Molar Ratios Drive Signal" slogan in favor of measured audit framing.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parents[2]
DER111 = REPO_ROOT / "04_predictions_and_metrics"
V12 = REPO_ROOT / "04_predictions_and_metrics"
GA_DIR = Path(os.environ.get("LNP_GA_OUT_DIR", str(REPO_ROOT / "reproduced_graphical_abstract")))
GA_DIR.mkdir(parents=True, exist_ok=True)

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURP = "#7A5195"
C_ORANGE = "#E69F00"
C_GREY = "#595959"
C_INK = "#111111"


def main() -> None:
    sns.set_theme(style="ticks", context="paper", font="Arial",
                  rc={"font.size": 8.0, "pdf.fonttype": 42, "svg.fonttype": "none"})
    opt = json.loads((V12 / "V12_OPTIONA_METRICS.json").read_text(encoding="utf-8"))
    v2 = json.loads((DER111 / "V2_FOLLOWUP_METRICS.json").read_text(encoding="utf-8"))

    arms = opt["cluster_inference"]["arm_summaries"]
    raw = opt["raw_size_and_kshot"]["raw_size_summary"]
    d7 = v2["complete_tables_and_ladder"]["d7_all_columns"]
    na_p3 = v2["z_analog_and_tabular12"]["nearest_analog_z_parity"]["P3"]
    na_z = float(na_p3["mean_rho_z"])
    na_se = float(na_p3["sd_rho_z"]) / np.sqrt(float(na_p3["n_partitions"]))

    fig = plt.figure(figsize=(12.0, 5.2), facecolor="white")
    fig.suptitle(
        "Benchmarking Cross-Publication Generalization of Lipid Nanoparticle Particle-Size Models (Curated LNP Atlas v1)",
        fontsize=11.0, fontweight="bold", color=C_INK, y=0.975,
    )

    gs_left = fig.add_gridspec(1, 1, left=0.015, right=0.295, top=0.885, bottom=0.06)
    gs_mid = fig.add_gridspec(1, 1, left=0.435, right=0.695, top=0.865, bottom=0.11)
    gs_right = fig.add_gridspec(2, 1, left=0.770, right=0.980, top=0.865, bottom=0.11, hspace=0.52)

    # Column 1: Clean workflow & key audit takeaways
    ax_l = fig.add_subplot(gs_left[0, 0])
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 10)
    ax_l.axis("off")

    def box(x, y, w, h, title, lines, fc, ec, tc):
        p = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.16,rounding_size=0.22",
                                    facecolor=fc, edgecolor=ec, linewidth=1.0)
        ax_l.add_patch(p)
        ax_l.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=7.8, fontweight="bold", color=tc)
        ax_l.text(x + w / 2, y + h / 2 - 0.22, "\n".join(lines), ha="center", va="center", fontsize=6.4, color="#222222", linespacing=1.35)

    box(0.2, 7.1, 9.6, 2.55, "1. Curated LNP Atlas v1 Audit Cohort",
        ["712 formulations · 52 publications (30 L1 author clusters)",
         "36 held-out publications (672 test rows); 11-paper ratio audit",
         "98.9% row accuracy (175/177) for smaller-pos PEG rule"],
        "#F8FAFC", "#94A3B8", C_INK)
    ax_l.annotate("", xy=(5.0, 6.42), xytext=(5.0, 6.95), arrowprops=dict(arrowstyle="-|>", color=C_GREY, lw=1.2))

    box(0.2, 3.65, 9.6, 2.60, "2. Cross-Publication Evaluation (7,716 Runs)",
        ["12 neural models (4-GIN+Attn G0c, A1, NSE, C1, C2...)",
         "6 high-dim trees + low-dim Chem/Tabular GAM & Ridge",
         "Zero-training -PEG% rule · L1-cluster bootstrap inference"],
        "#EFF6FF", C_BLUE, C_BLUE)
    ax_l.annotate("", xy=(5.0, 2.95), xytext=(5.0, 3.50), arrowprops=dict(arrowstyle="-|>", color=C_GREY, lw=1.2))

    box(0.2, 0.20, 9.6, 2.60, "3. Core Empirical Conclusions",
        ["• No detected gain from GNN complexity over tabular GAM",
         "• Zero-training -PEG% alone recovers ~69% of G0c rank ρ",
         "• Zero-shot raw nm & 60–100 nm window fail vs. constant",
         "• Ionizable attn null (+0.016); PEG attn shifts (+0.103)"],
        "#FFF7ED", C_VERM, "#9A3412")

    # Column 2: Matched z-target P3 ranking comparison (all classes!)
    ax_m = fig.add_subplot(gs_mid[0, 0])
    comp = [
        ("Tab-12-SplineGAM-Ridge", "Tab-12 GAM (0 chem)", C_TEAL, arms["Tab-12-SplineGAM-Ridge"]["mean_rho_36"], arms["Tab-12-SplineGAM-Ridge"]["L1_cluster_ci95"]),
        ("A1", "A1 (4-GIN, Attn off)", C_BLUE, arms["A1"]["mean_rho_36"], arms["A1"]["L1_cluster_ci95"]),
        ("Chem-Desc44-Tab12-Ridge", "Desc44+Tab12 Ridge", C_PURP, arms["Chem-Desc44-Tab12-Ridge"]["mean_rho_36"], arms["Chem-Desc44-Tab12-Ridge"]["L1_cluster_ci95"]),
        ("G0c", "G0c (Ref. 4-GIN+Attn)", C_VERM, arms["G0c"]["mean_rho_36"], arms["G0c"]["L1_cluster_ci95"]),
        ("C2", "C2 (Tabular MLP)", C_TEAL, arms["C2"]["mean_rho_36"], arms["C2"]["L1_cluster_ci95"]),
        ("Tab-12-Ridge", "Tab-12 Ridge", C_TEAL, arms["Tab-12-Ridge"]["mean_rho_36"], arms["Tab-12-Ridge"]["L1_cluster_ci95"]),
        ("T1-XGB-nst", "T1-XGB-nst (4,152)", C_ORANGE, arms["T1-XGB-nst"]["mean_rho_36"], arms["T1-XGB-nst"]["L1_cluster_ci95"]),
        ("Rule-NegPEG", "-PEG mol% (0 params)", "#166534", arms["Rule-NegPEG"]["mean_rho_36"], arms["Rule-NegPEG"]["L1_cluster_ci95"]),
        ("T1-RF-nst", "T1-RF-nst (4,152)", C_ORANGE, arms["T1-RF-nst"]["mean_rho_36"], arms["T1-RF-nst"]["L1_cluster_ci95"]),
        ("Nearest-Analog-z", "Nearest-Analog (z)", C_GREY, na_z, [na_z - 1.96 * na_se, na_z + 1.96 * na_se]),
    ]
    ym = np.arange(len(comp))[::-1]
    for y, (_, lbl, col, m, ci) in zip(ym, comp):
        ax_m.barh(y, m, height=0.62, color=col, alpha=0.86)
        ax_m.errorbar(m, y, xerr=[[m - ci[0]], [ci[1] - m]], fmt="none", ecolor=C_INK, elinewidth=0.95, capsize=2.0)
        ax_m.text(ci[1] + 0.012, y, f"{m:+.3f}", va="center", ha="left", fontsize=6.6, fontweight="bold")
    ax_m.axvline(0, color=C_INK, lw=0.7)
    ax_m.set_yticks(ym)
    ax_m.set_yticklabels([c[1] for c in comp], fontsize=6.8)
    ax_m.set_xlabel("Unseen-Publication (P3) Mean ρ (95% L1 CI)")
    ax_m.set_title("Within-Publication Ranking (Matched z-Target)", fontsize=8.3, fontweight="bold", loc="left")
    ax_m.set_xlim(-0.02, 0.52)
    ax_m.grid(axis="x", alpha=0.35)
    sns.despine(ax=ax_m)

    # Column 3 Top: Zero-shot Raw Size MAE vs Constant Mean
    ax_r1 = fig.add_subplot(gs_right[0, 0])
    r_items = [
        ("Constant", raw["GR"]["baseline_pooled_nm_mae"], C_INK),
        ("Tab-12", raw["Tab-12-Ridge-Raw"]["pooled_nm_mae"], C_TEAL),
        ("TR-LGB", raw["TR-LGB-def"]["pooled_nm_mae"], C_BLUE),
        ("GR", raw["GR"]["pooled_nm_mae"], C_VERM),
    ]
    xr = np.arange(len(r_items))
    ax_r1.bar(xr, [x[1] for x in r_items], color=[x[2] for x in r_items], width=0.58, alpha=0.88)
    for i, (_, val, _) in enumerate(r_items):
        ax_r1.text(i, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax_r1.set_xticks(xr)
    ax_r1.set_xticklabels([x[0] for x in r_items], fontsize=6.8)
    ax_r1.set_ylabel("Pooled MAE (nm)")
    ax_r1.set_title("Zero-Shot Raw nm Fails vs. Constant", fontsize=8.0, fontweight="bold", loc="left")
    ax_r1.set_ylim(0, max(x[1] for x in r_items) * 1.25)
    sns.despine(ax=ax_r1)

    # Column 3 Bottom: Attention column shift (G0c - Shuffled AN)
    ax_r2 = fig.add_subplot(gs_right[1, 0])
    roles = ["ionizable", "helper", "sterol", "peg"]
    rlbl = ["Ionizable", "Helper", "Sterol", "PEG"]
    ds = [d7[r]["paired_diff"] for r in roles]
    los = [d7[r]["paired_diff"] - d7[r]["paired_ci"][0] for r in roles]
    his = [d7[r]["paired_ci"][1] - d7[r]["paired_diff"] for r in roles]
    cols = [C_GREY, C_GREY, C_GREY, C_TEAL]
    ax_r2.bar(np.arange(4), ds, yerr=[los, his], color=cols, width=0.55, capsize=2.5, alpha=0.88, error_kw={"lw": 1.0})
    ax_r2.axhline(0, color=C_INK, lw=0.8, ls="--")
    ax_r2.set_xticks(np.arange(4))
    ax_r2.set_xticklabels(rlbl, fontsize=6.8)
    ax_r2.set_ylabel("Attn Col Δ (G0c−AN)")
    ax_r2.set_title("Attention Control (Ionizable Null; PEG +0.103)", fontsize=7.8, fontweight="bold", loc="left")
    ax_r2.set_ylim(-0.15, 0.20)
    sns.despine(ax=ax_r2)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(GA_DIR / f"Graphical_Abstract_Clean_v1.2.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote Graphical_Abstract_Clean_v1.2 (.png/.pdf/.svg) to {GA_DIR}")


if __name__ == "__main__":
    main()
