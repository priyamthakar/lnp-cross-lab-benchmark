# Benchmarking Cross-Publication Generalization of Lipid Nanoparticle Particle-Size Models

[![License: MIT / CC BY 4.0](https://img.shields.io/badge/License-MIT%20(Code)%20%2F%20CC%20BY%204.0%20(Data)-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.2.0-brightgreen.svg)]()

Complete, SHA-256-verified reproducibility and audit archive for:

> **Benchmarking Cross-Publication Generalization of Lipid Nanoparticle Particle-Size Models**  
> Priyam Thakar,¹ Neelesh Kumar Mehra,² and Tejal A. Mehta¹*  
> ¹ *Department of Pharmaceutics, Institute of Pharmacy, Nirma University, S. G. Highway, Ahmedabad 382481, Gujarat, India*  
> ² *Pharmaceutical Nanotechnology Research Laboratory, Department of Pharmaceutics, NIPER, Hyderabad 500037, Telangana, India*  
---
Corresponding Author: `tejal.shah@nirmauni.ac.in` (`tjshah3@gmail.com`)  
Additional Contact: `priyamthakar1@gmail.com`

## Key Verified Findings (Leave-One-Publication-Out `P3`, 36 Held-Out Studies / 23 L1 Author Clusters)

| Model Class | P3 Equal-Weight Mean ρ (95% L1 CI) | Key Takeaway |
|---|---:|---|
| **Attention-off 4-GIN (`A1`)** | **+0.305** (+0.199 to +0.407) | Top fold-mean point estimate (`G0c − A1 = −0.033`, L1 *p* = 0.024; Holm-adjusted *p* = 0.475) |
| **12-Feature Spline GAM (structure-free)** | **+0.296** (+0.181 to +0.394) | Matches `G0c` without molecular graphs (`G0c − GAM = −0.023`, L1 *p* = 0.571; L1-LOCO **+0.302**) |
| **44-Descriptor + 12-Tabular Ridge** | **+0.292** (+0.176 to +0.404) | Matches `G0c` (`G0c − Desc44 = −0.020`, L1 *p* = 0.669) and leads Top-1 screening (**29.3%**, 2.90×) |
| **Reference 4-GIN + Cross-Attention (`G0c`)** | **+0.273** (+0.156 to +0.381) | No detectable advantage over simpler tabular/chemical baselines (`628,845–628,973` params) |
| **Matched Low-Dim Trees (`Tab12` / `Desc44+Tab12`)** | **+0.148** to **+0.226** | Removing 4,096 Morgan bits lifts RF (`+0.142 → +0.226`), yet all 6 low-dim trees still trail GAM/Desc44-Ridge/G0c |
| **Zero-Training Physical Rule (`−PEG mol%`)** | **+0.188** (+0.067 to +0.300) | 0 parameters; recovers ~69% of `G0c`, beats 4,152-feat default LightGBM (+0.139), nested RF (+0.142), nested LightGBM (+0.178) |
| **Zero-Shot Raw-Size Prediction (`GR` & 6 raw arms)** | `GR` MAE **46.6 nm** vs. **42.6 nm** constant | `GR` lags fold mean (`slope = −0.042`); 60–100 nm screening shows no BH-6 adjusted gain across all 6 raw arms (best `TR-RF-def` 63.0%, BH-6 *p* = 0.105) |
---

## Raw Upstream Dataset & Authoritative Curated Cohort

- **Raw Upstream Source (Not Redistributed):** Official Zenodo LNP Atlas v1 release — DOI [`10.5281/zenodo.17243733`](https://doi.org/10.5281/zenodo.17243733) (`LNP_Atlas_DB_202509_v1.csv`, 1,092 rows × 28 columns; MD5 `f77ec01fe88e16f558c09c41bcc10610`; SHA-256 `624ba8424cc89855251ff20d8a3edf81f36e87a89b0f8c789c375860bbe83cb0`).
- **Sole Authoritative Curated Cohort (`712` rows × `71` columns):**
  - File: `01_data_and_curation/LNP_Atlas_Clean_Cohort_712.csv`
  - SHA-256: `d198b8066e1d126136b6a89248e5d90e2b7db73a8876497b9b8ca334d34dcbbc`
  - Verified programmatically as the single input cohort hash across all **7,716** scheduled neural and tree runs (`96` arm × protocol groups, **222,899** test predictions, `0` failed, `0` diverged, `0` non-finite, `203` constant-prediction undefined-ρ runs; see `04_predictions_and_metrics/run_accounting_v1_2.json`).
- **Release Lineage (`v1.1.1` → `v1.2.0`):** `v1.2.0` is the analysis, visualization, and deposit packaging release consuming the frozen, SHA-256-verified `v1.1.1` Colab GPU prediction archives (`04_predictions_and_metrics/stage_archives_7716_runs/stage_0..7.tar.gz`) and appending local CPU tabular, additive, physical-rule, calibration, and audit diagnostics (`V12_OPTIONA_METRICS.json`).

---

## Repository Structure

```text
.
├── 01_data_and_curation/        # Authoritative 712-row cohort CSV, curation script, diff & 11-article manual ratio audit
├── 02_splits_and_clusters/      # Frozen P1/P2a/P2b/P3 manifests + hand-checked L1 (30) & L2 (21) author clusters
├── 03_code_and_protocol/        # Frozen protocol, neural/tree runners, and Clean v1.2 CPU analysis & figure scripts
├── 04_predictions_and_metrics/  # Complete 7,716-run prediction archives (stage_0..7), run accounting & JSON ledgers
├── 05_environment/              # Clean installable requirements_cpu/gpu.txt + historical runtime snapshots + R0 log
├── docs/                        # Supporting Information PDF (Notes S1-S4 + Tables S1-S19)
├── figures/                     # High-resolution data figures (repo Fig. 1–4 = Manuscript Fig. 2–5; Manuscript Fig. 1 is workflow diagram) + GA
├── CITATION.cff                 # Standard citation metadata
├── LICENSE                      # MIT (code) / CC BY 4.0 (data & docs)
├── SHA256SUMS.txt               # Recursive SHA-256 verification ledger for all repository files
└── .zenodo.json                 # Zenodo release metadata
```

---

## Cryptographic Integrity Verification

```bash
# Linux / macOS
sha256sum -c SHA256SUMS.txt

# Windows (PowerShell)
python -c "import hashlib, pathlib, sys; bad=[r.strip() for h, r in (l.split('  ',1) for l in open('SHA256SUMS.txt', encoding='utf-8') if l.strip()) if hashlib.sha256(pathlib.Path(r.strip()).read_bytes()).hexdigest() != h]; print('FAIL:', bad) if bad else print('ALL CHECKSUMS VERIFIED'); sys.exit(1 if bad else 0)"
```

## Self-Contained CPU Analysis & Figure Regeneration

All CPU analysis and figure scripts resolve paths relative to the repository root and read the 7,716 deposited runs directly from `04_predictions_and_metrics/stage_archives_7716_runs/stage_*.tar.gz`:

```bash
python 03_code_and_protocol/analysis_scripts/optionA_cpu_analyses.py
python 03_code_and_protocol/analysis_scripts/build_figures_v12.py
python 03_code_and_protocol/analysis_scripts/build_ga_v12.py
```
