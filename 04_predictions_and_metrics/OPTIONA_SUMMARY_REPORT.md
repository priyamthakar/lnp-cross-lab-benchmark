# Clean v1.2 Option A CPU & Prediction-Audit Summary

## 1. Interpretable Single-Variable, Ablated Tabular, GAM & Low-Dim Chemical Baselines (P3)
| Model | 36-Study Mean ρ | L1-Cluster 95% CI | L1-Cluster-Equal ρ | Row-Wt ρ | Pooled ρ | Drop-Undef ρ (k folds) |
|---|---:|---|---:|---:|---:|---:|
| G0c | +0.2728 | [+0.1558, +0.3810] | +0.2641 | +0.2360 | +0.2063 | +0.2728 (36) |
| A1 | +0.3054 | [+0.1991, +0.4074] | +0.3005 | +0.2298 | +0.2045 | +0.3054 (36) |
| C1 | +0.2670 | [+0.1312, +0.3845] | +0.2339 | +0.2046 | +0.1685 | +0.2998 (32) |
| C2 | +0.2387 | [+0.1386, +0.3339] | +0.2185 | +0.1916 | +0.1594 | +0.3206 (27) |
| NSE | +0.2710 | [+0.1658, +0.3709] | +0.2685 | +0.2201 | +0.1995 | +0.2710 (36) |
| T1-XGB-nst | +0.2207 | [+0.0948, +0.3194] | +0.1688 | +0.1698 | +0.2011 | +0.2270 (35) |
| T1-LGB-def | +0.1391 | [-0.0051, +0.2681] | +0.0865 | +0.1468 | +0.1839 | +0.1430 (35) |
| T1-RF-nst | +0.1420 | [+0.0295, +0.2451] | +0.1145 | +0.1373 | +0.1733 | +0.1460 (35) |
| Rule-NegPEG | +0.1881 | [+0.0673, +0.3001] | +0.1525 | +0.1977 | +0.1591 | +0.3224 (21) |
| Rule-NegFlow | +0.0271 | [-0.0601, +0.1307] | +0.0553 | +0.0195 | +0.0378 | +0.1220 (8) |
| Rule-PosIon | +0.0774 | [-0.0002, +0.1813] | +0.1120 | +0.0760 | +0.0399 | +0.1549 (18) |
| Rule-PosHelp | -0.1076 | [-0.1960, -0.0037] | -0.0565 | -0.1156 | -0.0676 | -0.2152 (18) |
| Rule-PosSter | +0.0358 | [-0.0642, +0.1319] | +0.0323 | +0.0324 | +0.0250 | +0.0613 (21) |
| Rule-NegFRR | +0.0203 | [-0.0267, +0.0838] | +0.0499 | +0.0079 | -0.0079 | +0.1458 (5) |
| Tab-RatioOnly-Ridge | +0.2066 | [+0.1082, +0.3037] | +0.1952 | +0.1782 | +0.0751 | +0.3542 (21) |
| Tab-ProcessOnly-Ridge | +0.0285 | [-0.0339, +0.0972] | +0.0202 | +0.0210 | +0.0519 | +0.1027 (10) |
| Tab-MissingOnly-Ridge | +0.0682 | [-0.0323, +0.1768] | +0.0561 | +0.0239 | +0.0354 | +0.2046 (12) |
| Tab-RatioProc-Ridge | +0.1605 | [+0.0092, +0.2925] | +0.1178 | +0.0765 | +0.0796 | +0.1806 (32) |
| Tab-12-Ridge | +0.2283 | [+0.1143, +0.3185] | +0.1891 | +0.1613 | +0.1249 | +0.2651 (31) |
| Tab-12-Ridge-Fixed10 | +0.2599 | [+0.1439, +0.3450] | +0.2058 | +0.2318 | +0.1184 | +0.3226 (29) |
| Tab-12-ElasticNet | +0.2587 | [+0.1226, +0.3617] | +0.1973 | +0.2303 | +0.1149 | +0.2911 (32) |
| Tab-12-Interactions-Ridge | +0.2334 | [+0.1177, +0.3208] | +0.1889 | +0.2157 | +0.1374 | +0.2710 (31) |
| Tab-12-SplineGAM-Ridge | +0.3234 | [+0.2169, +0.4231] | +0.3099 | +0.2641 | +0.1345 | +0.3638 (32) |
| Chem-Desc44-Tab12-Ridge | +0.2732 | [+0.1369, +0.3958] | +0.2486 | +0.2684 | +0.1652 | +0.2732 (36) |
| Chem-PCA32-Desc44-Tab12-Ridge | +0.1948 | [+0.0317, +0.3272] | +0.1312 | +0.1740 | +0.0740 | +0.1948 (36) |

## 2. Key Paired Contrasts Under L1-Cluster Bootstrap (Unified CI + Concordant p)
| Contrast | Δ (36-study) | L1-Cluster 95% CI | L1 p_boot | L2 p_boot | Drop-Undef Δ (L1 p) |
|---|---:|---|---:|---:|---|
| G0c − A1 | -0.0326 | [-0.0758, -0.0037] | 0.0238 | 0.0148 | -0.0326 (p=0.0218) |
| G0c − A2 | +0.0016 | [-0.0751, +0.0691] | 0.9601 | 0.9613 | +0.0016 (p=0.9670) |
| G0c − A3 | +0.0217 | [-0.0737, +0.1110] | 0.6235 | 0.6073 | +0.0217 (p=0.6189) |
| G0c − C1 | +0.0058 | [-0.1108, +0.1087] | 0.8545 | 0.8680 | +0.0078 (p=0.8333) |
| G0c − C2 | +0.0341 | [-0.0392, +0.1089] | 0.3457 | 0.3535 | +0.0562 (p=0.0749) |
| G0c − NSE | +0.0018 | [-0.0609, +0.0494] | 0.9362 | 0.9380 | +0.0018 (p=0.9412) |
| G0c − T1-XGB-nst | +0.0521 | [-0.0228, +0.1502] | 0.1792 | 0.1628 | +0.0558 (p=0.1656) |
| G0c − T1-LGB-def | +0.1337 | [+0.0274, +0.2637] | 0.0116 | 0.0200 | +0.1398 (p=0.0123) |
| G0c − T1-RF-nst | +0.1308 | [+0.0526, +0.2157] | 0.0013 | 0.0021 | +0.1368 (p=0.0008) |
| G0c − S_NORATIO | +0.1518 | [+0.0154, +0.2729] | 0.0296 | 0.0257 | +0.1205 (p=0.0737) |
| G0c − S_STRICT | +0.0682 | [-0.0123, +0.1328] | 0.0979 | 0.0984 | +0.0682 (p=0.0994) |
| G0c − Tab-12-Ridge | +0.0445 | [-0.0530, +0.1585] | 0.3790 | 0.3812 | +0.0880 (p=0.0668) |
| G0c − Rule-NegPEG | +0.0847 | [+0.0070, +0.1869] | 0.0311 | 0.0290 | +0.1162 (p=0.0487) |
| G0c − Tab-RatioOnly-Ridge | +0.0662 | [-0.0035, +0.1356] | 0.0624 | 0.0542 | +0.0844 (p=0.0755) |
| G0c − Chem-Desc44-Tab12-Ridge | -0.0004 | [-0.1043, +0.0971] | 0.9943 | 0.9450 | -0.0004 (p=0.9838) |
| Tab-12-Ridge − A1 | -0.0771 | [-0.1905, +0.0137] | 0.0990 | 0.0918 | -0.1006 (p=0.0301) |
| Tab-12-Ridge − C1 | -0.0387 | [-0.1391, +0.0531] | 0.4123 | 0.4096 | -0.0305 (p=0.4944) |
| Tab-12-Ridge − C2 | -0.0104 | [-0.0881, +0.0466] | 0.7810 | 0.7953 | +0.0041 (p=0.8889) |
| Tab-12-Ridge − T1-XGB-nst | +0.0076 | [-0.1049, +0.1278] | 0.8976 | 0.8945 | +0.0056 (p=0.9265) |
| Tab-12-Ridge − Rule-NegPEG | +0.0402 | [-0.0686, +0.1628] | 0.4800 | 0.4665 | +0.0494 (p=0.5795) |
| Tab-12-Ridge − Tab-RatioOnly-Ridge | +0.0217 | [-0.0707, +0.1004] | 0.6220 | 0.6102 | +0.0176 (p=0.7701) |
| Tab-12-Ridge − Chem-Desc44-Tab12-Ridge | -0.0449 | [-0.1711, +0.0717] | 0.4434 | 0.4993 | -0.0603 (p=0.3210) |
| Rule-NegPEG − A1 | -0.1173 | [-0.2223, -0.0372] | 0.0038 | 0.0015 | -0.1255 (p=0.0356) |
| Rule-NegPEG − C2 | -0.0506 | [-0.1563, +0.0270] | 0.2338 | 0.2270 | -0.0621 (p=0.3732) |
| Rule-NegPEG − T1-XGB-nst | -0.0326 | [-0.1078, +0.0443] | 0.4047 | 0.3768 | -0.0378 (p=0.5051) |
| Rule-NegPEG − Tab-12-Ridge | -0.0402 | [-0.1628, +0.0686] | 0.4800 | 0.4665 | -0.0494 (p=0.5795) |
| Rule-NegPEG − Tab-RatioOnly-Ridge | -0.0186 | [-0.1111, +0.0411] | 0.6469 | 0.6607 | -0.0318 (p=0.6337) |

## 3. Complete NSE (No Study Embedding) Ablation Across P1, P2a, P2b, P3
- **P1**: G0c = +0.2486, NSE = +0.2215, Δ = +0.0271
- **P2a**: G0c = +0.3180, NSE = +0.2615, Δ = +0.0565
- **P2b**: G0c = +0.1103, NSE = +0.1748, Δ = -0.0645
- **P3**: G0c = +0.2728, NSE = +0.2710, Δ = +0.0018

## 4. Ratio-Heuristic Manual Audit & Role-Flip Noise Sensitivity
- Audited: 11 open-access studies (9 in P3), 177 unlabelled 4-number rows.
- Row accuracy of smaller-position PEG heuristic: **175/177 (98.9%, 95% exact CI 96.0%–99.9%)**.
- Study-level 100% accuracy: **9/11 (81.8%)**.
- Stratified G0c: audited (9 studies) = +0.3070 vs unaudited (27) = +0.2614
- Stratified A1: audited (9 studies) = +0.3132 vs unaudited (27) = +0.3028
- Stratified C2: audited (9 studies) = +0.1708 vs unaudited (27) = +0.2613
- Stratified T1-XGB-nst: audited (9 studies) = +0.1877 vs unaudited (27) = +0.2317
- Stratified Tab-12-Ridge: audited (9 studies) = +0.0962 vs unaudited (27) = +0.2723
- Stratified Tab-12-SplineGAM-Ridge: audited (9 studies) = +0.2376 vs unaudited (27) = +0.3519
- Stratified Rule-NegPEG: audited (9 studies) = +0.1682 vs unaudited (27) = +0.1947
- Study-level role-flip curve (Tab-12-Ridge / Rule-NegPEG): 0% -> +0.260 / +0.188; 5% -> +0.249 / +0.185; 10% -> +0.236 / +0.174; 20% -> +0.233 / +0.183; 30% -> +0.231 / +0.163; 50% -> +0.233 / +0.144

## 5. Harmonized Particle-Size Modality Subsets
- **all_clean_36** (36 studies, 672 rows): G0c=+0.2728, Tab-12-Ridge=+0.2283, Rule-NegPEG=+0.1881
- **harmonized_plain_plus_meansd** (31 studies, 605 rows): G0c=+0.2462, Tab-12-Ridge=+0.2250, Rule-NegPEG=+0.1661
- **harmonized_plain_only** (23 studies, 490 rows): G0c=+0.2322, Tab-12-Ridge=+0.2042, Rule-NegPEG=+0.1890
- **non_plain_or_meansd_only** (6 studies, 47 rows): G0c=+0.3070, Tab-12-Ridge=+0.1761, Rule-NegPEG=+0.2450

## 6. Robust Raw-Size Metrics & Regularized Few-Shot Calibration (k=5)
- **GR**: pooled log10 RMSE=0.2311 (base 0.2177), MAE=46.6 nm (base 42.6), MedAE=37.5 nm, cal slope=-0.042, mean log10 R2=-0.748 (excl worst fold: -0.350)
- **TR-RF-def**: pooled log10 RMSE=0.2133 (base 0.2177), MAE=42.1 nm (base 42.6), MedAE=30.9 nm, cal slope=0.482, mean log10 R2=-0.091 (excl worst fold: -0.047)
- **TR-RF-nst**: pooled log10 RMSE=0.2111 (base 0.2177), MAE=41.4 nm (base 42.6), MedAE=30.2 nm, cal slope=0.628, mean log10 R2=-0.092 (excl worst fold: +0.000)
- **TR-LGB-def**: pooled log10 RMSE=0.2472 (base 0.2177), MAE=46.5 nm (base 42.6), MedAE=35.2 nm, cal slope=0.006, mean log10 R2=-0.201 (excl worst fold: -0.020)
- **TR-LGB-nst**: pooled log10 RMSE=0.2219 (base 0.2177), MAE=43.3 nm (base 42.6), MedAE=33.1 nm, cal slope=0.302, mean log10 R2=-0.094 (excl worst fold: -0.007)
- **Tab-12-Ridge-Raw**: pooled log10 RMSE=0.2357 (base 0.2177), MAE=45.4 nm (base 42.6), MedAE=31.8 nm, cal slope=0.056, mean log10 R2=-2.227 (excl worst fold: -0.606)
- **k=5 GR**: support_mean=31.58 nm, support_median=32.23 nm, ridge_100=30.95 nm (gain +0.62), nested_loo_ridge=30.85 nm (gain +0.73)
- **k=5 TR-LGB-def**: support_mean=31.58 nm, support_median=32.23 nm, ridge_100=30.27 nm (gain +1.30), nested_loo_ridge=30.26 nm (gain +1.32)
- **k=5 Tab-12-Ridge-Raw**: support_mean=31.58 nm, support_median=32.23 nm, ridge_100=30.90 nm (gain +0.67), nested_loo_ridge=30.83 nm (gain +0.75)

## 7. Decision-Analytic Ranking, Target-Window (60-100 nm) & Same-Chemistry LOSO
- **G0c**: Top-1=21.2% [11.2–32.1%] (enrichment 2.10x), exp saved to min=+3.00 (+23.7%)
- **A1**: Top-1=22.8% [12.8–33.0%] (enrichment 2.25x), exp saved to min=+2.63 (+26.6%)
- **Tab-12-Ridge**: Top-1=23.5% [12.7–34.7%] (enrichment 2.32x), exp saved to min=+2.23 (+24.3%)
- **Rule-NegPEG**: Top-1=22.4% [11.6–33.6%] (enrichment 2.21x), exp saved to min=+2.02 (+20.4%)
- Target window 60-100 nm (top-1 in-window vs random): GR: 48.1% vs 44.3% (p=0.700); TR-LGB-def: 48.1% vs 44.3% (p=0.577); TR-RF-nst: 55.6% vs 44.3% (p=0.178); Tab-12-Ridge-Raw: 37.0% vs 44.3% (p=0.404)
- Same-chem pairs **G0c**: all-7 pair acc=87.4%, study-eq=83.1%, excl dominant study (136 pairs)=87.3% (LOSO pair range 85.8%–88.8%)
- Same-chem pairs **Tab-12-Ridge**: all-7 pair acc=86.6%, study-eq=82.9%, excl dominant study (136 pairs)=87.3% (LOSO pair range 84.9%–88.0%)
- Same-chem pairs **Rule-NegPEG**: all-7 pair acc=80.3%, study-eq=84.6%, excl dominant study (136 pairs)=83.2% (LOSO pair range 77.8%–83.2%)

## 8. Learning Curve (Tab-12-Ridge)
- k=5: +0.138, k=10: +0.170, k=15: +0.206, k=20: +0.230, k=25: +0.240, k=30: +0.244, k=40: +0.253, k=46: +0.263

## 9. Fold 13 Dedup Sensitivity: Δfold13=+0.00000, Δ36-mean=+0.000000
