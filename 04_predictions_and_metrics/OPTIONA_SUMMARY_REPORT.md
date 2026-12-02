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
| T1-LGB-nst | +0.1777 | [+0.0735, +0.2655] | +0.1514 | +0.1759 | +0.1831 | +0.1827 (35) |
| T1-LGB-def | +0.1391 | [-0.0051, +0.2681] | +0.0865 | +0.1468 | +0.1839 | +0.1430 (35) |
| T1-RF-nst | +0.1420 | [+0.0295, +0.2451] | +0.1145 | +0.1373 | +0.1733 | +0.1460 (35) |
| Tab12-RF-nst | +0.2257 | [+0.1143, +0.3160] | +0.1874 | +0.1580 | +0.1395 | +0.3125 (26) |
| Tab12-LGB-nst | +0.1594 | [+0.0298, +0.2577] | +0.1253 | +0.1296 | +0.1161 | +0.2295 (25) |
| Tab12-XGB-nst | +0.1903 | [+0.0835, +0.2691] | +0.1553 | +0.1363 | +0.1375 | +0.2635 (26) |
| Desc44-Tab12-RF-nst | +0.1480 | [+0.0196, +0.2743] | +0.1489 | +0.1426 | +0.1701 | +0.1522 (35) |
| Desc44-Tab12-LGB-nst | +0.1841 | [+0.0498, +0.2901] | +0.1214 | +0.1168 | +0.1185 | +0.1894 (35) |
| Desc44-Tab12-XGB-nst | +0.1739 | [+0.0230, +0.2991] | +0.1238 | +0.1677 | +0.1975 | +0.1789 (35) |
| Nearest-Analog-z | +0.1174 | [+0.0098, +0.2221] | +0.1159 | +0.0667 | +0.0271 | +0.1320 (32) |
| Rule-NegPEG | +0.1881 | [+0.0673, +0.3001] | +0.1525 | +0.1977 | +0.1634 | +0.3224 (21) |
| Rule-NegFlow | +0.0271 | [-0.0601, +0.1307] | +0.0553 | +0.0195 | +0.0330 | +0.1220 (8) |
| Rule-PosIon | +0.0774 | [-0.0002, +0.1813] | +0.1120 | +0.0760 | +0.0399 | +0.1549 (18) |
| Rule-PosHelp | -0.1076 | [-0.1960, -0.0037] | -0.0565 | -0.1156 | -0.0700 | -0.2152 (18) |
| Rule-PosSter | +0.0358 | [-0.0642, +0.1319] | +0.0323 | +0.0324 | +0.0257 | +0.0613 (21) |
| Rule-NegFRR | +0.0203 | [-0.0267, +0.0838] | +0.0499 | +0.0079 | -0.0069 | +0.1458 (5) |
| Tab-RatioOnly-Ridge | +0.1875 | [+0.0798, +0.2902] | +0.1652 | +0.1431 | +0.0771 | +0.3214 (21) |
| Tab-ProcessOnly-Ridge | +0.0285 | [-0.0339, +0.0972] | +0.0202 | +0.0210 | +0.0526 | +0.1027 (10) |
| Tab-MissingOnly-Ridge | +0.0682 | [-0.0323, +0.1768] | +0.0561 | +0.0239 | +0.0197 | +0.2046 (12) |
| Tab-RatioProc-Ridge | +0.1864 | [+0.0580, +0.2964] | +0.1454 | +0.1728 | +0.0856 | +0.2581 (26) |
| Tab-12-Ridge | +0.2311 | [+0.1108, +0.3257] | +0.1778 | +0.1786 | +0.0936 | +0.3200 (26) |
| Tab-12-Ridge-Fixed10 | +0.2533 | [+0.1352, +0.3458] | +0.2057 | +0.1994 | +0.1158 | +0.3507 (26) |
| Tab-12-ElasticNet | +0.2555 | [+0.1378, +0.3466] | +0.2083 | +0.2058 | +0.1256 | +0.3537 (26) |
| Tab-12-Interactions-Ridge | +0.2216 | [+0.0924, +0.3202] | +0.1666 | +0.1888 | +0.1196 | +0.3069 (26) |
| Tab-12-SplineGAM-Ridge | +0.2961 | [+0.1809, +0.3935] | +0.2657 | +0.2159 | +0.0839 | +0.4100 (26) |
| Chem-Desc44-Tab12-Ridge | +0.2923 | [+0.1762, +0.4037] | +0.2878 | +0.2757 | +0.1946 | +0.3007 (35) |
| Chem-PCA32-Desc44-Tab12-Ridge | +0.2098 | [+0.0754, +0.3276] | +0.1682 | +0.2054 | +0.1446 | +0.2158 (35) |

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
| G0c − Tab-12-Ridge | +0.0417 | [-0.0488, +0.1571] | 0.3888 | 0.3911 | +0.0715 (p=0.1883) |
| G0c − Rule-NegPEG | +0.0847 | [+0.0070, +0.1869] | 0.0311 | 0.0290 | +0.1162 (p=0.0487) |
| G0c − Tab-RatioOnly-Ridge | +0.0853 | [+0.0159, +0.1575] | 0.0158 | 0.0142 | +0.1172 (p=0.0137) |
| G0c − Chem-Desc44-Tab12-Ridge | -0.0195 | [-0.1185, +0.0607] | 0.6689 | 0.6659 | -0.0178 (p=0.7115) |
| Tab-12-Ridge − A1 | -0.0743 | [-0.1897, +0.0115] | 0.0916 | 0.0839 | -0.0853 (p=0.0987) |
| Tab-12-Ridge − C1 | -0.0359 | [-0.1403, +0.0515] | 0.4441 | 0.4486 | -0.0323 (p=0.4831) |
| Tab-12-Ridge − C2 | -0.0076 | [-0.0871, +0.0436] | 0.8578 | 0.8496 | -0.0070 (p=0.9111) |
| Tab-12-Ridge − T1-XGB-nst | +0.0104 | [-0.1037, +0.1250] | 0.8486 | 0.8634 | +0.0084 (p=0.9085) |
| Tab-12-Ridge − Rule-NegPEG | +0.0430 | [-0.0680, +0.1602] | 0.4511 | 0.4356 | +0.0393 (p=0.6620) |
| Tab-12-Ridge − Tab-RatioOnly-Ridge | +0.0436 | [-0.0461, +0.1150] | 0.2954 | 0.3019 | +0.0403 (p=0.4586) |
| Tab-12-Ridge − Chem-Desc44-Tab12-Ridge | -0.0612 | [-0.1842, +0.0390] | 0.2346 | 0.2828 | -0.0278 (p=0.6484) |
| Rule-NegPEG − A1 | -0.1173 | [-0.2223, -0.0372] | 0.0038 | 0.0015 | -0.1255 (p=0.0356) |
| Rule-NegPEG − C2 | -0.0506 | [-0.1563, +0.0270] | 0.2338 | 0.2270 | -0.0621 (p=0.3732) |
| Rule-NegPEG − T1-XGB-nst | -0.0326 | [-0.1078, +0.0443] | 0.4047 | 0.3768 | -0.0378 (p=0.5051) |
| Rule-NegPEG − Tab-12-Ridge | -0.0430 | [-0.1602, +0.0680] | 0.4511 | 0.4356 | -0.0393 (p=0.6620) |
| Rule-NegPEG − Tab-RatioOnly-Ridge | +0.0006 | [-0.0947, +0.0718] | 0.9581 | 0.9574 | +0.0010 (p=0.9645) |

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
- Stratified Tab-12-Ridge: audited (9 studies) = +0.1324 vs unaudited (27) = +0.2640
- Stratified Tab-12-SplineGAM-Ridge: audited (9 studies) = +0.1878 vs unaudited (27) = +0.3322
- Stratified Rule-NegPEG: audited (9 studies) = +0.1682 vs unaudited (27) = +0.1947
- Study-level role-flip curve (Tab-12-Ridge / Rule-NegPEG): 0% -> +0.253 / +0.188; 5% -> +0.249 / +0.185; 10% -> +0.240 / +0.174; 20% -> +0.241 / +0.183; 30% -> +0.237 / +0.163; 50% -> +0.237 / +0.144

## 5. Harmonized Particle-Size Modality Subsets
- **all_clean_36** (36 studies, 672 rows): G0c=+0.2728, Tab-12-Ridge=+0.2311, Rule-NegPEG=+0.1881
- **harmonized_plain_plus_meansd** (31 studies, 605 rows): G0c=+0.2462, Tab-12-Ridge=+0.2230, Rule-NegPEG=+0.1661
- **harmonized_plain_only** (23 studies, 490 rows): G0c=+0.2322, Tab-12-Ridge=+0.1911, Rule-NegPEG=+0.1890
- **non_plain_or_meansd_only** (6 studies, 47 rows): G0c=+0.3070, Tab-12-Ridge=+0.2191, Rule-NegPEG=+0.2450

## 6. Robust Raw-Size Metrics & Regularized Few-Shot Calibration (k=5)
- **GR**: pooled log10 RMSE=0.2311 (base 0.2177), MAE=46.6 nm (base 42.6), MedAE=37.5 nm, cal slope=-0.042, mean log10 R2=-0.748 (excl worst fold: -0.350)
- **TR-RF-def**: pooled log10 RMSE=0.2133 (base 0.2177), MAE=42.1 nm (base 42.6), MedAE=30.9 nm, cal slope=0.482, mean log10 R2=-0.091 (excl worst fold: -0.047)
- **TR-RF-nst**: pooled log10 RMSE=0.2111 (base 0.2177), MAE=41.4 nm (base 42.6), MedAE=30.2 nm, cal slope=0.628, mean log10 R2=-0.092 (excl worst fold: +0.000)
- **TR-LGB-def**: pooled log10 RMSE=0.2472 (base 0.2177), MAE=46.5 nm (base 42.6), MedAE=35.2 nm, cal slope=0.006, mean log10 R2=-0.201 (excl worst fold: -0.020)
- **TR-LGB-nst**: pooled log10 RMSE=0.2219 (base 0.2177), MAE=43.3 nm (base 42.6), MedAE=33.1 nm, cal slope=0.302, mean log10 R2=-0.094 (excl worst fold: -0.007)
- **Tab-12-Ridge-Raw**: pooled log10 RMSE=0.2323 (base 0.2177), MAE=44.9 nm (base 42.6), MedAE=31.4 nm, cal slope=0.098, mean log10 R2=-2.226 (excl worst fold: -0.604)
- **k=5 GR**: support_mean=31.58 nm, support_median=32.23 nm, ridge_100=30.95 nm (gain +0.62), nested_loo_ridge=30.85 nm (gain +0.73)
- **k=5 TR-LGB-def**: support_mean=31.58 nm, support_median=32.23 nm, ridge_100=30.27 nm (gain +1.30), nested_loo_ridge=30.26 nm (gain +1.32)
- **k=5 Tab-12-Ridge-Raw**: support_mean=31.58 nm, support_median=32.23 nm, ridge_100=31.00 nm (gain +0.58), nested_loo_ridge=30.99 nm (gain +0.59)

## 7. Decision-Analytic Ranking, Target-Window (60-100 nm) & Same-Chemistry LOSO
- **G0c**: Top-1=21.2% [11.2–32.1%] (enrichment 2.10x), exp saved to min=+3.00 (+23.7%)
- **A1**: Top-1=22.8% [12.8–33.0%] (enrichment 2.25x), exp saved to min=+2.63 (+26.6%)
- **Tab-12-Ridge**: Top-1=20.7% [10.3–31.0%] (enrichment 2.04x), exp saved to min=+1.54 (+20.1%)
- **Rule-NegPEG**: Top-1=21.9% [11.8–32.9%] (enrichment 2.17x), exp saved to min=+1.73 (+21.0%)
- Target window 60-100 nm (top-1 in-window vs random): GR: 48.9% vs 44.3% (p=0.578); TR-RF-def: 63.0% vs 44.3% (p=0.017); TR-RF-nst: 55.6% vs 44.3% (p=0.136); TR-LGB-def: 49.4% vs 44.3% (p=0.436); TR-LGB-nst: 47.5% vs 44.3% (p=0.592); Tab-12-Ridge-Raw: 37.3% vs 44.3% (p=0.266)
- Same-chem pairs **G0c**: all-7 pair acc=87.4%, study-eq=83.1%, excl dominant study (136 pairs)=87.3% (LOSO pair range 85.8%–88.8%)
- Same-chem pairs **Tab-12-Ridge**: all-7 pair acc=87.4%, study-eq=83.1%, excl dominant study (136 pairs)=87.3% (LOSO pair range 85.8%–88.8%)
- Same-chem pairs **Rule-NegPEG**: all-7 pair acc=80.3%, study-eq=84.6%, excl dominant study (136 pairs)=83.2% (LOSO pair range 77.8%–83.2%)

## 8. Learning Curve (Tab-12-Ridge)
- k=5: +0.144, k=10: +0.178, k=15: +0.209, k=20: +0.233, k=25: +0.236, k=30: +0.245, k=40: +0.253, k=46: +0.253

## 9. Fold 13 Dedup Sensitivity: Δfold13=+0.00000, Δ36-mean=+0.000000

## 10. Strict Leave-One-Author-Cluster-Out (L1-LOCO) Sensitivity Audit
- Affected folds (training L1 siblings dropped): **19/36** (total exposed L1 folds: 21/36; mean rows dropped on affected folds: 63.5).
| Model | P3 (36-Study ρ) | L1-LOCO (36-Study ρ, L1 CI) | Δ (P3 − LOCO) | L1 p (BH-9) | Affected-Folds P3 vs LOCO (Δ, L1 p) |
|---|---:|---|---:|---:|---|
| Tab-12-Ridge | +0.2311 | +0.2381 [+0.123, +0.327] | -0.0070 | 0.4837 (0.5725) | +0.3031 vs +0.3164 (Δ=-0.0133, p=0.4651) |
| Tab-12-SplineGAM-Ridge | +0.2961 | +0.3022 [+0.199, +0.390] | -0.0061 | 0.7745 (0.7745) | +0.3278 vs +0.3393 (Δ=-0.0115, p=0.7594) |
| Chem-Desc44-Tab12-Ridge | +0.2923 | +0.2644 [+0.154, +0.377] | +0.0279 | 0.0746 (0.3357) | +0.3067 vs +0.2538 (Δ=+0.0529, p=0.0499) |
| Tab12-RF-nst | +0.2257 | +0.1775 [+0.066, +0.290] | +0.0481 | 0.1228 (0.3684) | +0.2603 vs +0.1691 (Δ=+0.0912, p=0.0931) |
| Tab12-LGB-nst | +0.1594 | +0.1201 [+0.009, +0.234] | +0.0392 | 0.5089 (0.5725) | +0.1749 vs +0.1006 (Δ=+0.0743, p=0.5089) |
| Tab12-XGB-nst | +0.1903 | +0.1474 [+0.034, +0.263] | +0.0429 | 0.3513 (0.5725) | +0.2152 vs +0.1339 (Δ=+0.0813, p=0.3422) |
| Desc44-Tab12-RF-nst | +0.1480 | +0.1659 [+0.038, +0.291] | -0.0179 | 0.5055 (0.5725) | +0.1447 vs +0.1787 (Δ=-0.0340, p=0.4916) |
| Desc44-Tab12-LGB-nst | +0.1841 | +0.1157 [-0.010, +0.233] | +0.0684 | 0.0491 (0.3357) | +0.2952 vs +0.1656 (Δ=+0.1296, p=0.0371) |
| Desc44-Tab12-XGB-nst | +0.1739 | +0.1285 [-0.000, +0.260] | +0.0454 | 0.3512 (0.5725) | +0.2314 vs +0.1454 (Δ=+0.0860, p=0.3535) |
