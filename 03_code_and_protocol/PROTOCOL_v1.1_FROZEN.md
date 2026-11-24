# Clean LNP Atlas benchmark protocol v1.1

Frozen before any v1.1 GPU execution. This protocol supersedes v1.0 for execution. The October rerun and v1.0 audit supplied design and curation evidence. This is a prespecified reanalysis of the same study cohort, and the earlier results were already known. The study was never registered.

## Data and curation

Use the local MD5-verified Zenodo release, record 17243733, LNP_Atlas_DB_202509_v1.csv, MD5 `f77ec01fe88e16f558c09c41bcc10610`. The gate is 1,092 raw rows, 934 with a valid ionizable-lipid structure, 747 with four valid lipid structures, 717 with a recorded size and 712 with a DOI. Preserve the 712 formulation IDs from the October cohort, 52 DOI groups and all 36 P3 folds covering 672 test rows. The remaining 40 rows can contribute to training or validation. A DOI identifies a study. Laboratory independence would require a separate author/affiliation audit.

Use desalted canonical SMILES. Parse reaction and measurement fields from the release, convert the explicit 17,000 mL/h values to mL/min, and keep the missing indicators when process values or molar-ratio components are unresolved. For particle size, select the pH 7.4 value when paired with a pH 4 value and the DLS value when paired with TDA. Use range midpoints for the main target. These are endpoint harmonization choices. They do not establish that every study measured the same particle-size endpoint or used equivalent conditions.

For four-number ratios, apply explicit labels and reviewed source mappings first, then use the smaller of positions two and four for PEG in remaining unlabelled records, with the documented sterol-second pattern as an exception. Treat the unresolved record with conflicting source composition as missing. Preserve Atlas-estimated compositions with an evidence flag. Both canonical and strict-position alternatives use normalized mole fractions. Normalization and plausible component ranges cannot verify role assignments. For 174 ambiguous organic-first flow-ratio labels, retain the conflict flag and mark aqueous-to-organic ratio unknown in the primary input. Assign directly labelled ratios outside this conflict by direction. Save raw values and curation rules for audit. The full policy and row-level inventory are in [CURATION_REPORT_v1.1.md](step1_data_audit/CURATION_REPORT_v1.1.md).

## Splits and model fitting

P1 has eight random partitions. P2a and P2b have eight group-disjoint partitions each, holding out four-lipid sets and ionizable lipids, respectively. Their validation and test studies have at least three training rows. P3 has 36 held-out DOI groups and whole-study validation. Cross-study copy exclusion uses the formulation key plus a size tolerance of 0.5 nm. This is outcome-informed dataset deduplication and is documented as such. Excluded rows do not enter fold target standardization. P3 target values are z-scored for each study over retained rows. P1/P2 target statistics are estimated from training rows, with a pooled training fallback for unavailable study statistics. P3 within-study Spearman is invariant to the held-out study's positive affine target transformation. P3 z-scale R² is an oracle-normalized diagnostic.

Use the exact train rows for tree and neural fits. Neural early stopping can use the separate validation rows. The primary neural features are four molar fractions, log10 flow, aqueous-to-organic flow ratio, microfluidic indicator, pH, and four binary missingness indicators. Perform median imputation and neural standardization on training rows, clipping standardized neural features at ±5. The all-missing training-column fallback is zero. Tree tuning uses study-grouped inner folds with inner-training preprocessing. Raw targets are log10 nm standardized on training rows, and raw tree inner scores use log10 nm squared error.

The reference is G0c, four role-specific GIN encoders with cross-component attention, a study embedding, and the primary tabular inputs. Training code fixes three message-passing layers, 128 hidden units, four attention heads, dropout 0.2, batch size 32, AdamW at 0.0005, and at most 150 epochs with patience 30. Report all arm recipes and deviations from the package.

## Run matrix

The exact executable table is defined in [run_inventory.py](step2_package/code/run_inventory.py). P3 real-target arms use seeds 42, 1337, 2026, 7, and 13. Known-lab protocols and synthetic controls use seeds 42, 1337, and 2026.

| Stage | Arms and scope | Runs |
|---|---|---:|
| 1 | Twelve core neural arms on P3 | 2,160 |
| 2 | The same core arms on P1, P2a, and P2b | 864 |
| 3 | GR on P3 and P1 | 204 |
| 4 | AN and three synthetic neural arms on P3 | 504 |
| 5 | S_STRICT, S_NORATIO, S_FIRSTNUM, S_NORANGE on P3 | 720 |
| 6 | Six T1 tree baselines on all protocols, four TR raw arms on P1 and P3, two synthetic tree arms and four tree sensitivities on P3 | 3,264 |
| | **Total scored configurations** | **7,716** |

The 12 core neural arms are G0c, A1, A2, A3, C1, NSE, A4, C2, B1, B2, B5, and E1. T1 uses RF, LGB, and XGB with default and nested settings. TR uses RF and LGB with default and nested settings. SYNT1-RF-def and SYNT1-LGB-def are the synthetic trees. Test RF nested and LGB default without ratios and with strict-position ratios. Nested fits are additional compute within the reported tree runs.

## Estimands and decisions

- **Primary architecture contrasts.** Average seed-level rho within each P3 fold, then give studies equal weight. Compare G0c minus A1, A2, A3 and C1 by paired fold differences, two-sided Monte Carlo sign-flip tests with 20,000 draws, and Holm at family alpha 0.05. Report unadjusted 95% paired bootstrap intervals and leave-one-fold-out ranges as supporting summaries. A directional superiority claim requires the correct sign and the Holm result. NSE is a separate single test. All other architecture and tree comparisons are exploratory. Retain prespecified folds if a comparison is inconclusive.
- **Failures.** Record every scheduled job, test row, failed run, divergence flag, nonfinite prediction, and undefined rho. For primary rho, a constant or undefined correlation contributes zero. A nonfinite prediction makes the corresponding run's rho undefined and zero. Keep flagged finite runs in the reported estimates. If a raw or ranking inference cannot be computed with its full run set, report it unavailable.
- **Ranking utility.** Use G0c on P3. Score lowest-size top one, top-quartile precision, NDCG@3, and range-normalized top-three regret. True minima ties count as hits. Average 20 tie-breaks of predicted ranks per run, then average over seeds and studies. Permute row identities 5,000 times independently by study and share each permutation across all prediction orders from that study. Use one-sided tests with BH across the four measures.
- **D6 absolute prediction.** Report GR and TR raw-scale results in nm alongside log10 nm R² against the geometric training mean. Use P3 GR as the claim-bearing raw model. On P3 studies with at least ten test rows, draw 50 shared support/query splits per study. Query rows are the final n − 5 in each draw and are shared across arms, seeds and k. At k = 0 score native predictions against the geometric training mean. At k = 2, 3, or 5 fit a nonnegative affine recalibration on support rows and compare on query rows with the support mean. The raw GR R² test and GR k = 5 RMSE benefit support distinct, explicitly scoped claims when their lower 95% paired bootstrap bound exceeds zero. Other raw arms and k values are descriptive.
- **Curation sensitivities.** Compare each variant against its arm's reference using the same seeds, same scored row IDs and cleaned size. S_NORANGE removes all range-midpoint rows from training, validation and test and rescales targets on the retained rows. S_FIRSTNUM changes the training/validation target while the paired outcome uses the main endpoint. Report native-target summaries separately. These comparisons test robustness to specific assumptions.
- **D7 and G2.** AN shuffles training and validation labels within study, independently per fold and model seed. Compare the G0c mean ionizable attention column sum against the range of AN fold means and report the paired interval. This describes the model and cannot establish a physical interaction. G2 synthetic labels are a fixed, internally constructed positive control rather than external prediction data. Report recovery and normal-approximation MDEs. SE below 0.0255 is a necessary precision condition for a centered, unadjusted 95% normal interval to fit inside ±0.05. Equivalence needs an explicit inferential rule and evidence beyond this precision check.

## Runtime and provenance

Use Colab G4 through the documented orchestrator after explicit approval. Stage 0 must pass actual deterministic CUDA smoke probes and the CPU R0 suite. Capture the device, Python and installed package versions. Stage archives require their exact scheduled inventory and hashes. Preserve the archive, manifest, environment, run ledger, per-run predictions and diagnostics, derived reports and claim-level checks. A passing local dry run verifies release files, while runtime behavior requires the Colab smoke. The October results are historical. A headline comparison with October is descriptive because curation, splits, model settings and seed allocations can change together.
