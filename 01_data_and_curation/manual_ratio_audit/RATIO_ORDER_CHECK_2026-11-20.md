# Molar-ratio order: check against source studies (2026-11-20)

Audit only. Nothing in the draft or the data was changed; no compute was run. Question: the Atlas paper documents the ratio string as ionizable:PEG:sterol:helper, but the model's helper and PEG inputs are the second and fourth numbers of the string (666 of 710 four-number strings; `STEP14_NOTES.md`). Which one matches the source studies?

## Answer

In the six flagged studies I could read, the paper itself lists the helper lipid before the PEG-lipid (or gives roles that settle it), the Atlas string is in the Atlas's documented order, and the model's helper and PEG inputs are therefore **swapped**: 140 of 142 records (the other 2 carry other values, see below). In the unflagged studies the model's inputs were right in three of four studies (26 of 28 records), and wrong in one (a third order). In the one mixed study the Atlas uses both orders inside one study. The flag from the Atlas string alone (a PEG share above the helper share) was right in every flagged study I read; it is not a complete rule, because one unflagged study is also wrong.

## Method

- **Plan fixed first.** `ratio_order_sample_plan.py` (hashed in `ratio_order_check/SAMPLE_PLAN_SHA256SUMS.txt` before any paper was opened). The unit is the study. Strata come from the Atlas string alone: flagged (the fourth number exceeds the second in every four-number string; 27 studies, 444 records), unflagged (in none; 22 studies, 266 records), mixed (3 studies). A seeded draw (seed 20261120) gave a walk order within each stratum; the rule was to read the first 6 flagged, 4 unflagged and 2 mixed studies whose full text could be read, and to log every skip. The prediction written down in advance: flagged studies are in the documented order (inputs swapped), unflagged studies are in the helper-before-PEG order (inputs right).
- **Reading.** Open-access full texts only (publisher pages, PubMed Central author manuscripts, one J-STAGE PDF). No paywall was bypassed and no 403 was worked around. The saved sources are in `ratio_order_check/sources/` with hashes (`SOURCES_SHA256SUMS_2026-11-20.txt`).
- **Evidence.** `ratio_order_evidence.py` records, for every Atlas string of each study read, the paper's quoted statement, the order the paper uses, and a verdict; it stops if a quoted sentence is not found in the saved source. Outputs: `ratio_order_check/EVIDENCE_2026-11-20.csv` (one row per study and string) and `RESULT_2026-11-20.md`. Record counts per verdict come from the manifest.

## Result (records)

| Stratum | Studies read | Swapped | Right | Other (inputs match the paper neither way) | Not found in the text |
|---|---|---|---|---|---|
| flagged | 6 | 140 | 0 | 2 | 0 |
| mixed | 1 | 3 | 6 | 1 | 0 |
| unflagged | 4 | 0 | 26 | 1 | 1 |

- **Flagged (6 of 6 swapped).** In each, the paper's order is ionizable:helper:sterol:PEG (or the roles are stated), for example "CAD lipids, the phospholipid DOPE, cholesterol, and lipid-anchored poly(ethylene glycol) (C14PEG2K) (35:16:46.5:2.5 molar ratio)", while the Atlas string is 35:2.5:46.5:16 and the model's inputs are helper 2.5, PEG 16 (95 records, the largest study in the cohort). The same holds for 10.1038/s41467-022-33157-4 (7 of 8), 10.1073/pnas.1209367109 (5 of 6), 10.1039/d1na00712b (18), 10.1039/d1bm01454d (5) and 10.1126/sciadv.abc2315 (10). The 2 "other" records: a string with an explicit label in the Atlas ("40:2:48:10 (DLinDMA:PEG-DMG:cholesterol:DSPC)") whose inputs are helper 10, PEG 1.5 (the paper has PEG 2), and a record whose ratio text is not four numbers ("variable based on N/P:1.5:38.5:10.5").
- **Mixed (10.1038/s41563-020-00886-0).** The paper writes ionizable:helper:chol:PEG. The Atlas has the same formulations both in that order (6 records, inputs right) and in the documented order (3 records, inputs swapped), plus one string ("60:0.4:30:40") that matches the paper in neither order. So the Atlas is not in one order even inside one study.
- **Unflagged (3 of 4 right).** 10.1248/cpb.c24-00089 (9 records), 10.1016/j.jpha.2024.100996 (15) and 10.1016/j.omtn.2019.01.013 (2): the Atlas string equals the paper's helper-before-PEG order and the inputs are right. 10.1021/acsnano.8b03640: the paper's own order is "7C1: cholesterol: C14PEG2000: 18:1 Lyso PC = 50:29:11:10", the Atlas keeps it, and so the model's inputs are wrong in all three of sterol, PEG and helper (helper input 29, true 10); its second string (50:40:2:8) is not in the readable text.

How much this says about the whole cohort: with 6 of 6 flagged studies swapped, the one-sided 95% lower bound for the share of flagged studies that are swapped is 0.61 (0.05 to the power 1/6). The sample is small and not representative of access: papers I could not read were skipped (below), and the biggest flagged study is in it. I did not weight by records and I made no estimate for the 21 unread flagged studies, the 18 unread unflagged studies or the 2 strings that are not four numbers. If the flagged finding held for every flagged record, about 444 of the 712 cohort records (62%) would have helper and PEG swapped; that is an extrapolation, not a result.

## A second finding: 46 records carry a default ratio vector, not their own string

`ratio_default_vector_check.py` (output `ratio_order_check/DEFAULT_VECTOR_2026-11-20.json`) counts the cohort records whose four encoded ratios equal neither the numbers of the string in the written order nor in the documented order, or whose string is not four numbers: 46 of 712 (6.5%), from 6 studies. **All 46 carry the same vector, ionizable 50, helper 10, sterol 38.5, PEG 1.5** (the MC3-style composition), whatever their string says. They are 39 strings "50:38.5:10:1.5 (Estimated molar ratio 45-55:0-5:35-50:0-10)", 5 other strings with a bracketed label (for example "35:16:46.5:2.5 (ionizable_lipid:cholesterol:DOPE:C14-mPEG2000)", whose own numbers are not used), and 2 strings that are not four numbers ("variable based on N/P:1.5:38.5:10.5", "15:2:25:20+62"). Every record with a bracketed note (44 in the cohort) is in this set. So the molar-ratio inputs are filled with a default for these records, as flow rate, ratio and pH are for others. This makes two statements incomplete: the version 2 Atlas note ("no record has missing ratio text or a missing encoded ratio, so nothing is filled") and the draft's clause that only the flow rate, the ratio and pH were filled. `STEP14_NOTES.md` repeats the first. Neither was changed; the correction waits for your decision, like the rest.

## Limits of the reading

- The script checks that each quoted sentence exists in the saved source. The verdict for each string (swapped, right, other) is my reading of that quote, not derived by the script.
- The bound of 0.61 assumes the 11 readable studies are like the 13 I could not read. They may not be: closed-access papers lean older and toward Elsevier journals, and 4 of the 5 skipped flagged studies are closed-access.

## Skipped (all logged, none dropped silently)

| Stratum | Walk | Study | Reason |
|---|---|---|---|
| flagged | 2 | 10.1038/s41587-019-0247-3 | closed access |
| flagged | 6 | 10.1016/j.jconrel.2005.06.014 | closed access |
| flagged | 7 | 10.1016/j.jconrel.2016.05.059 | closed access |
| flagged | 8 | 10.1016/j.nano.2016.12.014 | closed access |
| flagged | 9 | 10.1039/d5nr00433k | RSC PDF returned HTTP 403, no PubMed Central copy |
| unflagged | 1 | 10.34133/bmr.0017 | publisher page returned HTTP 403, no Europe PMC record |
| unflagged | 3 | 10.1021/jacs.2c12893 | accepted manuscript read; it gives no molar ratios in the text (probably in the supporting information, not available) |
| unflagged | 4 | 10.1002/adma.201606944 | closed access |
| unflagged | 5 | 10.1101/2024.09.27.614859 | bioRxiv page returned HTTP 403 |
| unflagged | 6 | 10.1016/j.cej.2022.136310 | closed access |
| unflagged | 7 | 10.1002/adma.201505822 | accepted manuscript read; no molar ratios in the text |
| mixed | 2 | 10.1016/j.ijpharm.2023.123050 | closed access |
| mixed | 3 | 10.1038/s41551-021-00786-x | PubMed Central copy read; it gives PEG percentages but not the full four-part ratios |

Read: flagged walks 1, 3, 4, 5, 10, 11; unflagged walks 2, 8, 9, 10; mixed walk 1. Deviation from the plan: I fetched flagged walks 10 and 11 before I tried walk 9; walk 9 was inaccessible, so the selection is the same as if I had gone in order.

## What this means

- **The finding stands for a large part of the cohort.** The Atlas curators re-ordered the strings of many studies into the documented order (PEG second) and left others as the paper wrote them; our input table read every string as ionizable:helper:sterol:PEG. The helper and PEG molar-ratio inputs are therefore swapped for most records of the flagged studies, and the draft's marker now has evidence behind "may be swapped".
- **A fix needs a decision, and compute.** Correcting the inputs and rerunning the models would be new compute on the pod (Route N says none, and a pod needs your approval with the hourly price quoted). A per-study order rule would also be needed; the plausibility flag fits the flagged studies I read but is not complete (one unflagged study is in a third order, and the mixed study uses two orders). Without a rerun, the honest options are to state the defect in Methods and Limitations with this evidence, or to leave the marker as it is.
- **Not changed.** The draft (step 14), the Atlas check files, the data and the input table.

## Files

`ratio_order_sample_plan.py`, `ratio_order_check/SAMPLE_PLAN_2026-11-20.md` / `.csv`, `ratio_order_check/SAMPLE_PLAN_SHA256SUMS.txt`, `ratio_order_evidence.py`, `ratio_order_check/EVIDENCE_2026-11-20.csv`, `ratio_order_check/RESULT_2026-11-20.md`, `ratio_order_check/sources/` (13 article pages and one PDF with its text), `ratio_order_check/SOURCES_SHA256SUMS_2026-11-20.txt`, `ratio_default_vector_check.py`, `ratio_order_check/DEFAULT_VECTOR_2026-11-20.json`, this note, `RATIO_ORDER_SHA256SUMS_2026-11-20.txt`.
