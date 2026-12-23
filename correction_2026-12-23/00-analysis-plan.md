# Analysis plan: P1 criterion check in patients only

Written 2026-12-23, before script 269 existed or was run. SHA-256 is in `00-analysis-plan.sha256` and was sent to the project conversation before computing.

## This plan is post hoc
The published check used 87 people from ds004504, including 29 controls who all have MMSE 30. Reviewing it led to this change. The following were already seen and could have influenced the plan:
- the published all-87 table, and a patients-only table for all 15 concepts in ds004504 (58 patients: no concept criterion-dominated, relative theta nominally artefact-dominated);
- correlations of 12 related spectral markers with MMSE within Alzheimer's disease in ds004504 (36) and P-ADIC (42: theta/alpha -0.54, relative theta -0.59, alpha frequency +0.55), and with MoCA in BrainLat (25);
- the MMSE distributions of both cohorts, the EasyCog battery, and a preview of between-session ICCs (66 people, old numbering map).
The 15 P1 concepts in P-ADIC's Alzheimer's patients have not been correlated with MMSE. They are close relatives of the markers above, so this is not an independent confirmation.

## Data (fixed)
- **ds004504:** the 58 patients (36 AD, 22 FTD) of the published 87. Features `channel_clean`.
- **P-ADIC:** the 42 AD patients in `padic_channel_clean`. For the 28 P-ADIC MCI recordings present in both feature sets, all concepts are identical, so the configuration is the same (20 Hz ceiling, 24 windows of 4 s, per-channel scaling, `aggregate_subject`).
- **P-ADIC MMSE:** field `m`. File name, column and row were checked against the recording used for all 42. The score is identical across repeat recordings of a patient, so it belongs to the patient, not the recording. The file gives EEG dates but no MMSE date, so the interval is unknown. One patient scores 30 and stays in the primary analysis.
- No control enters any primary analysis.

## Definitions (fixed)
- Rank correlation with average ranks. ds004504: partial Spearman adjusted for diagnosis (AD or FTD). P-ADIC: Spearman.
- **Expected direction** with MMSE: opposite to `CLINICAL_DIRECTION` in script 129. The four concepts without one (both asymmetries, aperiodic exponent, spectral entropy) take the sign of the CAUEEG dementia-versus-control difference, reversed. The artefact correlation takes the sign of the concept-instrument correlation in CAUEEG. Signs therefore never come from the test patients.
- **Per cohort:** rho with a 95% interval (Fisher z, variance 1.06/(n-3-k), k = covariates).
- **Pooled:** random effects (DerSimonian-Laird) on Fisher z over the two cohorts, with Q, I2 and the fixed-effect value. With two cohorts the between-cohort variance is poorly estimated, so cohort values are always shown beside the pooled one.
- **Concept versus artefact:** D = oriented rho(artefact) - oriented rho(MMSE). Per cohort: Williams's test with the formula and orientation of script 129. Pooled: D weighted by n-3, 10,000 bootstrap resamples within cohort and diagnosis, percentile interval, two-sided p. The two-sided p is twice the smaller tail share.
- **Multiplicity:** Holm across the 15 concepts, separately for the MMSE association and for D. Unadjusted p values are shown.

## Verdict rule (fixed)
1. **MMSE association supported:** pooled rho in the expected direction, Holm p < 0.05, and the same sign in both cohorts. **Nominal:** the same with only unadjusted p < 0.05. Otherwise **not shown**.
2. **Criterion-dominated:** D interval below zero with Holm p < 0.05, and the MMSE association at least nominal. **Artefact-dominated:** D interval above zero with Holm p < 0.05. **Unresolved:** everything else. Verdicts that hold only without Holm are labelled nominal and are not counted as resolved.
3. The paper's tallies, abstract and conclusions follow these verdicts whatever they are.
4. The failures found by other checks (wide-band artefact tracking on all 87; no response to amplitude) are re-described, not re-decided, by this analysis. The wide-band comparison is repeated in ds004504 patients and reported.

## Sensitivity (reported, never used for the verdict)
Age added as a covariate; AD only in both cohorts; P-ADIC without the patient scoring 30; the all-87 analysis; BrainLat AD patients with MoCA (not pooled); the stored EasyCog results as published (they mix diagnoses and controls; the raw data are not opened).

## Amplitude-referenced concepts
Gradient, maximality and asymmetry from globally scaled data, in patients only: ds004504 from `global_clean`; P-ADIC AD extracted anew with the same functions and windows. Same statistics. Holm across the three.
Script 148 computes Williams's test differently from script 129: it takes a second square root of the denominator and does not reorient the artefact-MMSE correlation. This was found by reading the code; the corrected p has not been computed. Its published values will be reproduced with its own formula, then recomputed with script 129's formula, and both reported.

## Validity against use
Spearman across the 14 classifier concepts between |pooled patients-only rho| and the stored permutation importance, for each of the four tasks. A correlation of about 0.53 is needed for p < 0.05 at n = 14, so a null result cannot exclude a moderate relation.

## Between-session agreement
The 15 concepts from `protocol_ecd` and the current `protocol_pho` (ds006036 v1.1.0), matched by participant ID (68 people): ICC(3,1) with percentile intervals from 10,000 subject resamples. These are the dataset authors' preprocessed files run through script 260, not P1's own cleaning. The sessions are on the same day under different conditions, so this is not test-retest across days.

## Gate
Script 269 first reproduces the published all-87 values (script 129: rho with MMSE and artefact, Williams p, all 15 concepts; script 148: three concepts). If any differs by more than 1e-6, stop.

## Expected precision
100 patients detect a pooled |rho| of about 0.28 at unadjusted p < 0.05 with 80% power, and about 0.37 at the strictest Holm step. Missing evidence is not evidence of absence.
