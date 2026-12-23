# Correction, 2026-12-23

**The claims that named EEG concepts track the MMSE are withdrawn.** The link is unproven, not
disproven.

## What was wrong
1. **Controls at the ceiling.** The first criterion check used 87 people from ds004504. All 29 controls
   score 30 on the MMSE, so it largely repeated the patient-versus-control difference.
2. **Script 148 had a wrong Williams formula.** It took a second square root of the denominator and did
   not reorient one correlation. For the amplitude-referenced gradient the p value is 0.057, not
   0.040. The script is corrected; the old formula is kept as `williams_superseded`, only so that
   script 269 can reproduce the values first reported.
3. **Ties.** Scripts 123, 129, 143 and 174 broke tied ranks by row order. They now use average ranks.

## What changed
- The primary criterion analysis is script 269, in 100 patients (58 from ds004504, 42 from P-ADIC).
- 0 of 15 concepts is resolved between MMSE and artefact (first reported: 4 of 15). No MMSE association
  survives Holm correction.
- Agreement between two same-day sessions was added: median ICC 0.81 in 68 people.
- Unchanged: six of the 15 concepts fail their checks, the reader study, and all AUC results.

## This analysis is post hoc
It was changed **after the first results were known**. The plan was written on 2026-12-23, before
script 269 was run, and its SHA-256 was recorded at 03:52 UTC. The plan lists what had already been
seen. It is not a preregistration.

Departures from the plan, none of which changes a verdict: the expected sign for amplitude-referenced
maximality was set in the script, because the plan's sign belongs to the rank form; Holm values within
each cohort were added later and are marked `unplanned` in the JSON.

## Files
`correction_2026-12-23/`: the plan, its SHA-256, and the aggregate results (no per-subject values).

## Dates
The code was first committed on 2026-11-16 (commit `460c08805fec3aaf6975e5cd9176977b33f4f35d`). That
version held no analysis plan or protocol. It also held the two readers' blinded grades, which are now
available on request (see the README).
