# APGI protocol specification release 1.2

Prepared 2026-12-01 from the deposited release 1.1.0 (22 October 2026) and the OSF Amendment 2 filing version (prepared 30 November 2026; to be filed on osf.io/yk29g on 4 December 2026, moved from 1 December). Version strings use `1.2.0`. Every changed field keeps its 1.1.0 text under `v1_1_text` and names its basis under `amended_by`.

## Status

Amendment 2 is not yet filed. Each file records it with `filing_status: pending` and `doi: null`, and `readiness.registration_verified` is false. Until the filing, the registered Amendment 1 wording governs every changed rule. After the filing, `set_amendment_doi.py` records the DOI and date, sets the registration to verified and regenerates MANIFEST.json and VALIDATION.json. This release remains a pre-collection specification, not authorization for recruitment or a claim of validation.

## Authority

The OSF registration as amended by Amendment 2 governs empirical designs, statistical decisions and the equation forms protocols fit. SSOT v1.2 states the canonical core and notation; Amendment 2 notes A2-E35, A2-E41 and A2-E52 map the registered forms to it; every claim of A2-E52 is proved in Lean (apgi-lean, claim CL-47). Amendment 2 §A2.7 lists these companion updates and states that they introduce no rule beyond the amendment.

## Changes common to all protocols

- Version 1.1.0 → 1.2.0; Amendment 2 recorded (number, prepared date, planned filing date, filing document SHA-256, DOI pending) with an amendment history.
- The drive is written S_inst, with the A2-E41 mapping to the registration's u(t); u(t) is the SSOT v1.2 urgency read-out.
- The reduced precision equation carries the A2-E35 note (exact relation to EQ-PREC-ODE-1).
- The registered §1.5 threshold equation is kept, because every protocol fits it, and carries the A2-E52 note: the cost term maps to the per-event increment η_θ·c₂·B(t−1) and δ_reset·B(t) (not separately identifiable, RD-C2-RESET); Δ_info·V_info maps to η_θ·V(t); the additive NE rate and the v1.2 multiplicative NE read-out θ_eff = θ·(1 + γ_NE·g_NE) are not equal and agree only at stationarity (τ_θ·γ_NE^θ·NE = θ*·γ_NE·g_NE).
- The A2.5 parameter-recovery gate and dispositions, the OP-V12 operating-point disclosure and the κ_syn band note (A2-E30 – A2-E34) are recorded under `apgi_parameters`.
- Every prediction carries its OSF Table 15 severity tier as amended (A2.1, A2.3); the A2-E39 and A2-E40 notes are recorded.
- The Data-Admissibility Gate note applies to every EEG-dependent protocol (A2-E8); the §4.3.2(a) excerpt is corrected (A2-E5).
- Source excerpts whose registered wording Amendment 2 changes are corrected where the erratum binds their words, or marked `v1_2_status`.

## Schema

`x-version` 1.2.0. Protocol 1 membership is Pred 1.A–1.G (41 predictions in all: OSF Table 19's 40 plus Pred 1.G). A structured `severity` object is required on every prediction. The amendment object carries `filing_status` and `doi`; a filed amendment must carry a DOI and a pending one must not.

## Protocol 0 — Empirical Prerequisite

Pred 0.B decision arm is the noradrenergic manipulation (atomoxetine 40 mg oral vs identical oral placebo; two added visits; CYP2D6 poor metabolisers excluded; pupil manipulation gate; registered cardiac control b; d ≥ 0.50 and BF₁₀ ≥ 100 without the +15% criterion; power 0.93 at N = 115). The physostigmine arm stays and is reported as a test of cholinergic gain (A2.2, R4). The ≥ 2-failure demotion rule is confirmed present (A2-E40).

Open source/lock requirements:

- Pred 0.B central EEG engagement band/direction/normalization/window and authorized pharmacological protocol must be locked; no fixed dose schedule is authorized by this JSON.
- Replication conjunction power simulation pending.
- Pred 0.A/0.C source alternates > and >= at retention boundary; strict > used provisionally from prediction table; exact-boundary results require source clarification.
- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.
- Amendment 2 filing (planned 2026-12-04) and its DOI must be recorded before this file is cited as registered (B-14).
- Pred 0.B noradrenergic arm: Amendment 2 states no arm-specific falsifier; the generic Scenario E rule is used here. Confirm.
- Pred 0.B noradrenergic arm: the visit order of the oral pair relative to the IV pair and the stopping criteria for the atomoxetine visits are not stated; fix with the study physician before Protocol 0 runs.
- Proxy-gate wording for a failed Pred 0.B (registered 'not cholinergic precision') should be restated for the noradrenergic decision arm.

## Protocol 1 — Cardiac-EEG

New Pred 1.G (Severity A): no-report neural bifurcation test, per-trial late-window (250–500 ms) decoder output, Pred 6.A's two-sided per-participant rule, group 95% Clopper–Pearson majority rule (A2.3, R10). Pred 1.E moves to Severity B with its estimand and decision rule unchanged. Pred 1.F estimand fixed as β_std with a pooled-sample falsifier (A2.1). Pred 1.B falsifier by Scenario E (A2-E9, A2-E10). Gate cited at §4.2.1 (A2-E4).

Open source/lock requirements:

- Main-session QUEST top-up is 30 in Data phases but 50 in session-total paragraph (590 vs 610 including mini-blocks); resolve before acquisition lock.
- Usable-trial minima are explicitly labeled proposals in source; require prospective lock.
- Pred 1.E hierarchical priors, comparator parameterization, observation likelihood and acquisition rules require archived lock.
- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.
- Amendment 2 filing (planned 2026-12-04) and its DOI must be recorded before this file is cited as registered (B-14).
- Pred 1.G trial count per participant and the session in which the no-report block runs must be fixed before the analysis lock; the 610-trial session total does not yet include it.
- Pred 1.G decoder specification (classifier, training trials from the report blocks, cross-validation) must be locked before acquisition.

## Protocol 2 — Somatic-AgentSim

Pred 2.C confirmatory statistic is the median within-seed Kendall τ > 0.3 with a seed-level bootstrap CI; the ≥ 75% leading fraction is a summary (A2-E21, A2-E22). Simulations reported as model predictions state their operating point (OP-V12, r_max a design value). Pred 2.E human-model comparison sits behind the A2.5 recovery gate.

Open source/lock requirements:

- CP-3a calibration, scaled information-matrix pre-check and parameter/observation manifest must pass before confirmatory simulation.
- Pilot convergence archive unverified; pilot data cannot enter confirmatory tests.
- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.
- Amendment 2 filing (planned 2026-12-04) and its DOI must be recorded before this file is cited as registered (B-14).
- Each confirmatory simulation sweep must record its operating point (OP-V12 or stated) in the released configuration before running.

## Protocol 3 — Anticipation-fMRI

Table 15 criteria added: incremental R² > 0.02 (Pred 3.A) and contrast null p > 0.20 (Pred 3.C) (A2-E40). Per-code H5 tiers recorded (A2.1).

Open source/lock requirements:

- Framework integration section labels anticipatory PPI as Pred 3.A, whereas detailed prediction registry assigns it Pred 3.B; this export uses 3.B and flags cross-protocol labeling for amendment.
- Composite-parameter fallback and identifiability evaluation grid require prospective lock.
- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.
- Amendment 2 filing (planned 2026-12-04) and its DOI must be recorded before this file is cited as registered (B-14).
- Pred 3.A incremental R² > 0.02 (A2-E40): the base model over which R² is incremental must be fixed in the analysis manifest.

## Protocol 4 — Metabolic-State Crossover

Pred 4.A re-registered as a uniform conservative criterion shift: Δc = c(depleted) − c(fed); confirmation Δc > 0 with BF₁₀ ≥ 100 and p < 0.0167 in gate-passing sessions; falsifier A2-E42; glucose/β-hydroxybutyrate manipulation gate with β-hydroxybutyrate covariate; vigilance arm as fatigue; sequential Bayes plan (looks at 55/65/75/85/90 analyzable, ceiling 105 enrolled) (A2.4, R8). Data-Admissibility Gate per session with participant exclusion (A2-E3). Attrition ≈ 14% (A2-E6, A2-E7). Pred 4.B and 4.C unchanged at the registered sample.

Open source/lock requirements:

- Level-2 mechanistic timescale model/recovery simulation not specified; ordering deferred, session trends descriptive.
- Threshold-recovery analysis remains exploratory; no primary framework falsification vote.
- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.
- Amendment 2 filing (planned 2026-12-04) and its DOI must be recorded before this file is cited as registered (B-14).
- Pred 4.A load factor: choose between removing cardiac-phase synchronization as the interoceptive-load factor and fully crossing it with load (A2.4 item 4 leaves both open).
- Pred 4.A manipulation gate: the 'intended shift' criterion for capillary glucose and β-hydroxybutyrate (direction, size, time points) must be locked before Protocol 4 collects data.
- Pred 4.A enrollment ceiling of 105 must be confirmed against site capacity at filing (Amendment 2 checklist).

## Protocol 5 — Insula-TMS

Pred 5.A falsifier corrected (A2-E14, A2-E15; vertex check c kept). Pred 5.B falsifier corrected (A2-E16 – A2-E20). Pred 5.C at η² > 0.10 confirmed (A2-E43).

Open source/lock requirements:

- Approved dosimetry/stimulation parameters, persistence during PCI probing and corrected-alpha simulation required before recruitment.
- Companion Tier-2 engagement threshold differs from OSF full-specification gate; OSF gate used here; reconcile before site activation.
- IA moderation family allocation is not fully resolved by the final three-contrast delta-PCI family; require locked analysis manifest rather than importing older p<0.05 prose.
- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.
- Amendment 2 filing (planned 2026-12-04) and its DOI must be recorded before this file is cited as registered (B-14).

## Protocol 6 — Ignition-iEEG

Pred 6.A confirmation with the parametric-bootstrap LRT and falsifier (A2-E46, A2-E47, A2-E50); regional specificity under Pred 6.B (A2-E48, A2-E49, A2-E51). Pred 6.C: AC1 is the decision criterion and RT the behavioral tier (A2-E23 – A2-E27, A2-E36); the v1.1 conjunctive decision rule is corrected. Rejected-trial exclusion wording (A2-E1, A2-E2).

Open source/lock requirements:

- Five samples per 50-ms AC1 window at 100 Hz: finite-sample estimator recovery and power must be archived; otherwise Pred 6.C deferred.
- Absolute contrast grid in OSF conflicts with threshold-relative companion grid; OSF grid governs.
- CE upgrade requires prospective amendment and independent replication in >=12 additional patients.
- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.
- Amendment 2 filing (planned 2026-12-04) and its DOI must be recorded before this file is cited as registered (B-14).

## Protocol 7 — DoC-Biomarker

Pred 7.B is the HEP–PCI double dissociation with DMN falsifier and indeterminate band; HEP group contrast descriptive (A2-E11 – A2-E13). Pred 7.C falsifier by Scenario E on the interaction (A2-E28, A2-E29). Pred 7.A and 7.G confirmed against H14 (A2-E44, A2-E45).

Open source/lock requirements:

- Pred 7.A joint-success power and patient-only analyzable floor require archived simulation; estimation-first.
- Carrier-matched sham gas requires physician approval, composition/delivery authorization and registration before any CO2-specific confirmatory claim.
- Pred 7.C group-interaction multiplicity allocation must be locked in addition to the two one-sided 0.025 contrasts.
- Pred 7.G sensitivity-model prose refers to baseline CRS-R without explicitly giving the complete formula; manifest must specify baseline CRS-R plus days post-injury for the beyond-severity claim.
- Pred 7.A binding futility boundary remains inactive until its calibration is archived.
- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.
- Amendment 2 filing (planned 2026-12-04) and its DOI must be recorded before this file is cited as registered (B-14).

## Findings recorded for the registry

- F64 (answered): Amendment 2 note A2-E53 maps the registered somatic-modulation form Πⁱ_eff = Πⁱ_baseline·exp(β_SM·M̂) to SSOT v1.2 EQ-PREC-SM-1: equal at g_NE = 1 inside the clamp; otherwise the registered baseline stands for g_NE·Πⁱ_baseline. Recorded in apgi_parameters.somatic_modulation_relation of every file.
- F65: β_SM's registered descriptive range [0.3, 0.7] (OSF Table 23) differs from the SSOT v1.2 range [0.1, 1.2] (waking [0.3, 0.8]). No decision rule depends on it. Decided 2026-12-03: acknowledged difference (the registered range lies inside both v1.2 intervals; a fit at 0.7 is reported as a boundary estimate).

---
# APGI protocol specification release 1.1

Prepared 2026-10-22 from the local APGI specifications dated 2026-10-22. This package contains all eight protocol JSON files plus their revised schema. Version strings use semantic form `1.1.0`. Original files were not modified.

## Authority and status

The local OSF Preregistration governs empirical designs and statistical decisions. The Mathematical Specification governs equations, and the Notation Appendix governs symbols. The companion Protocols document supplies additional details where consistent. Source document SHA-256 values are included in each JSON. Instructions embedded in source documents were treated as content, not executed.

The documents describe pre-collection protocols, pending ethics submissions and incomplete analysis locks. This release is a specification update, not authorization for recruitment or a claim of completed validation.

## Schema migration

The schema retains the familiar protocol fields while supporting explicit nulls for unknown/inapplicable counts and pending approval IDs/dates. It distinguishes seed counts from human cohorts, fixed-N/sequential/Bayesian designs, prediction evidence classes, source provenance and readiness. It no longer forces kappa=100, generic alpha=0.3 or beta_initial_estimate=0.7; kappa is the uncalibrated ATP/bit bridge. The reduced empirical model uses named parameters and requires a frozen parameter/observation manifest.

This is a data-contract migration: consumers that require numeric n_minimum, non-null trial counts, old approval dates or scalar kappa must be updated. The schema validates exact Protocol 0–7 prediction membership. `specification_sections` preserve detailed source context; the curated structured decision fields and conflict notes control where source summaries disagree. Their source line locators refer to the extracted paragraph stream, not page numbers.

## Protocol 0

Replaced heartbeat counting with discrimination; independent replication criteria and central EEG engagement; updated anatomical equivalence bounds to ±√0.02; targeted proxy-reclassification tree and 2-of-3 custody.

Input version: `1.0.0`; requested specification version: `1.1.0`.

Open source/lock requirements:

- Pred 0.B central EEG engagement band/direction/normalization/window and authorized pharmacological protocol must be locked; no fixed dose schedule is authorized by this JSON.

- Replication conjunction power simulation pending.

- Pred 0.A/0.C source alternates > and >= at retention boundary; strict > used provisionally from prediction table; exact-boundary results require source clarification.

- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.

## Protocol 1

Updated personalized cardiac windows; N = 62 enrollment/N = 59 power target/N = 48 conditional floor; six-level 480-trial sessions; continuous IA; separate Pred 1.D coupling, 1.E Weibull decision and 1.F trait effect.

Input version: `2.0.0`; requested specification version: `1.1.0`.

Open source/lock requirements:

- Main-session QUEST top-up is 30 in Data phases but 50 in session-total paragraph (590 vs 610 including mini-blocks); resolve before acquisition lock.

- Usable-trial minima are explicitly labeled proposals in source; require prospective lock.

- Pred 1.E hierarchical priors, comparator parameterization, observation likelihood and acquisition rules require archived lock.

- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.

## Protocol 2

Seven architectures; independent CP-3a calibration; scaled identifiability diagnostics; deterministic 1,000-seed-per-condition sweep; human BIC separated from simulation; new exploratory 2.F/2.G.

Input version: `2.0.0`; requested specification version: `1.1.0`.

Open source/lock requirements:

- CP-3a calibration, scaled information-matrix pre-check and parameter/observation manifest must pass before confirmatory simulation.

- Pilot convergence archive unverified; pilot data cannot enter confirmatory tests.

- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.

## Protocol 3

N = 40/36; 200 trials with value/contrast and foreperiod controls; updated ROIs, fMRI pipeline and parameter-identifiability gate; exploratory timing and trait claims separated.

Input version: `2.0.0`; requested specification version: `1.1.0`.

Open source/lock requirements:

- Framework integration section labels anticipatory PPI as Pred 3.A, whereas detailed prediction registry assigns it Pred 3.B; this export uses 3.B and flags cross-protocol labeling for amendment.

- Composite-parameter fallback and identifiability evaluation grid require prospective lock.

- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.

## Protocol 4

N = 64/55/48 across two labs; four sessions and three-level contrast grid; signed 15% d′ contrast and probit GLMM; arousal adjustment is not metabolic mediation; timescale claims deferred/exploratory.

Input version: `1.0.0`; requested specification version: `1.1.0`.

Open source/lock requirements:

- Level-2 mechanistic timescale model/recovery simulation not specified; ordering deferred, session trends descriptive.

- Threshold-recovery analysis remains exploratory; no primary framework falsification vote.

- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.

## Protocol 5

Right-aINS tFUS/dTMS hierarchy; modality-matched sham and engagement gates; separate resting PCI probes; updated contrast family; 95% HDI ROPE equivalence; Tier 3 separate and exploratory.

Input version: `2.0.0`; requested specification version: `1.1.0`.

Open source/lock requirements:

- Approved dosimetry/stimulation parameters, persistence during PCI probing and corrected-alpha simulation required before recruitment.

- Companion Tier-2 engagement threshold differs from OSF full-specification gate; OSF gate used here; reconcile before site activation.

- IA moderation family allocation is not fully resolved by the final three-contrast delta-PCI family; require locked analysis manifest rather than importing older p<0.05 prose.

- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.

## Protocol 6

N = 20/12 CE (Confirmatory-Exploratory) design; 600-trial absolute contrast grid per OSF; distinct LFP/microwire/aINS subsets; fixed-contrast mixture tests; AC1 validation hold; surrogate-controlled >=3-timescale recovery.

Input version: `2.0.0`; requested specification version: `1.1.0`.

Open source/lock requirements:

- Five samples per 50-ms AC1 window at 100 Hz: finite-sample estimator recovery and power must be archived; otherwise Pred 6.C deferred.

- Absolute contrast grid in OSF conflicts with threshold-relative companion grid; OSF grid governs.

- CE upgrade requires prospective amendment and independent replication in ≥ 12 additional patients.

- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.

## Protocol 7

Pred 7.G primary at α = 0.048, N = 80 patients; 300 clean heartbeats and absolute Cz HEP; 7.A estimation-first with four-group AND patient-only McFadden ΔR²; carrier-matched perturbation control; 7.E/7.F exploratory; corrected CRS-R/GOS-E and missingness rules.

Input version: `2.0.0`; requested specification version: `1.1.0`.

Open source/lock requirements:

- Pred 7.A joint-success power and patient-only analyzable floor require archived simulation; estimation-first.

- Carrier-matched sham gas requires physician approval, composition/delivery authorization and registration before any CO2-specific confirmatory claim.

- Pred 7.C group-interaction multiplicity allocation must be locked in addition to the two one-sided 0.025 contrasts.

- Pred 7.G sensitivity-model prose refers to baseline CRS-R without explicitly giving the complete formula; manifest must specify baseline CRS-R plus days post-injury for the beyond-severity claim.

- Pred 7.A binding futility boundary remains inactive until its calibration is archived.

- Final site-specific eligibility, approvals, roles, observation model and executable analysis manifest must be prospectively locked; source specification is not a completed operational study authorization.

## Cross-source resolutions

- Pred 0.C uses OSF ±√0.02, not the companion ±0.10 shorthand.

- Protocol 6 uses the OSF absolute Michelson grid, not the companion c50-relative grid.

- Protocol 5 uses the final OSF three-contrast delta-PCI secondary family; older companion descriptions differ.

- Pred 7.A C-index cannot independently falsify the incremental-prediction claim; the detailed decision rule governs over the abbreviated table.

- Nonsignificance alone does not establish equivalence or falsification. Detailed positive-evidence and indeterminate rules supersede shorthand null statements.

- Generic source paragraphs may still use legacy shorthand; no omitted operational detail, unverified power or unresolved threshold is silently supplied from the old JSON.

## Validation

All eight protocol instances pass the supplied Draft 2020-12 schema with format checking. Forty unique prediction records are present. Trial arithmetic, cohort totals, pending approval fields and original input hashes were checked. See VALIDATION.json. No empirical analysis or power simulation was run.

## 2026-10-22 validation and repository integration audit

The supplied 1.1.0 package passed its original schema and manifest checks. All four cited source-document hashes matched the documents at audit time, and all eight historical input hashes matched the repository's pre-migration files. These are provenance checks, not scientific validation. The original supplied package was backed up separately before this audit; the files in this release have now been updated in place.

Corrections made against the local specifications:

- Protocol 1: set the unresolved main-session QUEST top-up count to null, preserving the source alternatives 30 and 50. Mark usable-trial minima explicitly as proposals pending prospective lock. This does not resolve the conflicting source schedule.
- Protocol 2.C: restore the missing Kendall tau >0.3 criterion, the ±5-trial correlation window, median within-seed tau and seed-level bootstrap interval (OSF Table 6 and detailed Protocol 2.C). Ignition events are not independent replicates.
- Protocol 4.A: align the summary with the signed ≥ 15% proportional margin, BF10 and effect-size requirements; preserve the separate secondary rule for nonpositive baseline d′ (OSF detailed Protocol 4.A).
- Protocol 5.A: replace the universal vertex-sham summary with the binding modality-matched comparisons. Flag 5.C/5.D as conditional on the unresolved IA-moderation multiplicity lock.
- Protocol 6.B: replace nonsignificant occipital dip shorthand with positive model evidence and a direct regional contrast (OSF detailed Protocol 6.B).
- All eight protocols: make the precedence of prediction-specific interval/evidence rules explicit. Nonsignificance and point estimates alone cannot establish equivalence or falsification; no unregistered interval bounds or Bayesian hypotheses have been invented. Source excerpts remain historical context.

Schema and tooling corrections:

- Enforce null kappa while uncalibrated and a positive numeric value when calibrated; restrict the eight reduced quantities to the registered names.
- Pending as well as unsubmitted approvals cannot contain granted approval identifiers/dates or authorize enrollment. Validate readiness booleans, source fields and clinical group counts.
- Replace import-time broad JSON discovery with runtime protocol-only discovery. Add strict JSON parsing, format checks, schema self-validation, cross-field sample/trial/cohort checks, exact eight-protocol membership, report consistency and manifest coverage/checksum validation.
- Add optional local source-hash verification and explicit metadata regeneration. The generated report replaces the ambiguous historical `source_unchanged` flags; it states which checks are reproducible and which scientific/source-lock issues remain unresolved.
- Update repository CI, protocol documentation and mutation regression tests for release 1.1.0. The Python library retains its independent package version.

The previously listed scientific lock requirements remain open. In particular, this audit does not select new statistical hypotheses, supply unverified power simulations, resolve conflicting source thresholds, or authorize study activation.
