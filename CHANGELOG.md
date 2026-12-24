# Changelog

All notable changes to `apgi-validation` are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.2.0] — SSOT v1.2 conformance (2026-12-24)

The application version is 1.2.0 (previously 1.3.0), matching the release tag `v1.2.0`. The
configuration-file schema version stays 1.3.0.

### Changed
Simulated numbers from the items below differ from earlier runs.
- **VP-03 and FP-01/04/05 run on the canonical core** through the new `apgi_core/sim_core.py`:
  standardised signed drive, estimated precision, allostatic threshold, single reset, OP-V12.
  Agents ignite on a few percent of steps (VP-03 previously 77–100 %). FP-04 no longer adds
  threshold–surprise coupling or noise terms, and ignores supplied precision, β and M/A inputs.
- **VP-01, VP-04 and VP-05** use the signed excess drive (EQ-DRIVE-1); S can be negative.
- **Hazard sampling.** The per-step state machines in VP-03 and FP-01/04/05 drew Bernoulli(Bₜ)
  every step, which depends on dt (SSOT §10.1). They now use EQ-HAZARD-1 with the OP-V12 r_max.
- **r_max default** is 10 s⁻¹ (OP-V12 design value) in `APGIParameters` (full model) and the
  `equations` parameters; the former 100 s⁻¹ placeholder may not back a model prediction (§9.3).
- **θ floor 0** in `HierarchicalProcessor`, the Turing machine, VP-03, FP-01 and FP-04 (§8.2).
- Release records drop the Amendment 2 DOI step (§32).

### Security
- pillow ≥ 13.0.0; the unused sphinx dependency (and docutils) is removed. CVE-2026-137940 has no
  fixed release and is ignored in `pip-audit`; the repository does not call `ImageMath`.

### Fixed
- VP-03 Πⁱ and α lesion agents changed attributes that nothing read, so they lesioned nothing.
- FP-01 threshold and precision ablations were overwritten on the first step.
- FP-05 `EvolvableAgent.conscious_access` drew a new random event on every read; it now returns the
  event sampled by the last `step()`.
- macOS GUI crash (bus error in `update()`): font resolution no longer creates throwaway Tk
  roots, and the GUI tests keep their interpreters alive.

## [Unreleased] — SSOT v1.2 verification fixes (2026-12-05)

### Fixed
- **Installed CLI could not start.** The wheel shipped `apgi-cli = "main:cli"` without `main.py`
  (top-level modules are not collected by `packages.find`). `pyproject.toml` now lists `main` and
  the seven `*_GUI` launchers as `py-modules` and ships `config/` (schema, templates) beside them.
- **Test collection aborted without a master key.** `main.py` ran the secret policy at import time
  and called `sys.exit(1)`, so any test module importing `main` crashed collection (and import wrote
  `.keys/`). The policy now runs when a CLI command starts; commands still refuse to run without
  `APGI_MASTER_KEY` (or the explicit dev flag).
- **SSoTCore.** The standalone core kept its own arithmetic (EMA reference statistics, an ad hoc
  Π̄ average, hard-coded η_pred = 0.1, per-step Bernoulli "trial window") and accepted NaN inputs,
  any timestep and any floor. Every step now runs through `reference_v12.core_step`, so SSoTCore is
  bit-identical to the reference; `SSoTCoreConfig` validates finiteness, EQ-STEP-1, θ_floor = 0,
  Π bounds, ρ_retain, sign constraints and EQ-PRED-1, and refuses per-step Bernoulli sampling.
  `tests/test_ssot_standalone.py` tested a private copy defined inside the test; it now tests the
  shipped class against the reference.
- **Positive θ floor.** `APGIParameters` (full model), `CanonicalModel` (v12), `SSoTCoreConfig` and
  `reference_v12.core_step` refuse a floor above 0 (SSOT §8.2, §10.1 prohibited shortcut).
- GUI defects found by driving the windows on a real display: the Parameters tab was built before
  its parameter table existed (no sliders; `reset_parameters` raised KeyError); every validation run
  discarded its own FINAL RESULT and completion status from the update queue; status/results updates
  were dropped when the queue was full; `update_summary` raised on reports without tier results; the
  Falsification GUI crashed (UnboundLocalError) when a protocol with numeric parameters was selected.
- `DataCollector.get_recent_data` allowed two tables that do not exist and refused the two the GUIs
  read, so every history/trend/analytics view was empty. `LogAnalyzer` default patterns lacked
  `security_patterns` (KeyError on analysis). `DataValidator` raised KeyError when no timestamp
  column was assessed. `InputValidator` opened files with `open(path, "rb", encoding=...)`, which
  raises for every file.

### Tests and coverage
- `tests/test_gui_real_tk_operation.py`: every GUI built on a real Tk display and its handlers
  driven (selection, parameters, status/progress/results, settings, alerts, exports, analytics,
  workers, real subprocess runs, protocol execution). CI installs Tk and xvfb; the coverage gate
  (55%) is enforced on the headless run plus the real-display run (`--cov-append`).
- Three files of always-skipping tests (65 tests that imported names that do not exist) were
  rewritten against the shipped APIs; new contract tests for input validation, cross-protocol
  consistency, the phenotype mapper, the data collector and packaging.
- Permission-denial tests skip when run as root (root bypasses file modes).

## [Unreleased] — register remediation, round 3

### Removed fabricated results (APGI-INT-003, S4-VAL-12.4)
- VP_15 empirical branch returned invented "EMPIRICAL_VALIDATED" passes; now NOT_EVALUATED.
- VP_07 P7.1–P7.3 inputs were chosen so p < 0.01 by construction; now NOT_EVALUATED without EEG data.
- Assumed data-quality scores (0.8/0.9), fixed 85 % quality improvement, fixed n_obs in BIC,
  fabricated p = 1.0, and always-passing performance gates replaced by measurements or explicit "not computed".

### Added
- Deviation register with exploratory propagation into results, K-gates and reports (APGI-REP-004).
- AES-256-GCM at-rest encryption for backups/datasets (APGI-API-003).
- Per-data-class retention policy and enforcement (APGI-DAT-003; periods pending approval).
- Acquisition-quality checks (S4-VAL-12.2); health checks with structured alerts (APGI-IMP-003).
- Build record + SBOM per main build, release-certificate CLI, PR change-impact template (APGI-IMP-001, REL-001/003/005).
- Notation inventory scan (APGI-SCI-004); parameter provenance in validation reports (APGI-SCI-005).
- Cloud Run Job IaC for the isolated validation runner (S4-VAL-14; not deployed).
- `ProtocolResult.export_for_exchange()` (APGI-INT-001); framework-vote eligibility (APGI-VAL-001).

### Changed
- Validation report schema 2.0.0: required `deviations` and `parameter_provenance`.
- Measurement equations take an optional `rng`; the orchestrated model passes its seeded stream (APGI-REP-002).
- CLI validation scores are labelled simulation-based (APGI-SCI-007).

---

## [Unreleased] — APGI v1.2 validation-specification remediation

Implements the code-actionable items of the v1.2 software-validation registers.
Full item-by-item status: `docs/validation/traceability.md`. Items needing data,
approvals or other components remain **blocked** and are not reported as done.

### Breaking (scientific)
- `CoreIgnitionSystem.accumulated_signal` now computes the specified
  Sₜ = Πᵉ|zᵉ| + Πⁱ_eff|zⁱ| (APGI-SCI-001); the old quadratic form is
  `quadratic_surprise_signal` (non-canonical). Ignition is strictly `S > θ`.
- `HierarchicalProcessor` uses the canonical L0–L4 hierarchy (APGI-SCI-003);
  level names are now `L0`…`L4`; `num_levels` default 5.
- Power/sample-size helpers raise `UnsupportedMethodError` /
  `MissingScientificDependencyError` instead of returning 0.8 / 50 (APGI-REP-003).
- Hurst estimation raises `ScientificComputationError` instead of returning 0.5 (APGI-INT-003).
- `ProtocolResult` cannot report `success` when incomplete (APGI-API-004) and
  carries schema/protocol/producer versions and dataset provenance (APGI-INT-001, DAT-004).

### Breaking (security/operations)
- Authentication is enforced unless `APGI_ENFORCE_AUTH=0` is set explicitly;
  `--headless` uses the same gate; dev opt-outs and ephemeral master keys are
  refused when `APGI_ENV=production` (APGI-IMP-002). No implicit admin override (API-002).
- Protocol definitions load only after the registered lock verifies
  (`config/protocol_lock.json` trust anchor, per-file SHA-256); any failure aborts
  the whole load (APGI-REP-001, PRO-002).
- `data_repository/empirical_data/` renamed `synthetic_data/`; labels are `synthetic` (S4-VAL-13.5).

### Added
- Record provenance labels, research-store guard (`utils/data_provenance.py`).
- K1–K8 catalog and interval/band/sufficiency classifier (`utils/kgate.py`);
  registered estimators (`utils/psychometrics.py`); signed validation reports
  (`utils/validation_report.py`, `config/schemas/validation_report.schema.json`).
- Consent gate and lineage-wide withdrawal (`utils/consent_gate.py`);
  quarantine/reconciliation (`utils/data_quarantine.py`).
- Release certificate and certificate-before-deposit gate (`utils/release_certificate.py`).
- `release/` reproducibility package (12 artifacts) with builder/verifier.
- `CITATION.cff`, terminology scan, content/history secret scan.
- Validation governance documents under `docs/validation/`.
- CI: `validation-gates.yml` (registered rules, synthetic fixtures, result classification).

### Fixed
- CI-NOLDS (nolds 0.6.3 import failure on Python 3.11): scoped import shim (`apgi_core/_nolds_compat.py`); setuptools stays current (84.2.1) so pip-audit advisories remain fixable.
- CI-BANDIT: severity/confidence policy moved to supported CLI flags.
- CI-ISORT: import order.
- CI-MEMORY: `oom_fixture` left `RLIMIT_AS` at 10 MB after nested use, so later
  allocations raised MemoryError; it now restores limits re-entrantly.
- CI-SEMGREP: GitHub Actions pinned to commit SHAs; NPZ loading uses
  `allow_pickle=False`; TAR restore no longer extracts the whole archive per
  member (it ignored component selection and `overwrite`); reviewed false
  positives annotated.
- NumPy 1.26 compatibility of `metabolic_cost` (APGI-REP-005); seeded RNG streams (REP-002).
- Docker builds from `requirements.lock` on a digest-pinned base (APGI-IMP-001).
- Six non-canonical APGI expansions corrected (APGI-SCI-006).

---

## [Unreleased] — APGI protocol specification 1.1.0

Brings this repository into line with protocol specification release 1.1.0,
as already adopted by `apgi-framework`. The package version (`1.3.0`) is
independent of the specification version.

### Protocol specification

- `protocols/` now holds the 1.1.0 release, byte-identical to apgi-framework:
  all eight `protocol_*.json` files, `schemas/protocol.schema.json` (Draft 2020-12,
  `x-version` 1.1.0), `CHANGELOG.md`, `VALIDATION.json` and `MANIFEST.json`. The
  previous files mixed 1.1.0 and 2.1.0 version strings from the pre-release lineage.
- `scripts/validate_protocols.py` and `tests/test_validate_protocols.py` (ported
  from apgi-framework) check schema conformance, cross-field arithmetic, exact
  Protocol 0–7 membership, null κ while uncalibrated, pending-approval rules and
  MANIFEST checksums. Run with `make protocols-check`; CI runs it before the test
  suite.
- `protocols/apgi_protocol_template.json` → `config/apgi_protocol_template.json`.
  The template predates 1.1.0, and the release folder may only contain files
  covered by `MANIFEST.json`.

### Data contract

- `utils/protocol_loader.py` reads the 1.1.0 fields: `study_status` (replaces
  `validation_status`), `submission_blocking_issues` (replaces `caveats`), and
  per-prediction `status`, `indeterminate_rule`, `confirming_thresholds` and
  `falsifying_thresholds`. New: `SPECIFICATION_VERSION`, `Verdict`,
  `classify_prediction()` and `spec_prediction_results()`.
- `utils/protocol_schema.py` adds `PredictionStatus.INDETERMINATE`.
- Registered predictions are reported with the 1.1.0 three-way rule: a failure to
  confirm is not falsification. `VP_09`, `VP_20`, `VP_22`, `FP_04` and `FP_09`
  previously matched legacy keys (`"P1a"`, `"P6a"`, …) that never occur in the
  JSON (`"Pred 1.A"`, …), so every registered prediction was reported FAILED. They
  now link only simulation checks that implement the registered test
  (`Pred 6.A` ← V20.1, `Pred 6.C` ← V20.2, `Pred 3.C` ← P5c); the rest are INDETERMINATE.

### Protocol numbering

- `utils/protocol_registry.py` registers APGI-P00–P07 against the real 1.1.0
  filenames (it pointed at six files that no longer exist) and corrects
  cross-links that used the pre-1.1 numbering: TMS → P05, agent simulations and
  somatic-marker identifiability → P02, fMRI anticipation → P03, DoC → P07.
- `VP_22_FMRIAnticipationExperience` loads APGI-P03 (fMRI anticipation) rather than
  APGI-P05 (causal TMS). Its internal `P5a`–`P5d` keys are unchanged.
- `Validation_GUI.py` extended-protocol labels and
  `Theory/APGI_Somatic_Marker_Identifiability.py` follow the same numbering.

### Naming

- Project name unified as *Allostatic Precision-Gated Ignition* in `pyproject.toml`,
  `main.py`, `README.md` and `docs/Validation.md` (previously "Adaptive Pattern
  Generation and Integration" and "Active Perception and Global Ignition").

### Not changed

- Model defaults in `config/*.yaml` and `utils/threshold_registry.py` are not
  re-derived from 1.1.0 here. Several sit outside the registered ranges
  (e.g. `theta0: 0.03` vs θ₀ band 0.25–0.85; sigmoid `alpha: 8.0`/`10.0` vs
  `gamma_sig` 2–7.5; `tau_S: 1.0` vs 0.2–0.5 s) and need a deliberate review.
