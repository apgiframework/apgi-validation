# APGI v1.2 Release Checklist — apgi-validation

**Last updated**: 2026-12-23
**Governing record**: APGI Single Source of Truth v1.2 (2026-12-09), §24 (conformance tests),
§30 (blockers), §31 (acceptance criteria)
**Status**: canonical core conforms; CI green is required on the commit to be tagged; external
gates listed below remain open.

The application version (1.3.0) is independent of the APGI framework release (v1.2) and of the
protocol bundle (1.2.0); see `docs/validation/release-procedure.md` §1.

---

## 1. Repository gates (checked on the candidate commit)

- [x] `scripts/validate_protocols.py`: all 8 protocols valid, bundle 1.2.0
- [x] `scripts/build_release_package.py --check`: release package matches controlled sources
- [x] `ruff check .`, `black --check .`, `isort --check-only .`, mypy allowlist
- [x] Golden vectors pinned (`.apgi-spec.lock`): apgi-lean commit
      `dd662cc5d7cbdb91909a54c8346617c157b3a978`, SHA-256 `a1b12ce0…0ecb`, 57 vectors in 14 families
- [x] Every library drive path computes EQ-DRIVE-1 (SSOT §7.5); the uncentered v1.1 form,
      prohibited by §10.1, is kept only as `uncentered_signal_v11`
- [x] θ_floor = 0 enforced in every canonical path (§8.2, §10.1)
- [x] OP-V12 declared: γ_sig = 7.5, θ₀ = 0.62 AU, r_max = 10 s⁻¹ → floor 0.0095, baseline 0.095 s⁻¹ (B-13)
- [ ] CI green on Python 3.11 and 3.12 for the commit to be tagged (`tests.yml`, `validation-gates.yml`,
      `quality-and-performance.yml`)

## 2. Conformance tests (SSOT §24) — where each is checked

| TC | Checked in this repository | Notes |
|---|---|---|
| TC-04 | `tests/test_scientific_conformance.py`, `tests/test_ssot_standalone.py` | all drive paths equal `reference_v12.drive` |
| TC-05 | `tests/test_ssot_core_fixed.py`, `tests/test_scientific_conformance.py` | boundary and strict hard threshold |
| TC-06 | `tests/test_ssot_core_fixed.py`, `tests/test_ssot_core_conformance.py` | hazard dt-invariance |
| TC-07 | `tests/test_ssot_core_*.py`, `tests/test_scientific_conformance.py` | null operating point |
| TC-09 | `tests/test_ssot_core_*.py` | sign symmetry |
| TC-10 | `tests/test_scientific_conformance.py::test_tc10_precision_and_ne_clamps_hold_every_step` | clamps hold every step; clamped fractions reported by `reference_v12.clamp_report` |
| TC-13 | `reference_v12.core_step`, `SSoTCoreConfig` | NaN/Inf and EQ-STEP-1 handling |
| TC-14 | `tests/test_ssot_core_*.py`, `tests/test_ssot_standalone.py`, `reference_v12.operating_point` | soft floor report |
| TC-18 | `tests/test_golden_vectors.py` | 57 vectors, rel 1e-9 / abs 1e-12 |
| TC-24 | `tests/test_scientific_conformance.py` | declared divergence `SCI-F1-QUADRATIC-LEGACY` is a strict xfail |
| TC-26 (partial) | `scripts/validate_protocols.py`, `tests/test_protocol_lock_enforcement.py` | schema, cross-field and lock checks and the Amendment 2 edit trace; comparison with the locked OSF record is not automated |
| TC-01, 02, 03, 11, 12, 17, 22, 23 | apgi-lean (`test_twins.py`, `test_registry_files.py`, Lean build) | not reproducible from this repository |
| TC-08, 15, 16, 19, 20, 21, 25 | not covered here | need recovery runs, data or cross-repository audits |

## 3. External gates (SSOT §30.1, §32)

- [ ] **B-11** — release tag `v1.2.0` and version DOI 10.5281/zenodo.25024109 (the tag closes it)
- [ ] **B-14** — OSF Amendment 2 filed 2026-12-09 as an update to osf.io/yk29g; no separate
      amendment DOI exists (SSOT §32). Closes when the verified filing record and its digest are
      entered in the release manifest. The bundle records the filing as pending until then
- [ ] **B-16** — corpus re-pin at release (`release_repin.py`, apgi-lean)
- [ ] **B-07**, **B-17** — waived by the author for v1.2 (2026-12-09); not performed. No statement
      in this repository is an independent review.

## 4. Tagging

Tag only a commit whose CI is green on every workflow above. Creating the tag and the archive is
the release authority's decision (`docs/validation/release-procedure.md` §3).
