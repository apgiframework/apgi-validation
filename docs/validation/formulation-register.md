# Formulation register (APGI-SCI-001, APGI-SCI-002, APGI-SCI-003)

**Status:** implementation declaration. Equation IDs from the Formal Mathematical
Specification are **not yet confirmed** (spec marks them `[CONFIRM IDs]`, AUD-SPEC-03),
so this register uses local IDs (`SCI-F*`) that must be mapped once approved.

## SCI-F1 — accumulated signal and ignition (APGI-SCI-001)

Specification: SSOT v1.2 **EQ-DRIVE-1** (§7.5), the signed precision-weighted excess
**S_inst = Πᵉ_rel·(|zᵉ| − m₀) + Πⁱ_rel·(|zⁱ| − m₀)**, m₀ = √(2/π), Π_rel = Π_eff/Π̄;
ignition iff **S > θ_eff** (strict, EQ-IGN-1) or by the dt-invariant hazard (EQ-HAZARD-1).
SSOT §10.1 prohibits the uncentered drive Π·|z|.

| Entry point | Formula | Conforms to v1.2 |
|---|---|---|
| `apgi_core.reference_v12.drive`, `core_step` | EQ-DRIVE-1 | Yes (reference; golden vectors TC-18) |
| `apgi_core.equations.CoreIgnitionSystem.accumulated_signal` | EQ-DRIVE-1 via `reference_v12.drive` | Yes (2026-12-17) |
| `apgi_core.engine.APGICoreSignal.accumulated_signal` | EQ-DRIVE-1 via `reference_v12.drive` | Yes (2026-12-17) |
| `Theory.APGI_Multimodal_Integration.APGICoreIntegration.compute_accumulated_signal` | EQ-DRIVE-1 | Yes (2026-12-17) |
| `apgi_core.engine.APGISystemDynamics.signal_dynamics`, `APGIEngine.step` | continuous form with excess drive terms | Drive term yes; continuous form pending (SCI-F2) |
| `CoreIgnitionSystem.ignites`, `APGIIgnitionMechanism.hard_ignition` | `S > θ` | Yes |
| `uncentered_signal_v11` (equations, engine) | Πᵉ·\|zᵉ\| + Πⁱ_eff·\|zⁱ\| | **No — non-canonical v1.1 form**, kept to reproduce legacy results |
| `CoreIgnitionSystem.quadratic_surprise_signal` | ½Πᵉ(εᵉ)² + ½Πⁱ_eff(εⁱ)² | **No — explicitly non-canonical**, `SCI-F1-QUADRATIC-LEGACY` |

Verification: `tests/test_scientific_conformance.py` checks every canonical entry point
against `reference_v12.drive` (TC-04), the stimulus-free null point (TC-07) and the strict
equality boundary.

### Adjudication record

* **2026-12-17 (SSOT v1.2):** the library paths returned the v1.1 uncentered drive, which
  SSOT §10.1 prohibits. They now delegate to `reference_v12.drive`. Audit probe
  (Πᵉ=2, zᵉ=0.5, Πⁱ=1, zⁱ=1): quadratic 0.75, v1.1 uncentered 2.0, v1.2 2 − 3m₀ ≈ −0.394.
  The v1.1 form survives only as `uncentered_signal_v11`.
* **Earlier release:** `CoreIgnitionSystem.accumulated_signal` returned the quadratic
  energy form; it was moved to `quadratic_surprise_signal`.
* **Open — declared divergence:** the continuous dynamics
  `DynamicalSystemEquations.signal_dynamics`
  (`dS/dt = −S/τ_S + ½Πᵉ(εᵉ)² + ½Πⁱ_eff(εⁱ)² + σξ`, S clamped ≥ 0) still uses the
  quadratic drive. It is recorded as a strict xfail
  (`test_quadratic_continuous_form_matches_v12_drive`, TC-24) pending the scientific
  authority (AUD-SPEC-03), and is **not** used for the canonical rule.
* **Downstream effect:** `Validation/VP_09` calls `accumulated_signal`; its simulated
  numbers change. VP outputs are synthetic and carry no registered vote. Results computed
  under the uncentered drive need a versioned rerun before citation (SSOT §10.1).

### Protocol simulation models (not canonical)

The synthetic agents and generators in `Validation/` and `Falsification/` keep their own
accumulators. VP-03 and FP-01/04/05 drive S with unstandardised, uncentered error norms and
clamp S at zero, which SSOT §7.6 and §10.1 do not adopt. Their output is not an APGI v1.2
model prediction, carries no registered vote, and needs a versioned rerun on the canonical
core before citation (SSOT §10.1). Since 2026-12-23 their per-step ignition sampling uses
EQ-HAZARD-1 at the OP-V12 design r_max and their θ floor is 0. Trial-level Bernoulli draws
(one per decision window) remain, as SSOT §9.1 allows.

## SCI-F2 — dynamic threshold and dynamics (APGI-SCI-002)

θₜ is dynamically regulated in every entry point; none presents it as a fixed
psychophysical threshold.

| Entry point | Formulation | Integration | dt | Reset / refractory | RNG |
|---|---|---|---|---|---|
| `equations.EnhancedSurpriseIgnitionSystem.step` | continuous reduced form (SDE) | Euler–Maruyama | caller `dt` (s) | as coded in `threshold_dynamics`; **pending approval** | one seeded stream `self.rng` |
| `engine.APGISystemDynamics` | continuous ODE/SDE | Euler | caller `dt` | none declared — **pending** | `self.rng` |
| `full_model.APGIFullDynamicModel.step` | discrete update | explicit per step | 1 step | as coded; **pending** | `self.rng` |
| `model.HierarchicalProcessor` | per-level leaky integration | Euler | default 0.01 s | per level | none |

Approved fixture sets per formulation are **not available** (AUD-SPEC-03); conformance
for SCI-002 therefore remains blocked.

## SCI-F3 — temporal hierarchy (APGI-SCI-003)

Canonical levels implemented in `apgi_core/temporal_hierarchy.py` and used by
`HierarchicalProcessor` (codes `L0`–`L4`, out-of-range overrides raise):

| Level | Range | Representative τ |
|---|---|---|
| L0 | 10–100 ms | 50 ms |
| L1 | 100 ms–3 s | 1 s |
| L2 | 1–30 min | 10 min |
| L3 | hours–days → **1 h–7 d (interpretation)** | 1 d |
| L4 | months–years → **30 d–10 y (interpretation)** | 6 months |

The numeric bounds for L3/L4 and the "shared edge belongs to the lower level" rule at
100 ms are implementation interpretations requiring confirmation (AUD-SPEC-07).

`utils/constants.LEVEL_TIMESCALES` (sensory 0.05 s; organ 0.2 s; cognitive 0.5 s;
homeostatic 2.0 s) is a **physiological sub-level scheme inside L0/L1**, not an
alternative hierarchy; it must not be labelled as L0–L4.
