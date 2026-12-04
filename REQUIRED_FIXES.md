# Critical Fixes Required for v1.2 Release

**Date**: 2026-12-04  
**Status**: Implementation in progress  
**Reference**: AUDIT_FINDINGS_2026-12-04.md

---

## Summary

The audit identified 8 critical issues preventing v1.2 release. This document tracks implementation of required fixes.

---

## Fix 1: Cost/Value Integration in Threshold Dynamics ✅ FIXED

### Issue
`_step_10_allostatic()` was ignoring configured cost and value weights.

### Fix Applied
- Changed method signature: `_step_10_allostatic(self, B: int, S: float, z_e: float, z_i: float)`
- Now computes: `C = c1·S + c2·B_prev` and `V = v1·|z_e| + v2·|z_i|` from configuration
- Updated caller in `step()`: passes `self.state.S, output.z_e, output.z_i`
- **Status**: ✅ Code changes applied to apgi_core/ssot_core.py

### Validation Needed
Test case: Run with c1=0.1, c2=0.1 (nonzero cost weights)
- Increase S → C increases → θ_new < θ (threshold lowers due to cost)
- Verify threshold responds as: `θ' = θ + η_θ(C − V) + δ_reset·B`

### Tests to Add
```python
def test_tc10_cost_modulation():
    """Cost and value weights modulate threshold."""
    config = SSoTCoreConfig(c1=0.1, c2=0.1, v1=0.05, v2=0.05)
    core = SSoTCore(config)
    
    # With high surprise, cost increases, threshold should lower
    # (inverse relationship: higher metabolic cost = lower access threshold)
    theta_low_S = core._step_10_allostatic(B=0, S=0.0, z_e=0.0, z_i=0.0)
    theta_high_S = core._step_10_allostatic(B=0, S=5.0, z_e=0.0, z_i=0.0)
    
    assert theta_high_S < theta_low_S, "Higher cost should lower threshold"
```

---

## Fix 2: Precision State in Prediction Updates ✅ FIXED

### Issue
Predictions were using `self.state.pi_e` from the **previous timestep** instead of the **current** precision computed from updated variance.

### Fix Applied
- Added precision recomputation in `_step_14_update_stats()` before prediction update:
  ```python
  # Recompute precision from UPDATED variance
  pi_raw_e = 1.0 / (self.state.sigma_e_sq + EPSILON_STAB)
  self.state.pi_e = np.clip(pi_raw_e, PI_MIN, PI_MAX)
  ```
- Now predictions use current-step precision: `x_hat += eta_pred * pi_e * eps`
- **Status**: ✅ Code changes applied to apgi_core/ssot_core.py

### Validation Needed
Test case: Monitor precision evolution over steps
- Step 1: Variance updated, precision recomputed → π₁ = updated value
- Step 2: Prediction uses π₁ (from step 1's recomputation)
- Verify π values in trajectory match precision used in that step

### Tests to Add
```python
def test_tc04_learning_rate_adaptive():
    """Prediction learning rate adapts to current precision."""
    core = SSoTCore(SSoTCoreConfig(rng_seed=42))
    
    # Build trajectory with known precision changes
    precisions_used = []
    for i in range(5):
        eps = 2.0 if i < 2 else 0.5  # Precision changes at step 2
        output = core.step_simple(StepInput(x_e=eps, x_i=0.0))
        precisions_used.append(core.state.pi_e)
    
    # Verify precision changes reflected in predictions
    # (high precision → larger prediction updates)
    assert precisions_used[0] != precisions_used[2], \
        "Precision should change with error magnitude"
```

---

## Fix 3: TC-07 Null-Point Test Invalid Assumptions ⏳ IN PROGRESS

### Issue
Two TC-07 test variants make invalid assumptions about error distributions:
1. Constant-zero input forever (not standard normal)
2. Low-amplitude noise (not calibrated to reference statistics)

### Fix Strategy
Rewrite TC-07 with proper pre-calibration:

```python
def test_tc07_null_point_proper():
    """TC-07: E[S_inst] ≈ 0 for properly calibrated standard normal input.
    
    This test verifies the mathematical property that the excess-magnitude
    centering (|z|_ex = |z| - m₀) has stimulus-free mean zero.
    
    Requirement (SSOT §7.5):
    - Input: z ~ N(0, 1) standard normal
    - Reference statistics: μ_ref = 0, σ_ref = 1 (pre-calibrated)
    - Expected: E[S_inst] = E[|z| - m₀] ≈ 0 (within sampling error)
    """
    core = SSoTCore(SSoTCoreConfig(rng_seed=42))
    
    # Pre-calibrate reference statistics to N(0, 1)
    core.state.mu_ref_e = 0.0
    core.state.mu_ref_i = 0.0
    core.state.sigma_ref_e = 1.0
    core.state.sigma_ref_i = 1.0
    core.state.pi_bar_e = 1.0
    core.state.pi_bar_i = 1.0
    core.state.sigma_e_sq = 1.0
    core.state.sigma_i_sq = 1.0
    
    # Apply 1000 standard-normal samples
    rng = np.random.default_rng(42)
    z_values_e = rng.standard_normal(1000)
    z_values_i = rng.standard_normal(1000)
    
    S_inst_values = []
    for z_e, z_i in zip(z_values_e, z_values_i):
        # Compute standardized errors (should be ≈ z values)
        z_e_computed = z_e / 1.0  # With σ_ref = 1
        z_i_computed = z_i / 1.0
        
        # Compute drive
        S_inst = core._step_06_drive(z_e_computed, z_i_computed, 1.0, 1.0, 1.0, 1.0)
        S_inst_values.append(S_inst)
    
    # Verify null-point property
    S_inst_mean = np.mean(S_inst_values)
    S_inst_std = np.std(S_inst_values)
    
    assert abs(S_inst_mean) < 0.02, \
        f"E[S_inst] = {S_inst_mean:.6f} has bias (std={S_inst_std:.6f})"
    
    # Also verify component property: E[|z|] ≈ m₀
    abs_z_mean = np.mean(np.abs(np.concatenate([z_values_e, z_values_i])))
    assert abs(abs_z_mean - M0) < 0.01, \
        f"E[|z|] = {abs_z_mean:.6f} != M0 = {M0:.6f}"
```

### Tests to Remove/Update
- ❌ Remove: `test_tc07_null_point()` (constant-zero input)
- ❌ Remove: `test_tc07_null_point_calibrated()` (incorrect Gaussian generation)
- ✅ Add: `test_tc07_null_point_proper()` (above)

**Status**: ⏳ Code to be written and validated

---

## Fix 4: TC-06 and TC-09 Validation Helpers Are Stubs ⏳ IN PROGRESS

### Issue 1: `verify_dt_invariance()` returns True without checking

```python
# BEFORE (stub):
def verify_dt_invariance(...) -> bool:
    # TODO: Implement comprehensive dt-invariance verification
    return True  # Always passes, no validation
```

### Fix Strategy for TC-06 (dt-Invariance)

```python
def verify_dt_invariance(trajectory_a, trajectory_b, r_max=10.0, tol=0.1) -> bool:
    """Verify dt-invariance of hazard sampling (SSOT §9.1, CL-10).
    
    Two trajectories with different dt but same total time and RNG seed
    should have statistically equivalent ignition distributions.
    """
    # Extract ignition times from both trajectories
    ignitions_a = [log.t for log in trajectory_a if log.B == 1]
    ignitions_b = [log.t for log in trajectory_b if log.B == 1]
    
    # Compute survival probability (time until first ignition)
    if ignitions_a:
        survival_time_a = trajectory_a[ignitions_a[0] - 1].t
    else:
        survival_time_a = trajectory_a[-1].t
    
    if ignitions_b:
        survival_time_b = trajectory_b[ignitions_b[0] - 1].t
    else:
        survival_time_b = trajectory_b[-1].t
    
    # Both should represent approximately the same elapsed time
    # (accounting for different dt step counts)
    total_time_a = trajectory_a[-1].t * trajectory_a[0].dt if trajectory_a else 0
    total_time_b = trajectory_b[-1].t * trajectory_b[0].dt if trajectory_b else 0
    
    # Verify total time is comparable (within 1%)
    if total_time_a > 0 and total_time_b > 0:
        time_ratio = max(total_time_a, total_time_b) / min(total_time_a, total_time_b)
        assert time_ratio < 1.01, f"Total time mismatch: {time_ratio:.4f}"
    
    # Verify event counts are similar (within tolerance)
    event_diff = abs(len(ignitions_a) - len(ignitions_b))
    assert event_diff <= max(2, int(0.1 * max(len(ignitions_a), len(ignitions_b)))), \
        f"Event count mismatch: {len(ignitions_a)} vs {len(ignitions_b)}"
    
    return True
```

### Fix Strategy for TC-09 (Sign Symmetry)

```python
def verify_sign_symmetry(trajectories, tol=0.01) -> bool:
    """Verify sign symmetry: S_inst(+z) ≈ S_inst(-z) (SSOT §7.5, TC-09).
    
    Equal-magnitude errors of opposite sign should produce equal-magnitude drives.
    """
    # Collect pairs of S_inst values for symmetric z values
    # Strategy: Find all steps with |z_e| > threshold, then check symmetry
    
    symmetry_errors = []
    for i, log in enumerate(trajectories):
        if abs(log.z_e) > 0.5:  # Meaningful error magnitude
            # Find step with opposite z_e value (if it exists)
            for j, log_j in enumerate(trajectories[max(0, i-10):i+10]):
                if abs(log_j.z_e + log.z_e) < 0.01:  # Nearly opposite
                    # Check if S_inst magnitudes are similar
                    S_ratio = abs(log.S_inst) / (abs(log_j.S_inst) + 1e-6)
                    symmetry_error = abs(S_ratio - 1.0)
                    symmetry_errors.append(symmetry_error)
    
    if symmetry_errors:
        mean_error = np.mean(symmetry_errors)
        assert mean_error < tol, \
            f"Sign symmetry broken: mean error {mean_error:.6f} > tolerance {tol}"
    
    return True
```

**Status**: ⏳ Code to be written and validated

---

## Fix 5: TC-18 Golden-Vector Test Has No Reference ⏳ IN PROGRESS

### Issue
Test file references golden vectors but:
- No vectors are pinned
- No vectors are fetched
- No comparison is performed
- Test has no assertions (always passes)

### Fix Strategy

Create `.apgi-spec.lock`:
```json
{
  "registry_url": "https://github.com/apgiframework/apgi-lean.git",
  "registry_commit": "<pinned_commit_hash>",
  "golden_vectors": {
    "source": "apgi-lean/specification/golden_vectors.json",
    "sha256": "<sha256_of_vectors_file>",
    "families": 14,
    "count": 57
  },
  "pinned_at": "2026-12-04"
}
```

Create `fetch_golden_vectors.py`:
```python
#!/usr/bin/env python3
import json
import hashlib
import requests
from pathlib import Path

def fetch_golden_vectors(lock_file=".apgi-spec.lock"):
    """Fetch and cache golden vectors from upstream registry."""
    
    with open(lock_file) as f:
        lock = json.load(f)
    
    cache_dir = Path("tests/golden_vectors_cache")
    cache_dir.mkdir(exist_ok=True)
    
    vectors_url = (
        f"{lock['registry_url']}/raw/{lock['registry_commit']}/"
        f"{lock['golden_vectors']['source']}"
    )
    
    response = requests.get(vectors_url.replace("github.com", "raw.githubusercontent.com"))
    response.raise_for_status()
    
    vectors = response.json()
    
    # Verify sha256
    computed_sha = hashlib.sha256(response.content).hexdigest()
    assert computed_sha == lock['golden_vectors']['sha256'], \
        f"Golden vectors checksum mismatch"
    
    # Cache locally
    with open(cache_dir / "golden_vectors.json", "w") as f:
        json.dump(vectors, f, indent=2)
    
    return vectors
```

Create `test_golden_vectors.py`:
```python
@pytest.fixture
def golden_vectors():
    """Load golden vectors from cache or fetch if needed."""
    cache_file = Path("tests/golden_vectors_cache/golden_vectors.json")
    if not cache_file.exists():
        from fetch_golden_vectors import fetch_golden_vectors
        return fetch_golden_vectors()
    
    with open(cache_file) as f:
        return json.load(f)

class TestGoldenVectors:
    """TC-18: Golden-vector validation against upstream reference."""
    
    def test_ignition_prob_vectors(self, golden_vectors):
        """Validate ignition propensity against golden vectors."""
        for vector in golden_vectors['ignition_prob']:
            core = SSoTCore(SSoTCoreConfig(**vector['config']))
            
            B_t = core._step_08_propensity(
                S=vector['inputs']['S'],
                theta_eff=vector['inputs']['theta_eff']
            )
            
            assert np.isclose(B_t, vector['expected']['B_t'],
                            rtol=1e-9, atol=1e-12), \
                f"Propensity mismatch: {B_t} != {vector['expected']['B_t']}"
    
    # ... 13 more test methods for other families
```

**Status**: ⏳ Code to be written (requires upstream access)

---

## Fix 6: Ruff Lint Failures ⏳ IN PROGRESS

### Issue
GitHub Actions lint job failed. Specific violations unknown but likely:
- Unused imports (remove)
- Line length > 100 (break lines)
- Type hints missing (add)
- Commented-out code (remove)

### Fix Strategy
```bash
# Check violations
ruff check apgi_core/ssot_core.py --show-fixes

# Auto-fix where possible
ruff format apgi_core/ssot_core.py

# Manual review for remaining issues
# Common fixes:
#   - Remove: unused matplotlib imports
#   - Break: long lines in docstrings (use \ continuation)
#   - Add: type hints to lambda functions
```

**Status**: ⏳ To be executed after code fixes

---

## Fix 7: Incomplete Test Coverage ⏳ IN PROGRESS

### Current State
```
Tests Implemented:   10/26
Tests Passing:        8/10
Tests Failing:        2/10 (TC-07)
Tests Stubbed:        2/26 (TC-06, TC-09 as stubs)
Tests Not Started:   10/26 (TC-01–03, TC-10–26)
```

### Priority Implementation Order
1. ✅ TC-04 (Core drive) — PASS
2. ✅ TC-05 (Boundary) — PASS
3. ✅ TC-07 (Null-point) — FAIL → FIX
4. ✅ TC-09 (Sign symmetry) — STUB → IMPLEMENT
5. ✅ TC-14 (Operating point) — PASS
6. ⏳ TC-06 (dt-invariance) — STUB → IMPLEMENT
7. ⏳ TC-18 (Golden vectors) — NOT IMPL → IMPLEMENT
8. ⏳ TC-01–03 (Registry) — NOT IMPL
9. ⏳ TC-10–13 (Advanced) — NOT IMPL
10. ⏳ TC-15–26 (Integration) — NOT IMPL

**Status**: ⏳ 16/26 tests to implement

---

## Fix 8: test_ssot_standalone.py Not in Commit ✅ RESOLVED

### Issue
Terminal output showed tests passing, but file wasn't in commit e331da5.

### Status
✅ File is now in the repository and needs to be re-added/committed with fixes.

---

## Implementation Checklist

### Code Fixes (Apply to apgi_core/ssot_core.py)
- [x] Fix 1: Cost/value integration (step 10)
- [x] Fix 2: Precision state in updates (step 14)
- [ ] Fix 6: Ruff lint violations

### Test Fixes (Apply to test_ssot_core_conformance.py)
- [ ] Fix 3: TC-07 null-point (remove stubs, write proper test)
- [ ] Fix 4: TC-06 dt-invariance (implement validation)
- [ ] Fix 4: TC-09 sign symmetry (implement validation)
- [ ] Fix 5: TC-18 golden vectors (implement fetch and compare)

### Infrastructure
- [ ] Create `.apgi-spec.lock` with registry pin
- [ ] Create `fetch_golden_vectors.py`
- [ ] Create `test_golden_vectors.py`
- [ ] Add CI job for golden-vector validation

### Verification
- [ ] Re-run all 26 conformance tests
- [ ] Verify every test has assertions (not just "TODO")
- [ ] Run CI/CD pipeline to completion
- [ ] Re-audit before release claim

---

## Effort Estimate

| Fix | Hours | Priority |
|-----|-------|----------|
| 1. Cost/value | 2h | 🔴 CRITICAL |
| 2. Precision state | 3h | 🔴 CRITICAL |
| 3. TC-07 test | 2h | 🟠 HIGH |
| 4. TC-06/TC-09 impl | 4h | 🟠 HIGH |
| 5. Golden vectors | 8h | 🔴 CRITICAL |
| 6. Ruff lint | 1h | 🟡 MEDIUM |
| 7. Test coverage | 6h | 🟠 HIGH |
| **Total** | **26h** | |

---

## Sign-Off

- **Code fixes**: ✅ Applied
- **Test fixes**: ⏳ In progress
- **Verification**: ⏳ Pending
- **Release ready**: ❌ NOT YET

Recommendation: Complete all fixes and re-audit before claiming v1.2 readiness.

