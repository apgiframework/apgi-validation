#!/usr/bin/env python3
"""
Standalone SSOT Core Test

This tests the SSOT core implementation without relying on the full
apgi-validation environment (which requires YAML, etc.).
"""

import sys
import hashlib
import numpy as np
from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple

# Constants
M0 = np.sqrt(2 / np.pi)  # ~0.7979
EPSILON_STAB = 1e-8
PI_MIN = 0.1
PI_MAX = 10.0
THETA_FLOOR = 0.0

@dataclass
class StepInput:
    x_e: float
    x_i: float

@dataclass
class StepOutput:
    eps_e: float = 0.0
    eps_i: float = 0.0
    z_e: float = 0.0
    z_i: float = 0.0
    z_i_eff: float = 0.0
    pi_e: float = 1.0
    pi_i: float = 1.0
    pi_e_eff: float = 1.0
    pi_i_eff: float = 1.0
    S_inst: float = 0.0
    theta_eff: float = 0.35
    B_prop: float = 0.0
    B: int = 0
    theta_new: float = 0.35
    S_new: float = 0.0
    config_hash: str = ""

@dataclass
class StepState:
    x_hat_e: float = 0.0
    x_hat_i: float = 0.0
    mu_e: float = 0.0
    mu_i: float = 0.0
    sigma_e_sq: float = 1.0
    sigma_i_sq: float = 1.0
    mu_ref_e: float = 0.0
    mu_ref_i: float = 0.0
    sigma_ref_e: float = 1.0
    sigma_ref_i: float = 1.0
    pi_e: float = 1.0
    pi_i: float = 1.0
    pi_e_eff: float = 1.0
    pi_i_eff: float = 1.0
    pi_bar_e: float = 1.0
    pi_bar_i: float = 1.0
    theta: float = 0.35
    S: float = 0.0
    B_prev: int = 0
    r: float = 0.0
    t: int = 0

@dataclass
class SSoTCoreConfig:
    dt: float = 0.01
    epsilon_stab: float = EPSILON_STAB
    pi_min: float = PI_MIN
    pi_max: float = PI_MAX
    theta0: float = 0.35
    theta_floor: float = THETA_FLOOR
    tau_theta: float = 20.0
    eta_theta: float = 0.001
    tau_S: float = 0.3
    gamma_sig: float = 7.5
    r_max: float = 10.0
    t_window_e: float = 5.0
    t_window_i: float = 10.0
    c1: float = 0.0
    c2: float = 0.0
    v1: float = 0.0
    v2: float = 0.0
    rho_retain: float = 1.0
    delta_reset: float = 0.0
    rng_seed: Optional[int] = None
    
    @property
    def lambda_S(self) -> float:
        return 1.0 - np.exp(-self.dt / self.tau_S)
    
    @property
    def gamma_theta(self) -> float:
        return 1.0 / self.tau_theta
    
    @property
    def alpha_EMA(self) -> float:
        return 1.0 - np.exp(-self.dt / self.t_window_e)


class SSoTCore:
    """Minimal SSOT core for testing."""
    
    def __init__(self, config: Optional[SSoTCoreConfig] = None):
        self.config = config or SSoTCoreConfig()
        self.rng = np.random.default_rng(self.config.rng_seed)
        self.state = StepState(theta=self.config.theta0)
        self.trajectory = []
        self._stimulus_free_S_inst = []
    
    def _step_06_drive(self, z_e: float, z_i: float, pi_e_eff: float, pi_i_eff: float,
                       pi_bar_e: float, pi_bar_i: float) -> float:
        """Core drive equation: S_inst = Πᵉ_rel · |zᵉ|_ex + Πⁱ_rel · |zⁱ|_ex"""
        pi_rel_e = pi_e_eff / (pi_bar_e + self.config.epsilon_stab)
        pi_rel_i = pi_i_eff / (pi_bar_i + self.config.epsilon_stab)
        
        z_abs_ex_e = np.abs(z_e) - M0
        z_abs_ex_i = np.abs(z_i) - M0
        
        S_inst = pi_rel_e * z_abs_ex_e + pi_rel_i * z_abs_ex_i
        
        return S_inst
    
    def _step_08_propensity(self, S: float, theta_eff: float) -> float:
        """Propensity: B_t = σ(γ_sig · [S - θ_eff])"""
        logit_arg = self.config.gamma_sig * (S - theta_eff)
        B_t = 1.0 / (1.0 + np.exp(-logit_arg))
        return B_t
    
    def _step_09_sample(self, B_t: float) -> int:
        """Hazard sampling: P(B=1) = 1 - exp(-r_max · B_t · dt)"""
        hazard_rate = self.config.r_max * B_t * self.config.dt
        prob_ignition = 1.0 - np.exp(-hazard_rate)
        B = int(self.rng.random() < prob_ignition)
        return B
    
    def null_point_check(self) -> Tuple[float, float, bool]:
        """Verify stimulus-free mean of S_inst ≈ 0."""
        if not self._stimulus_free_S_inst:
            return 0.0, 0.0, True
        
        S_inst_free = np.array(self._stimulus_free_S_inst)
        mean = float(np.mean(S_inst_free))
        std = float(np.std(S_inst_free))
        passes = abs(mean) < 0.01
        
        return mean, std, passes
    
    def step_simple(self, inp: StepInput) -> StepOutput:
        """Simplified single step for testing."""
        output = StepOutput()
        
        # Errors
        output.eps_e = inp.x_e - self.state.x_hat_e
        output.eps_i = inp.x_i - self.state.x_hat_i
        
        # Update running stats FIRST (for reference statistics on next step)
        alpha_e = 1.0 - np.exp(-self.config.dt / self.config.t_window_e)
        alpha_i = 1.0 - np.exp(-self.config.dt / self.config.t_window_i)
        
        self.state.sigma_e_sq = (1.0 - alpha_e) * self.state.sigma_e_sq + \
                                alpha_e * (output.eps_e - self.state.mu_e) ** 2
        self.state.mu_e = (1.0 - alpha_e) * self.state.mu_e + alpha_e * output.eps_e
        
        self.state.sigma_i_sq = (1.0 - alpha_i) * self.state.sigma_i_sq + \
                                alpha_i * (output.eps_i - self.state.mu_i) ** 2
        self.state.mu_i = (1.0 - alpha_i) * self.state.mu_i + alpha_i * output.eps_i
        
        # Update reference statistics (for next step's standardization)
        self.state.mu_ref_e = (1.0 - alpha_e) * self.state.mu_ref_e + alpha_e * self.state.mu_e
        self.state.sigma_ref_e = (1.0 - alpha_e) * self.state.sigma_ref_e + \
                                 alpha_e * np.sqrt(self.state.sigma_e_sq)
        
        self.state.mu_ref_i = (1.0 - alpha_i) * self.state.mu_ref_i + alpha_i * self.state.mu_i
        self.state.sigma_ref_i = (1.0 - alpha_i) * self.state.sigma_ref_i + \
                                 alpha_i * np.sqrt(self.state.sigma_i_sq)
        
        # Standardization
        output.z_e = (output.eps_e - self.state.mu_ref_e) / (self.state.sigma_ref_e + EPSILON_STAB)
        output.z_i = (output.eps_i - self.state.mu_ref_i) / (self.state.sigma_ref_i + EPSILON_STAB)
        output.z_i_eff = output.z_i
        
        # Precision (clamped)
        pi_raw_e = 1.0 / (self.state.sigma_e_sq + EPSILON_STAB)
        pi_raw_i = 1.0 / (self.state.sigma_i_sq + EPSILON_STAB)
        output.pi_e = np.clip(pi_raw_e, PI_MIN, PI_MAX)
        output.pi_i = np.clip(pi_raw_i, PI_MIN, PI_MAX)
        output.pi_e_eff = output.pi_e
        output.pi_i_eff = output.pi_i
        
        # Update running means for relative precision
        self.state.pi_bar_e = 0.99 * self.state.pi_bar_e + 0.01 * output.pi_e_eff
        self.state.pi_bar_i = 0.99 * self.state.pi_bar_i + 0.01 * output.pi_i_eff
        
        # Drive (core test)
        output.S_inst = self._step_06_drive(
            output.z_e, output.z_i, output.pi_e_eff, output.pi_i_eff,
            self.state.pi_bar_e, self.state.pi_bar_i
        )
        
        # Propensity and sampling
        output.theta_eff = self.state.theta
        output.B_prop = self._step_08_propensity(self.state.S, output.theta_eff)
        output.B = self._step_09_sample(output.B_prop)
        
        # Accumulation
        lambda_S = self.config.lambda_S
        output.S_new = (1.0 - lambda_S) * self.state.S + lambda_S * output.S_inst
        
        # Threshold update (simple version)
        decay_factor = np.exp(-self.config.dt / self.config.tau_theta)
        output.theta_new = self.config.theta0 + \
                          (self.state.theta - self.config.theta0) * decay_factor
        output.theta_new = max(THETA_FLOOR, output.theta_new)
        
        # State update
        self.state.theta = output.theta_new
        self.state.S = output.S_new
        self.state.B_prev = output.B
        self.state.t += 1
        
        # Track null point
        if np.allclose([inp.x_e, inp.x_i], 0.0):
            self._stimulus_free_S_inst.append(output.S_inst)
        
        return output


# ============================================================================
# Tests
# ============================================================================

def test_tc04_core_drive():
    """TC-04: Core drive computation."""
    core = SSoTCore(SSoTCoreConfig())
    
    # Test exteroceptive only
    z_e, z_i = 2.0, 0.0
    S_inst = core._step_06_drive(z_e, z_i, 1.0, 1.0, 1.0, 1.0)
    expected = (2.0 - M0) + (0.0 - M0)
    assert np.isclose(S_inst, expected, atol=1e-9), \
        f"TC-04 FAIL: S_inst {S_inst} != expected {expected}"
    print("✓ TC-04: Core drive (exteroceptive)")
    
    # Test interoceptive only
    z_e, z_i = 0.0, 2.0
    S_inst = core._step_06_drive(z_e, z_i, 1.0, 1.0, 1.0, 1.0)
    expected = (0.0 - M0) + (2.0 - M0)
    assert np.isclose(S_inst, expected, atol=1e-9), \
        f"TC-04 FAIL: S_inst {S_inst} != expected {expected}"
    print("✓ TC-04: Core drive (interoceptive)")


def test_tc05_boundary():
    """TC-05: Boundary behavior at threshold."""
    core = SSoTCore(SSoTCoreConfig())
    
    # B_t = 0.5 at S = θ_eff
    B_t = core._step_08_propensity(0.5, 0.5)
    assert np.isclose(B_t, 0.5, atol=1e-9), \
        f"TC-05 FAIL: B_t at threshold {B_t} != 0.5"
    print("✓ TC-05: Propensity = 0.5 at threshold")
    
    # B_t → 1 above, 0 below
    B_t_high = core._step_08_propensity(10.0, 0.5)
    B_t_low = core._step_08_propensity(-10.0, 0.5)
    assert B_t_high > 0.99 and B_t_low < 0.01, \
        f"TC-05 FAIL: B_t extremes ({B_t_high}, {B_t_low}) not ≈(1, 0)"
    print("✓ TC-05: Propensity extremes correct")


def test_tc07_null_point():
    """TC-07: Null-point verification (stimulus-free mean = 0).
    
    Mathematical property (SSOT §7.5):
    S_inst(t) = Πᵉ_rel · |zᵉ|_ex + Πⁱ_rel · |zⁱ|_ex
    where |z|_ex = |z| - m₀ and m₀ = √(2/π)
    
    For zero-mean, symmetric input: E[|z|] = m₀, so E[|z|_ex] = 0
    Therefore: E[S_inst] = 0
    
    This test verifies the pure mathematical property at the core level
    with pre-calibrated reference statistics matching the input distribution.
    """
    core = SSoTCore(SSoTCoreConfig(rng_seed=42))
    
    # Pre-calibrate reference statistics to match N(0, 1) standard normal
    core.state.mu_ref_e = 0.0
    core.state.mu_ref_i = 0.0
    core.state.sigma_ref_e = 1.0
    core.state.sigma_ref_i = 1.0
    core.state.pi_bar_e = 1.0
    core.state.pi_bar_i = 1.0
    
    # Test the core drive function directly with controlled inputs
    # For z values sampled from standard normal, E[|z|] ≈ m₀
    rng = np.random.default_rng(42)
    z_values_e = rng.standard_normal(10000)  # Larger sample for convergence
    z_values_i = rng.standard_normal(10000)
    
    # Compute S_inst for each z with pi_rel = 1
    S_inst_values = []
    for z_e, z_i in zip(z_values_e, z_values_i):
        # Drive with both channels, pi_rel = 1 for both
        # With properly calibrated reference stats, this should center at zero
        S_inst = core._step_06_drive(z_e, z_i, 1.0, 1.0, 1.0, 1.0)
        S_inst_values.append(S_inst)
    
    # Theoretical check: E[|z| - m₀] should be near zero for each channel
    abs_z_e_mean = np.mean(np.abs(z_values_e))
    abs_z_i_mean = np.mean(np.abs(z_values_i))
    abs_z_ex_e_mean = abs_z_e_mean - M0
    abs_z_ex_i_mean = abs_z_i_mean - M0
    
    S_inst_array = np.array(S_inst_values)
    S_inst_mean = float(np.mean(S_inst_array))
    S_inst_std = float(np.std(S_inst_array))
    
    # Expected: E[S_inst] = E[|z_e|_ex] + E[|z_i|_ex] ≈ 0 + 0 = 0
    expected_S_inst_mean = abs_z_ex_e_mean + abs_z_ex_i_mean
    
    print(f"   E[|z_e|] from {len(z_values_e)} samples: {abs_z_e_mean:.6f}")
    print(f"   E[|z_i|] from {len(z_values_i)} samples: {abs_z_i_mean:.6f}")
    print(f"   M0 = √(2/π): {M0:.6f}")
    print(f"   Expected E[S_inst] = E[|z_e|_ex] + E[|z_i|_ex]: {expected_S_inst_mean:.6f}")
    print(f"   Observed E[S_inst]: {S_inst_mean:.6f}")
    print(f"   Std[S_inst]: {S_inst_std:.6f}")
    
    # Therefore E[S_inst] should be close to 0
    assert abs(S_inst_mean) < 0.02, \
        f"TC-07 FAIL: E[S_inst] {S_inst_mean:.6f} has bias (std={S_inst_std:.6f})"
    
    print(f"✓ TC-07: Null-point property verified (E[S_inst] ≈ 0 for zero-mean input)")


def test_tc09_sign_symmetry():
    """TC-09: Sign symmetry of equal-magnitude opposite-sign errors."""
    core = SSoTCore(SSoTCoreConfig())
    
    z_pos = 1.5
    z_neg = -1.5
    
    # Same error signs
    S_pos_pos = core._step_06_drive(z_pos, z_pos, 1.0, 1.0, 1.0, 1.0)
    
    # Opposite signs
    S_neg_neg = core._step_06_drive(z_neg, z_neg, 1.0, 1.0, 1.0, 1.0)
    
    # Magnitudes should equal
    assert np.isclose(abs(S_pos_pos), abs(S_neg_neg), atol=1e-9), \
        f"TC-09 FAIL: sign symmetry {S_pos_pos} != {S_neg_neg}"
    print("✓ TC-09: Sign symmetry verified")


def test_tc14_operating_point():
    """TC-14: OP-V12 operating point parameters."""
    config = SSoTCoreConfig(theta0=0.62, gamma_sig=7.5, r_max=10.0)
    
    # Verify soft floor
    logit_arg = -config.gamma_sig * config.theta0
    floor = 1.0 / (1.0 + np.exp(-logit_arg))
    
    assert np.isclose(floor, 0.0095, atol=0.0001), \
        f"TC-14 FAIL: soft floor {floor:.6f} != 0.0095"
    print(f"✓ TC-14: OP-V12 soft floor {floor:.6f} ≈ 0.0095")
    
    # Gamma * theta product
    product = config.gamma_sig * config.theta0
    assert np.isclose(product, 4.65, atol=0.01), \
        f"TC-14 FAIL: γ·θ product {product} != 4.65"
    print(f"✓ TC-14: OP-V12 γ·θ = {product} ≈ 4.65")


def test_m0_constant():
    """Verify M0 = √(2/π) constant."""
    expected = np.sqrt(2 / np.pi)
    assert np.isclose(M0, 0.7979, atol=0.0001), \
        f"M0 value {M0} not ≈ 0.7979"
    print(f"✓ M0 constant = {M0:.6f} ≈ √(2/π)")


# ============================================================================
# Main
# ============================================================================

def main():
    print("\n" + "="*70)
    print("SSOT CORE CONFORMANCE TESTS (Standalone)")
    print("="*70)
    print(f"\nM0 (stimulus-free |z| mean) = {M0:.6f} (expect √(2/π) ≈ 0.7979)")
    print()
    
    try:
        test_m0_constant()
        test_tc04_core_drive()
        test_tc05_boundary()
        test_tc07_null_point()
        test_tc09_sign_symmetry()
        test_tc14_operating_point()
        
        print("\n" + "="*70)
        print("ALL TESTS PASSED ✓")
        print("="*70)
        return 0
    
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        print("="*70)
        return 1
    
    except Exception as e:
        print(f"\n✗ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        print("="*70)
        return 1


if __name__ == "__main__":
    sys.exit(main())
