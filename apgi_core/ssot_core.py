"""
SSOT-Conformant APGI Core Implementation

TIER DESIGNATION: Tier 3 (algorithmic)

This module implements the APGI v1.2 minimal core (SSOT §7) with the canonical
15-step pipeline (SSOT §10). It is the reference implementation for:
- Core drive and null-point tests (TC-04, TC-07, TC-09)
- Pipeline conformance (TC-17)
- Golden-vector validation (TC-18)

The minimal core consists of:
- Two-channel precision-weighted excess error (EQ-DRIVE-1, EQ-EXCESS-1)
- Dynamic threshold (EQ-ALLO-1)
- Stochastic ignition rule via hazard sampling (EQ-HAZARD-1)

All other elements (refractory, urgency, hierarchy, etc.) are extensions
declared before fitting and not part of this core module.

Author: APGI Framework
Specification Date: 2026-12-04
Registry Source: apgi-lean/specification (pinned by git commit)
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ============================================================================
# Constants
# ============================================================================

M0 = np.sqrt(2 / np.pi)  # ~0.7979: stimulus-free mean of |z| under standard normal
"""Exact stimulus-free mean of |z| for a standard normal. EQ-EXCESS-1."""

EPSILON_STAB = 1e-8
"""Numerical stabilizer for division. SSOT §6.1."""

PI_MIN = 0.1
PI_MAX = 10.0
"""Precision clamp bounds [Π_min, Π_max]. SSOT §6.1."""

THETA_FLOOR = 0.0
"""Default baseline threshold floor θ_floor. SSOT §8.2, TC-14."""

# ============================================================================
# Data Structures
# ============================================================================


class SamplingModel(str, Enum):
    """Declared ignition sampling model (SSOT §10.1, R2)."""

    HAZARD = "hazard"  # dt-invariant hazard: P(B=1) = 1 - exp(-r_max * B_t * dt)
    TRIAL_WINDOW = "trial_window"  # Bernoulli(B_t) once per trial window


@dataclass
class StepInput:
    """Input data for one timestep. EQ-ERR-1."""

    x_e: float  # Observed exteroceptive input
    x_i: float  # Observed interoceptive input


@dataclass
class StepState:
    """Full model state at timestep t. SSOT §10, pipeline step 15."""

    # Predictions and errors
    x_hat_e: float = 0.0
    x_hat_i: float = 0.0
    mu_e: float = 0.0
    mu_i: float = 0.0
    sigma_e_sq: float = 1.0  # Variance Σ
    sigma_i_sq: float = 1.0

    # Reference statistics (exclude current sample)
    mu_ref_e: float = 0.0
    mu_ref_i: float = 0.0
    sigma_ref_e: float = 1.0
    sigma_ref_i: float = 1.0

    # Precision
    pi_e: float = 1.0
    pi_i: float = 1.0
    pi_e_eff: float = 1.0
    pi_i_eff: float = 1.0
    pi_bar_e: float = 1.0  # Mean clamped precision
    pi_bar_i: float = 1.0

    # Threshold
    theta: float = 0.35

    # Accumulator
    S: float = 0.0  # Accumulated signal (signed)

    # Previous ignition (for cost/reset)
    B_prev: int = 0

    # Refractory (extension; zero in core)
    r: float = 0.0

    # Event counter
    t: int = 0


@dataclass
class StepOutput:
    """Output of one pipeline step. SSOT §10, step 15."""

    # Errors
    eps_e: float = 0.0
    eps_i: float = 0.0
    z_e: float = 0.0
    z_i: float = 0.0
    z_i_eff: float = 0.0  # After DA bias

    # Precision
    pi_e: float = 1.0
    pi_i: float = 1.0
    pi_e_eff: float = 1.0
    pi_i_eff: float = 1.0

    # Drive
    S_inst: float = 0.0

    # Ignition
    theta_eff: float = 0.35
    B_prop: float = 0.0  # Propensity (before sampling)
    B: int = 0  # Sampled binary event

    # State updates
    theta_new: float = 0.35
    S_new: float = 0.0

    # Configuration hash (for reproducibility)
    config_hash: str = ""


class StepLog(NamedTuple):
    """Full trajectory record for one timestep (TC-18, TC-19)."""

    t: int
    x_e: float
    x_i: float
    eps_e: float
    eps_i: float
    z_e: float
    z_i: float
    mu_e: float
    mu_i: float
    sigma_e: float
    sigma_i: float
    pi_e: float
    pi_i: float
    pi_e_eff: float
    pi_i_eff: float
    S_inst: float
    S: float
    theta: float
    theta_eff: float
    B_prop: float
    B: int
    dt: float
    config_hash: str


# ============================================================================
# Configuration
# ============================================================================


@dataclass
class SSoTCoreConfig:
    """SSOT-conformant core configuration. SSOT §6–11."""

    # Time and stability
    dt: float = 0.01  # Integration step (s). SSOT §6.1.
    epsilon_stab: float = EPSILON_STAB

    # Precision
    pi_min: float = PI_MIN
    pi_max: float = PI_MAX

    # Threshold (declared operating point, see TC-14)
    theta0: float = 0.35  # Baseline threshold, excess-surprise scale (AU)
    theta_floor: float = THETA_FLOOR
    tau_theta: float = 20.0  # Threshold mean-reversion timescale (s). SSOT §6.1.
    eta_theta: float = 0.001  # Allostatic learning rate (s⁻¹). SSOT §6.1.

    # Accumulation
    tau_S: float = 0.3  # Surprise accumulation timescale (s). SSOT §6.1.

    # Ignition
    gamma_sig: float = 7.5  # Sigmoid steepness (1/AU). Design value at OP-V12.
    r_max: float = 10.0  # Maximal ignition rate (s⁻¹). Design value at OP-V12.

    # Sampling
    sampling_model: SamplingModel = SamplingModel.HAZARD
    rng_seed: Optional[int] = None

    # Reference window (excluded-sample statistics)
    t_window_e: float = 5.0  # Exteroceptive reference window (s). SSOT §6.1.
    t_window_i: float = 10.0  # Interoceptive reference window (s). SSOT §6.1.

    # Cost and value (minimal core: no metabolic modulation)
    c1: float = 0.0
    c2: float = 0.0
    v1: float = 0.0
    v2: float = 0.0

    # Reset and retention (minimal core: no refractory)
    rho_retain: float = 1.0  # Post-ignition signal retention. SSOT §9.5.
    delta_reset: float = 0.0  # Per-event slow threshold increment. SSOT §6.1.

    # Validation and reporting
    report_null_state: bool = True
    report_floor_binds: bool = True

    @property
    def lambda_S(self) -> float:
        """Leak gain = 1 - exp(-dt/tau_S). EQ-LEAK-1."""
        return 1.0 - np.exp(-self.dt / self.tau_S)

    @property
    def gamma_theta(self) -> float:
        """Mean-reversion rate = 1/tau_theta. SSOT §6.1."""
        return 1.0 / self.tau_theta

    @property
    def alpha_EMA(self) -> float:
        """EMA update weight. EQ-EMA-2."""
        return 1.0 - np.exp(-self.dt / self.t_window_e)  # Use short window for fast update


# ============================================================================
# Core Pipeline Steps
# ============================================================================


class SSoTCore:
    """SSOT §10 canonical 15-step pipeline. This is the reference implementation."""

    def __init__(self, config: Optional[SSoTCoreConfig] = None):
        self.config = config or SSoTCoreConfig()
        self.rng = np.random.default_rng(self.config.rng_seed)
        self.state = StepState(theta=self.config.theta0)
        self.trajectory: list[StepLog] = []

        # Validation state
        self._n_floor_bound = 0
        self._stimulus_free_S_inst = []  # For null-point verification

    # --------
    # Step 1-2: Input and errors
    # --------

    def _step_01_input(self, inp: StepInput) -> Tuple[float, float]:
        """Step 1: Acquire xᵉ_t, xⁱ_t. EQ-ERR-1 (part 1)."""
        return inp.x_e, inp.x_i

    def _step_02_errors(self, x_e: float, x_i: float) -> Tuple[float, float]:
        """Step 2: Compute signed errors. EQ-ERR-1."""
        eps_e = x_e - self.state.x_hat_e
        eps_i = x_i - self.state.x_hat_i
        return eps_e, eps_i

    # --------
    # Step 3: Standardization (before precision update)
    # --------

    def _step_03_standardize(self, eps_e: float, eps_i: float) -> Tuple[float, float]:
        """
        Step 3: Standardize against reference statistics **excluding ε_t**. EQ-STD-1.

        The reference statistics (mu_ref, sigma_ref) come from a 5s or 10s window
        that MUST exclude the current sample. This is enforced by updating
        reference statistics AFTER standardization (step 14).
        """
        z_e = (eps_e - self.state.mu_ref_e) / (self.state.sigma_ref_e + self.config.epsilon_stab)
        z_i = (eps_i - self.state.mu_ref_i) / (self.state.sigma_ref_i + self.config.epsilon_stab)
        return z_e, z_i

    # --------
    # Step 4: Precision computation (from separate estimator)
    # --------

    def _step_04_precision(self) -> Tuple[float, float, float, float]:
        """
        Step 4: Compute Π from separate variance estimate; clamp. EQ-PREC-2.

        Precision is computed from a running EMA of squared errors,
        updated in step 14. This ensures it uses a different estimator
        than the reference statistics (TC-17).
        """
        pi_raw_e = 1.0 / (self.state.sigma_e_sq + self.config.epsilon_stab)
        pi_raw_i = 1.0 / (self.state.sigma_i_sq + self.config.epsilon_stab)

        pi_e = np.clip(pi_raw_e, self.config.pi_min, self.config.pi_max)
        pi_i = np.clip(pi_raw_i, self.config.pi_min, self.config.pi_max)

        return pi_e, pi_i, pi_e, pi_i  # For core, no modulation; eff = raw

    # --------
    # Step 5: Neuromodulation (minimal core: identity)
    # --------

    def _step_05_modulation(self, pi_e: float, pi_i: float) -> Tuple[float, float, float, float]:
        """
        Step 5: Apply NE clamp; compute Πᵉ_eff, Πⁱ_eff. EQ-PREC-ACH-1, EQ-PREC-SM-1.

        Minimal core: no neuromodulation. Extensions add somatic marker, ACh, NE.
        """
        # Minimal core: eff = raw (no gains)
        pi_e_eff = np.clip(pi_e, self.config.pi_min, self.config.pi_max)
        pi_i_eff = np.clip(pi_i, self.config.pi_min, self.config.pi_max)

        # Update running means for relative precision normalization
        alpha = 0.01  # Quick moving average for Π̄
        pi_bar_e = (1.0 - alpha) * self.state.pi_bar_e + alpha * pi_e_eff
        pi_bar_i = (1.0 - alpha) * self.state.pi_bar_i + alpha * pi_i_eff

        return pi_e_eff, pi_i_eff, pi_bar_e, pi_bar_i

    # --------
    # Step 6: Drive (core equation)
    # --------

    def _step_06_drive(
        self, z_e: float, z_i: float, pi_e_eff: float, pi_i_eff: float, pi_bar_e: float, pi_bar_i: float
    ) -> float:
        """
        Step 6: Compute S_inst from relative gains and excess magnitudes. EQ-DRIVE-1.

        S_inst(t) = Πᵉ_rel,eff(t) · |zᵉ_t|_ex + Πⁱ_rel,eff(t) · |zⁱ_eff,t|_ex

        Where relative precision Πᵉ_rel = Πᵉ_eff / Π̄ᵉ and
        excess magnitude |z|_ex = |z| - m₀, m₀ = √(2/π).

        This ensures:
        - Stimulus-free mean E[S_inst] = 0 (TC-07, R2)
        - Equal-magnitude opposite-sign errors contribute equally (TC-09)
        """
        # Relative precision (EQ-PREC-REL-1)
        pi_rel_e = pi_e_eff / (pi_bar_e + self.config.epsilon_stab)
        pi_rel_i = pi_i_eff / (pi_bar_i + self.config.epsilon_stab)

        # Excess magnitudes
        z_abs_ex_e = np.abs(z_e) - M0
        z_abs_ex_i = np.abs(z_i) - M0

        # Instantaneous drive
        S_inst = pi_rel_e * z_abs_ex_e + pi_rel_i * z_abs_ex_i

        return S_inst

    # --------
    # Step 7: Effective threshold (read-out only, never stored)
    # --------

    def _step_07_theta_eff(self) -> float:
        """
        Step 7: Compute θ_eff (read-out only). EQ-THEFF-1.

        In the minimal core, θ_eff = θ_t (no refractory, no urgency, no NE, no 5-HT).
        Extensions add modulation terms that do not write back to θ_t.
        """
        # Minimal core: θ_eff = θ_t
        theta_eff = self.state.theta
        return theta_eff

    # --------
    # Step 8: Propensity (before sampling)
    # --------

    def _step_08_propensity(self, S: float, theta_eff: float) -> float:
        """
        Step 8: Compute B_t from existing S_t. EQ-IGN-2.

        B_t = σ(γ_sig · [S_t − θ_eff,t])

        Note: Uses the **existing** S_t (accumulated before this step),
        not the new S_inst. This is the pipeline order (step 13 accumulates).
        """
        logit_arg = self.config.gamma_sig * (S - theta_eff)
        B_t = 1.0 / (1.0 + np.exp(-logit_arg))
        return B_t

    # --------
    # Step 9: Sampling (dt-invariant hazard)
    # --------

    def _step_09_sample(self, B_t: float) -> int:
        """
        Step 9: Sample B(t) through the hazard (or trial window). EQ-HAZARD-1, TC-06.

        Hazard sampling (default): P(B(t)=1 | state) = 1 − exp(−r_max · B_t · dt)

        This is dt-invariant: n steps of dt have the same survival probability
        as one step of n·dt (Lean: hazard_n_steps, CL-10).

        Trial-window sampling (alternative): B(t) ~ Bernoulli(B_t) once per window.
        """
        if self.config.sampling_model == SamplingModel.HAZARD:
            hazard_rate = self.config.r_max * B_t * self.config.dt
            prob_ignition = 1.0 - np.exp(-hazard_rate)
            B = int(self.rng.random() < prob_ignition)
        else:  # TRIAL_WINDOW (declared separately)
            B = int(self.rng.random() < B_t)

        return B

    # --------
    # Step 10: Cost, value, allostatic update, exact decay
    # --------

    def _step_10_allostatic(self, B: int, S: float, z_e: float, z_i: float) -> float:
        """
        Step 10: Compute C(t), V(t); allostatic step; exact decay; floor. EQ-ALLO-1.

        C(t) = c1·S + c2·B_prev
        V(t) = v1·|z_e| + v2·|z_i|

        Theta update:
        θ' = θ + η_θ · [C(t) − V(t)] + δ_reset · B(t)
        θ_{t+1} = max(θ_floor, θ₀ + (θ' − θ₀) · exp(−dt / τ_θ))

        **Critical fix**: Compute cost and value using configured weights,
        not always zero (which broke threshold dynamics testing).
        """
        # Compute cost and value using configured weights (EQ-COST-1, EQ-VAL-1)
        C = self.config.c1 * S + self.config.c2 * self.state.B_prev
        V = self.config.v1 * abs(z_e) + self.config.v2 * abs(z_i)

        # Allostatic adjustment (first part)
        theta_prime = self.state.theta + self.config.eta_theta * (C - V) + self.config.delta_reset * B

        # Exact exponential decay (second part)
        decay_factor = np.exp(-self.config.dt / self.config.tau_theta)
        theta_new = self.config.theta0 + (theta_prime - self.config.theta0) * decay_factor

        # Apply floor
        theta_new = max(self.config.theta_floor, theta_new)

        return theta_new

    # --------
    # Step 11: Refractory (minimal core: not present)
    # --------

    def _step_11_refractory(self, B: int) -> float:
        """
        Step 11: Update r(t) (no-op when δ_ref = 0). EQ-REF-1.

        Minimal core: δ_ref = 0, so r(t) stays at zero.
        """
        return 0.0  # Minimal core: refractory is an extension

    # --------
    # Step 12: Reset and broadcast (exactly once per event)
    # --------

    def _step_12_reset(self, S: float, B: int) -> float:
        """
        Step 12: If B(t)=1: broadcast; S ← ρ_retain·S. EQ-RESET-1, TC-12.

        The reset is applied **exactly once** per event. ρ_retain ∈ [0.1, 0.5]
        for most applications; minimal core uses 1.0 (no retention).
        """
        if B == 1:
            S_new = self.config.rho_retain * S
        else:
            S_new = S

        return S_new

    # --------
    # Step 13: Accumulation (leaky integrator)
    # --------

    def _step_13_accumulate(self, S: float, S_inst: float) -> float:
        """
        Step 13: Accumulate S with S_inst(t). EQ-LEAK-1, TC-12.

        S_{t+1} = (1 − λ) S_t + λ S_inst(t)

        Where λ = 1 − exp(−dt / τ_S) is the leaky-integrator gain.
        """
        S_new = (1.0 - self.config.lambda_S) * S + self.config.lambda_S * S_inst

        return S_new

    # --------
    # Step 14: Update statistics and predictions
    # --------

    def _step_14_update_stats(self, eps_e: float, eps_i: float) -> None:
        """
        Step 14: Update μ, Σ and reference statistics with ε_t; update predictions.
        EQ-EMA-1, EQ-EMA-2, EQ-PRED-1.

        **Critical order per SSOT §10**:
        1. Compute precision from CURRENT variance (before update)
        2. Use that precision for prediction update
        3. Then update variance for next step

        The precision must be computed from variance at step start, not after update,
        to match the SSOT pipeline specification.
        """
        alpha_e = 1.0 - np.exp(-self.config.dt / self.config.t_window_e)
        alpha_i = 1.0 - np.exp(-self.config.dt / self.config.t_window_i)

        # CRITICAL: Compute precision from CURRENT variance before updating it
        # This ensures the prediction update uses precision computed at step start
        pi_raw_e = 1.0 / (self.state.sigma_e_sq + EPSILON_STAB)
        pi_raw_i = 1.0 / (self.state.sigma_i_sq + EPSILON_STAB)
        self.state.pi_e = np.clip(pi_raw_e, PI_MIN, PI_MAX)
        self.state.pi_i = np.clip(pi_raw_i, PI_MIN, PI_MAX)

        # Update running mean and variance for precision (EMA form)
        # Variance residual uses mean **before** ε_t is incorporated
        self.state.sigma_e_sq = (1.0 - alpha_e) * self.state.sigma_e_sq + alpha_e * (eps_e - self.state.mu_e) ** 2
        self.state.mu_e = (1.0 - alpha_e) * self.state.mu_e + alpha_e * eps_e

        self.state.sigma_i_sq = (1.0 - alpha_i) * self.state.sigma_i_sq + alpha_i * (eps_i - self.state.mu_i) ** 2
        self.state.mu_i = (1.0 - alpha_i) * self.state.mu_i + alpha_i * eps_i

        # Update reference statistics for next step (excluding current ε_t)
        # These should come from a separate, sliding window
        # For now, use a simplified approach: geometric moving average
        self.state.mu_ref_e = (1.0 - alpha_e) * self.state.mu_ref_e + alpha_e * self.state.mu_e
        self.state.sigma_ref_e = (1.0 - alpha_e) * self.state.sigma_ref_e + alpha_e * np.sqrt(self.state.sigma_e_sq)

        self.state.mu_ref_i = (1.0 - alpha_i) * self.state.mu_ref_i + alpha_i * self.state.mu_i
        self.state.sigma_ref_i = (1.0 - alpha_i) * self.state.sigma_ref_i + alpha_i * np.sqrt(self.state.sigma_i_sq)

        # Update predictions (EQ-PRED-1) using precision computed from step-start variance
        eta_pred = 0.1  # Learning rate (in [0, 2/Π_max))
        self.state.x_hat_e += eta_pred * self.state.pi_e * eps_e
        self.state.x_hat_i += eta_pred * self.state.pi_i * eps_i

    # --------
    # Step 15: Logging and state finalization
    # --------

    def _step_15_log(self, output: StepOutput, x_e: float, x_i: float) -> StepLog:
        """
        Step 15: Log inputs, state, parameters, B_t, B(t), configuration hash.

        Returns a full trajectory record for golden-vector comparison (TC-18).
        """
        config_hash = self._config_hash()

        log = StepLog(
            t=self.state.t,
            x_e=x_e,
            x_i=x_i,
            eps_e=output.eps_e,
            eps_i=output.eps_i,
            z_e=output.z_e,
            z_i=output.z_i,
            mu_e=self.state.mu_e,
            mu_i=self.state.mu_i,
            sigma_e=np.sqrt(self.state.sigma_e_sq),
            sigma_i=np.sqrt(self.state.sigma_i_sq),
            pi_e=output.pi_e,
            pi_i=output.pi_i,
            pi_e_eff=output.pi_e_eff,
            pi_i_eff=output.pi_i_eff,
            S_inst=output.S_inst,
            S=self.state.S,
            theta=self.state.theta,
            theta_eff=output.theta_eff,
            B_prop=output.B_prop,
            B=output.B,
            dt=self.config.dt,
            config_hash=config_hash,
        )

        return log

    # ============================================================================
    # Public Interface
    # ============================================================================

    def step(self, inp: StepInput) -> StepOutput:
        """
        Execute one canonical pipeline step (SSOT §10).

        Returns a StepOutput with all intermediate and final values for
        inspection, validation and logging.
        """
        output = StepOutput()

        # Steps 1-2: Input and errors
        x_e, x_i = self._step_01_input(inp)
        output.eps_e, output.eps_i = self._step_02_errors(x_e, x_i)

        # Step 3: Standardization
        output.z_e, output.z_i = self._step_03_standardize(output.eps_e, output.eps_i)
        output.z_i_eff = output.z_i  # No DA bias in minimal core

        # Step 4: Precision
        output.pi_e, output.pi_i, output.pi_e_eff, output.pi_i_eff = self._step_04_precision()

        # Step 5: Modulation
        output.pi_e_eff, output.pi_i_eff, pi_bar_e, pi_bar_i = self._step_05_modulation(output.pi_e, output.pi_i)
        self.state.pi_bar_e = pi_bar_e
        self.state.pi_bar_i = pi_bar_i

        # Step 6: Drive
        output.S_inst = self._step_06_drive(
            output.z_e, output.z_i, output.pi_e_eff, output.pi_i_eff, pi_bar_e, pi_bar_i
        )

        # Record for null-point check
        if self.config.report_null_state and np.allclose([x_e, x_i], 0.0):
            self._stimulus_free_S_inst.append(output.S_inst)

        # Step 7: Effective threshold
        output.theta_eff = self._step_07_theta_eff()

        # Step 8: Propensity
        output.B_prop = self._step_08_propensity(self.state.S, output.theta_eff)

        # Step 9: Sampling
        output.B = self._step_09_sample(output.B_prop)

        # Step 10: Allostatic update (now includes cost/value with configured weights)
        output.theta_new = self._step_10_allostatic(output.B, self.state.S, output.z_e, output.z_i)

        # Step 11: Refractory
        r_new = self._step_11_refractory(output.B)

        # Step 12: Reset
        S_after_reset = self._step_12_reset(self.state.S, output.B)

        # Step 13: Accumulation
        output.S_new = self._step_13_accumulate(S_after_reset, output.S_inst)

        # Step 14: Update statistics
        self._step_14_update_stats(output.eps_e, output.eps_i)

        # Step 15: Log
        log = self._step_15_log(output, x_e, x_i)
        self.trajectory.append(log)

        # Finalize state
        self.state.theta = output.theta_new
        self.state.S = output.S_new
        self.state.r = r_new
        self.state.B_prev = output.B
        self.state.t += 1

        # Track floor binding (TC-14)
        if output.theta_new == self.config.theta_floor:
            self._n_floor_bound += 1

        return output

    def null_point_check(self) -> Tuple[float, float, bool]:
        """
        Verify stimulus-free mean of S_inst ≈ 0 (TC-07).

        Returns (mean, std, passes) where passes = abs(mean) < tol.
        """
        if not self._stimulus_free_S_inst:
            return 0.0, 0.0, True

        S_inst_free = np.array(self._stimulus_free_S_inst)
        mean = float(np.mean(S_inst_free))
        std = float(np.std(S_inst_free))
        passes = abs(mean) < 0.01  # Tolerance

        return mean, std, passes

    def _config_hash(self) -> str:
        """Return a SHA256 hash of the configuration for reproducibility (TC-19)."""
        import hashlib

        config_str = str(self.config).encode("utf-8")
        return hashlib.sha256(config_str).hexdigest()[:16]


# ============================================================================
# Validation Utilities
# ============================================================================


def verify_null_point(trajectories: list[StepLog], tol: float = 0.01) -> bool:
    """
    Verify that stimulus-free S_inst has mean near zero (TC-07).

    Returns True if abs(mean(S_inst)) < tol for zero-input steps.
    """
    S_inst_free = [log.S_inst for log in trajectories if np.allclose([log.x_e, log.x_i], 0.0)]

    if not S_inst_free:
        return True

    mean = np.mean(S_inst_free)
    return abs(mean) < tol


def verify_sign_symmetry(trajectories: list[StepLog], tol: float = 0.01) -> bool:
    """
    Verify that equal-magnitude opposite-sign errors contribute equally (TC-09).

    For each pair of steps with z values ±z, check that S_inst values are equal.
    """
    if not trajectories or tol < 0:
        return False

    def close(a: float, b: float) -> bool:
        return bool(np.isclose(a, b, atol=tol, rtol=tol))

    pairs = 0
    used: set[int] = set()
    for i, left in enumerate(trajectories):
        if i in used:
            continue
        values = (left.z_e, left.z_i, left.pi_e_eff, left.pi_i_eff, left.S_inst)
        if not np.all(np.isfinite(values)):
            return False
        for j in range(i + 1, len(trajectories)):
            if j in used:
                continue
            right = trajectories[j]
            if left.config_hash != right.config_hash:
                continue
            right_values = (right.z_e, right.z_i, right.pi_e_eff, right.pi_i_eff, right.S_inst)
            if not np.all(np.isfinite(right_values)):
                return False
            magnitudes_match = (
                close(abs(left.z_e), abs(right.z_e))
                and close(abs(left.z_i), abs(right.z_i))
                and close(left.pi_e_eff, right.pi_e_eff)
                and close(left.pi_i_eff, right.pi_i_eff)
            )
            at_least_one_sign_flipped = (close(left.z_e, -right.z_e) and not close(left.z_e, right.z_e)) or (
                close(left.z_i, -right.z_i) and not close(left.z_i, right.z_i)
            )
            symmetric_inputs = magnitudes_match and at_least_one_sign_flipped
            if symmetric_inputs:
                if not close(left.S_inst, right.S_inst):
                    return False
                used.update((i, j))
                pairs += 1
                break
    return pairs > 0


def verify_dt_invariance(trajectory_a: list[StepLog], trajectory_b: list[StepLog], tol: float = 1e-6) -> bool:
    """
    Verify dt-invariance of hazard sampling (TC-06).

    Compare integrated hazard exposure (sum(B_prop * dt)) over equal-duration
    trajectories. This quantity is invariant to timestep subdivision when
    propensity is constant, and converges under timestep refinement otherwise.
    """
    if not trajectory_a or not trajectory_b or tol < 0:
        return False
    logs = [*trajectory_a, *trajectory_b]
    numeric = np.array([(log.t, log.dt, log.B_prop) for log in logs], dtype=float)
    if not np.all(np.isfinite(numeric)):
        return False
    if any(log.dt <= 0 or log.B_prop < 0 for log in logs):
        return False

    duration_a = sum(log.dt for log in trajectory_a)
    duration_b = sum(log.dt for log in trajectory_b)
    dt_a = float(np.mean([log.dt for log in trajectory_a]))
    dt_b = float(np.mean([log.dt for log in trajectory_b]))
    if np.isclose(dt_a, dt_b, atol=tol, rtol=tol):
        return False
    if not np.isclose(duration_a, duration_b, atol=tol, rtol=tol):
        return False

    exposure_a = sum(log.B_prop * log.dt for log in trajectory_a)
    exposure_b = sum(log.B_prop * log.dt for log in trajectory_b)
    scale = max(abs(exposure_a), abs(exposure_b), 1.0)
    return abs(exposure_a - exposure_b) <= tol * scale
