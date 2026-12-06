"""
SSOT-Conformant APGI Core Implementation

TIER DESIGNATION: Tier 3 (algorithmic)

This module implements the APGI v1.2 minimal core (SSOT §7) with the canonical
15-step pipeline (SSOT §10). Every step is computed by the float64 reference
``apgi_core.reference_v12.core_step`` (the apgi-lean twin), so SSoTCore and the
reference agree bit for bit for the same parameters and draws; this class adds
configuration validation, the hazard draw from a seeded RNG, the StepLog
trajectory and the TC-07/TC-14 reports. It serves:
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

import hashlib
import logging
import math
from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import NamedTuple, Optional, Tuple

import numpy as np

from apgi_core import reference_v12 as ref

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

THETA_FLOOR = ref.THETA_FLOOR
"""θ_floor = 0 (SSOT §8.2). A floor above 0 is a prohibited shortcut (SSOT §10.1)."""

# ============================================================================
# Data Structures
# ============================================================================


class SamplingModel(str, Enum):
    """Declared ignition sampling model (SSOT §10.1, R2)."""

    HAZARD = "hazard"  # dt-invariant hazard: P(B=1) = 1 - exp(-r_max * B_t * dt)
    # Bernoulli(B_t) once per *declared* trial window. A per-step Bernoulli is a prohibited
    # shortcut (SSOT §10.1), so SSoTCore, which samples every step, refuses this model.
    TRIAL_WINDOW = "trial_window"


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


class SSoTConfigError(ValueError):
    """A configuration outside the SSOT v1.2 domain (TC-13, EQ-STEP-1, §8.2, §10.1)."""


_NON_NEGATIVE = ("eta_theta", "delta_reset", "c1", "c2", "v1", "v2", "eta_pred_e", "eta_pred_i")
_POSITIVE = (
    "dt",
    "epsilon_stab",
    "pi_min",
    "pi_max",
    "theta0",
    "tau_theta",
    "tau_S",
    "gamma_sig",
    "r_max",
    "t_window_e",
    "t_window_i",
    "pi_bar_e",
    "pi_bar_i",
)


@dataclass
class SSoTCoreConfig:
    """SSOT-conformant core configuration. SSOT §6–11.

    Validated on construction and again before every step (fields may be reassigned):
    every number finite (TC-13); dt ≤ min(τ_S, τ_θ)/10 (EQ-STEP-1); θ_floor = 0 (§8.2, §10.1);
    0 < Π_min ≤ Π_max; ρ_retain ∈ [0, 1]; η_θ, δ_reset, cost and value weights ≥ 0;
    η_pred·Π_max < 2 (EQ-PRED-1); hazard sampling only (§10.1).
    """

    # Time and stability
    dt: float = 0.01  # Integration step (s). SSOT §6.1.
    epsilon_stab: float = EPSILON_STAB

    # Precision
    pi_min: float = PI_MIN
    pi_max: float = PI_MAX
    pi_bar_e: float = 1.0  # Π̄ᵉ: mean clamped precision, declared (calibration block or causal window). §6.1.
    pi_bar_i: float = 1.0  # Π̄ⁱ

    # Threshold (declared operating point, see TC-14)
    theta0: float = 0.35  # Baseline threshold, excess-surprise scale (AU)
    theta_floor: float = THETA_FLOOR
    tau_theta: float = 20.0  # Threshold mean-reversion timescale (s). SSOT §6.1.
    eta_theta: float = 0.001  # Allostatic learning rate (discrete). SSOT §6.1.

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

    # Reset and retention
    rho_retain: float = 1.0  # Post-ignition signal retention. SSOT §9.5.
    delta_reset: float = 0.0  # Per-event slow threshold increment. SSOT §6.1.

    # Prediction update (EQ-PRED-1); 0 keeps x̂ fixed, as in CFG-CORE
    eta_pred_e: float = 0.0
    eta_pred_i: float = 0.0

    # Validation and reporting
    report_null_state: bool = True
    report_floor_binds: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise SSoTConfigError if any value lies outside the SSOT v1.2 domain."""
        for f in fields(self):
            if f.name in ("sampling_model", "rng_seed", "report_null_state", "report_floor_binds"):
                continue
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v):
                raise SSoTConfigError(f"{f.name} must be a finite real number, got {v!r}")
        for name in _POSITIVE:
            if not getattr(self, name) > 0:
                raise SSoTConfigError(f"{name} must be positive, got {getattr(self, name)!r}")
        for name in _NON_NEGATIVE:
            if getattr(self, name) < 0:
                raise SSoTConfigError(f"{name} must be non-negative, got {getattr(self, name)!r}")
        if self.pi_min > self.pi_max:
            raise SSoTConfigError("pi_min must not exceed pi_max")
        if self.theta_floor != THETA_FLOOR:
            raise SSoTConfigError(
                f"theta_floor must be {THETA_FLOOR} (SSOT §8.2); a floor above 0 is a prohibited shortcut "
                f"(SSOT §10.1), got {self.theta_floor!r}"
            )
        if not self.theta0 > self.theta_floor:
            raise SSoTConfigError("theta0 must exceed theta_floor")
        if not 0.0 <= self.rho_retain <= 1.0:
            raise SSoTConfigError(f"rho_retain must lie in [0, 1], got {self.rho_retain!r}")
        if not ref.step_rule(self.dt, self.tau_S, self.tau_theta):
            raise SSoTConfigError("EQ-STEP-1 violated: dt must be <= min(tau_S, tau_theta)/10")
        for ch in ("e", "i"):
            if not getattr(self, f"eta_pred_{ch}") * self.pi_max < 2.0:
                raise SSoTConfigError(f"EQ-PRED-1 violated: eta_pred_{ch}·pi_max must be < 2")
        if SamplingModel(self.sampling_model) is not SamplingModel.HAZARD:
            raise SSoTConfigError(
                "SSoTCore samples every step and therefore uses the hazard (EQ-HAZARD-1); per-step "
                "Bernoulli(B_t) is a prohibited shortcut (SSOT §10.1). Declare trial windows per protocol."
            )
        if self.rng_seed is not None and (
            isinstance(self.rng_seed, bool) or not isinstance(self.rng_seed, (int, np.integer))
        ):
            raise SSoTConfigError("rng_seed must be an integer or None")

    @property
    def lambda_S(self) -> float:
        """Leak gain = 1 - exp(-dt/tau_S). EQ-LEAK-1."""
        return ref.leak_gain(self.dt, self.tau_S)

    @property
    def gamma_theta(self) -> float:
        """Mean-reversion rate = 1/tau_theta. SSOT §6.1."""
        return 1.0 / self.tau_theta

    @property
    def alpha_EMA(self) -> float:
        """Exteroceptive EMA weight 1 − exp(−dt/T_window,e). EQ-EMA-2."""
        return ref.ema_alpha(self.dt, self.t_window_e)

    def reference_params(self) -> dict:
        """The same configuration as the parameter dict of reference_v12.core_step (CFG-CORE keys)."""
        self.validate()
        return {
            **ref.CORE_DEFAULTS,
            "dt": float(self.dt),
            "tau_S": float(self.tau_S),
            "theta0": float(self.theta0),
            "tau_theta": float(self.tau_theta),
            "theta_floor": float(self.theta_floor),
            "eta_theta": float(self.eta_theta),
            "delta_reset": float(self.delta_reset),
            "rho_retain": float(self.rho_retain),
            "gamma_sig": float(self.gamma_sig),
            "r_max": float(self.r_max),
            "c1": float(self.c1),
            "c2": float(self.c2),
            "v1": float(self.v1),
            "v2": float(self.v2),
            "pi_min": float(self.pi_min),
            "pi_max": float(self.pi_max),
            "pi_bar_e": float(self.pi_bar_e),
            "pi_bar_i": float(self.pi_bar_i),
            "eta_pred_e": float(self.eta_pred_e),
            "eta_pred_i": float(self.eta_pred_i),
            "T_e": float(self.t_window_e),
            "T_i": float(self.t_window_i),
            "eps_stab": float(self.epsilon_stab),
        }


# ============================================================================
# Core Pipeline
# ============================================================================


class SSoTCore:
    """SSOT §10 canonical 15-step pipeline, computed by reference_v12.core_step."""

    def __init__(self, config: Optional[SSoTCoreConfig] = None):
        self.config = config or SSoTCoreConfig()
        self.config.validate()
        self.rng = np.random.default_rng(self.config.rng_seed)
        self._ref_state = ref.core_state(self.config.reference_params())
        self.state = StepState(theta=self.config.theta0, pi_bar_e=self.config.pi_bar_e, pi_bar_i=self.config.pi_bar_i)
        self.trajectory: list[StepLog] = []
        self._n_floor_bound = 0
        self._stimulus_free_S_inst: list[float] = []

    # --------
    # Single-equation helpers (reference functions with this configuration)
    # --------

    def _step_06_drive(
        self, z_e: float, z_i: float, pi_e_eff: float, pi_i_eff: float, pi_bar_e: float, pi_bar_i: float
    ) -> float:
        """Step 6: S_inst = Πᵉ_rel·|zᵉ|_ex + Πⁱ_rel·|zⁱ_eff|_ex (EQ-DRIVE-1, EQ-PREC-REL-1)."""
        return ref.drive(ref.prec_rel(pi_e_eff, pi_bar_e), z_e, ref.prec_rel(pi_i_eff, pi_bar_i), z_i)

    def _step_07_theta_eff(self) -> float:
        """Step 7: θ_eff (read-out only). In the minimal core θ_eff = θ_t (EQ-THEFF-1)."""
        return ref.theta_eff(self.state.theta)

    def _step_08_propensity(self, S: float, theta_eff: float) -> float:
        """Step 8: B_t = σ(γ_sig·[S_t − θ_eff,t]) on the existing S (EQ-IGN-2)."""
        return ref.ignition_prob(self.config.gamma_sig, S, theta_eff)

    def _step_10_allostatic(self, B: int, S: float, z_e: float, z_i: float) -> float:
        """Step 10: C = c₁S + c₂B_prev, V = v₁|zᵉ| + v₂|zⁱ_eff|; EQ-ALLO-1 with exact decay and floor."""
        c = self.config
        C = c.c1 * S + c.c2 * self.state.B_prev
        V = c.v1 * abs(z_e) + c.v2 * abs(z_i)
        return ref.threshold_step(
            self.state.theta, c.theta0, c.eta_theta, C, V, c.delta_reset, B, c.dt, c.tau_theta, c.theta_floor
        )

    # ============================================================================
    # Public Interface
    # ============================================================================

    def step(self, inp: StepInput) -> StepOutput:
        """Execute one canonical pipeline step (SSOT §10) through reference_v12.core_step.

        Raises reference_v12.NonFiniteInputError for NaN/Inf/non-numeric inputs and SSoTConfigError
        for an invalid configuration; a rejected step leaves the state unchanged (TC-13).
        """
        params = self.config.reference_params()
        x_e = ref.require_finite("x_e", inp.x_e)
        x_i = ref.require_finite("x_i", inp.x_i)
        u = float(self.rng.random())
        new_state, log = ref.core_step(self._ref_state, x_e, x_i, params, u)
        self._ref_state = new_state

        output = StepOutput(
            eps_e=log["eps_e"],
            eps_i=log["eps_i"],
            z_e=log["z_e"],
            z_i=log["z_i"],
            z_i_eff=log["z_i_eff"],
            pi_e=log["pi_e"],
            pi_i=log["pi_i"],
            pi_e_eff=log["pi_e_eff"],
            pi_i_eff=log["pi_i_eff"],
            S_inst=log["S_inst"],
            theta_eff=log["theta_eff"],
            B_prop=log["B_prop"],
            B=int(log["B"]),
            theta_new=new_state["theta"],
            S_new=new_state["S"],
            config_hash=self._config_hash(),
        )
        if self.config.report_null_state and x_e == 0.0 and x_i == 0.0:
            self._stimulus_free_S_inst.append(output.S_inst)

        self._sync_state(log)
        self.trajectory.append(self._step_15_log(output, x_e, x_i))
        self.state.t += 1
        if self.config.report_floor_binds and output.theta_new == self.config.theta_floor:
            self._n_floor_bound += 1
        return output

    def _sync_state(self, log: dict) -> None:
        """Mirror the reference state into the StepState view (read-only information)."""
        s = self._ref_state
        (me, se), (mi, si) = ref._ref_stats(s["ref_e"]), ref._ref_stats(s["ref_i"])
        self.state.x_hat_e, self.state.x_hat_i = s["xhat_e"], s["xhat_i"]
        self.state.mu_e, self.state.mu_i = s["mu_e"], s["mu_i"]
        self.state.sigma_e_sq, self.state.sigma_i_sq = s["s2_e"], s["s2_i"]
        self.state.mu_ref_e, self.state.sigma_ref_e, self.state.mu_ref_i, self.state.sigma_ref_i = me, se, mi, si
        self.state.pi_e, self.state.pi_i = log["pi_e"], log["pi_i"]
        self.state.pi_e_eff, self.state.pi_i_eff = log["pi_e_eff"], log["pi_i_eff"]
        self.state.pi_bar_e, self.state.pi_bar_i = self.config.pi_bar_e, self.config.pi_bar_i
        self.state.theta, self.state.S, self.state.r = s["theta"], s["S"], s["r"]
        self.state.B_prev = int(s["B_prev"])

    def _step_15_log(self, output: StepOutput, x_e: float, x_i: float) -> StepLog:
        """Step 15: log inputs, state, B_t, B(t) and the configuration hash (TC-18, TC-19)."""
        return StepLog(
            t=self.state.t,
            x_e=x_e,
            x_i=x_i,
            eps_e=output.eps_e,
            eps_i=output.eps_i,
            z_e=output.z_e,
            z_i=output.z_i,
            mu_e=self.state.mu_e,
            mu_i=self.state.mu_i,
            sigma_e=math.sqrt(self.state.sigma_e_sq),
            sigma_i=math.sqrt(self.state.sigma_i_sq),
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
            config_hash=output.config_hash,
        )

    def null_point_check(self) -> Tuple[float, float, bool]:
        """Verify stimulus-free mean of S_inst ≈ 0 (TC-07). Returns (mean, std, passes)."""
        if not self._stimulus_free_S_inst:
            return 0.0, 0.0, True
        S_inst_free = np.array(self._stimulus_free_S_inst)
        mean = float(np.mean(S_inst_free))
        return mean, float(np.std(S_inst_free)), abs(mean) < 0.01

    def floor_report(self) -> dict:
        """TC-14 / SSOT §8.2: the floor value and the number of steps on which it bound."""
        return {"theta_floor": self.config.theta_floor, "steps": self.state.t, "floor_bound_steps": self._n_floor_bound}

    def _config_hash(self) -> str:
        """SHA-256 of the configuration (TC-19), stable across processes."""
        payload = {k: (v.value if isinstance(v, Enum) else v) for k, v in asdict(self.config).items()}
        return hashlib.sha256(repr(sorted(payload.items())).encode("utf-8")).hexdigest()[:16]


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
