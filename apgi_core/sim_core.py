"""Canonical APGI v1.2 accumulator for the synthetic agents in Validation/ and Falsification/.

A protocol simulation owns its generative model; this adapter owns everything after it and
runs every step through ``reference_v12.core_step`` (SSOT §10): standardisation against a
reference that excludes the current sample, inverse-variance precision, relative gain, the
signed excess drive (EQ-DRIVE-1), the hazard sampler, the allostatic threshold with θ_floor = 0
and the single post-ignition reset.

Channel mapping (simulation choice, not part of the specification): each channel receives one
number per step, the magnitude of that channel's prediction-error vector.

The operating point is OP-V12. ``SIM_SETTINGS`` holds declared simulation settings, not fitted
estimates: tau_S, tau_theta and rho_retain lie in their SSOT §6 ranges; the allostatic, cost and
value weights are fitted quantities for which the SSOT gives only a sign constraint.
"""

from __future__ import annotations

import math

import numpy as np

from apgi_core.reference_v12 import CORE_DEFAULTS, M0, OP_V12, core_state, core_step, prec_clamp, step_rule

SIM_SETTINGS = dict(
    tau_S=0.5,  # top of [0.2, 0.5] s, so that the agents' dt = 0.05 s satisfies EQ-STEP-1
    tau_theta=20.0,
    eta_theta=0.01,
    delta_reset=0.05,
    rho_retain=0.3,
    c1=0.1,
    c2=0.5,
    v1=0.05,
    v2=0.05,
)

#: Relative precision Π/Π̄ with Π̄ this large is zero: it switches a channel off (ablations).
_CHANNEL_OFF = 1e300


class SimAccumulator:
    """State of one simulated agent on the canonical pipeline.

    Args:
        params: overrides of ``OP_V12`` and ``SIM_SETTINGS``.
        intero: False removes the interoceptive channel (exteroceptive-only workspace models).
        constant_pi_e, constant_pi_i: True holds that channel's Π_rel at 1 (precision lesions).
        beta_somatic: linear somatic weight on the interoceptive Π_rel (the SSOT's continuous-form
            β_somatic, never merged with the exponential β_SM). 1 leaves the pipeline unchanged.

    Set ``ignition_enabled`` to False to ablate the threshold gate: no step ignites.
    """

    def __init__(
        self,
        params: dict | None = None,
        intero: bool = True,
        constant_pi_i: bool = False,
        constant_pi_e: bool = False,
        beta_somatic: float = 1.0,
    ):
        self.params = {**OP_V12, **SIM_SETTINGS, **(params or {})}
        self.intero = intero
        self.constant_pi_e = constant_pi_e
        self.constant_pi_i = constant_pi_i
        self.ignition_enabled = True
        self.beta_somatic = beta_somatic
        self.state = core_state(self.params)
        self._pi_sum_e = self._pi_sum_i = 0.0
        self._n = 0

    @property
    def S(self) -> float:
        return self.state["S"]

    @property
    def theta(self) -> float:
        return self.state["theta"]

    def step(
        self, x_e: float, x_i: float, dt: float, m_hat: float = 0.0, beta_sm: float = 0.0, u: float | None = None
    ) -> dict:
        """Advance one step and return the core log.

        ``log["B"]`` is the ignition event; ``log["drive_e"]`` and ``log["drive_i"]`` are the two
        terms of EQ-DRIVE-1.
        """
        p = {**self.params, "dt": dt}
        if not step_rule(dt, p["tau_S"], p["tau_theta"]):
            raise ValueError(f"dt = {dt} s breaks EQ-STEP-1 (dt <= min(tau_S, tau_theta)/10)")
        # Π̄: causal mean of the clamped precision of each channel, current step included.
        lo, hi, eps = (p.get(k, CORE_DEFAULTS[k]) for k in ("pi_min", "pi_max", "eps_stab"))
        pi_e, pi_i = (prec_clamp(lo, hi, 1.0 / (self.state[k] + eps)) for k in ("s2_e", "s2_i"))
        self._n += 1
        self._pi_sum_e += pi_e
        self._pi_sum_i += pi_i
        p["pi_bar_e"] = self._pi_sum_e / self._n
        p["pi_bar_i"] = self._pi_sum_i / self._n
        if self.constant_pi_e:
            p["pi_bar_e"] = pi_e
        if self.constant_pi_i:
            p["pi_bar_i"] = pi_i
        p["pi_bar_i"] /= self.beta_somatic
        if not self.intero:
            x_i, p["pi_bar_i"] = 0.0, _CHANNEL_OFF
        # EQ-PREC-SM-1: Πⁱ_eff = clip(g_NE·Πⁱ·exp(β_SM·M̂)). With γ_NE = 0 the gain g_NE reaches
        # only Πⁱ, so it carries the somatic factor without changing the reference pipeline.
        p["gamma_ne"] = 0.0
        p["g_ne"] = math.exp(beta_sm * min(2.0, max(-2.0, m_hat)))
        draw = float(np.random.random()) if u is None else u
        if not self.ignition_enabled:
            draw = 1.0  # the hazard sampler never fires
        self.state, log = core_step(self.state, float(x_e), float(x_i), p, draw)
        log["drive_e"] = log["pi_e_eff"] / p["pi_bar_e"] * (abs(log["z_e"]) - M0)
        log["drive_i"] = log["pi_i_eff"] / p["pi_bar_i"] * (abs(log["z_i_eff"]) - M0)
        return log
