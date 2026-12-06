"""Application adapter for the SSOT v1.2 single-scale minimal core.

The reference equations are vendored from apgiframework/apgi-lean,
verification/python/apgi_ref.py (Git blob 628127e6e3541206f43e2c01e36fa944e8799258).
See REFERENCE-LICENSE.txt. Legacy experimental models remain separate variants.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from apgi_core import reference_v12 as ref


class CanonicalModel:
    """Seeded continuous-time hazard model at the declared OP-V12 design point.

    Unfitted coefficients use the reference's zero placeholders. Unit calibration
    precisions assume standardized calibration data, not participant estimates.
    """

    specification_version = "1.2.0"

    def __init__(self, params: dict | None = None, seed: int = 42):
        params = dict(params or {})
        unknown = params.keys() - ref.CORE_DEFAULTS.keys()
        if unknown:
            raise ValueError(f"Unknown v1.2 parameters: {sorted(unknown)}")
        self.params = {**ref.CORE_DEFAULTS, **ref.OP_V12, **params}
        p = self.params
        for key, value in p.items():
            p[key] = ref.require_finite(key, value)
        for key in (
            "dt",
            "tau_S",
            "tau_theta",
            "tau_ref",
            "T_e",
            "T_i",
            "eps_stab",
            "pi_min",
            "pi_max",
            "pi_bar_e",
            "pi_bar_i",
            "gamma_sig",
            "r_max",
        ):
            if p[key] <= 0:
                raise ValueError(f"{key} must be positive")
        if p["pi_min"] != 0.1 or p["pi_max"] != 10.0 or p["eps_stab"] != ref.EPS_STAB:
            raise ValueError("v1.2 requires precision bounds [0.1, 10] and eps_stab=1e-8")
        if not ref.step_rule(p["dt"], p["tau_S"], p["tau_theta"], p["T_e"], p["T_i"]):
            raise ValueError("dt must be at most one tenth of the shortest time constant")
        if not 0 <= p["rho_retain"] <= 1:
            raise ValueError("rho_retain must be in [0, 1]")
        for key in (
            "eta_theta",
            "delta_reset",
            "delta_ref",
            "g_ach",
            "g_ne",
            "c1",
            "c2",
            "v1",
            "v2",
            "eta_pred_e",
            "eta_pred_i",
        ):
            if p[key] < 0:
                raise ValueError(f"{key} must be nonnegative")
        if p["theta_floor"] != ref.THETA_FLOOR:
            # SSOT §8.2: θ_floor = 0; a floor above 0 is a prohibited shortcut (SSOT §10.1).
            raise ValueError("theta_floor must be 0 (SSOT §8.2, §10.1)")
        if not p["theta0"] > p["theta_floor"]:
            raise ValueError("theta0 must exceed theta_floor")
        if max(p["eta_pred_e"], p["eta_pred_i"]) * p["pi_max"] >= 2:
            raise ValueError("prediction learning requires eta_pred * pi_max < 2")
        # These require additional state/inputs absent from the minimal core.
        if any(p[k] != 0 for k in ("kappa_up", "u_urg", "beta_da", "beta_5ht", "delta_ref")):
            raise ValueError(
                "Hierarchy, urgency, dopamine, serotonin and refractory extensions require a named variant"
            )
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.state = ref.core_state(p)
        self.logs: list[dict] = []
        self.config_hash = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()

    def step(self, x_e: float, x_i: float, *, draw: float | None = None) -> dict:
        # Reject bad inputs before consuming the reproducibility stream.
        x_e = ref.require_finite("x_e", x_e)
        x_i = ref.require_finite("x_i", x_i)
        if draw is None:
            draw = float(self.rng.random())
        draw = ref.require_finite("draw", draw)
        if not 0 <= draw <= 1:
            raise ValueError("draw must be in [0, 1]")
        state, log = ref.core_step(self.state, x_e, x_i, self.params, draw)
        log.update(
            surprise=state["S"],
            threshold=state["theta"],
            ignition=log["B"],
            time=len(self.logs) * self.params["dt"],
            x_e=x_e,
            x_i=x_i,
            draw=draw,
            S=state["S"],
            theta=state["theta"],
            seed=self.seed,
            config_hash=self.config_hash,
            specification_version=self.specification_version,
        )
        self.state = state
        self.logs.append(log)
        return dict(log)

    def report(self) -> dict:
        p = self.params
        elapsed = len(self.logs) * p["dt"]
        return {
            "specification_version": self.specification_version,
            "model_form": "single-scale continuous-time hazard",
            "operating_point": (
                "OP-V12" if all(p[k] == v for k, v in ref.OP_V12.items()) else "custom; not fitted by this runner"
            ),
            "parameter_status": "design values and unfitted placeholders; not empirical estimates",
            "calibration": "pi_bar_e/pi_bar_i must be supplied from calibration for empirical runs",
            "seed": self.seed,
            "config_hash": self.config_hash,
            "parameters": dict(p),
            **ref.operating_point(p["gamma_sig"], p["theta0"], p["r_max"]),
            **ref.clamp_report(self.logs),
            "realized_event_rate": sum(row["B"] for row in self.logs) / elapsed if elapsed else 0.0,
        }


def run_demo(steps: int = 1000, seed: int = 42, params: dict | None = None):
    """Reproducible synthetic smoke run; separate stimulus and sampler streams."""
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 1_000_000:
        raise ValueError("steps must be an integer in [1, 1000000]")
    model = CanonicalModel(params=params, seed=seed)
    stimulus = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    for x_e, x_i in stimulus.normal(size=(steps, 2)):
        model.step(float(x_e), float(x_i))
    return model
