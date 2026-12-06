"""SSoTCore against the float64 reference (apgi_core.reference_v12), with input and configuration guards.

This file previously exercised a private copy of SSoTCore defined inside the test module. That copy
accepted NaN inputs and any timestep and diverged numerically from the reference, and it tested
nothing that ships. Every test here runs the shipped apgi_core.ssot_core.SSoTCore.
"""

import math

import numpy as np
import pytest

from apgi_core import reference_v12 as ref
from apgi_core.ssot_core import (
    M0,
    SamplingModel,
    SSoTConfigError,
    SSoTCore,
    SSoTCoreConfig,
    StepInput,
)

CONFIGS = [
    dict(),
    dict(theta0=0.62, gamma_sig=7.5, r_max=10.0, rho_retain=0.3),
    dict(
        theta0=0.3,
        gamma_sig=5.0,
        r_max=5.0,
        rho_retain=0.5,
        eta_theta=0.5,
        c1=2e-3,
        c2=5e-3,
        v1=1e-3,
        v2=1e-3,
        delta_reset=0.02,
        eta_pred_e=0.05,
        eta_pred_i=0.02,
        pi_bar_e=1.4,
        pi_bar_i=0.8,
    ),
    dict(dt=0.001, tau_S=0.2, tau_theta=10.0, t_window_e=1.0, t_window_i=2.0, pi_min=0.2, pi_max=5.0),
]


@pytest.mark.parametrize("overrides", CONFIGS)
def test_ssot_core_is_bit_identical_to_reference(overrides):
    """Same inputs and the same uniform draws: every logged quantity equals reference_v12.core_step exactly."""
    cfg = SSoTCoreConfig(rng_seed=2026, **overrides)
    core = SSoTCore(cfg)
    rng = np.random.default_rng(7)
    n = 600
    x_e = rng.normal(0.0, 1.0, n) + 2.5 * ((np.arange(n) % 60) < 10)
    x_i = rng.normal(0.0, 1.5, n)
    u = np.random.default_rng(2026).random(n)
    params = cfg.reference_params()
    state, events = ref.core_state(params), 0
    for t in range(n):
        out = core.step(StepInput(float(x_e[t]), float(x_i[t])))
        state, log = ref.core_step(state, float(x_e[t]), float(x_i[t]), params, float(u[t]))
        for key in ("z_e", "z_i", "pi_e", "pi_i", "pi_e_eff", "pi_i_eff", "S_inst", "theta_eff", "B_prop", "B"):
            assert getattr(out, key) == log[key], (t, key)
        assert out.S_new == state["S"] and out.theta_new == state["theta"], t
        events += out.B
    assert core.state.S == state["S"] and core.state.theta == state["theta"]
    assert len(core.trajectory) == n


@pytest.mark.parametrize(
    "bad",
    [
        dict(dt=float("nan")),
        dict(dt=0.0),
        dict(dt=0.05),  # EQ-STEP-1: dt > τ_S/10
        dict(tau_S=-0.3),
        dict(theta_floor=0.1),  # SSOT §10.1 prohibited shortcut
        dict(theta_floor=-0.5),
        dict(theta0=0.0),
        dict(pi_min=5.0, pi_max=1.0),
        dict(pi_min=0.0),
        dict(rho_retain=1.5),
        dict(eta_theta=-1e-3),
        dict(c1=-0.1),
        dict(gamma_sig=float("inf")),
        dict(r_max=0.0),
        dict(eta_pred_e=0.25),  # EQ-PRED-1: η_pred·Π_max < 2
        dict(sampling_model=SamplingModel.TRIAL_WINDOW),  # per-step Bernoulli prohibited (§10.1)
        dict(t_window_e=True),
        dict(rng_seed=1.5),
    ],
)
def test_invalid_configuration_is_rejected(bad):
    with pytest.raises(SSoTConfigError):
        SSoTCoreConfig(**bad)


def test_reassigned_invalid_configuration_is_rejected_before_the_step():
    core = SSoTCore(SSoTCoreConfig(rng_seed=1))
    core.step(StepInput(0.2, -0.1))
    before = (core.state.S, core.state.theta, core.state.t, len(core.trajectory))
    core.config.theta_floor = 0.05
    with pytest.raises(SSoTConfigError):
        core.step(StepInput(0.2, -0.1))
    core.config.theta_floor = 0.0
    core.config.dt = 1.0
    with pytest.raises(SSoTConfigError):
        core.step(StepInput(0.2, -0.1))
    assert (core.state.S, core.state.theta, core.state.t, len(core.trajectory)) == before


@pytest.mark.parametrize("x", [float("nan"), float("inf"), -float("inf"), "1.0", None, True])
def test_non_finite_or_non_numeric_input_is_rejected_and_state_unchanged(x):
    core = SSoTCore(SSoTCoreConfig(rng_seed=3))
    core.step(StepInput(0.5, 0.5))
    before = (core.state.S, core.state.theta, core.state.t, dict(core._ref_state))
    with pytest.raises(ref.NonFiniteInputError):
        core.step(StepInput(x, 0.0))
    with pytest.raises(ref.NonFiniteInputError):
        core.step(StepInput(0.0, x))
    assert (core.state.S, core.state.theta, core.state.t) == before[:3]
    assert core._ref_state == before[3]


def test_tc04_core_drive():
    core = SSoTCore()
    assert core._step_06_drive(2.0, 0.0, 1.0, 1.0, 1.0, 1.0) == pytest.approx((2.0 - M0) + (0.0 - M0))
    assert core._step_06_drive(0.0, -1.5, 2.0, 1.0, 1.0, 1.0) == pytest.approx(2.0 * (0.0 - M0) + (1.5 - M0))


def test_tc05_boundary():
    core = SSoTCore(SSoTCoreConfig(gamma_sig=7.5))
    assert core._step_08_propensity(0.4, 0.4) == 0.5
    assert core._step_08_propensity(5.0, 0.4) > 0.99 and core._step_08_propensity(-5.0, 0.4) < 0.01


def test_tc07_null_point():
    core = SSoTCore()
    rng = np.random.default_rng(11)
    values = [core._step_06_drive(e, i, 1.0, 1.0, 1.0, 1.0) for e, i in rng.standard_normal((20000, 2))]
    assert abs(float(np.mean(values))) < 0.02


def test_tc09_sign_symmetry():
    core = SSoTCore()
    for z in (0.3, 1.0, 2.7):
        assert core._step_06_drive(z, -z, 1.3, 0.7, 1.0, 1.0) == core._step_06_drive(-z, z, 1.3, 0.7, 1.0, 1.0)


def test_tc14_operating_point_and_floor_report():
    cfg = SSoTCoreConfig(theta0=0.62, gamma_sig=7.5, r_max=10.0)
    op = ref.operating_point(cfg.gamma_sig, cfg.theta0, cfg.r_max)
    assert op["gamma_sig_theta0"] == pytest.approx(4.65) and op["propensity_floor"] == pytest.approx(0.0095, abs=1e-4)
    core = SSoTCore(cfg)
    for _ in range(50):
        core.step(StepInput(0.0, 0.0))
    rep = core.floor_report()
    assert rep == {"theta_floor": 0.0, "steps": 50, "floor_bound_steps": 0}


def test_m0_constant():
    assert M0 == pytest.approx(math.sqrt(2 / math.pi)) and M0 == pytest.approx(ref.M0)


def test_config_hash_is_stable_and_sensitive():
    a, b = SSoTCore(SSoTCoreConfig(rng_seed=1)), SSoTCore(SSoTCoreConfig(rng_seed=1))
    assert a._config_hash() == b._config_hash()
    assert a._config_hash() != SSoTCore(SSoTCoreConfig(rng_seed=1, theta0=0.4))._config_hash()
