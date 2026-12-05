"""Migration conformance: independent equation checks and application wiring."""
import math

import numpy as np
import pytest

from apgi_core.v12 import CanonicalModel, run_demo


def test_initial_step_uses_prior_statistics_and_existing_signal():
    model = CanonicalModel()
    row = model.step(2.0, 0.0, draw=1.0)
    assert row["z_e"] == pytest.approx(2 / (1 + 1e-8))
    assert row["S_decided"] == 0
    assert row["B_prop"] == pytest.approx(1 / (1 + math.exp(7.5 * .62)))
    drive = (1 / (1 + 1e-8)) * (2 / (1 + 1e-8) - 2 * math.sqrt(2 / math.pi))
    assert row["S_inst"] == pytest.approx(drive)
    assert row["S"] == pytest.approx(-math.expm1(-.01 / .3) * drive)
    assert model.state["mu_e"] == pytest.approx(-math.expm1(-.01 / 5) * 2)


def test_zero_input_is_signed_excess_not_zero_or_rectified():
    row = CanonicalModel().step(0., 0., draw=1.)
    assert row["S_inst"] == pytest.approx(-2 * math.sqrt(2 / math.pi) / (1 + 1e-8))
    assert row["S"] < 0


def test_hazard_event_exact_reset_and_threshold_update_order():
    model = CanonicalModel({"eta_theta": .2, "delta_reset": .1, "c1": .3,
                            "c2": .4, "v1": .2, "rho_retain": .25})
    model.state.update(S=2., theta=.8, B_prev=1)
    row = model.step(1., 0., draw=0.)
    assert row["B"] == 1
    assert row["C"] == pytest.approx(1.)
    expected_theta = .62 + (.8 + .2 * (row["C"] - row["V"]) + .1 - .62) * math.exp(-.01/20)
    assert row["theta"] == pytest.approx(expected_theta)
    lam = -math.expm1(-.01/.3)
    assert row["S"] == pytest.approx((1-lam)*.25*2 + lam*row["S_inst"])


def test_shared_ne_clamp_and_post_gain_precision_clamp():
    model = CanonicalModel({"g_ne": 100., "gamma_ne": -.2, "g_ach": 100.})
    model.state.update(s2_e=0., s2_i=0.)
    row = model.step(0., 0., draw=1.)
    assert row["g_ne"] == pytest.approx(2.5)
    assert row["pi_e_eff"] == row["pi_i_eff"] == 10
    assert row["theta_eff"] == pytest.approx(.62*.5)
    assert row["theta"] == pytest.approx(.62)
    assert row["clamp_pi"] and row["clamp_ne"]


def test_hazard_boundary_and_dt_composition():
    m = CanonicalModel()
    propensity = 1/(1+math.exp(4.65))
    p = -math.expm1(-10*propensity*.01)
    assert m.step(0., 0., draw=p)["B"] == 0
    assert CanonicalModel().step(0., 0., draw=p * (1 - 1e-12))["B"] == 1
    assert 1-(1-p)**2 == pytest.approx(-math.expm1(-10*propensity*.02))


@pytest.mark.parametrize("params", [{"dt": .1}, {"pi_bar_e": 0}, {"rho_retain": 1.1},
                                  {"r_max": float("nan")}, {"alpha": 5}, {"u_urg": .1}])
def test_invalid_or_undeclared_variant_parameters_fail(params):
    with pytest.raises(ValueError):
        CanonicalModel(params)


def test_invalid_input_does_not_mutate_state_or_consume_stream():
    model = CanonicalModel()
    with pytest.raises(ValueError):
        model.step(float("nan"), 0.)
    assert model.step(1., 1.) == CanonicalModel().step(1., 1.)


def test_reproducible_report_and_theory_entrypoint():
    a, b = run_demo(100), run_demo(100)
    assert a.logs == b.logs
    report = a.report()
    assert report["specification_version"] == "1.2.0"
    assert report["gamma_sig_theta0"] == pytest.approx(4.65)
    assert report["baseline_rate"] == pytest.approx(10/(1+math.exp(4.65)))
    assert report["steps"] == 100
    assert len(report["config_hash"]) == 64
    from Theory.APGI_Canonical_V12 import run_analysis
    assert run_analysis()["steps"] == 1000
