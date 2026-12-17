"""TC-SCI-01/02/03, TC-REP-02/03/05 and INT-003 failure-propagation tests."""

import math

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.power import TTestIndPower, TTestPower

from apgi_core import temporal_hierarchy as th
from apgi_core.engine import APGICoreSignal
from apgi_core.equations import CoreIgnitionSystem, DerivedQuantities, EnhancedSurpriseIgnitionSystem
from apgi_core.errors import ScientificComputationError, UnsupportedMethodError
from utils.statistical_tests import compute_power_analysis, compute_required_n

# ---------------------------------------------------------------------------
# APGI-SCI-001: canonical signal and strict ignition boundary
# ---------------------------------------------------------------------------

M0 = math.sqrt(2.0 / math.pi)  # EQ-EXCESS-1

# (Pi_e, z_e, Pi_i_eff, z_i, expected v1.1 uncentered S). The v1.2 drive (EQ-DRIVE-1)
# is Pi_e*(|z_e| - m0) + Pi_i*(|z_i| - m0); the v1.1 values are kept for the legacy helper.
GOLDEN = [
    (2.0, 0.5, 1.0, 1.0, 2.0),
    (1.0, -1.5, 0.5, 2.0, 2.5),
    (0.0, 3.0, 0.0, -3.0, 0.0),
    (1.25, 0.8, 2.0, -0.25, 1.5),
]


@pytest.mark.parametrize("pi_e,z_e,pi_i,z_i,v11", GOLDEN)
def test_signal_golden_vectors_agree_across_implementations(pi_e, z_e, pi_i, z_i, v11):
    """TC-04: every drive implementation computes EQ-DRIVE-1, the reference value."""
    from apgi_core.reference_v12 import drive

    expected = pi_e * (abs(z_e) - M0) + pi_i * (abs(z_i) - M0)
    a = CoreIgnitionSystem.accumulated_signal(pi_e, z_e, pi_i, z_i)
    b = APGICoreSignal.accumulated_signal(pi_e, z_e, pi_i, z_i)
    assert a == b == drive(pi_e, z_e, pi_i, z_i)
    assert math.isclose(a, expected, rel_tol=0, abs_tol=1e-12)
    # The v1.1 uncentered form survives only under its non-canonical name.
    assert math.isclose(CoreIgnitionSystem.uncentered_signal_v11(pi_e, z_e, pi_i, z_i), v11, abs_tol=1e-12)
    assert CoreIgnitionSystem.uncentered_signal_v11(pi_e, z_e, pi_i, z_i) == APGICoreSignal.uncentered_signal_v11(
        pi_e, z_e, pi_i, z_i
    )


def test_probe_from_audit_now_matches_specification():
    # Audit probe (Pi_e=2, z_e=0.5, Pi_i=1, z_i=1): quadratic 0.75, v1.1 uncentered 2.0,
    # v1.2 EQ-DRIVE-1 2*(0.5 - m0) + (1 - m0) = 2 - 3*m0.
    assert math.isclose(CoreIgnitionSystem.accumulated_signal(2.0, 0.5, 1.0, 1.0), 2.0 - 3 * M0, abs_tol=1e-12)


def test_drive_null_point_under_stimulus_free_input():
    """TC-07 for the library paths: stimulus-free N(0,1) input gives mean drive ~ 0."""
    z = np.random.default_rng(20261209).standard_normal((200_000, 2))
    s = np.array([CoreIgnitionSystem.accumulated_signal(1.0, a, 1.0, b) for a, b in z[:20_000]])
    assert abs(s.mean()) < 0.03


def test_theory_multimodal_drive_matches_reference():
    """TC-04: the Theory module's accumulated signal uses EQ-DRIVE-1."""
    pytest.importorskip("torch")
    from apgi_core.reference_v12 import drive
    from Theory.APGI_Multimodal_Integration import APGICoreIntegration

    integ = APGICoreIntegration.__new__(APGICoreIntegration)
    for pi_e, z_e, pi_i, z_i, _ in GOLDEN:
        got = integ.compute_accumulated_signal(z_e, z_i, pi_e, pi_i)
        assert math.isclose(got, drive(pi_e, z_e, pi_i, z_i), abs_tol=1e-12)


@pytest.mark.parametrize("delta,ignites", [(np.nextafter(1.0, 2.0) - 1.0, True), (0.0, False), (-1e-12, False)])
def test_equality_boundary(delta, ignites):
    assert CoreIgnitionSystem.ignites(1.0 + delta, 1.0) is ignites


# ---------------------------------------------------------------------------
# APGI-SCI-003: canonical temporal hierarchy
# ---------------------------------------------------------------------------

BOUNDARIES = [
    (0.010, "L0"),
    (0.100, "L0"),  # shared edge belongs to the lower level
    (0.1000001, "L1"),
    (3.0, "L1"),
    (60.0, "L2"),
    (1800.0, "L2"),
    (3600.0, "L3"),
    (7 * th.DAY, "L3"),
    (30 * th.DAY, "L4"),
    (10 * th.YEAR, "L4"),
]


@pytest.mark.parametrize("seconds,code", BOUNDARIES)
def test_boundaries_classify(seconds, code):
    assert th.classify_timescale(seconds).code == code


@pytest.mark.parametrize(
    "seconds", [0.0099, 3.0001, 59.9, 1800.1, 3599.0, 8 * th.DAY, 10 * th.YEAR + 1, -1.0, float("nan")]
)
def test_out_of_range_rejected(seconds):
    with pytest.raises(th.TimescaleOutOfRangeError):
        th.classify_timescale(seconds)


def test_representative_taus_lie_in_their_levels():
    for lvl in th.TEMPORAL_LEVELS:
        th.validate_level_timescale(lvl.index, lvl.representative_tau_seconds)


def test_processor_rejects_out_of_range_override():
    from apgi_core.model import HierarchicalProcessor

    with pytest.raises(th.TimescaleOutOfRangeError):
        HierarchicalProcessor(config={"level_taus": [0.1, 0.2, 0.4, 1.0, 5.0]})


# ---------------------------------------------------------------------------
# APGI-REP-003: power / sample size arithmetic, no placeholders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d,n,alpha", [(0.5, 64, 0.05), (0.8, 26, 0.05), (0.6, 100, 0.01)])
def test_ttest_ind_power_matches_statsmodels(d, n, alpha):
    expected = TTestIndPower().power(effect_size=d, nobs1=n, alpha=alpha, ratio=1.0, alternative="two-sided")
    assert math.isclose(compute_power_analysis(d, n, alpha, "ttest_ind"), expected, rel_tol=1e-6)


def test_ttest_rel_power_matches_statsmodels():
    expected = TTestPower().power(effect_size=0.7, nobs=50, alpha=0.01, alternative="two-sided")
    assert math.isclose(compute_power_analysis(0.7, 50, 0.01, "ttest_rel"), expected, rel_tol=1e-6)


def test_pearsonr_probe_no_longer_returns_placeholder():
    power = compute_power_analysis(0.01, 5, 0.05, "pearsonr")
    assert power < 0.06  # audit probe returned 0.8
    z = stats.norm.ppf(0.975)
    delta = math.atanh(0.01) * math.sqrt(2)
    assert math.isclose(power, stats.norm.cdf(delta - z) + stats.norm.cdf(-delta - z), rel_tol=1e-6)


@pytest.mark.parametrize("test_type,effect", [("ttest_ind", 0.5), ("ttest_rel", 0.4), ("pearsonr", 0.3)])
def test_required_n_is_minimal_ceiling(test_type, effect):
    n = compute_required_n(effect, 0.8, 0.05, test_type)
    assert compute_power_analysis(effect, n, 0.05, test_type) >= 0.8
    assert compute_power_analysis(effect, n - 1, 0.05, test_type) < 0.8


def test_known_sample_sizes():
    assert compute_required_n(0.5, 0.8, 0.05, "ttest_ind") == 64
    assert compute_required_n(0.3, 0.8, 0.05, "pearsonr") == 85


@pytest.mark.parametrize("fn", [compute_power_analysis, compute_required_n])
def test_unsupported_test_type_raises(fn):
    with pytest.raises(UnsupportedMethodError):
        fn(0.5, 30, 0.05, "anova") if fn is compute_power_analysis else fn(0.5, 0.8, 0.05, "anova")


# ---------------------------------------------------------------------------
# APGI-INT-003: no substituted Hurst exponent
# ---------------------------------------------------------------------------


def test_hurst_failure_propagates(monkeypatch):
    from apgi_core import full_model

    model = full_model.APGIFullDynamicModel()

    class Boom:
        @staticmethod
        def dfa(x):
            raise RuntimeError("dfa broke")

        @staticmethod
        def hurst_rs(x):
            raise RuntimeError("rs broke")

    monkeypatch.setattr(full_model, "nolds", Boom, raising=False)
    monkeypatch.setattr(full_model, "HAS_NOLDS", True)
    with pytest.raises(ScientificComputationError):
        model.compute_hurst_exponent_dfa(np.random.default_rng(0).standard_normal(500))


def test_hurst_missing_dependency_propagates(monkeypatch):
    from apgi_core import full_model

    monkeypatch.setattr(full_model, "HAS_NOLDS", False)
    with pytest.raises(ScientificComputationError, match="No default"):
        full_model.APGIFullDynamicModel().compute_hurst_exponent_dfa(np.zeros(200) + np.arange(200))


# ---------------------------------------------------------------------------
# APGI-REP-002: seeded, repeatable orchestrated dynamics
# ---------------------------------------------------------------------------


def _trajectory(seed):
    system = EnhancedSurpriseIgnitionSystem(seed=seed)
    out = []
    for i in range(50):
        system.step({"observed_e": np.sin(i / 5), "observed_i": 0.1}, dt=0.01)
        out.append((system.S, system.theta, system.M))
    return np.array(out)


def test_same_seed_bitwise_identical():
    a, b = _trajectory(123), _trajectory(123)
    assert a.tobytes() == b.tobytes()


def test_different_seed_differs():
    assert not np.array_equal(_trajectory(1), _trajectory(2))


# ---------------------------------------------------------------------------
# APGI-REP-005: metabolic cost runs on the pinned NumPy and has stated units
# ---------------------------------------------------------------------------


def test_metabolic_cost_trapezoid_independent():
    s = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    # Independent hand calculation: dt * (0/2 + 1 + 2 + 1 + 0/2) = 0.1 * 4 = 0.4 [signal·s]
    assert math.isclose(DerivedQuantities.metabolic_cost(s, 0.1), 0.4, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# TC-24: declared divergences of legacy continuous forms (strict xfail)
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Declared divergence SCI-F1-QUADRATIC-LEGACY: DynamicalSystemEquations.signal_dynamics "
        "drives S with ½Π·ε² and clamps S ≥ 0, not the signed EQ-DRIVE-1 excess (SSOT v1.2 §7.5, "
        "§10.1). Pending the scientific authority (AUD-SPEC-03); see formulation-register.md. "
        "Results from this path need a versioned rerun before citation."
    ),
)
def test_quadratic_continuous_form_matches_v12_drive():
    from apgi_core.equations import DynamicalSystemEquations
    from apgi_core.reference_v12 import drive

    dt, tau = 0.01, 0.3
    s_new = DynamicalSystemEquations.signal_dynamics(
        S=0.0, Pi_e=1.0, eps_e=0.1, Pi_i_eff=1.0, eps_i=0.1, tau_S=tau, sigma_S=0.0, dt=dt
    )
    assert math.isclose(s_new / dt, drive(1.0, 0.1, 1.0, 0.1), abs_tol=1e-9)


# ---------------------------------------------------------------------------
# TC-10: clamps hold after every modulation and their frequency is reported
# ---------------------------------------------------------------------------


def test_tc10_precision_and_ne_clamps_hold_every_step():
    from apgi_core.reference_v12 import NE_BOUND, run_core

    rng = np.random.default_rng(10101)
    n = 2_000
    # Large inputs push 1/Σ outside [Π_min, Π_max]; γ_NE·g_NE = 1.6 > 0.5 forces the NE clamp.
    p = {"gamma_ne": 0.8, "g_ne": 2.0, "g_ach": 3.0, "eta_pred_e": 0.05, "eta_pred_i": 0.05}
    x_e = rng.normal(0.0, 5.0, n)
    x_i = np.concatenate([rng.normal(0.0, 0.01, n // 2), rng.normal(0.0, 20.0, n // 2)])
    _, logs, report = run_core(x_e, x_i, rng.random(n), p)
    for entry in logs:
        for key in ("pi_e", "pi_i", "pi_e_eff", "pi_i_eff"):
            assert 0.1 <= entry[key] <= 10.0, (key, entry[key])
        assert abs(p["gamma_ne"]) * entry["g_ne"] <= NE_BOUND + 1e-15
    assert report["steps"] == n
    assert 0.0 < report["precision_clamped_fraction"] <= 1.0
    assert report["ne_clamped_fraction"] == 1.0
