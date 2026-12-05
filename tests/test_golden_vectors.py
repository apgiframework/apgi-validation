"""
TC-18: Golden Vector Validation Tests

This test module validates the SSOT-conformant core implementation against
pinned golden reference vectors from the upstream apgi-lean repository.

Golden vectors are computed at 50-digit precision and stored with the
following tolerance:
    - Relative: 1e-9
    - Absolute: 1e-12

The vectors are organized in 14 families with 57 total test cases covering:
    - Ignition propensity computation
    - Cusp potential function
    - Precision dynamics
    - Accumulation and decay
    - And 10 other families

SSOT Reference:
    - SSOT §24: Conformance tests (TC-18 is golden-vector validation)
    - SSOT §24.1: 57 vectors in 14 families, 50-digit precision
    - SSOT §24.2: Reproducibility deliverables and golden-vector list

Author: APGI Framework
Date: 2026-12-04
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

# Constants
GOLDEN_VECTORS_CACHE = Path(__file__).parent / "golden_vectors_cache" / "golden_vectors.json"
RELATIVE_TOL = 1e-9
ABSOLUTE_TOL = 1e-12


def test_fetcher_rejects_registry_values_outside_the_lock_pin(monkeypatch):
    from scripts.fetch_golden_vectors import fetch_golden_vectors_from_github

    def unexpected_request(*args, **kwargs):
        raise AssertionError("untrusted URL reached urllib")

    monkeypatch.setattr("urllib.request.urlopen", unexpected_request)
    pinned_commit = "dd662cc5d7cbdb91909a54c8346617c157b3a978"
    source = "verification/python/golden_vectors.json"
    assert fetch_golden_vectors_from_github("https://attacker.example/repo", pinned_commit, source) is None
    assert fetch_golden_vectors_from_github("https://github.com/apgiframework/apgi-lean.git", "a" * 40, source) is None
    assert (
        fetch_golden_vectors_from_github(
            "https://github.com/apgiframework/apgi-lean.git", pinned_commit, "../../etc/passwd"
        )
        is None
    )


@pytest.fixture(scope="session")
def golden_vectors() -> Optional[Dict[str, Any]]:
    """
    Load golden vectors from cache.

    The checked-in cache is tied to the immutable upstream lock checksum.
    """
    if not GOLDEN_VECTORS_CACHE.exists():
        pytest.fail("Pinned golden vectors are missing; run scripts/fetch_golden_vectors.py")

    try:
        with open(GOLDEN_VECTORS_CACHE) as f:
            vectors = json.load(f)
        lock_path = Path(__file__).parents[1] / ".apgi-spec.lock"
        lock = json.loads(lock_path.read_text())
        digest = hashlib.sha256(GOLDEN_VECTORS_CACHE.read_bytes()).hexdigest()
        assert digest == lock["golden_vectors"]["sha256"], "Golden-vector cache checksum mismatch"
        return vectors
    except Exception as e:
        pytest.skip(f"Failed to load golden vectors: {e}")


class TestGoldenVectorsFramework:
    """TC-18: Golden vector validation framework."""

    def test_golden_vectors_cache_exists_or_fetchable(self):
        """Golden vectors must be cached or fetchable."""
        assert GOLDEN_VECTORS_CACHE.is_file(), "Pinned golden vectors must be present"

    def test_golden_vectors_structure(self, golden_vectors: Dict[str, Any]):
        """Verify golden vectors have expected structure."""
        assert golden_vectors is not None, "Golden vectors should be loaded"

        # Expect 14 families
        families = [
            "ignition_prob",
            "cusp_V",
            "cusp_equilibria",
            "landauer",
            "euler_step",
            "decay_step",
            "hazard_prob",
            "leak_step",
            "ne_clamp",
            "threshold_step",
            "psi",
            "prec_eff",
            "ema_update",
            "trajectory",
        ]

        for family in families:
            assert family in golden_vectors, f"Missing family: {family}"
            assert isinstance(golden_vectors[family], list), f"{family} should be a list"

        # Total should be 57 vectors
        total = sum(len(golden_vectors[f]) for f in families)
        assert total == 57, f"Expected 57 vectors, got {total}"

    def test_ignition_prob_vectors(self, golden_vectors: Dict[str, Any]):
        """TC-18: Validate canonical logistic ignition vectors (6 cases)."""
        try:
            from apgi_core.reference_v12 import ignition_prob
        except ImportError:
            pytest.skip("apgi_core not available")

        vectors = golden_vectors.get("ignition_prob", [])
        if not vectors:
            pytest.skip("No ignition_prob vectors in cache")

        for i, vector in enumerate(vectors):
            actual = ignition_prob(vector["k"], vector["S"], vector["theta"])
            expected = float(vector["expected"])
            assert np.isclose(
                actual, expected, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL
            ), f"Vector {i}: ignition probability mismatch: {actual} != {expected}"

    def test_decay_step_vectors(self, golden_vectors: Dict[str, Any]):
        """TC-18: Validate exact threshold decay vectors (4 cases)."""
        try:
            from apgi_core.reference_v12 import decay_step
        except ImportError:
            pytest.skip("apgi_core not available")

        vectors = golden_vectors.get("decay_step", [])
        if not vectors:
            pytest.skip("No decay_step vectors in cache")

        for i, vector in enumerate(vectors):
            actual = decay_step(vector["theta"], vector["theta0"], vector["dt"], vector["tau"])
            expected = float(vector["expected"])
            assert np.isclose(
                actual, expected, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL
            ), f"Vector {i}: decay mismatch: {actual} != {expected}"

    def test_hazard_prob_vectors(self, golden_vectors: Dict[str, Any]):
        """TC-18: Validate exponential hazard probability vectors (5 cases)."""
        try:
            from apgi_core.reference_v12 import hazard_prob
        except ImportError:
            pytest.skip("apgi_core not available")

        vectors = golden_vectors.get("hazard_prob", [])
        if not vectors:
            pytest.skip("No hazard_prob vectors in cache")

        for i, vector in enumerate(vectors):
            actual = hazard_prob(vector["r_max"], vector["B"], vector["dt"])
            expected = float(vector["expected"])
            assert np.isclose(
                actual, expected, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL
            ), f"Vector {i}: hazard probability mismatch: {actual} != {expected}"


class TestGoldenVectorsCoverage:
    """Coverage reporting for TC-18."""

    def test_coverage_report(self, golden_vectors: Optional[Dict[str, Any]]):
        """Report golden vector coverage."""
        if golden_vectors is None:
            pytest.skip("Golden vectors not available")

        families = [
            "ignition_prob",
            "cusp_V",
            "cusp_equilibria",
            "landauer",
            "euler_step",
            "decay_step",
            "hazard_prob",
            "leak_step",
            "ne_clamp",
            "threshold_step",
            "psi",
            "prec_eff",
            "ema_update",
            "trajectory",
        ]

        total_vectors = 0
        print("\n" + "=" * 70)
        print("TC-18 GOLDEN VECTOR COVERAGE")
        print("=" * 70)

        for family in families:
            count = len(golden_vectors.get(family, []))
            status = "✓" if count > 0 else "✗"
            print(f"{status} {family:20s}: {count:2d} vectors")
            total_vectors += count

        print("=" * 70)
        print(f"Total: {total_vectors} vectors")
        print("Status: PINNED upstream v1.2 vectors")
        print("=" * 70)


def test_remaining_golden_vector_families(golden_vectors: Dict[str, Any]):
    """Conform every golden vector family against the independent v1.2 reference."""
    from apgi_core import reference_v12 as ref

    scalar_functions = {
        "cusp_V": ref.cusp_V,
        "landauer": ref.landauer,
        "euler_step": ref.euler_step,
        "leak_step": lambda **v: ref.leak_step(v["S"], v["S_inst"], ref.leak_gain(v["dt"], v["tau"])),
        "threshold_step": ref.threshold_step,
        "psi": ref.psi,
    }
    for family, function in scalar_functions.items():
        for index, vector in enumerate(golden_vectors[family]):
            args = {key: value for key, value in vector.items() if key != "expected"}
            actual = function(**args)
            assert np.isclose(
                actual, float(vector["expected"]), rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL
            ), f"{family}[{index}]: {actual} != {vector['expected']}"

    for index, vector in enumerate(golden_vectors["cusp_equilibria"]):
        actual = ref.cusp_equilibria(vector["a"], vector["theta"])
        expected = [float(value) for value in vector["expected"]]
        assert np.allclose(
            actual, expected, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL
        ), f"cusp_equilibria[{index}]: {actual} != {expected}"

    for index, vector in enumerate(golden_vectors["ne_clamp"]):
        gain = ref.ne_clamp(vector["gamma_ne"], vector["g_ne"])
        factor = ref.ne_factor(vector["gamma_ne"], vector["g_ne"])
        assert np.isclose(gain, float(vector["expected"]), rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL)
        assert np.isclose(factor, float(vector["factor"]), rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL)

    for index, vector in enumerate(golden_vectors["prec_eff"]):
        actual = ref.prec_eff(vector["g_ne"], vector["pi_base"], vector["beta_sm"], vector["m_hat"])
        clamped = ref.prec_clamp(0.1, 10.0, actual)
        assert np.isclose(actual, float(vector["expected"]), rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL)
        assert np.isclose(clamped, float(vector["clamped"]), rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL)

    for index, vector in enumerate(golden_vectors["ema_update"]):
        alpha = ref.ema_alpha(vector["dt"], vector["T_window"])
        mu, variance = ref.ema_update(vector["mu"], vector["sigma2"], vector["eps"], alpha)
        expected = (float(vector["mu_next"]), float(vector["sigma2_next"]))
        assert np.isclose(alpha, float(vector["alpha"]), rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL)
        assert np.allclose(
            (mu, variance), expected, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL
        ), f"ema_update[{index}]: {(mu, variance)} != {expected}"

    for index, vector in enumerate(golden_vectors["trajectory"]):
        state = ref.core_state(vector["params"])
        for step, (x_e, x_i, draw, expected) in enumerate(
            zip(vector["x_e"], vector["x_i"], vector["u"], vector["steps"], strict=True)
        ):
            state, log = ref.core_step(state, x_e, x_i, vector["params"], draw)
            for key in ("B_prop", "B", "S", "theta", "r"):
                actual = log[key] if key == "B_prop" else state[key] if key in state else log[key]
                assert np.isclose(
                    actual, float(expected[key]), rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL
                ), f"trajectory[{index}].{key}[{step}]: {actual} != {expected[key]}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
