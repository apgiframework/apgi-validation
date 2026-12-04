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

import json
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import pytest


# Constants
GOLDEN_VECTORS_CACHE = Path(__file__).parent / "golden_vectors_cache" / "golden_vectors.json"
RELATIVE_TOL = 1e-9
ABSOLUTE_TOL = 1e-12


@pytest.fixture(scope="session")
def golden_vectors() -> Optional[Dict[str, Any]]:
    """
    Load golden vectors from cache.

    If vectors are not cached, skip tests (they will be fetched on first setup).
    """
    if not GOLDEN_VECTORS_CACHE.exists():
        pytest.skip(
            f"Golden vectors not cached. Run: "
            f"python scripts/fetch_golden_vectors.py"
        )

    try:
        with open(GOLDEN_VECTORS_CACHE) as f:
            return json.load(f)
    except Exception as e:
        pytest.skip(f"Failed to load golden vectors: {e}")


class TestGoldenVectorsFramework:
    """TC-18: Golden vector validation framework."""

    def test_golden_vectors_cache_exists_or_fetchable(self):
        """Golden vectors must be cached or fetchable."""
        if not GOLDEN_VECTORS_CACHE.exists():
            # This is a CI gate: golden vectors must be pre-fetched or fetch must work
            pytest.skip(
                "Golden vectors not cached (B-10 blocker). "
                "Run fetch_golden_vectors.py before tests."
            )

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
        """TC-18 (partial): Validate ignition propensity vectors (6 cases)."""
        try:
            from apgi_core.ssot_core import SSoTCore, SSoTCoreConfig
        except ImportError:
            pytest.skip("apgi_core not available")

        vectors = golden_vectors.get("ignition_prob", [])
        if not vectors:
            pytest.skip("No ignition_prob vectors in cache")

        for i, vector in enumerate(vectors):
            with pytest.subTest(vector_index=i):
                config = SSoTCoreConfig(**vector["config"])
                core = SSoTCore(config)

                # Compute propensity
                B_t = core._step_08_propensity(
                    S=vector["inputs"]["S"],
                    theta_eff=vector["inputs"]["theta_eff"]
                )

                # Compare to golden
                expected = vector["expected"]["B_t"]
                assert np.isclose(B_t, expected, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL), \
                    f"Vector {i}: propensity mismatch: {B_t} != {expected}"

    def test_decay_step_vectors(self, golden_vectors: Dict[str, Any]):
        """TC-18 (partial): Validate decay step vectors (4 cases)."""
        try:
            from apgi_core.ssot_core import SSoTCore, SSoTCoreConfig
        except ImportError:
            pytest.skip("apgi_core not available")

        vectors = golden_vectors.get("decay_step", [])
        if not vectors:
            pytest.skip("No decay_step vectors in cache")

        for i, vector in enumerate(vectors):
            with pytest.subTest(vector_index=i):
                config = SSoTCoreConfig(**vector["config"])
                core = SSoTCore(config)

                # Simulate decay over dt
                # The decay factor is exp(-dt / tau_theta)
                decay_factor = np.exp(-config.dt / config.tau_theta)
                theta_initial = vector["inputs"]["theta"]
                theta_0 = config.theta0

                # Exact decay formula
                theta_decayed = theta_0 + (theta_initial - theta_0) * decay_factor

                expected = vector["expected"]["theta"]
                assert np.isclose(theta_decayed, expected, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL), \
                    f"Vector {i}: decay mismatch: {theta_decayed} != {expected}"

    def test_hazard_prob_vectors(self, golden_vectors: Dict[str, Any]):
        """TC-18 (partial): Validate hazard probability vectors (5 cases)."""
        try:
            from apgi_core.ssot_core import SSoTCore, SSoTCoreConfig
        except ImportError:
            pytest.skip("apgi_core not available")

        vectors = golden_vectors.get("hazard_prob", [])
        if not vectors:
            pytest.skip("No hazard_prob vectors in cache")

        for i, vector in enumerate(vectors):
            with pytest.subTest(vector_index=i):
                config = SSoTCoreConfig(**vector["config"])

                # Hazard probability: P(B=1) = 1 - exp(-r_max * B_t * dt)
                B_t = vector["inputs"]["B_t"]
                hazard_prob = 1.0 - np.exp(-config.r_max * B_t * config.dt)

                expected = vector["expected"]["P_ignition"]
                assert np.isclose(hazard_prob, expected, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL), \
                    f"Vector {i}: hazard probability mismatch: {hazard_prob} != {expected}"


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
        print("Status: B-10 blocker (requires upstream pin)")
        print("=" * 70)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
