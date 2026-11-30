#!/usr/bin/env python3
"""
Unit Test Suite for Threshold Consistency

Validates that falsification_thresholds.py constants match paper specifications
and tests boundary conditions for threshold functions.
"""

import numpy as np
import pytest


def test_f5_1_constants():
    """Test F5.1 constants match paper specifications"""
    from utils.falsification_thresholds import (
        F5_1_MIN_ALPHA,
        F5_1_MIN_PROPORTION,
        F5_4_MIN_PEAK_SEPARATION,
        F5_5_PCA_MIN_LOADING,
        F5_5_PCA_MIN_VARIANCE,
    )

    # Test proportion threshold - should be 0.75 per paper spec
    assert F5_1_MIN_PROPORTION == 0.75, f"F5_1_MIN_PROPORTION should be 0.75, got {F5_1_MIN_PROPORTION}"

    # Test alpha threshold - should be 4.0 per paper spec
    assert F5_1_MIN_ALPHA == 4.0, f"F5_1_MIN_ALPHA should be 4.0, got {F5_1_MIN_ALPHA}"

    # Test PCA variance threshold - should be 0.70 per paper spec
    assert F5_5_PCA_MIN_VARIANCE == 0.70, f"F5_5_PCA_MIN_VARIANCE should be 0.70, got {F5_5_PCA_MIN_VARIANCE}"

    # Test loading threshold - should be 0.60 per paper spec
    assert F5_5_PCA_MIN_LOADING == 0.60, f"F5_5_PCA_MIN_LOADING should be 0.60, got {F5_5_PCA_MIN_LOADING}"

    # Test peak separation threshold - should be 0.12 per paper spec (bits)
    # Source: APGI Framework Paper, Appendix A.4, Table S3
    assert (
        F5_4_MIN_PEAK_SEPARATION == 0.12
    ), f"F5_4_MIN_PEAK_SEPARATION should be 0.12 (bits), got {F5_4_MIN_PEAK_SEPARATION}"


def test_f6_1_constants():
    """Test F6.1 constants match paper specifications"""
    from utils.falsification_thresholds import F6_1_LTCN_MAX_TRANSITION_MS

    # Test LTCN transition threshold - should be 50.0ms per paper spec
    assert (
        F6_1_LTCN_MAX_TRANSITION_MS == 50.0
    ), f"F6_1_LTCN_MAX_TRANSITION_MS should be 50.0, got {F6_1_LTCN_MAX_TRANSITION_MS}"


def test_v12_1_constants():
    """Test V12.1 constants match paper specifications"""
    from utils.falsification_thresholds import (
        V12_1_MIN_COHENS_D,
        V12_1_MIN_IGNITION_REDUCTION_PCT,
        V12_1_MIN_P3B_REDUCTION_PCT,
        V12_2_MIN_CORRELATION,
    )

    # Test P3b reduction threshold - should be 50.0% per paper spec
    assert (
        V12_1_MIN_P3B_REDUCTION_PCT == 50.0
    ), f"V12_1_MIN_P3B_REDUCTION_PCT should be 50.0, got {V12_1_MIN_P3B_REDUCTION_PCT}"

    # Test ignition reduction threshold - should be 50.0% per paper spec
    assert (
        V12_1_MIN_IGNITION_REDUCTION_PCT == 50.0
    ), f"V12_1_MIN_IGNITION_REDUCTION_PCT should be 50.0, got {V12_1_MIN_IGNITION_REDUCTION_PCT}"

    # Test coherence threshold - should be 0.80 per paper spec
    assert V12_1_MIN_COHENS_D == 0.80, f"V12_1_MIN_COHENS_D should be 0.80, got {V12_1_MIN_COHENS_D}"

    # Test correlation threshold - should be 0.60 per paper spec
    assert V12_2_MIN_CORRELATION == 0.60, f"V12_2_MIN_CORRELATION should be 0.60, got {V12_2_MIN_CORRELATION}"


def test_f1_f3_criteria_consistency():
    """Ensure the threshold registry mirrors its named runtime constants."""
    from utils.falsification_thresholds import (
        F1_1_MIN_ADVANTAGE_PCT,
        F1_1_MIN_COHENS_D,
        F2_1_MIN_ADVANTAGE_PCT,
        F2_1_MIN_COHENS_H,
        F2_1_MIN_PP_DIFF,
        F2_2_MIN_CORR,
        F2_2_MIN_FISHER_Z,
        F2_4_MIN_BETA_INTERACTION,
        F2_4_MIN_CONFIDENCE_EFFECT_PCT,
        F2_5_MAX_TRIALS,
        F2_5_MIN_HAZARD_RATIO,
        F3_1_MIN_ADVANTAGE_PCT,
        F3_1_MIN_COHENS_D,
        F3_2_MIN_COHENS_D,
        F3_2_MIN_INTERO_ADVANTAGE_PCT,
        F3_3_MIN_COHENS_D,
        F3_3_MIN_REDUCTION_PCT,
        F3_4_MIN_COHENS_D,
        F3_4_MIN_REDUCTION_PCT,
        F3_6_MAX_TRIALS,
        F3_6_MIN_HAZARD_RATIO,
        THRESHOLD_REGISTRY,
    )

    expected = {
        "F1.1_ADVANTAGE": F1_1_MIN_ADVANTAGE_PCT,
        "F1.1_COHENS_D": F1_1_MIN_COHENS_D,
        "F2.1_ADVANTAGE": F2_1_MIN_ADVANTAGE_PCT,
        "F2.1_PP_DIFF": F2_1_MIN_PP_DIFF,
        "F2.1_COHENS_H": F2_1_MIN_COHENS_H,
        "F2.2_CORR": F2_2_MIN_CORR,
        "F2.2_FISHER_Z": F2_2_MIN_FISHER_Z,
        "F2.4_CONFIDENCE_EFFECT": F2_4_MIN_CONFIDENCE_EFFECT_PCT,
        "F2.4_BETA_INTERACTION": F2_4_MIN_BETA_INTERACTION,
        "F2.5_MAX_TRIALS": F2_5_MAX_TRIALS,
        "F2.5_HAZARD_RATIO": F2_5_MIN_HAZARD_RATIO,
        "F3.1_ADVANTAGE": F3_1_MIN_ADVANTAGE_PCT,
        "F3.1_COHENS_D": F3_1_MIN_COHENS_D,
        "F3.2_INTERO_ADVANTAGE": F3_2_MIN_INTERO_ADVANTAGE_PCT,
        "F3.2_COHENS_D": F3_2_MIN_COHENS_D,
        "F3.3_REDUCTION": F3_3_MIN_REDUCTION_PCT,
        "F3.3_COHENS_D": F3_3_MIN_COHENS_D,
        "F3.4_REDUCTION": F3_4_MIN_REDUCTION_PCT,
        "F3.4_COHENS_D": F3_4_MIN_COHENS_D,
        "F3.6_MAX_TRIALS": F3_6_MAX_TRIALS,
        "F3.6_HAZARD_RATIO": F3_6_MIN_HAZARD_RATIO,
    }
    assert {key: THRESHOLD_REGISTRY[key] for key in expected} == expected


def test_f6_1_boundary_conditions():
    """Test F6.1 function handles boundary conditions correctly."""
    from utils.falsification_thresholds import test_f6_1_intrinsic_threshold_behavior

    # Test with valid data (verify function runs and returns expected structure)
    ltcn_data = np.array([50.0, 50.0, 50.0, 50.0])
    feedf_data = np.array([60.0, 60.0, 60.0, 60.0])
    result = test_f6_1_intrinsic_threshold_behavior(ltcn_data, feedf_data)
    assert "passed" in result
    assert isinstance(result["passed"], bool)
    assert "ltcn_median_time" in result
    assert "cliffs_delta" in result
    assert "p_value" in result

    # Test with minimum sample size (2 elements)
    ltcn_min = np.array([40.0, 40.0])
    feedf_min = np.array([60.0, 60.0])
    result = test_f6_1_intrinsic_threshold_behavior(ltcn_min, feedf_min)
    assert "passed" in result


def test_f6_3_boundary_conditions():
    """Test F6.3 function handles boundary conditions correctly."""
    from utils.falsification_thresholds import test_f6_3_metabolic_selectivity

    # Test with valid data (verify function runs and returns expected structure)
    ltcn_data = np.array([30.0, 30.0, 30.0, 30.0, 30.0])
    standard_data = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    result = test_f6_3_metabolic_selectivity(ltcn_data, standard_data)
    assert "passed" in result
    assert isinstance(result["passed"], bool)
    assert "ltcn_mean_reduction" in result
    assert "standard_mean_reduction" in result
    assert "cohens_d" in result
    assert "p_value" in result


def test_f6_5_boundary_conditions():
    """Test F6.5 function handles boundary conditions correctly."""
    from utils.falsification_thresholds import test_f6_5_bifurcation_structure

    # Test with theta_t at boundary
    theta_t = 0.5
    result = test_f6_5_bifurcation_structure(theta_t)
    assert "passed" in result
    assert "hysteresis_width" in result
    assert "bifurcation_point" in result

    # Test with very small theta_t
    theta_t_small = 0.1
    result = test_f6_5_bifurcation_structure(theta_t_small)
    assert "hysteresis_width" in result

    # Test with large theta_t
    theta_t_large = 2.0
    result = test_f6_5_bifurcation_structure(theta_t_large)
    assert "hysteresis_width" in result


def test_threshold_function_input_validation():
    """Test threshold functions validate input correctly."""
    from utils.falsification_thresholds import test_f6_1_intrinsic_threshold_behavior, test_f6_3_metabolic_selectivity

    # Test with arrays of different lengths (should handle gracefully or raise error)
    ltcn = np.array([40.0, 40.0, 40.0])
    feedf = np.array([60.0, 60.0])  # Different length

    try:
        test_f6_1_intrinsic_threshold_behavior(ltcn, feedf)
        # If it doesn't raise, check result structure
    except (ValueError, IndexError):
        # Or raise appropriate error
        pass

    # Test with minimum sample size (should raise ValueError)
    ltcn_single = np.array([40.0])
    feedf_single = np.array([60.0])

    with pytest.raises(ValueError):
        test_f6_1_intrinsic_threshold_behavior(ltcn_single, feedf_single)

    with pytest.raises(ValueError):
        test_f6_3_metabolic_selectivity(ltcn_single, feedf_single)


if __name__ == "__main__":
    pytest.main([__file__])
