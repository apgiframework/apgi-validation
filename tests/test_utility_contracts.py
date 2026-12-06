"""Contracts of three utility modules that had no tests: input validation, cross-protocol
consistency and the clinical phenotype mapper."""

from __future__ import annotations

import pandas as pd
import pytest


# ---------------------------------------------------------------- utils.input_validation
@pytest.fixture()
def validator():
    from utils.input_validation import InputValidator

    return InputValidator()


@pytest.mark.parametrize(
    "schema, good, bad",
    [
        ({"required": {}}, "x", None),
        ({"string": {"min_length": 2}}, "abc", 5),
        ({"integer": {"min": 0, "max": 10}}, 3, "x"),
        ({"float": {"min": 0.0, "max": 1.0}}, 0.5, "nan-text"),
        ({"boolean": {}}, True, "maybe"),
        ({"email": {}}, "a@b.org", "not-an-email"),
        ({"url": {}}, "https://example.org", "notaurl"),
        ({"range": {}}, "[1, 5]", "[5, 1]"),
        ({"length": {"min": 1, "max": 3}}, "ab", "abcdef"),
        ({"pattern": {"pattern": r"^[A-Z]{2}\d$"}}, "AB1", "ab"),
    ],
)
def test_input_validator_accepts_good_and_rejects_bad(validator, schema, good, bad):
    assert validator.validate_field("f", good, schema).is_valid is True
    assert validator.validate_field("f", bad, schema).is_valid is False


def test_input_validator_paths_forms_custom_and_env_keys(validator, tmp_path):
    from utils.input_validation import ValidationResult, get_validator, validate_env_key

    f = tmp_path / "data.csv"
    f.write_text("a\n")
    assert validator.validate_field("p", str(f), {"file_path": {"must_exist": True}}).is_valid is True
    assert validator.validate_field("d", str(tmp_path), {"directory_path": {"must_exist": True}}).is_valid is True
    assert (
        validator.validate_field("d", str(tmp_path / "nope"), {"directory_path": {"must_exist": True}}).is_valid
        is False
    )
    form = validator.validate_form({"n": 3, "e": "bad"}, {"n": {"integer": {}}, "e": {"email": {}}})
    assert form["n"].is_valid and not form["e"].is_valid
    validator.add_custom_validator("even", lambda v: ValidationResult(v % 2 == 0, "even"))
    assert get_validator() is get_validator()
    assert validate_env_key("APGI_MASTER_KEY") is True
    assert validate_env_key("bad key;rm") is False
    assert validator.validate_field("x", 1, {"unknown_rule": {}}).is_valid is True


# ---------------------------------------------------------------- utils.cross_protocol_consistency
def test_cross_protocol_consistency_report():
    from utils.cross_protocol_consistency import (
        CrossProtocolConsistencyChecker,
        run_cross_protocol_consistency_check,
        validate_cross_protocol_coupling,
        validate_tms_causal_consistency,
    )

    chk = CrossProtocolConsistencyChecker()
    chk.add_protocol_results(
        "Validation_Protocol_1",
        {"falsified": False, "alpha": 0.05, "parameters": {"theta0": 0.35}, "p_value": 0.01, "effect_size": 0.6},
    )
    chk.add_protocol_results(
        "Falsification_Protocol_1",
        {"falsified": True, "alpha": 0.01, "parameters": {"theta0": 0.5}, "p_value": 0.2, "effect_size": 0.1},
    )
    for fn in (
        chk.verify_falsification_criteria_consistency,
        chk.verify_parameter_consistency,
        chk.verify_statistical_threshold_consistency,
        chk.check_protocol_data_pipeline_consistency,
    ):
        assert isinstance(fn(), dict)
    report = chk.generate_consistency_report()
    assert isinstance(report, dict)
    assert isinstance(run_cross_protocol_consistency_check({"VP-1": {"falsified": False}}), dict)
    assert isinstance(
        validate_tms_causal_consistency({"effect": 0.4, "passed": True}, {"effect": 0.35, "passed": True}), dict
    )
    assert isinstance(validate_cross_protocol_coupling({"FP-01": {"passed": True}}, {"VP-10": {"passed": True}}), dict)


# ---------------------------------------------------------------- utils.clinical_phenotype_mapper
def test_clinical_phenotype_mapper_profiles_tables_and_simulation():
    from utils.clinical_phenotype_mapper import ClinicalPhenotypeMapper, create_clinical_profile_summary

    m = ClinicalPhenotypeMapper()
    disorders = m.list_all_disorders()
    assert len(disorders) >= 5
    prof = m.get_disorder_profile(disorders[0])
    assert prof is not None
    assert m.get_disorder_profile("no-such-disorder") is None
    table = m.get_precision_summary_table()
    assert isinstance(table, pd.DataFrame) and len(table) == len(disorders)
    assert isinstance(m.compare_level_profiles(1), dict)
    assert isinstance(m.get_disorders_by_category("anxiety"), list)
    sim = m.simulate_phenotype(disorders[0], n_trials=5, duration=0.5, dt=0.01)
    assert isinstance(sim, dict)
    assert isinstance(create_clinical_profile_summary(), str)


def test_pytensor_compiledir_flag_uses_forward_slashes(monkeypatch, tmp_path):
    """A backslash path in PYTENSOR_FLAGS became a stray relative directory on Windows."""
    from utils import runtime_environment

    monkeypatch.delenv("PYTENSOR_FLAGS", raising=False)
    runtime_environment.configure_runtime_environment()
    flag = __import__("os").environ["PYTENSOR_FLAGS"]
    assert flag.startswith("compiledir=") and "\\" not in flag
