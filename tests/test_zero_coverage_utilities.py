"""Smoke tests for utility APIs that are part of the current codebase.

These tests intentionally exercise the public names and signatures that the
modules currently export; they should not encode compatibility with removed
helpers from earlier drafts.
"""

import json

import pytest


def test_lockfile_parser_reads_valid_requirements(tmp_path):
    from utils.check_lockfile import read_requirements

    req_file = tmp_path / "requirements.txt"
    req_file.write_text("numpy>=1.24.0  # numerical array support\nscipy>=1.11.0\n", encoding="utf-8")

    reqs = read_requirements(req_file)
    assert [req.name for req in reqs] == ["numpy", "scipy"]


def test_deprecated_decorator_warns_and_preserves_result():
    from utils.deprecation_manager import deprecated

    @deprecated("use replacement")
    def old_function():
        return "result"

    with pytest.warns(DeprecationWarning, match="old_function is deprecated"):
        assert old_function() == "result"


def test_protocol_contract_registry_validates_files(tmp_path):
    from utils.protocol_contracts import ProtocolContract, ProtocolContractRegistry

    (tmp_path / "protocol.py").write_text("# protocol\n", encoding="utf-8")
    contract = ProtocolContract(protocol_id="TEST_01", file="protocol.py", entrypoint="run")
    assert "TEST_01" in ProtocolContractRegistry([contract]).validate(tmp_path)


def test_validation_protocol_interface_is_abstract():
    from utils.protocol_interface import ValidationProtocolInterface

    with pytest.raises(TypeError):
        ValidationProtocolInterface()


def test_system_config_validates_nested_values():
    from pydantic import ValidationError

    from utils.config_schema import APGISystemConfig

    assert APGISystemConfig().temporal.dt_ms > 0
    with pytest.raises(ValidationError):
        APGISystemConfig(temporal={"dt_ms": 0})


def test_data_protection_tags_and_minimizes_pii():
    from utils.data_protection import minimize_data, tag_pii_in_data

    text = "Contact user@example.com"
    assert "user@example.com" in tag_pii_in_data(text)["email"]
    assert "example.com" not in minimize_data(text)


def test_parameter_bounds_validate_known_values():
    from utils.parameter_bounds import FP07_BOUNDS

    valid, _ = FP07_BOUNDS.validate_parameter("alpha", 0.5)
    invalid, _ = FP07_BOUNDS.validate_parameter("alpha", 50.0)
    assert valid is True
    assert invalid is False


def test_performance_gate_enforcer_reports_passed_gate():
    from utils.performance_gates import GateStatus, PerformanceGate, PerformanceGateEnforcer

    enforcer = PerformanceGateEnforcer()
    enforcer.register_gate(PerformanceGate("runtime", "runtime limit", 1.0, "s", lambda: 0.5))
    assert enforcer.enforce_all()["runtime"] is GateStatus.PASSED


def test_level_designation_checker_accepts_declared_level(tmp_path):
    from utils.level_designation_compliance import LevelDesignationComplianceChecker

    source = tmp_path / "declared.py"
    source.write_text('"""TIER DESIGNATION: Tier 1. Level 1."""\n', encoding="utf-8")
    result = LevelDesignationComplianceChecker(tmp_path).check_file(source)
    assert result["compliant"] is True


def test_template_benchmark_returns_missing_for_unknown_protocol():
    from utils.protocol_schema import PredictionStatus
    from utils.template_benchmark_validator import validate_against_template_benchmark

    result = validate_against_template_benchmark("UNKNOWN", "unknown", 1.0)
    assert result.status is PredictionStatus.MISSING_PROTOCOL


def test_consistency_checker_returns_a_report():
    from utils.validation_falsification_consistency import ValidationFalsificationConsistency

    report = ValidationFalsificationConsistency({}, {}).generate_consistency_report()
    assert isinstance(report, dict)


def test_unified_output_manager_uses_requested_project_root(tmp_path):
    from utils.unified_output_manager import UnifiedOutputManager

    manager = UnifiedOutputManager(project_root=tmp_path)
    output_dir = manager.get_protocol_output_dir("VP_TEST")
    assert output_dir.is_dir()
    assert output_dir.is_relative_to(tmp_path)


def test_framework_status_checker_handles_missing_module():
    from utils.verify_framework_status import check_protocol

    result = check_protocol("missing_protocol.py", "P_TEST", quick_mode=True)
    assert isinstance(result, dict)


def test_protocol_output_verifier_reads_json(tmp_path):
    from utils.verify_protocol_outputs import verify_protocol_output

    path = tmp_path / "result.json"
    path.write_text(json.dumps({"status": "NOT_EVALUATED"}), encoding="utf-8")
    result = verify_protocol_output(path)
    assert result.is_success()


def test_threshold_lint_exposes_canonical_definitions():
    from utils.threshold_lint import get_thresholds_from_canonical_file

    assert get_thresholds_from_canonical_file()


@pytest.mark.parametrize(
    "module_name",
    [
        "utils.check_lockfile",
        "utils.deprecation_manager",
        "utils.protocol_contracts",
        "utils.protocol_interface",
        "utils.config_schema",
        "utils.data_protection",
        "utils.parameter_bounds",
        "utils.performance_gates",
        "utils.level_designation_compliance",
        "utils.template_benchmark_validator",
        "utils.validation_falsification_consistency",
        "utils.unified_output_manager",
        "utils.verify_framework_status",
        "utils.verify_protocol_outputs",
        "utils.threshold_lint",
    ],
)
def test_utility_module_importable(module_name):
    __import__(module_name)
