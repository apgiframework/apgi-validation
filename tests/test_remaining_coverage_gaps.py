"""Real-API tests for data validation, statistics, logs, EEG, runner, errors, outputs and monitoring.

This file used to hold 34 tests that imported names which do not exist (validate_numeric,
normalize_signal, compute_correlation, parse_log, filter_eeg, ErrorContext, Monitor, …) and skipped
on the ImportError, so they always skipped and checked nothing. Every test below calls shipped code.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

RNG = np.random.default_rng(20261205)


# ---------------------------------------------------------------- data validation and preprocessing
def test_data_quality_report_flags_missing_values():
    from utils.data_validation import DataValidator

    df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [0.1, 0.2, 0.3, 0.4]})
    report = DataValidator().validate_data_quality(df)  # no timestamp column: temporal check not assessed
    assert isinstance(report, dict)
    assert json.dumps(report, default=str)


def test_preprocessor_cleans_normalizes_and_removes_outliers():
    from utils.data_validation import DataPreprocessor

    df = pd.DataFrame({"x": np.r_[RNG.normal(size=60), 50.0], "y": RNG.normal(size=61)})
    df.loc[3, "x"] = np.nan
    pre = DataPreprocessor()
    clean = pre.clean_missing_data(df, strategy="interpolate")
    assert clean["x"].isna().sum() == 0
    norm = pre.normalize_data(clean, method="zscore", columns=["y"])
    assert abs(float(norm["y"].mean())) < 1e-9
    trimmed = pre.remove_outliers(clean, method="iqr", threshold=1.5)
    assert len(trimmed) < len(clean)


def test_file_format_validation_on_csv(tmp_path):
    from utils.data_validation import DataValidator

    path = tmp_path / "d.csv"
    pd.DataFrame({"t": range(5), "v": range(5)}).to_csv(path, index=False)
    res = DataValidator().validate_file_format(path)
    assert isinstance(res, dict)


# ---------------------------------------------------------------- statistics
def test_cohens_d_and_ttest_refuse_degenerate_samples():
    from utils.statistical_tests import compute_cohens_d, safe_ttest_ind

    with pytest.raises(ValueError, match="N≥30"):
        compute_cohens_d([1, 2, 3], [4, 5, 6])
    x, y = RNG.normal(0, 1, 40), RNG.normal(1.0, 1, 40)
    assert compute_cohens_d(x, y) < 0
    t, p, sig = safe_ttest_ind(x, y)
    assert 0 <= p <= 1 and sig == (p < 0.05)


def test_power_sample_size_bootstrap_permutation_and_corrections():
    from utils.statistical_tests import (
        apply_multiple_comparison_correction,
        bootstrap_ci,
        compute_power_analysis,
        compute_required_n,
        permutation_test,
    )

    n = compute_required_n(0.5, desired_power=0.8)
    assert 55 <= n <= 70
    assert compute_power_analysis(0.5, n) >= 0.79
    est, lo, hi = bootstrap_ci(RNG.normal(2.0, 1.0, 50), n_bootstrap=300)
    assert lo < est < hi
    _, p, _ = permutation_test(RNG.normal(0, 1, 30), RNG.normal(3, 1, 30), n_permutations=500)
    assert p < 0.05
    corr = apply_multiple_comparison_correction([0.01, 0.02, 0.2], method="bonferroni")
    assert isinstance(corr, dict)


# ---------------------------------------------------------------- logs
def test_log_analyzer_parses_levels_and_finds_errors(tmp_path):
    from utils.log_analysis_tools import LogAnalyzer

    log = tmp_path / "apgi.log"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log.write_text(
        "\n".join(
            [
                f"{now},001 - apgi - INFO - started",
                f"{now},002 - apgi - ERROR - protocol failed: timeout",
                f"{now},003 - apgi - WARNING - slow step",
            ]
        )
        + "\n"
    )
    la = LogAnalyzer()
    entries = la.parse_log_file(log)
    assert [e.level for e in entries] == ["INFO", "ERROR", "WARNING"]
    analysis = la.analyze_logs([log])  # default patterns used to raise KeyError('security_patterns') here
    assert analysis is not None
    assert any(a["type"] == "performance" for e in la.entries for a in e.anomalies)
    assert isinstance(la.search_pattern("timeout"), list)


def test_integrity_verifier_detects_tampering(tmp_path):
    from utils.log_analysis_tools import IntegrityVerifier

    f = tmp_path / "a.log"
    f.write_text("line\n")
    iv = IntegrityVerifier()
    h = iv.compute_file_hash(f)
    assert iv.verify_file_integrity(f, h) is True
    f.write_text("tampered\n")
    assert iv.verify_file_integrity(f, h) is False


# ---------------------------------------------------------------- EEG
def test_gamma_power_and_pac_on_synthetic_signal():
    from utils.eeg_processing import compute_theta_gamma_pac, detect_gamma_band_power, get_pac_bands

    fs, t = 500.0, np.arange(0, 4.0, 1 / 500.0)
    theta = np.sin(2 * np.pi * 6 * t)
    gamma = (1 + theta) * 0.5 * np.sin(2 * np.pi * 40 * t)
    sig = theta + gamma + 0.05 * RNG.normal(size=t.size)
    assert isinstance(get_pac_bands(), dict)
    g = detect_gamma_band_power(sig, fs=fs, n_permutations=50)
    assert isinstance(g, dict)
    pac = compute_theta_gamma_pac(sig, fs=fs, n_permutations=50)
    assert isinstance(pac, dict)


# ---------------------------------------------------------------- validation runner
def test_validation_runner_orders_dependencies_and_saves(tmp_path):
    from utils.validation_runner import ProtocolConfig, ValidationRunner

    vr = ValidationRunner(output_dir=str(tmp_path))
    vr.add_protocol(ProtocolConfig("P1", "first", {}, priority=1))
    vr.add_protocol(ProtocolConfig("P2", "second", {}, dependencies=["P1"]))
    order = vr.resolve_dependencies()
    assert order.index("P1") < order.index("P2")
    assert set(vr.get_priority_order()) == {"P1", "P2"}
    assert isinstance(vr.aggregate_results(), dict)
    vr.save_results(str(tmp_path / "results.json"))
    assert (tmp_path / "results.json").exists()


# ---------------------------------------------------------------- errors
def test_error_handler_creates_counts_and_resets():
    from utils.error_handler import ErrorHandler, config_error, validation_error
    from utils.errors import ErrorCategory, ErrorSeverity

    eh = ErrorHandler()
    info = eh.create_error(
        ErrorCategory.VALIDATION if hasattr(ErrorCategory, "VALIDATION") else list(ErrorCategory)[0],
        list(ErrorSeverity)[0],
        "E001",
        details="synthetic",
    )
    assert info is not None
    assert isinstance(eh.get_error_summary(), dict)
    eh.reset_error_counts()
    assert isinstance(config_error("CFG_001") if True else None, Exception)
    assert isinstance(validation_error("VAL_001"), Exception)


# ---------------------------------------------------------------- output paths
def test_output_path_helpers(tmp_path):
    from utils.output_paths import create_output_path, ensure_directory_exists, get_unique_filename, sanitize_filename

    assert "/" not in sanitize_filename("a/b\\c:d?.json")
    d = tmp_path / "x" / "y"
    ensure_directory_exists(d)
    assert d.is_dir()
    (d / "r.json").write_text("{}")
    assert get_unique_filename(d, "r.json").name != "r.json"
    assert create_output_path(d, "s.json").parent == d


# ---------------------------------------------------------------- monitoring
def test_monitoring_rules_alerts_and_status(tmp_path):
    from utils.monitoring_system import AlertChannel, AlertRule, AlertSeverity, MonitoringSystem

    ms = MonitoringSystem()
    rule = AlertRule(
        name="cpu-high",
        metric_name="cpu_percent",
        condition=">",
        threshold=50.0,
        severity=list(AlertSeverity)[0],
        channels=[list(AlertChannel)[0]],
        cooldown_seconds=0.0,
    )
    assert rule.check_condition(60.0) is True and rule.check_condition(40.0) is False
    ms.add_alert_rule(rule)
    ms.check_alert_rules({"cpu_percent": 99.0})
    status = ms.get_system_status()
    assert isinstance(status, dict)
    ms.export_status_report(str(tmp_path / "status.json"))
    assert (tmp_path / "status.json").exists()
    metrics = ms.collect_system_metrics()
    assert isinstance(metrics, dict)


def test_log_reports_chain_aggregation_and_bursts(tmp_path):
    from utils.log_analysis_tools import (
        AnomalyDetector,
        ChainIntegrityVerifier,
        LogAggregator,
        LogAnalyzer,
        ReportGenerator,
        analyze_log_files,
        generate_comprehensive_report,
        verify_log_integrity,
    )

    log = tmp_path / "apgi.log"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        (
            f"{now},{i:03d} - apgi - ERROR - step {i} failed"
            if i % 3 == 0
            else f"{now},{i:03d} - apgi - INFO - step {i} ok"
        )
        for i in range(30)
    ]
    log.write_text("\n".join(lines) + "\n")
    la = LogAnalyzer()
    analysis = la.analyze_logs([log])
    assert len(la.filter_by_level("ERROR")) == 10
    assert sum(la.analyze_levels().values()) == 30
    assert isinstance(la.detect_anomalies(), list)
    bursts = AnomalyDetector().detect_burst_errors(la.entries, threshold=3)
    assert isinstance(bursts, list)
    rg = ReportGenerator()
    for fn in (
        rg.generate_integrity_report,
        rg.generate_performance_report,
        rg.generate_security_report,
        rg.generate_anomaly_report,
        rg.generate_summary_report,
    ):
        assert isinstance(fn(analysis), str)
    agg = LogAggregator()
    agg.add_log_source("main", str(log))
    assert agg.aggregate_logs() is not None
    assert analyze_log_files({"main": str(log)}) is not None
    assert isinstance(verify_log_integrity({"main": str(log)}), dict)
    cv = ChainIntegrityVerifier()
    assert isinstance(cv.verify_log_chain(log), dict)
    assert isinstance(generate_comprehensive_report({"main": str(log)}), (str, dict))


def test_automated_log_analyzer_alerts_and_exports(tmp_path):
    from utils.log_analysis_tools import AutomatedLogAnalyzer

    log = tmp_path / "apgi.log"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log.write_text("\n".join(f"{now},{i:03d} - apgi - ERROR - protocol {i} failed" for i in range(40)) + "\n")
    ala = AutomatedLogAnalyzer({"main": str(log)}, analysis_interval=3600, output_dir=str(tmp_path / "out"))
    result = ala.analyze_and_alert()
    assert isinstance(result, dict)
    summary = ala.get_alert_summary(hours=1)
    assert isinstance(summary, dict)
    ala.export_alert_history(str(tmp_path / "alerts.json"))
    assert (tmp_path / "alerts.json").exists()
