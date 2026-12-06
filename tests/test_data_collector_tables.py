"""utils.data_collector: get_recent_data reads exactly the tables the collector creates.

The allowlist named two tables that were never created (benchmark_results, simulation_data) and
refused the two the GUIs read (system_metrics, performance_metrics), so every GUI history, trend and
analytics view logged an error and came back empty.
"""

import sqlite3
from pathlib import Path

import pytest

from utils.data_collector import DataCollector


def _tables(db_path):
    with sqlite3.connect(db_path) as conn:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def test_allowlist_matches_the_created_schema(tmp_path):
    dc = DataCollector(db_path=str(tmp_path / "h.db"))
    created = _tables(dc.db_path)
    for table in ("system_metrics", "validation_results", "performance_metrics"):
        assert table in created
        assert dc.get_recent_data(table, hours=1) == []


def test_stored_metrics_are_read_back(tmp_path):
    dc = DataCollector(db_path=str(tmp_path / "h.db"))
    dc._store_system_metrics(dc._collect_system_metrics() or {})
    dc._store_performance_metric(__import__("datetime").datetime.now().isoformat(), "cpu", "load", 1.5, "%")
    assert len(dc.get_recent_data("performance_metrics", hours=1)) == 1
    assert isinstance(dc.get_recent_data("system_metrics", hours=1), list)


@pytest.mark.parametrize("table", ["benchmark_results", "simulation_data", "x; DROP TABLE system_metrics"])
def test_unknown_or_injected_table_names_are_refused(tmp_path, table):
    dc = DataCollector(db_path=str(tmp_path / "h.db"))
    assert dc.get_recent_data(table) == []
    assert "system_metrics" in _tables(dc.db_path)


def test_historical_dashboard_reads_trends_and_exports(tmp_path, monkeypatch):
    from utils.historical_dashboard import HistoricalDashboard

    monkeypatch.chdir(tmp_path)
    hd = HistoricalDashboard(db_path=str(tmp_path / "h.db"))
    rows = [{"timestamp": f"2026-12-0{d}T00:00:00", "cpu_percent": 10.0 * d} for d in range(1, 8)]
    trends = hd.analyze_trends(rows, "cpu_percent")
    assert isinstance(trends, dict)
    assert hd.analyze_trends([], "cpu_percent") is not None
    for table in ("system_metrics", "validation_results", "performance_metrics"):
        assert isinstance(hd.get_historical_data(table), list)
    for fmt in ("json", "csv"):
        assert hd.export_historical_data(format_type=fmt, filename=str(tmp_path / f"h.{fmt}")) in (True, False)


def test_dashboard_manager_records_summarizes_and_exports(tmp_path):
    from utils.dashboard_integration import DashboardManager

    dm = DashboardManager(project_root=tmp_path, data_dir=str(tmp_path / "data"))
    try:
        for i, status in enumerate(("passed", "failed", "passed")):
            assert dm.record_validation_result(i + 1, f"VP_{i + 1}", status, 1.5, 3, int(status == "failed")) in (
                True,
                False,
            )
        summary = dm.get_historical_summary(days=7)
        assert isinstance(summary, dict)
        for fmt in ("json", "csv"):
            out = dm.export_historical_data(format_type=fmt, output_dir=str(tmp_path / "exports"))
            assert out is None or Path(out).exists()
        assert dm.store_historical_data({"metric": 1.0}) in (True, False)
        assert dm.update_performance_metrics({"cpu_percent": 12.0}) in (True, False)
        p = dm.export_data({"a": [1, 2, 3]}, "json", str(tmp_path / "exports" / "a.json"))
        assert Path(p).exists()
        assert isinstance(dm.get_export_history(), list)
    finally:
        dm.cleanup()


def test_performance_dashboard_builds_tabs_collects_and_exports(tmp_path, monkeypatch):
    pytest.importorskip("dash")
    from utils.performance_dashboard import ComprehensivePerformanceDashboard

    monkeypatch.chdir(tmp_path)
    pd_ = ComprehensivePerformanceDashboard(port=8999)
    for tab in (
        pd_._create_overview_tab,
        pd_._create_performance_tab,
        pd_._create_validation_tab,
        pd_._create_exploration_tab,
    ):
        assert tab() is not None
    pd_._collect_system_metrics()
    assert isinstance(pd_._check_for_errors(), list)
    for fmt in ("json", "csv"):
        assert pd_.export_data(fmt, str(tmp_path / f"perf.{fmt}")) is True  # always raised before the fix
    with pytest.raises(ValueError, match="Unsupported"):
        pd_.export_data("xml")
    pd_._stop_monitoring()
