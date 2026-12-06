"""CLI commands driven through click's CliRunner (in-process), with outputs checked on disk."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def cli(monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    import main

    return main.cli


@pytest.fixture()
def work_dir():
    """The CLI only reads and writes inside the project, so outputs go to a removable subdirectory."""
    d = ROOT / "data_repository" / f"_pytest_cli_{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "time": np.arange(60) * 0.01,
            "S": np.random.default_rng(1).normal(size=60),
            "theta": np.linspace(0.3, 0.4, 60),
        }
    ).to_csv(d / "in.csv", index=False)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _run(cli, *args):
    res = CliRunner().invoke(cli, list(args), catch_exceptions=False)
    return res


@pytest.mark.parametrize(
    "args, expect",
    [
        (("info",), "APGI"),
        (("config", "--show"), ""),
        (("performance",), "performance"),
        (("backups",), "Backups"),
        (("errors",), "Error"),
        (("logs", "--tail", "5"), "Log"),
        (("analyze-logs",), "Log"),
        (("config-group", "explain"), "Precedence"),
        (("config-versions",), ""),
    ],
)
def test_informational_commands_exit_cleanly(cli, args, expect):
    res = _run(cli, *args)
    assert res.exit_code == 0, res.output
    assert expect.lower() in res.output.lower()


# seaborn's heatmap triggers matplotlib's set_bad PendingDeprecationWarning (third-party).
@pytest.mark.filterwarnings("ignore:The set_bad function:PendingDeprecationWarning")
@pytest.mark.parametrize("plot_type", ["time_series", "scatter", "heatmap", "distribution"])
def test_visualize_writes_each_plot_type(cli, work_dir, plot_type):
    out = work_dir / f"{plot_type}.png"
    res = _run(
        cli, "visualize", "--input-file", str(work_dir / "in.csv"), "--output-file", str(out), "--plot-type", plot_type
    )
    assert res.exit_code == 0, res.output
    assert "Error creating visualization" not in res.output, res.output
    assert out.exists() and out.stat().st_size > 1000


def test_export_and_import_round_trip(cli, work_dir):
    res = _run(
        cli,
        "export-data",
        "--input-file",
        str(work_dir / "in.csv"),
        "--output-file",
        str(work_dir / "out.json"),
        "--format",
        "json",
    )
    assert res.exit_code == 0, res.output
    exported = json.loads((work_dir / "out.json").read_text())
    assert len(exported) in (60, 3) or "data" in exported
    res = _run(
        cli,
        "import-data",
        "--input-file",
        str(work_dir / "in.csv"),
        "--output-file",
        str(work_dir / "imp.csv"),
        "--format",
        "csv",
    )
    assert res.exit_code == 0, res.output
    assert len(pd.read_csv(work_dir / "imp.csv")) == 60
