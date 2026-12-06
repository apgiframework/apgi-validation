"""Packaging and CLI start-up regressions.

* The wheel shipped the `apgi-cli = "main:cli"` entry point without main.py (top-level modules are
  not collected by packages.find), so the installed CLI could not start.
* main.py enforced the secret policy at import time and called sys.exit(1) without a master key,
  which aborted pytest collection for any test module that imports main.
"""

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _env_without_keys():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("APGI_MASTER_KEY", "APGI_ALLOW_EPHEMERAL"))}
    env["PYTHONPATH"] = str(ROOT)
    return env


def test_importing_main_has_no_exit_side_effect(tmp_path):
    r = subprocess.run(
        [sys.executable, "-c", "import main; print(type(main.cli).__name__)"],
        cwd=tmp_path,
        env=_env_without_keys(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "Group" in r.stdout
    assert not (tmp_path / ".keys").exists()


def test_cli_command_still_enforces_the_secret_policy(tmp_path):
    r = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "formal-model", "--simulation-steps", "5"],
        cwd=tmp_path,
        env=_env_without_keys(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 1
    assert "APGI_MASTER_KEY" in (r.stderr + r.stdout)


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    out = tmp_path_factory.mktemp("wheel")
    # Isolated build: a clean setuptools, unaffected by build plugins installed in this
    # interpreter (for example py2app, which cannot import on Windows).
    r = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", str(ROOT), "--no-deps", "-w", str(out), "-q"],
        capture_output=True,
        text=True,
        timeout=900,
    )
    offline = ("No module named pip", "No matching distribution", "Could not find a version")
    if r.returncode != 0 and any(m in r.stderr for m in offline):
        pytest.skip("pip or the build backend is unavailable (offline)")
    assert r.returncode == 0, r.stderr[-3000:]
    for d in (ROOT / "build", *ROOT.glob("*.egg-info")):
        subprocess.run([sys.executable, "-c", f"import shutil; shutil.rmtree({str(d)!r}, ignore_errors=True)"])
    return next(out.glob("apgi_validation-*.whl"))


def test_wheel_ships_the_cli_entry_module_guis_and_config(wheel):
    names = set(zipfile.ZipFile(wheel).namelist())
    for mod in (
        "main.py",
        "Validation_GUI.py",
        "Protocols_GUI.py",
        "Falsification_GUI.py",
        "OSF_GUI.py",
        "Utils_GUI.py",
        "Tests_GUI.py",
        "Theory_GUI.py",
    ):
        assert mod in names, mod
    for data in ("config/config_schema.json", "config/config_template.yaml", "config/default.yaml"):
        assert data in names, data
    entry = next(n for n in names if n.endswith("entry_points.txt"))
    assert "apgi-cli = main:cli" in zipfile.ZipFile(wheel).read(entry).decode()
