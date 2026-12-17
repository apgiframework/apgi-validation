"""Real-Tk operation of every GUI: build the window, then drive its handlers (APGI_REAL_TKINTER=1).

tests/test_gui_smoke_cross_platform.py proves each window can be created. This module goes further:
on a real Tk display (xvfb in CI) it drives the handlers a user reaches through the menus and buttons —
selection, parameter edits and validation, status/progress/output updates, console toggling, settings
and alert persistence, CSV/JSON/report export to a temporary directory, analytics and trend views, result
bookkeeping and error handling — and checks the visible state afterwards. Modal dialogs are replaced by
recorders (a modal dialog would block a headless run); file dialogs return paths under tmp_path; worker
threads are not started (protocol execution itself is covered by the protocol test suites).

Without APGI_REAL_TKINTER=1 every test here skips, so the mocked-tkinter suite is unaffected.

    APGI_REAL_TKINTER=1 xvfb-run -a python -m pytest tests/test_gui_real_tk_operation.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest import mock

import pytest

REAL_TKINTER = os.environ.get("APGI_REAL_TKINTER", "").strip().lower() in {"1", "true", "yes"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.tk_support import retire_tk_root  # noqa: E402

pytestmark = pytest.mark.skipif(not REAL_TKINTER, reason="needs APGI_REAL_TKINTER=1 and a display (xvfb-run)")


class DialogRecorder:
    """Stands in for tkinter.messagebox / filedialog / simpledialog and records every call."""

    def __init__(self, tmp_path: Path):
        self.calls: list[tuple[str, tuple]] = []
        self.tmp = tmp_path

    def _rec(self, name, *args, **kwargs):
        self.calls.append((name, args))

    def info(self, *a, **k):
        self._rec("info", *a)

    def warn(self, *a, **k):
        self._rec("warning", *a)

    def error(self, *a, **k):
        self._rec("error", *a)

    def ask_yes(self, *a, **k):
        self._rec("ask", *a)
        return True

    def ask_no(self, *a, **k):
        self._rec("ask", *a)
        return False

    def save_as(self, *a, defaultextension: str = ".txt", initialfile: str | None = None, **k):
        self._rec("save_as", *a)
        ext = defaultextension or ".txt"
        return str(self.tmp / ((initialfile or "export") if (initialfile or "").endswith(ext) else f"export{ext}"))

    def open_file(self, *a, **k):
        self._rec("open", *a)
        return ""

    def ask_string(self, *a, **k):
        self._rec("string", *a)
        return ""

    def errors(self) -> list:
        return [c for c in self.calls if c[0] == "error"]


@pytest.fixture()
def gui_env(tmp_path, monkeypatch):
    """A hidden real Tk root with modal dialogs recorded and every write kept under tmp_path."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog

    assert not isinstance(tk.Tk, mock.MagicMock), "tkinter is mocked despite APGI_REAL_TKINTER=1"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)  # relative writes (data_repository/, settings, exports) stay out of the repo
    monkeypatch.setenv("APGI_OUTPUT_DIR", str(tmp_path / "out"))
    rec = DialogRecorder(tmp_path)
    for name, fn in (
        ("showinfo", rec.info),
        ("showwarning", rec.warn),
        ("showerror", rec.error),
        ("askyesno", rec.ask_yes),
        ("askokcancel", rec.ask_yes),
        ("askyesnocancel", rec.ask_no),
        ("askquestion", lambda *a, **k: "yes"),
    ):
        monkeypatch.setattr(messagebox, name, fn)
    monkeypatch.setattr(filedialog, "asksaveasfilename", rec.save_as)
    monkeypatch.setattr(filedialog, "askopenfilename", rec.open_file)
    monkeypatch.setattr(filedialog, "askdirectory", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(simpledialog, "askstring", rec.ask_string)
    # Handlers that persist settings write next to the code (PROJECT_ROOT/config, utils); remove
    # whatever a test adds there so the working tree is left as it was found.
    watched = [PROJECT_ROOT / "config", PROJECT_ROOT / "utils"]
    before = {p for d in watched for p in d.iterdir()}
    snapshots = {p: p.read_bytes() for d in watched for p in d.glob("*.y*ml")}
    try:
        root = tk.Tk()
    except tk.TclError as exc:  # pragma: no cover - depends on the display
        pytest.skip(f"No usable display for Tk: {exc}")
    root.withdraw()
    try:
        yield root, rec, tmp_path
    finally:
        retire_tk_root(root)  # keeps the interpreter alive; see tests/tk_support.py
        for d in watched:
            for p in d.iterdir():
                if p not in before and p.is_file():
                    p.unlink()
        for p, data in snapshots.items():
            if p.exists() and p.read_bytes() != data:
                p.write_bytes(data)


def _pump(root, n: int = 3) -> None:
    for _ in range(n):
        root.update_idletasks()
        root.update()


def _drive(gui, root, ops) -> list[str]:
    """Call each (method, args) on the GUI, pumping the event loop; return failures as text."""
    failures = []
    for name, args in ops:
        fn = getattr(gui, name, None)
        if fn is None:
            failures.append(f"{name}: missing")
            continue
        try:
            if os.environ.get("APGI_GUI_TRACE"):
                print(f"[trace] {name} call", file=sys.__stderr__, flush=True)
            fn(*args)
            if os.environ.get("APGI_GUI_TRACE"):
                print(f"[trace] {name} pump", file=sys.__stderr__, flush=True)
            _pump(root)
        except Exception as exc:  # noqa: BLE001 - a handler that raises is the defect under test
            failures.append(f"{name}{args!r}: {type(exc).__name__}: {exc}")
    return failures


def _text(widget) -> str:
    return widget.get("1.0", "end").strip()


# ---------------------------------------------------------------- Validation_GUI and Protocols_GUI
VALIDATION_OPS = [
    ("show_import_status", ()),
    ("_show_workspace_status_card", ()),
    ("_toggle_console", ()),
    ("_toggle_console", ()),
    ("select_all_protocols", ()),
    ("deselect_all_protocols", ()),
    ("update_status", ("Ready for the operation test",)),
    ("update_progress", (42.0,)),
    ("update_results", ("result line from the operation test",)),
    ("update_parameter_display_labels", ()),
    ("reset_parameters", ()),
    ("save_settings", ()),
    ("_load_settings", ()),
    ("_load_alert_settings", ()),
    ("save_alert_settings", ()),
    ("clear_protocol_cache", ()),
    ("_process_gui_updates", ()),
    ("_ensure_ui_consistency", ()),
    ("view_historical_summary", ()),
    ("analyze_trends", ()),
    ("generate_analytics", ()),
    ("export_json", ()),
    ("export_csv", ()),
    ("export_enhanced_json", ()),
    ("export_historical_json", ()),
    ("export_comprehensive_json", ()),
    ("export_enhanced_csv", ()),
    ("export_historical_csv", ()),
    ("export_data_simple", ()),
    ("_export_csv", ()),
    ("generate_report", ()),
    ("generate_enhanced_report", ()),
    ("start_data_collection", ()),
    ("stop_data_collection", ()),
    ("stop_validation", ()),
    ("save_results", ()),
    ("clear_output", ()),
]


@pytest.mark.parametrize("module_name", ["Validation_GUI", "Protocols_GUI"])
def test_validation_gui_handlers_operate_on_a_real_window(gui_env, module_name):
    root, rec, tmp = gui_env
    module = __import__(module_name)
    gui = module.APGIValidationGUI(root)
    _pump(root)
    with mock.patch("threading.Thread.start"):  # no background protocol runs
        failures = _drive(gui, root, VALIDATION_OPS)
    assert failures == []
    assert gui.root.winfo_exists()


@pytest.mark.parametrize("module_name", ["Validation_GUI", "Protocols_GUI"])
def test_validation_gui_state_and_bookkeeping(gui_env, module_name):
    root, rec, tmp = gui_env
    module = __import__(module_name)
    gui = module.APGIValidationGUI(root)
    _pump(root)

    gui.update_status("Status from test")
    gui.update_progress(55.0)
    gui.update_progress(250.0)  # clamped to 100
    gui.update_results("visible result line\n")
    gui._process_gui_updates()  # the queue the worker thread writes to is drained on the Tk thread
    _pump(root)
    assert "Status from test" in gui.status_label.cget("text")
    assert float(gui.progress_var.get()) == pytest.approx(100.0)
    assert "visible result line" in _text(gui.results_text)

    # Spin-box validators accept in-range values and refuse the rest.
    assert gui._validate_spinbox_float("0.5", 0.0, 1.0) is True
    assert gui._validate_spinbox_float("abc", 0.0, 1.0) is False
    assert gui._validate_spinbox_float("2.5", 0.0, 1.0) is False
    assert gui._validate_spinbox_int("3", 1, 5) is True
    assert gui._validate_spinbox_int("9", 1, 5) is False

    # Result serialization, success determination and storage of a protocol outcome.
    import numpy as np

    payload = {"a": np.float64(1.5), "b": np.arange(3), "c": {"d": np.int64(2)}, "e": [np.bool_(True)]}
    clean = gui._convert_to_serializable(payload)
    json.dumps(clean)
    assert clean["a"] == 1.5 and clean["b"] == [0, 1, 2]
    assert gui._determine_protocol_success({"passed": True}, "", {}) in (True, False)
    assert gui._determine_protocol_success({"passed": False, "error": "x"}, "Traceback", {}) is False

    err = gui._handle_protocol_error(RuntimeError("synthetic failure"), 1)
    assert isinstance(err, dict)
    assert isinstance(gui._get_error_troubleshooting(ImportError("no module named torch"), 1), str)

    summary = gui._get_historical_summary()
    status_report = gui._get_system_status()
    analytics = gui._generate_detailed_analytics()
    recs = gui._generate_recommendations()
    assert isinstance(summary, dict) and isinstance(status_report, dict)
    assert isinstance(analytics, dict) and isinstance(recs, list)
    trends = gui._analyze_validation_trends(
        [
            {"protocol": 1, "passed": True, "timestamp": "2026-12-05T00:00:00"},
            {"protocol": 1, "passed": False, "timestamp": "2026-12-05T01:00:00"},
        ]
    )
    assert isinstance(trends, dict)
    assert isinstance(gui._analyze_system_trends([{"cpu_percent": 10.0, "memory_percent": 20.0}] * 3), dict)

    gui.update_summary({"total": 2, "passed": 1, "failed": 1, "protocols": {}})
    gui._process_gui_updates()
    assert "1/2 protocols passed" in gui.summary_label.cget("text")
    gui.update_summary({"falsification_status": {"primary": [{"passed": True}, {"passed": False}]}})
    gui._process_gui_updates()
    assert "Primary tier: 1/2 failed" in gui.summary_label.cget("text")
    _pump(root)
    gui.clear_output()
    _pump(root)
    assert gui.root.winfo_exists()


def test_parameter_change_updates_the_model_parameters(gui_env):
    root, rec, tmp = gui_env
    import Validation_GUI

    gui = Validation_GUI.APGIValidationGUI(root)
    _pump(root)
    params = getattr(gui, "params", None) or getattr(gui, "parameters", None) or {}
    for name in list(params)[:3]:
        gui.on_parameter_change(name, "0.5")
        _pump(root)
    gui.reset_parameters()
    _pump(root)
    assert rec.errors() == []


# ---------------------------------------------------------------- Falsification_GUI
def test_falsification_gui_selection_parameters_and_console(gui_env):
    root, rec, tmp = gui_env
    import Falsification_GUI

    gui = Falsification_GUI.ProtocolRunnerGUI(root)
    _pump(root)
    protocols = getattr(gui, "protocols", {}) or {}
    ops = [
        ("_show_workspace_empty_state", ()),
        ("_toggle_console", ()),
        ("_toggle_console", ()),
        ("set_status", ("Falsification operation test",)),
        ("log_message", ("log line",)),
        ("refresh_parameter_list", ()),
        ("load_default_parameters", ()),
        ("clear_console", ()),
        ("stop_protocol", ()),
        ("_finalize_tab_order", ()),
    ]
    if protocols:
        name, info = next(iter(protocols.items()))
        ops[1:1] = [
            ("select_protocol", (name, info)),
            ("display_protocol_parameters", (name,)),
            ("_update_protocol_card", (name, info)),
            ("save_parameters", ()),
        ]
    with mock.patch("threading.Thread.start"):
        failures = _drive(gui, root, ops)
    assert failures == []
    assert gui._validate_spinbox_float("0.3", 0, 1) is True and gui._validate_spinbox_int("x", 0, 9) is False
    assert gui._prediction_passed({"passed": True}) is True
    assert gui._is_successful_result({"status": "success"}) in (True, False)
    assert isinstance(gui._extract_result_status({"falsified": False}), (str, dict, tuple, bool, type(None)))
    gui._save_results({"passed": True, "value": 1.0}, str(tmp / "protocol_x.py"))
    _pump(root)


# ---------------------------------------------------------------- OSF_GUI
def test_osf_gui_protocol_cards_templates_and_snapshots(gui_env):
    root, rec, tmp = gui_env
    import OSF_GUI

    gui = OSF_GUI.OSFProtocolGUI(root)
    _pump(root)
    ops = [
        ("_show_workspace_empty_state", ()),
        ("_show_dependency_overview", ()),
        ("_toggle_console", ()),
        ("_toggle_console", ()),
        ("_log", ("OSF operation test",)),
        ("save_status_snapshot", ()),
        ("load_status_snapshot", ()),
        ("generate_prereg_template", ()),
        ("export_protocol_report", ()),
        ("clear_console", ()),
    ]
    keys = list(getattr(gui, "protocols", {}) or getattr(gui, "PROTOCOLS", {}) or [])
    for key in keys[:3]:
        ops[0:0] = [("_show_protocol_cards", (key,)), ("_populate_detail_panel", (key,))]
    failures = _drive(gui, root, ops)
    assert failures == []
    assert isinstance(gui._build_counter_text(), str)


# ---------------------------------------------------------------- Utils_GUI, Tests_GUI, ScriptRunnerGUI
def test_utils_gui_script_list_output_and_buttons(gui_env):
    root, rec, tmp = gui_env
    import Utils_GUI

    gui = Utils_GUI.UtilsRunnerGUI(root)
    _pump(root)
    scripts = gui.get_script_list()
    assert isinstance(scripts, list)
    assert all(gui._is_executable_script(p) in (True, False) for p in scripts[:5])
    assert gui._looks_like_json('{"a": 1}') is True and gui._looks_like_json("plain text") is False
    assert Utils_GUI.strip_ansi_codes("\x1b[31mred\x1b[0m") == "red"
    assert Utils_GUI.is_progress_bar_line("50%|#####     |") in (True, False)
    assert isinstance(gui.get_script_timeout("anything.py"), int)
    assert isinstance(gui._get_configured_buffer_size(), int)
    assert isinstance(gui.load_config(), dict)
    ops = [
        ("log_output", ("plain line",)),
        ("log_output", ("error line", "error")),
        ("process_output_queue", ()),
        ("update_status", ("Utils operation test",)),
        ("_update_button_states", ()),
        ("_update_stop_button_state", ()),
        ("_check_for_common_errors", ("ModuleNotFoundError: No module named 'x'", "s.py")),
        ("stop_selected_script", ()),
        ("clear_output", ()),
    ]
    failures = _drive(gui, root, ops)
    assert failures == []


def test_tests_gui_status_results_and_clear(gui_env):
    root, rec, tmp = gui_env
    import Tests_GUI

    gui = Tests_GUI.TestsGUI(root)
    _pump(root)
    ops = [
        ("show_status", ("info", "Tests operation test")),
        ("show_status", ("error", "failure shown")),
        (
            "display_results",
            ({"passed": 3, "failed": 1, "skipped": 0, "errors": 0, "output": "ok", "returncode": 1, "duration": 1.0},),
        ),
        ("_poll_output_queue", ()),
        ("clear_output", ()),
    ]
    failures = _drive(gui, root, ops)
    assert failures == []


def test_script_runner_discovers_protocols_and_parameters(gui_env):
    root, rec, tmp = gui_env
    from gui.script_runner_gui import ScriptRunnerGUI

    gui = ScriptRunnerGUI(root)
    _pump(root)
    protocols = getattr(gui, "protocols", {}) or {}
    assert isinstance(protocols, dict)
    ops = [
        ("set_status", ("Script runner operation test",)),
        ("log_message", ("line",)),
        ("refresh_parameter_list", ()),
        ("load_default_parameters", ()),
        ("_show_empty_params_state", ()),
        ("clear_console", ()),
        ("stop_protocol", ()),
    ]
    for name, info in list(protocols.items())[:3]:
        ops[0:0] = [("select_protocol", (name, info)), ("display_protocol_parameters", (name,))]
        assert isinstance(gui._format_display_name(name), str)
    with mock.patch("threading.Thread.start"):
        failures = _drive(gui, root, ops)
    assert failures == []


# ---------------------------------------------------------------- end-to-end runs on a real window
class SyncThread:
    """threading.Thread stand-in that runs the target on start(), on the Tk thread."""

    def __init__(self, group=None, target=None, name=None, args=(), kwargs=None, daemon=None):
        self._target, self._args, self._kwargs = target, args, kwargs or {}
        self.daemon = daemon
        self._alive = False

    def start(self):
        self._alive = True
        try:
            if self._target:
                self._target(*self._args, **self._kwargs)
        finally:
            self._alive = False

    def is_alive(self):
        return self._alive

    def join(self, timeout=None):
        return None


FAKE_PROTOCOL = """
class Proto:
    def __init__(self, n_trials=10):
        self.n_trials = n_trials
    def run_validation(self):
        return {"passed": True, "status": "success", "n_trials": self.n_trials}

class Experiment:
    def run_full_experiment(self, **kw):
        return {"passed": True, "status": "success"}

def main(n_trials=5):
    return {"passed": True, "status": "success", "n_trials": n_trials}
"""


def test_utils_gui_runs_a_real_script_and_shows_its_output(gui_env):
    root, rec, tmp = gui_env
    import Utils_GUI

    gui = Utils_GUI.UtilsRunnerGUI(root)
    _pump(root)
    script = tmp / "hello_apgi.py"
    script.write_text("print('hello from the operation test')\n")
    ok = gui.run_script(script, wait=True, timeout=60)
    for _ in range(20):
        gui.process_output_queue()
        _pump(root)
    assert ok is True
    assert "hello from the operation test" in _text(gui.output_text)
    bad = tmp / "fails.py"
    bad.write_text("raise SystemExit(3)\n")
    assert gui.run_script(bad, wait=True, timeout=60) is False


def test_script_runner_executes_protocol_modules_end_to_end(gui_env, monkeypatch):
    root, rec, tmp = gui_env
    import gui.script_runner_gui as srg

    monkeypatch.setattr(srg, "_verify_protocol", lambda *a, **k: True)
    monkeypatch.setattr("platform.system", lambda: "Darwin")  # the GUI's synchronous path
    gui = srg.ScriptRunnerGUI(root)
    _pump(root)
    path = tmp / "fake_protocol.py"
    path.write_text(FAKE_PROTOCOL)
    base = {"file": "fake_protocol.py", "file_path": str(path), "module_name": "fake_protocol_op"}
    for exec_info, params in (
        ({"type": "module_function", "function": "main"}, {"n_trials": "7"}),
        ({"type": "class_method", "class": "Proto", "method": "run_validation"}, {"n_trials": "3"}),
        ({"type": "exec_module"}, {"lr": "5.0"}),
    ):
        gui.run_protocol({**base, "execution_info": exec_info, "configured_params": params})
        for _ in range(10):
            _pump(root)
    assert rec.errors() == []


def test_falsification_gui_runs_a_protocol_inside_the_project(gui_env, monkeypatch):
    root, rec, tmp = gui_env
    import Falsification_GUI

    monkeypatch.setattr(Falsification_GUI, "_verify_protocol", lambda *a, **k: True)
    monkeypatch.setattr(Falsification_GUI.threading, "Thread", SyncThread)
    gui = Falsification_GUI.ProtocolRunnerGUI(root)
    _pump(root)
    name = f".pytest_falsification_op_{os.getpid()}.py"
    path = PROJECT_ROOT / name
    path.write_text(FAKE_PROTOCOL)
    try:
        gui.run_protocol({"file": name, "class": "Proto", "configured_params": {"n_trials": "4", "bad": "x"}})
        gui.run_protocol({"file": name, "class": "Experiment", "configured_params": {}})
        gui.run_protocol({"file": "../outside.py", "class": "Proto"})  # refused: path traversal
        for _ in range(10):
            gui._process_gui_queue()
            _pump(root)
    finally:
        path.unlink(missing_ok=True)
        for p in PROJECT_ROOT.glob(f"*{name[:-3]}*"):
            p.unlink(missing_ok=True)
    assert any("path traversal" in str(c[1]) for c in rec.errors())


@pytest.mark.parametrize("module_name", ["Validation_GUI", "Protocols_GUI"])
def test_parameter_simulation_and_validation_workers_complete(gui_env, module_name):
    root, rec, tmp = gui_env
    module = __import__(module_name)
    gui = module.APGIValidationGUI(root)
    _pump(root)
    gui._run_parameter_simulation_worker({"tau_S": 0.5, "tau_theta": 30.0, "theta_0": 0.5, "alpha": 5.0})
    for _ in range(5):
        gui._process_gui_updates()
        _pump(root)
    assert _text(gui.param_results_text)
    if gui.validator is None:
        pytest.skip("validator unavailable in this environment")

    def fake_protocol(protocol_num, i, total, tiers):
        gui._store_protocol_result(protocol_num, {"passed": True, "status": "success"}, tiers, True)

    gui._execute_single_protocol = fake_protocol
    gui.is_running = True
    gui._run_validation_worker([1, 2])
    for _ in range(5):
        gui._process_gui_updates()
        _pump(root)
    assert gui.is_running is False
    out = _text(gui.results_text)
    assert "FINAL RESULT" in out and "Overall Decision" in out
