"""GUI support code: headless helpers on every run, theme widgets on a real Tk display.

This file used to hold 27 tests that imported names which do not exist (THEME_CONFIG, get_theme,
run_headless, gui.utils, center_window, …) or instantiated GUIs without their root argument, and
skipped on the failure, so they always skipped. The GUI windows themselves are driven in
tests/test_gui_real_tk_operation.py; this file covers the shared helpers.
"""

from __future__ import annotations

import os

import pytest

from tests.tk_support import new_test_root, retire_tk_root

REAL_TKINTER = os.environ.get("APGI_REAL_TKINTER", "").strip().lower() in {"1", "true", "yes"}


# ---------------------------------------------------------------- headless-safe helpers (every run)
def test_utils_gui_text_filters():
    import Utils_GUI

    assert Utils_GUI.strip_ansi_codes("\x1b[1;32mok\x1b[0m done") == "ok done"
    assert Utils_GUI.is_progress_bar_line("") in (True, False)
    assert Utils_GUI.should_filter_line("") in (True, False)


def test_headless_runner_buffers_messages_and_discovers_theory_scripts():
    from gui.headless_runner import HeadlessRunner

    hr = HeadlessRunner()
    hr.log_message("first")
    hr.log_message("second")
    assert hr._messages == ["first", "second"]
    assert os.path.isdir(hr.theory_dir)
    ok, msg = hr._execute_protocol("missing", {"file_path": "/nonexistent/x.py", "file": "x.py"})
    assert ok is False and "File not found" in msg


def test_theme_palette_and_fonts_are_defined():
    from gui import theme

    for key in ("success", "alert", "info", "primary", "background", "soft_gray", "text_secondary"):
        assert isinstance(theme.COLORS[key], str) and theme.COLORS[key].startswith("#")
    assert set(theme.FONTS) == {"primary", "monospace", "academic"}


# ---------------------------------------------------------------- theme widgets (real Tk only)
@pytest.fixture()
def tk_root():
    if not REAL_TKINTER:
        pytest.skip("needs APGI_REAL_TKINTER=1 and a display (xvfb-run)")
    import tkinter as tk

    try:
        root = new_test_root()  # withdrawn except on Aqua; see tests/tk_support.py
    except tk.TclError as exc:  # pragma: no cover
        pytest.skip(f"No usable display for Tk: {exc}")
    try:
        yield root
    finally:
        retire_tk_root(root)  # keeps the interpreter alive; see tests/tk_support.py


def test_theme_styles_buttons_status_and_empty_state(tk_root):
    from gui import theme

    style = theme.apply_apgi_theme(tk_root)
    assert style is None or style.theme_use()
    clicks = []
    for factory in (
        theme.APGIButtons.primary,
        theme.APGIButtons.danger,
        theme.APGIButtons.secondary,
        theme.APGIButtons.standard,
    ):
        b = factory(tk_root, "Go", lambda: clicks.append(1))
        b.pack()
        b.invoke()
    assert clicks == [1, 1, 1, 1]
    for kind in ("success", "error", "warning", "info"):
        label = theme.show_status(tk_root, kind, "message")
        assert "message" in label.cget("text")
    frame = theme.create_empty_state(tk_root, "Nothing yet")
    tk_root.update_idletasks()
    assert frame.winfo_children()
    card = theme.APGICard(tk_root, "Protocols", "12")
    card.pack()
    tk_root.update_idletasks()
