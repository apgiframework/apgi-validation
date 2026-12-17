"""TEMPORARY macOS Tk diagnostics (removed before merge)."""

import faulthandler
import importlib.util
import os
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("rt", ROOT / "tests" / "test_gui_real_tk_operation.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)

variant = sys.argv[1]
faulthandler.dump_traceback_later(90, exit=True)
tmp = Path(tempfile.mkdtemp())
os.environ["HOME"] = str(tmp)
os.chdir(tmp)
rec = rt.DialogRecorder(tmp)
messagebox.showinfo = rec.info
messagebox.showwarning = rec.warn
messagebox.showerror = rec.error
messagebox.askyesno = rec.ask_yes
messagebox.askokcancel = rec.ask_yes
messagebox.askyesnocancel = rec.ask_no
filedialog.asksaveasfilename = rec.save_as
filedialog.askopenfilename = rec.open_file
filedialog.askdirectory = lambda *a, **k: str(tmp)
simpledialog.askstring = rec.ask_string

shared = None


def make_root():
    global shared
    if variant == "shared_root":
        if shared is None:
            shared = tk.Tk()
            shared.withdraw()
        top = tk.Toplevel(shared)
        top.withdraw()
        return top
    r = tk.Tk()
    r.withdraw()
    return r


def teardown(r):
    if variant == "cancel_after":
        for ident in r.tk.splitlist(r.tk.call("after", "info")):
            r.after_cancel(ident)
    r.destroy()


ops = list(rt.VALIDATION_OPS)
if variant == "no_import_status":
    ops = [o for o in ops if o[0] != "show_import_status"]

if variant == "smoke_then_ops":
    import Validation_GUI

    for mod in ("Validation_GUI", "Protocols_GUI", "Tests_GUI"):
        r = make_root()
        m = __import__(mod)
        cls = getattr(m, "APGIValidationGUI", None) or getattr(m, "TestsGUI")
        cls(r)
        r.update_idletasks()
        r.destroy()
        print("smoke root", mod, "destroyed", flush=True)
    sequence = ["Validation_GUI"]
else:
    sequence = ["Validation_GUI", "Protocols_GUI", "Validation_GUI"]

for i, mod in enumerate(sequence):
    print(f"== {variant}: GUI #{i} {mod}", flush=True)
    r = make_root()
    gui = __import__(mod).APGIValidationGUI(r)
    rt._pump(r)
    with mock.patch("threading.Thread.start"):
        failures = rt._drive(gui, r, ops)
    print("failures:", failures, flush=True)
    teardown(r)
print(f"SURVIVED {variant}", flush=True)
