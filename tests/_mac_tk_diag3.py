"""TEMPORARY macOS Tk diagnostics (removed before merge)."""

import _tkinter
import faulthandler
import importlib.util
import os
import sys
import tempfile
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("rt", ROOT / "tests" / "test_gui_real_tk_operation.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)
from tests.tk_support import retire_tk_root  # noqa: E402

variant = sys.argv[1]
faulthandler.dump_traceback_later(150, exit=True)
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

if "nomenu" in variant:
    _orig_conf = tk.Misc.configure

    def _conf(self, cnf=None, **kw):
        kw.pop("menu", None)
        if isinstance(cnf, dict):
            cnf = {k: v for k, v in cnf.items() if k != "menu"}
        return _orig_conf(self, cnf, **kw)

    tk.Misc.configure = tk.Misc.config = _conf

if "bounded" in variant:

    def bounded_pump(root, n=3):
        for _ in range(n):
            root.update_idletasks()
            count = 0
            t0 = time.monotonic()
            while root.tk.dooneevent(_tkinter.DONT_WAIT):
                count += 1
                if count >= 20000:
                    print(f"[flood] 20000 events in {time.monotonic() - t0:.2f}s, still pending", flush=True)
                    break
            if count > 50:
                print(f"[pump] {count} events", flush=True)

    rt._pump = bounded_pump

for i, mod in enumerate(["Validation_GUI", "Protocols_GUI", "Validation_GUI"]):
    print(f"== {variant}: GUI #{i} {mod}", flush=True)
    r = tk.Tk()
    r.withdraw()
    gui = __import__(mod).APGIValidationGUI(r)
    rt._pump(r)
    with mock.patch("threading.Thread.start"):
        failures = rt._drive(gui, r, rt.VALIDATION_OPS)
    print("failures:", failures, flush=True)
    retire_tk_root(r)
print(f"SURVIVED {variant}", flush=True)
