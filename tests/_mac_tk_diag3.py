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


def dump_windows(tag):
    import ctypes
    import ctypes.util

    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.object_getClassName.restype = ctypes.c_char_p
    objc.object_getClassName.argtypes = [ctypes.c_void_p]
    msg = objc.objc_msgSend

    def send(obj, sel, restype=ctypes.c_void_p, *args, argtypes=()):
        msg.restype = restype
        msg.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *argtypes]
        return msg(obj, objc.sel_registerName(sel.encode()), *args)

    app = send(objc.objc_getClass(b"NSApplication"), "sharedApplication")
    wins = send(app, "windows")
    n = send(wins, "count", ctypes.c_ulong)
    print(f"[windows:{tag}] count={n} needsToDraw={send(app, 'needsToDraw', ctypes.c_bool)}", flush=True)
    for i in range(n):
        w = send(wins, "objectAtIndex:", ctypes.c_void_p, i, argtypes=(ctypes.c_ulong,))
        title = send(send(w, "title"), "UTF8String", ctypes.c_char_p)
        cv = send(w, "contentView")
        cname = objc.object_getClassName(cv)
        needs = None
        if send(cv, "respondsToSelector:", ctypes.c_bool, objc.sel_registerName(b"tkNeedsDisplay"), argtypes=(ctypes.c_void_p,)):
            needs = send(cv, "tkNeedsDisplay", ctypes.c_bool)
        print(
            f"   #{i} {objc.object_getClassName(w).decode()} title={title!r} visible={send(w, 'isVisible', ctypes.c_bool)}"
            f" onActiveSpace={send(w, 'isOnActiveSpace', ctypes.c_bool)} view={cname.decode()} tkNeedsDisplay={needs}",
            flush=True,
        )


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
                    dump_windows("flood")
                    os._exit(3)
            if count > 50:
                print(f"[pump] {count} events", flush=True)

    rt._pump = bounded_pump

if "noimport" in variant:
    rt.VALIDATION_OPS = [o for o in rt.VALIDATION_OPS if o[0] != "show_import_status"]

_orig_drive_fn = rt._drive


def _drive_probe(gui, root, ops):
    out = []
    for op in ops:
        out += _orig_drive_fn(gui, root, [op])
        if op[0] in ("show_import_status", "_process_gui_updates", "clear_output"):
            dump_windows(f"after {op[0]}")
    return out


rt._drive = _drive_probe

for i, mod in enumerate(["Validation_GUI", "Protocols_GUI", "Validation_GUI"]):
    print(f"== {variant}: GUI #{i} {mod}", flush=True)
    r = tk.Tk()
    if "visible" not in variant:
        r.withdraw()
    gui = __import__(mod).APGIValidationGUI(r)
    rt._pump(r)
    with mock.patch("threading.Thread.start"):
        failures = rt._drive(gui, r, rt.VALIDATION_OPS)
    print("failures:", failures, flush=True)
    retire_tk_root(r)
print(f"SURVIVED {variant}", flush=True)
