"""TEMPORARY macOS Tk diagnostics (removed before merge)."""
import sys, time, tkinter as tk

mode = sys.argv[1]
print("mode", mode, flush=True)
if mode == "version":
    r = tk.Tk(); r.withdraw()
    print("patchlevel", r.tk.call("info", "patchlevel"), "ws", r.tk.call("tk", "windowingsystem"), flush=True)
    r.update(); r.destroy(); print("ok", flush=True)
elif mode == "stale_after":
    a = tk.Tk(); a.withdraw()
    def f():
        a.after(500, f)
    a.after(300, f)
    a.destroy()
    b = tk.Tk(); b.withdraw(); time.sleep(0.6)
    for _ in range(3):
        b.update_idletasks(); b.update()
    print("survived stale_after", flush=True)
elif mode == "two_roots_menu":
    for i in range(3):
        r = tk.Tk(); r.withdraw()
        m = tk.Menu(r); r.config(menu=m); fm = tk.Menu(m, tearoff=0); m.add_cascade(label="File", menu=fm)
        r.update_idletasks(); r.destroy(); print("root", i, "destroyed", flush=True)
    b = tk.Tk(); b.withdraw()
    t = tk.Toplevel(b); tk.Label(t, text="x").pack()
    for _ in range(3):
        b.update_idletasks(); b.update()
    print("survived two_roots_menu", flush=True)
elif mode == "toplevel_withdrawn":
    b = tk.Tk(); b.withdraw()
    m = tk.Menu(b); b.config(menu=m)
    t = tk.Toplevel(b); t.title("t"); t.geometry("600x400"); tk.Label(t, text="x").pack()
    for _ in range(3):
        b.update_idletasks(); b.update()
    print("survived toplevel_withdrawn", flush=True)
