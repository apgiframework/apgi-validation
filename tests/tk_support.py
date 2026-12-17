"""Real-Tk helpers shared by the GUI test fixtures (APGI_REAL_TKINTER=1).

Why test roots are retired, not freed
-------------------------------------
On macOS (Aqua), Tk keeps one NSApplication per process and stores a pointer to the
FIRST Tcl interpreter that initialised it (``-[TKApplication _setup:]``, called once
from ``TkpInit``). Whenever macOS validates the menu bar, which it does from inside
``update()``, ``-[TKApplication validateUserInterfaceItem:]`` calls
``Tcl_FindCommand`` on that interpreter. tkinter deletes a root's interpreter when the
``Tk`` object is garbage-collected, so a test suite that creates and frees one root per
test leaves Tk holding a dangling interpreter. The next ``update()`` in any later root
then dies with ``Fatal Python error: Bus error`` or ``Illegal instruction``, or hangs.
Linux (X11) and Windows keep no such pointer, which is why only the macOS job failed.

``retire_tk_root`` destroys the window but keeps the ``Tk`` object, and with it its
interpreter, alive until the process exits. It also cancels the root's pending
``after`` callbacks first. The Tcl event loop is shared by every interpreter in the
process, so without that the GUIs' poll loops (``root.after(500, ...)``) of a finished
test would fire inside a later test's ``update()``.
"""

from __future__ import annotations

from typing import Any, List

# Destroyed roots whose Tcl interpreters must outlive the test that created them.
_RETIRED_ROOTS: List[Any] = []


def retire_tk_root(root: Any) -> None:
    """Cancel pending callbacks and destroy ``root``, keeping its interpreter alive."""
    import tkinter as tk

    try:
        for ident in root.tk.splitlist(root.tk.call("after", "info")):
            root.after_cancel(ident)
    except tk.TclError:
        pass
    try:
        root.destroy()
    except tk.TclError:
        pass
    _RETIRED_ROOTS.append(root)
