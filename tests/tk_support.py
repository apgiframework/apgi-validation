"""Real-Tk helpers shared by the GUI test fixtures (APGI_REAL_TKINTER=1).

The macOS GUI smoke job used to die with ``Fatal Python error: Bus error`` inside
``root.update()``, then hang there once that was fixed. Both come from how Tk 8.6's
Aqua port behaves when a test process creates many hidden roots; X11 (Linux, under
xvfb) and Windows do neither, which is why only the macOS job failed. The two helpers
below address one cause each.

1. ``retire_tk_root``: never free a test root's Tcl interpreter.
   Tk keeps a single NSApplication per process and stores the FIRST Tcl interpreter
   that initialised it (``-[TKApplication _setup:]``, called once from ``TkpInit``).
   When macOS validates the menu bar, which it does from inside ``update()``,
   ``-[TKApplication validateUserInterfaceItem:]`` calls ``Tcl_FindCommand`` on that
   interpreter. tkinter deletes a root's interpreter when the ``Tk`` object is
   garbage-collected, so freeing one root per test leaves Tk with a dangling pointer,
   and the next ``update()`` in a later root crashes (SIGBUS or SIGILL). The helper
   destroys the window but keeps the ``Tk`` object, and with it the interpreter, alive
   until the process exits. It first cancels the root's pending ``after`` callbacks:
   every interpreter shares the Tcl event loop, so a finished GUI's poll loop
   (``root.after(500, ...)``) would otherwise fire inside a later test's ``update()``.

2. ``new_test_root``: do not withdraw the root on Aqua.
   On every event-loop pass ``TkMacOSXEventsCheckProc`` re-queues
   ``TkMacOSXDrawAllViews`` while any Tk view still has dirty rects, and only AppKit's
   ``drawRect:`` clears them. AppKit never draws a window that is not on screen, so as
   soon as a widget in a withdrawn root redraws, ``update()`` handles roughly 10,000
   redraw events a second and never returns. The macOS runner has a window server,
   so the root simply stays mapped there.
"""

from __future__ import annotations

from typing import Any, List

# Destroyed roots whose Tcl interpreters must outlive the test that created them.
_RETIRED_ROOTS: List[Any] = []


def new_test_root() -> Any:
    """Create a root for a test: withdrawn on X11 and Windows, left mapped on Aqua.

    Raises ``tkinter.TclError`` when there is no usable display, like ``tk.Tk()``.
    """
    import tkinter as tk

    root = tk.Tk()
    if root.tk.call("tk", "windowingsystem") != "aqua":
        root.withdraw()
    return root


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
