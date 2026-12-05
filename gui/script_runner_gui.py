"""ScriptRunnerGUI — APGI Theory Framework main GUI class."""

import importlib.util
import json
import logging
import os
import queue
import re
import sys
import threading
import tkinter as tk
import uuid
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk
from typing import List, Union

from gui.theme import COLORS, FONTS, APGIButtons, APGICard, apply_apgi_theme, create_empty_state

try:
    from utils.errors import SecurityError
    from utils.protocol_manifest import verify_protocol_file as _verify_protocol
except ImportError:
    _verify_protocol = None  # type: ignore[assignment]
    SecurityError = RuntimeError  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

# Project root is one level above this file's directory (gui/)
_PROJECT_ROOT = Path(__file__).parent.parent


class ScriptRunnerGUI:
    """APGI Theory Framework Runner - Scientific Instrument Interface."""

    def __init__(self, root):
        self.root = root
        self._ui_queue = queue.SimpleQueue()
        self._schedule_ui(50, self._drain_ui_queue)
        self.root.title("APGI Theory Framework - Scientific Instrument Interface")
        self.root.geometry("1200x850")
        self.root.minsize(900, 650)

        self.style = apply_apgi_theme(root)

        project_root = str(_PROJECT_ROOT)
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        theory_dir = str(_PROJECT_ROOT / "Theory")
        self.protocols = self._discover_protocols(theory_dir)

        self.stop_event = threading.Event()
        self.running_thread = None
        self.parameter_values = {}
        self.load_default_parameters()
        self.selected_protocol = None
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
        self._create_menu_bar()
        self._bind_shortcuts()
        self.setup_ui()
        self.log_message(f"Instrument initialized. Loaded {len(self.protocols)} theory scripts.")

    def _schedule_ui(self, delay, callback):
        """Only the Tk owner thread may register callbacks (including after)."""
        if threading.current_thread() is threading.main_thread():
            return self.root.after(delay, callback)
        self._ui_queue.put(callback)

    def _drain_ui_queue(self):
        try:
            while True:
                callback = self._ui_queue.get_nowait()
                callback()
        except queue.Empty:
            pass
        self.root.after(50, self._drain_ui_queue)

    def _discover_protocols(self, theory_dir):
        """Discover all Python scripts in Theory folder and introspect their capabilities."""
        import ast

        protocols: dict[str, dict[str, object]] = {}
        if not os.path.exists(theory_dir):
            self.log_message(f"Theory directory not found: {theory_dir}")
            return protocols

        for file in sorted(os.listdir(theory_dir)):
            if not file.endswith(".py") or file.startswith("__"):
                continue

            protocol_name = file.replace(".py", "")
            file_path = os.path.join(theory_dir, file)

            try:
                spec = importlib.util.spec_from_file_location(protocol_name, file_path)
                if spec is None or spec.loader is None:
                    continue

                with open(file_path, "r", encoding="utf-8") as f:
                    source = f.read()

                tree = ast.parse(source)
                runnable_classes = []
                module_level_runners = []
                has_main_block = False

                for node in tree.body:
                    if isinstance(node, ast.ClassDef):
                        class_name = node.name
                        methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                        if class_name.endswith("GUI"):
                            continue
                        if any(
                            m in methods
                            for m in [
                                "run_validation",
                                "run_falsification",
                                "run_full_experiment",
                                "run_analysis",
                            ]
                        ):
                            runnable_classes.append({"name": class_name, "methods": methods})

                    elif isinstance(node, ast.FunctionDef) and node.name in [
                        "run_analysis",
                        "run_validation",
                        "run_falsification",
                        "validate_cross_species_model",
                        "validate_cultural_modulation_effects",
                        "generate_cross_cultural_comparison",
                        "run_complete_demo",
                        "run_baseline_simulation",
                        "run_anxiety_comparison",
                    ]:
                        module_level_runners.append(node.name)
                    elif isinstance(node, ast.FunctionDef) and node.name == "main":
                        func_source = ast.get_source_segment(source, node)
                        if func_source and not (
                            "tkinter" in func_source and ("Tk()" in func_source or "tk.Tk()" in func_source)
                        ):
                            module_level_runners.append(node.name)
                    elif isinstance(node, ast.FunctionDef):
                        if node.name.startswith(("run_", "validate_")) and not node.name.startswith("_"):
                            skip_functions = [
                                "validate_joint_biomarker_advantage",
                                "validate_transition_plausibility",
                                "validate_ode_integration",
                                "validate_cross_level_consistency",
                                "validate_precision_surprise_relationship",
                                "validate_three_level_entropy",
                                "validate_information_gain_positive",
                                "validate_phase_transition",
                                "validate_metabolic_cost_scales",
                                "validate_cost_benefit_gating",
                                "validate_gradient_flow",
                                "validate_dataset_compliance",
                                "validate_replication_attempt",
                                "validate_open_science_compliance",
                                "validate_measurement",
                                "validate_implementation",
                                "stop_analysis",
                            ]
                            if node.name not in skip_functions:
                                module_level_runners.append(node.name)
                    elif isinstance(node, ast.If):
                        test = node.test
                        if isinstance(test, ast.Compare):
                            if isinstance(test.left, ast.Name) and test.left.id == "__name__":
                                for comparator in test.comparators:
                                    if isinstance(comparator, ast.Constant) and comparator.value == "__main__":
                                        has_main_block = True

                exec_info = self._determine_execution_strategy(
                    protocol_name,
                    runnable_classes,
                    module_level_runners,
                    has_main_block,
                )

                if exec_info:
                    try:
                        docstring = ast.get_docstring(tree) or f"Theory script: {protocol_name}"
                        description = docstring.split("\n")[0][:100]
                    except Exception as e:
                        logger.debug(f"Could not extract docstring for {protocol_name}: {e}")
                        description = f"Theory script: {protocol_name}"

                    display_name = self._format_display_name(protocol_name)
                    protocols[display_name] = {
                        "file": file,
                        "file_path": file_path,
                        "module_name": protocol_name,
                        "description": description,
                        "execution_info": exec_info,
                        "parameters": self._infer_parameters(source, exec_info),
                    }

            except Exception as e:
                logger.warning(f"Error analyzing {file}: {e}")
                continue

        return protocols

    def _determine_execution_strategy(
        self,
        protocol_name,
        runnable_classes,
        module_level_runners,
        has_main_block=False,
    ):
        """Determine how to execute a protocol based on its structure."""
        for func in ["run_falsification", "run_validation", "run_analysis", "main"]:
            if func in module_level_runners:
                return {"type": "module_function", "function": func}
        for func in module_level_runners:
            return {"type": "module_function", "function": func}
        for cls in runnable_classes:
            for method in [
                "run_falsification",
                "run_validation",
                "run_full_experiment",
                "run_analysis",
            ]:
                if method in cls["methods"]:
                    return {
                        "type": "class_method",
                        "class": cls["name"],
                        "method": method,
                    }
        return {"type": "exec_module", "has_main_block": has_main_block}

    def _format_display_name(self, protocol_name):
        """Convert filename to human-readable display name."""
        name = protocol_name.replace("APGI_", "").replace("_", " ")
        return name.title()

    def _infer_parameters(self, source, exec_info):
        """Infer configurable parameters from source code."""
        parameters = {}
        int_params = re.findall(r"(n_\w+|\w+_size|\w+_count)\s*=\s*(\d+)", source)
        for param_name, default_val in int_params:
            if param_name not in parameters:
                parameters[param_name] = {
                    "default": int(default_val),
                    "min": 1,
                    "max": max(int(default_val) * 10, 10000),
                    "type": "int",
                    "description": f"Number of {param_name.replace('n_', '').replace('_', ' ')}",
                }
        lr_params = re.findall(r"(lr_\w+|learning_rate)\s*=\s*([\d.]+)", source)
        for param_name, default_val in lr_params:
            if param_name not in parameters:
                parameters[param_name] = {
                    "default": float(default_val),
                    "min": 0.001,
                    "max": 1.0,
                    "type": "float",
                    "description": f"Learning rate for {param_name.replace('lr_', '').replace('_', ' ')}",
                }
        theta_params = re.findall(r"(theta_\w+|threshold_\w+|alpha|beta|rho)\s*=\s*([\d.]+)", source)
        for param_name, default_val in theta_params:
            if param_name not in parameters:
                parameters[param_name] = {
                    "default": float(default_val),
                    "min": 0.01,
                    "max": max(float(default_val) * 5, 100.0),
                    "type": "float",
                    "description": f"Parameter {param_name}",
                }
        dim_params = re.findall(r"(\w+_dim)\s*=\s*(\d+)", source)
        for param_name, default_val in dim_params:
            if param_name not in parameters:
                parameters[param_name] = {
                    "default": int(default_val),
                    "min": 1,
                    "max": max(int(default_val) * 4, 512),
                    "type": "int",
                    "description": f"Dimension for {param_name.replace('_dim', '').replace('_', ' ')}",
                }
        return parameters

    def _on_closing(self):
        """Handle window close event with proper thread cleanup."""
        if self.running_thread and self.running_thread.is_alive():
            self.stop_event.set()
            self.running_thread.join(timeout=2.0)
            if self.running_thread.is_alive():
                logging.warning("Thread did not stop cleanly on exit")
        self.root.destroy()

    # ── UI Layout ─────────────────────────────────────────────────────────────

    def setup_ui(self):
        """Setup the scientific instrument interface."""
        self.root.grid_columnconfigure(0, weight=0, minsize=220)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=0)
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_rowconfigure(2, weight=0, minsize=180)

        self._create_metric_bar()
        self._create_sidebar()
        self._create_workspace()
        self._create_console()
        self._setup_tab_order()

    def _create_menu_bar(self) -> None:
        """Create a consistent menu bar across APGI GUIs."""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)

        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(
            label="Run Selected",
            command=self.run_selected_protocol,
            accelerator="Ctrl+R",
        )
        file_menu.add_command(label="Run All", command=self.run_all_protocols, accelerator="Ctrl+Shift+R")
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self._on_closing, accelerator="Ctrl+Q")

        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Clear Console", command=self.clear_console, accelerator="Ctrl+L")

        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self._show_about)

    def _bind_shortcuts(self) -> None:
        """Bind keyboard shortcuts for common actions."""
        self.root.bind("<Control-q>", lambda e: self._on_closing())
        self.root.bind("<Command-q>", lambda e: self._on_closing())
        self.root.bind("<Control-r>", lambda e: self.run_selected_protocol())
        self.root.bind("<Control-Shift-R>", lambda e: self.run_all_protocols())
        self.root.bind("<Control-s>", lambda e: self.stop_protocol())
        self.root.bind("<Control-l>", lambda e: self.clear_console())

    def _show_about(self) -> None:
        """Show about dialog."""
        messagebox.showinfo(
            "About",
            "APGI Theory Framework\nScientific Instrument Interface\nVersion 1.3.0",
        )

    def _create_metric_bar(self):
        """Create top metric bar with system status indicators."""
        import platform

        metric_bar = ttk.Frame(self.root, padding=(15, 8))
        metric_bar.grid(row=0, column=0, columnspan=2, sticky="we")
        metric_bar.configure(style="TFrame")

        status_card = ttk.LabelFrame(
            metric_bar,
            text="SYSTEM STATUS",
            padding=(10, 5),
            style="Metric.TLabelframe",
        )
        status_card.pack(side=tk.LEFT, padx=(0, 15))
        self.system_status_label = ttk.Label(
            status_card,
            text="[OK] Ready",
            font=(FONTS["monospace"], 11),
            foreground=COLORS["success"],
        )
        self.system_status_label.pack(side=tk.LEFT)

        scripts_card = ttk.LabelFrame(
            metric_bar,
            text="ACTIVE SCRIPTS",
            padding=(10, 5),
            style="Metric.TLabelframe",
        )
        scripts_card.pack(side=tk.LEFT, padx=(0, 15))
        self.scripts_count_label = ttk.Label(
            scripts_card,
            text=str(len(self.protocols)),
            font=(FONTS["monospace"], 11),
            foreground=COLORS["primary"],
        )
        self.scripts_count_label.pack(side=tk.LEFT)

        platform_card = ttk.LabelFrame(metric_bar, text="PLATFORM", padding=(10, 5), style="Metric.TLabelframe")
        platform_card.pack(side=tk.LEFT)
        platform_label = ttk.Label(
            platform_card,
            text=f"{platform.system()} {platform.machine()}",
            font=(FONTS["monospace"], 10),
            foreground=COLORS["text_secondary"],
        )
        platform_label.pack(side=tk.LEFT)

    def _create_sidebar(self):
        """Create left sidebar with script selection."""
        sidebar = ttk.Frame(self.root, padding=15)
        sidebar.grid(row=1, column=0, sticky="nsew")
        sidebar.configure(style="TFrame")

        ttk.Label(sidebar, text="SCRIPT LIBRARY", style="Header.TLabel").pack(anchor="w", pady=(0, 15))
        ttk.Label(
            sidebar,
            text=f"{len(self.protocols)} Theory Modules Available",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(0, 10))

        script_canvas = tk.Canvas(sidebar, background=COLORS["background"], highlightthickness=0)
        scrollbar = ttk.Scrollbar(sidebar, orient="vertical", command=script_canvas.yview)
        self.script_list_frame = ttk.Frame(script_canvas, style="TFrame")
        self.script_list_frame.bind(
            "<Configure>",
            lambda e: script_canvas.configure(scrollregion=script_canvas.bbox("all")),
        )
        script_canvas.create_window((0, 0), window=self.script_list_frame, anchor="nw")
        script_canvas.configure(yscrollcommand=scrollbar.set)

        self.script_buttons = {}
        for protocol_name, protocol_info in self.protocols.items():
            btn_frame = ttk.Frame(self.script_list_frame, style="Card.TFrame")
            btn_frame.pack(fill="x", pady=(0, 8), padx=2)
            btn = ttk.Button(
                btn_frame,
                text=protocol_name,
                command=lambda info=protocol_info, name=protocol_name: self.select_protocol(name, info),  # type: ignore[misc, arg-type]
            )
            btn.pack(fill="x", padx=8, pady=8)
            self.script_buttons[protocol_name] = btn
            self.create_tooltip(btn, protocol_info["description"])

        script_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _create_workspace(self):
        """Create main workspace area with notebook tabs."""
        workspace = ttk.Frame(self.root, padding=15)
        workspace.grid(row=1, column=1, sticky="nsew")
        workspace.configure(style="TFrame")

        self.notebook = ttk.Notebook(workspace)
        self.notebook.pack(fill="both", expand=True)

        scripts_tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(scripts_tab, text="Protocols")
        self._setup_protocols_tab(scripts_tab)

        params_tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(params_tab, text="Parameters")
        self._setup_parameters_tab(params_tab)

    def _setup_protocols_tab(self, parent_frame):
        """Setup the protocols selection tab."""
        parent_frame.columnconfigure(0, weight=1)
        parent_frame.rowconfigure(1, weight=1)

        selected_card = ttk.LabelFrame(
            parent_frame,
            text="SELECTED PROTOCOL",
            padding=15,
            style="Metric.TLabelframe",
        )
        selected_card.grid(row=0, column=0, sticky="we", pady=(0, 15))

        self.selected_protocol_label = ttk.Label(
            selected_card,
            text="No protocol selected",
            font=(FONTS["primary"], 12, "bold"),
            foreground=COLORS["text_secondary"],
        )
        self.selected_protocol_label.pack(anchor="w")
        self.selected_protocol_desc = ttk.Label(
            selected_card,
            text="Select a theory script from the sidebar to begin",
            wraplength=500,
            foreground=COLORS["text_secondary"],
        )
        self.selected_protocol_desc.pack(anchor="w", pady=(5, 0))

        control_frame = ttk.Frame(parent_frame)
        control_frame.grid(row=1, column=0, sticky="we", pady=(0, 15))

        self.run_selected_button = APGIButtons.primary(control_frame, "Run Selected", self.run_selected_protocol)
        self.run_selected_button.pack(side=tk.LEFT, padx=(0, 10))
        self.run_selected_button.config(state=tk.DISABLED)

        self.run_all_button = APGIButtons.secondary(control_frame, "Run All Scripts", self.run_all_protocols)
        self.run_all_button.pack(side=tk.LEFT)

        stats_frame = ttk.LabelFrame(
            parent_frame,
            text="QUICK STATISTICS",
            padding=15,
            style="Metric.TLabelframe",
        )
        stats_frame.grid(row=2, column=0, sticky="nsew")
        stats_frame.columnconfigure(0, weight=1)
        stats_frame.columnconfigure(1, weight=1)
        stats_frame.columnconfigure(2, weight=1)

        self.stat_total_card = APGICard(stats_frame, "Total Scripts", str(len(self.protocols)))
        self.stat_total_card.grid(row=0, column=0, padx=(0, 10), pady=(0, 10), sticky="nsew")

        configurable_count = sum(1 for p in self.protocols.values() if p.get("parameters"))
        self.stat_config_card = APGICard(stats_frame, "Configurable", str(configurable_count))
        self.stat_config_card.grid(row=0, column=1, padx=(0, 10), pady=(0, 10), sticky="nsew")

        self.stat_ready_card = APGICard(stats_frame, "Status", "Ready")
        self.stat_ready_card.grid(row=0, column=2, pady=(0, 10), sticky="nsew")

    def _setup_parameters_tab(self, parent_frame):
        """Setup the parameters configuration tab."""
        parent_frame.columnconfigure(0, weight=1)
        parent_frame.rowconfigure(1, weight=1)

        selector_card = ttk.LabelFrame(
            parent_frame,
            text="SCRIPT SELECTION",
            padding=15,
            style="Metric.TLabelframe",
        )
        selector_card.grid(row=0, column=0, sticky="we", pady=(0, 15))

        selector_inner = ttk.Frame(selector_card)
        selector_inner.pack(fill="x")
        ttk.Label(selector_inner, text="Configure parameters for:").pack(side=tk.LEFT)
        self.protocol_selector = ttk.Combobox(
            selector_inner,
            values=list(self.protocols.keys()),
            state="readonly",
            width=40,
        )
        self.protocol_selector.pack(side=tk.LEFT, padx=(10, 0))
        self.protocol_selector.bind("<<ComboboxSelected>>", self.on_protocol_selected)

        params_card = ttk.LabelFrame(
            parent_frame,
            text="PARAMETER CONFIGURATION",
            padding=15,
            style="Metric.TLabelframe",
        )
        params_card.grid(row=1, column=0, sticky="nsew")

        self.params_canvas = tk.Canvas(params_card, background=COLORS["surface"])
        self.params_scrollbar = ttk.Scrollbar(params_card, orient="vertical", command=self.params_canvas.yview)
        self.params_scrollable_frame = ttk.Frame(self.params_canvas)
        self.params_scrollable_frame.bind(
            "<Configure>",
            lambda e: self.params_canvas.configure(scrollregion=self.params_canvas.bbox("all")),
        )
        self.params_canvas.create_window((0, 0), window=self.params_scrollable_frame, anchor="nw")
        self.params_canvas.configure(yscrollcommand=self.params_scrollbar.set)
        self.params_canvas.pack(side="left", fill="both", expand=True)
        self.params_scrollbar.pack(side="right", fill="y")

        control_frame = ttk.Frame(parent_frame)
        control_frame.grid(row=2, column=0, sticky="we", pady=(10, 0))
        APGIButtons.standard(control_frame, "Load Defaults", self.load_default_parameters).pack(
            side=tk.LEFT, padx=(0, 10)
        )
        APGIButtons.standard(control_frame, "Save Parameters", self.save_parameters).pack(side=tk.LEFT)
        self._show_empty_params_state()

    def _show_empty_params_state(self):
        """Show empty state for parameters tab."""
        for widget in self.params_scrollable_frame.winfo_children():
            widget.destroy()
        create_empty_state(
            self.params_scrollable_frame,
            "Select a script from the dropdown above to view configurable parameters",
        )

    def _create_console(self):
        """Create bottom console (log output)."""
        console_frame = ttk.LabelFrame(
            self.root,
            text="INSTRUMENT CONSOLE - Real-time Data Stream",
            padding=10,
            style="Metric.TLabelframe",
        )
        console_frame.grid(row=2, column=0, columnspan=2, sticky="nsew")

        toolbar = ttk.Frame(console_frame)
        toolbar.pack(fill="x", pady=(0, 5))

        self.console_status = ttk.Label(
            toolbar,
            text="Idle",
            foreground=COLORS["text_secondary"],
            font=(FONTS["monospace"], 9),
        )
        self.console_status.pack(side=tk.LEFT)

        APGIButtons.standard(toolbar, "Clear Console", self.clear_console).pack(side=tk.RIGHT, padx=(5, 0))
        self.stop_btn = APGIButtons.danger(toolbar, "Stop", self.stop_protocol)
        self.stop_btn.pack(side=tk.RIGHT)
        self.stop_btn.config(state=tk.DISABLED)

        console_container = ttk.Frame(console_frame)
        console_container.pack(fill="both", expand=True)

        self.output_console = scrolledtext.ScrolledText(
            console_container,
            height=10,
            font=(FONTS["monospace"], 10),
            background=COLORS["surface"],
            foreground=COLORS["text_primary"],
            insertbackground=COLORS["primary"],
            relief="solid",
            borderwidth=1,
        )
        self.output_console.pack(fill="both", expand=True)

        progress_frame = ttk.Frame(console_frame)
        progress_frame.pack(fill="x", pady=(5, 0))
        ttk.Label(progress_frame, text="Progress:").pack(side=tk.LEFT)
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(
            progress_frame,
            variable=self.progress_var,
            maximum=100.0,
            mode="determinate",
            length=400,
        )
        self.progress_bar.pack(side=tk.LEFT, padx=(10, 0), fill="x", expand=True)
        self.progress_label = ttk.Label(progress_frame, text="0%", font=(FONTS["monospace"], 9))
        self.progress_label.pack(side=tk.LEFT, padx=(5, 0))

    # ── Protocol Selection and Parameter Management ───────────────────────────

    def select_protocol(self, protocol_name, protocol_info):
        """Select a protocol for running."""
        self.selected_protocol = protocol_name
        self.selected_protocol_label.config(text=f"[OK] {protocol_name}", foreground=COLORS["success"])
        self.selected_protocol_desc.config(text=protocol_info["description"])
        self.run_selected_button.config(state=tk.NORMAL)
        self.stat_ready_card.lbl_value.config(text="Selected")
        self.protocol_selector.set(protocol_name)
        self.display_protocol_parameters(protocol_name)
        self.log_message(f"Selected protocol: {protocol_name}")
        self.log_message(f"  Description: {protocol_info['description']}")

    def on_protocol_selected(self, event):
        """Handle protocol selection for parameter configuration."""
        selected = self.protocol_selector.get()
        if selected:
            self.display_protocol_parameters(selected)

    def display_protocol_parameters(self, protocol_name):
        """Display parameter controls for the selected protocol."""
        for widget in self.params_scrollable_frame.winfo_children():
            widget.destroy()

        protocol_info = self.protocols.get(protocol_name)
        if not protocol_info or "parameters" not in protocol_info:
            ttk.Label(
                self.params_scrollable_frame,
                text="No configurable parameters for this protocol",
                foreground=COLORS["text_secondary"],
            ).pack(pady=20)
            return

        row = 0
        self.parameter_widgets = {}

        ttk.Label(
            self.params_scrollable_frame,
            text=f"Parameters for {protocol_name}",
            font=(FONTS["primary"], 11, "bold"),
        ).grid(row=row, column=0, columnspan=3, sticky=tk.W, pady=(0, 15))
        row += 1

        for param_name, param_config in protocol_info["parameters"].items():
            label_text = param_name.replace("_", " ").title()
            ttk.Label(
                self.params_scrollable_frame,
                text=f"{label_text}:",
                font=(FONTS["monospace"], 10),
            ).grid(row=row, column=0, sticky=tk.W, padx=(0, 15), pady=5)

            var: Union[tk.DoubleVar, tk.IntVar, tk.StringVar]
            if param_config["type"] == "float":
                var = tk.DoubleVar(value=param_config["default"])
                widget = tk.Spinbox(
                    self.params_scrollable_frame,
                    from_=param_config["min"],
                    to=param_config["max"],
                    increment=(param_config["max"] - param_config["min"]) / 100,
                    textvariable=var,
                    width=15,
                    font=(FONTS["monospace"], 10),
                    validate="key",
                    validatecommand=(
                        self.root.register(self._validate_spinbox_float),
                        "%P",
                        param_config["min"],
                        param_config["max"],
                    ),
                )
            elif param_config["type"] == "int":
                var = tk.IntVar(value=param_config["default"])
                widget = tk.Spinbox(
                    self.params_scrollable_frame,
                    from_=param_config["min"],
                    to=param_config["max"],
                    increment=1,
                    textvariable=var,
                    width=15,
                    font=(FONTS["monospace"], 10),
                    validate="key",
                    validatecommand=(
                        self.root.register(self._validate_spinbox_int),
                        "%P",
                        param_config["min"],
                        param_config["max"],
                    ),
                )
            else:
                var = tk.StringVar(value=param_config["default"])
                widget = ttk.Entry(
                    self.params_scrollable_frame,
                    textvariable=var,
                    width=17,
                    font=(FONTS["monospace"], 10),
                )

            widget.grid(row=row, column=1, sticky="we", pady=5)
            ttk.Label(
                self.params_scrollable_frame,
                text=param_config.get("description", ""),
                foreground=COLORS["text_secondary"],
                font=(FONTS["primary"], 9),
                wraplength=300,
            ).grid(row=row, column=2, sticky="w", padx=(10, 0), pady=5)

            self.parameter_widgets[param_name] = {"var": var, "widget": widget}
            row += 1

        self.params_scrollable_frame.columnconfigure(1, weight=0)
        self.params_scrollable_frame.columnconfigure(2, weight=1)

    def load_default_parameters(self):
        """Load default parameter values."""
        for protocol_name, protocol_info in self.protocols.items():
            if "parameters" in protocol_info:
                self.parameter_values[protocol_name] = {}
                for param_name, param_config in protocol_info["parameters"].items():
                    self.parameter_values[protocol_name][param_name] = param_config["default"]
        self.log_message("Default parameters loaded for all scripts")

    def save_parameters(self):
        """Save current parameter values with validation."""
        selected = self.protocol_selector.get()
        if not selected:
            messagebox.showwarning("No Selection", "Please select a protocol from the dropdown first.")
            return

        if hasattr(self, "parameter_widgets") and self.parameter_widgets:
            for param_name, widget_info in self.parameter_widgets.items():
                try:
                    value = widget_info["var"].get()
                    self.parameter_values[selected][param_name] = value
                except Exception as e:
                    messagebox.showerror("Update Error", f"Error updating {param_name}: {e}")
                    return

        validation_errors = []
        protocol_info = self.protocols[selected]
        if "parameters" in protocol_info:
            for param_name, param_config in protocol_info["parameters"].items():
                current_value = self.parameter_values[selected].get(param_name)
                if param_config["type"] == "float":
                    try:
                        value = float(current_value)
                        if value < param_config["min"] or value > param_config["max"]:
                            validation_errors.append(
                                f"{param_name}: {value} is out of range [{param_config['min']}, {param_config['max']}]"
                            )
                    except (ValueError, TypeError):
                        validation_errors.append(f"{param_name}: Invalid float value '{current_value}'")
                elif param_config["type"] == "int":
                    try:
                        value = int(current_value)
                        if value < param_config["min"] or value > param_config["max"]:
                            validation_errors.append(
                                f"{param_name}: {value} is out of range [{param_config['min']}, {param_config['max']}]"
                            )
                    except (ValueError, TypeError):
                        validation_errors.append(f"{param_name}: Invalid integer value '{current_value}'")
                elif param_config["type"] == "str":
                    if param_name == "surprise_range":
                        try:
                            value_list = json.loads(current_value)
                            if not isinstance(value_list, list) or len(value_list) != 2:
                                validation_errors.append(f"{param_name}: Must be in format [min, max]")
                        except (json.JSONDecodeError, TypeError):
                            validation_errors.append(f"{param_name}: Invalid range format '{current_value}'")

        if validation_errors:
            messagebox.showerror(
                "Validation Errors",
                "Please fix the following errors:\n\n" + "\n".join(validation_errors),
            )
            return

        try:
            config_dir = _PROJECT_ROOT / "config"
            config_dir.mkdir(parents=True, exist_ok=True)
            config_file = config_dir / f"{selected.lower().replace(' ', '_')}_params.json"
            with open(config_file, "w", encoding="utf-8") as f:
                json.dump(self.parameter_values[selected], f, indent=2)
            messagebox.showinfo("Success", f"Parameters saved to {config_file}")
            self.log_message(f"Parameters saved for {selected}")
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save parameters: {e}")
            self.log_message(f"Error saving parameters: {e}")

    def refresh_parameter_list(self):
        """Refresh the parameter display for the currently selected protocol."""
        selected = self.protocol_selector.get()
        if selected:
            self.display_protocol_parameters(selected)

    # ── Protocol Execution ───────────────────────────────────────────────────

    def run_all_protocols(self):
        """Run all protocols sequentially with default parameters."""
        import platform

        protocol_count = len(self.protocols)
        if not messagebox.askyesno(
            "Confirm Run All",
            f"This will execute all {protocol_count} theory scripts sequentially.\n\n"
            "This may take a significant amount of time.\n\nContinue?",
        ):
            return

        self.root.update()
        self.console_status.config(text="Running", foreground=COLORS["primary"])
        self.system_status_label.config(text="Processing", foreground=COLORS["primary"])
        self.stat_ready_card.lbl_value.config(text="Running All")

        is_macos = platform.system() == "Darwin"

        if is_macos:
            self.stop_event.clear()
            self.run_all_button.config(state=tk.DISABLED)
            self.stop_btn.config(state=tk.NORMAL)
            self.set_status("Running all protocols...")
            total = len(self.protocols)
            for idx, (protocol_name, protocol_info) in enumerate(self.protocols.items(), 1):
                if self.stop_event.is_set():
                    self.log_message("=== Run All stopped by user ===")
                    break
                self.log_message(f"\n{'=' * 60}")
                self.log_message(f"Running {protocol_name} ({idx}/{total})")
                self.log_message(f"{'=' * 60}")
                progress = (idx / total) * 100
                self.progress_var.set(progress)
                self.progress_label.config(text=f"{progress:.0f}%")
                self.root.update()
                protocol_info_with_params = protocol_info.copy()
                protocol_info_with_params["configured_params"] = {}
                self._run_single_protocol(protocol_info_with_params)
            self.log_message(f"\n{'=' * 60}")
            self.log_message("All protocols completed!")
            self.log_message(f"{'=' * 60}")
            self.set_status("Ready")
            self.run_all_button.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)
            self.console_status.config(text="Idle", foreground=COLORS["text_secondary"])
            self.system_status_label.config(text="[OK] Ready", foreground=COLORS["success"])
            self.stat_ready_card.lbl_value.config(text="Ready")
            self.progress_var.set(0)
            self.progress_label.config(text="0%")
            return

        def run_all_thread():
            total = len(self.protocols)
            for idx, (protocol_name, protocol_info) in enumerate(self.protocols.items(), 1):
                if self.stop_event.is_set():
                    self.log_message("=== Run All stopped by user ===")
                    break
                self.log_message(f"\n{'=' * 60}")
                self.log_message(f"Running {protocol_name} ({idx}/{total})")
                self.log_message(f"{'=' * 60}")
                progress = (idx / total) * 100
                self._schedule_ui(0, lambda p=progress: self.progress_var.set(p))
                self._schedule_ui(0, lambda p=progress: self.progress_label.config(text=f"{p:.0f}%"))
                protocol_info_with_params = protocol_info.copy()
                protocol_info_with_params["configured_params"] = {}
                self._run_single_protocol(protocol_info_with_params)
            self.log_message(f"\n{'=' * 60}")
            self.log_message("All protocols completed!")
            self.log_message(f"{'=' * 60}")
            self.set_status("Ready")
            self._schedule_ui(0, lambda: self.run_all_button.config(state=tk.NORMAL))
            self._schedule_ui(0, lambda: self.stop_btn.config(state=tk.DISABLED))
            self._schedule_ui(
                0,
                lambda: self.console_status.config(text="Idle", foreground=COLORS["text_secondary"]),
            )
            self._schedule_ui(
                0,
                lambda: self.system_status_label.config(text="[OK] Ready", foreground=COLORS["success"]),
            )
            self._schedule_ui(0, lambda: self.stat_ready_card.lbl_value.config(text="Ready"))
            self._schedule_ui(0, lambda: self.progress_var.set(0))
            self._schedule_ui(0, lambda: self.progress_label.config(text="0%"))

        self.stop_event.clear()
        self.run_all_button.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.set_status("Running all protocols...")
        thread = threading.Thread(target=run_all_thread)
        thread.daemon = True
        thread.start()

    def _run_single_protocol(self, protocol_info):
        """Run a single protocol synchronously (for use in run_all)."""
        try:
            project_root = str(_PROJECT_ROOT)
            if project_root not in sys.path:
                sys.path.insert(0, project_root)

            file_path = protocol_info.get("file_path")
            if not file_path or not os.path.exists(file_path):
                self.log_message(f"Error: Script file not found: {file_path}")
                return {"status": "ERROR", "message": "Script file not found"}

            _mod_key = protocol_info.get("module_name", protocol_info["file"].replace(".py", ""))
            _fp = Path(file_path)
            if _verify_protocol is not None and not _verify_protocol(_fp, "Theory"):
                self.log_message(f"Security: {_fp.name} failed manifest check — not loaded.")
                return {
                    "status": "ERROR",
                    "message": f"Protocol {_fp.name} not in manifest or hash mismatch",
                }
            spec = importlib.util.spec_from_file_location(_mod_key, file_path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[_mod_key] = module
            try:
                spec.loader.exec_module(module)
            finally:
                sys.modules.pop(_mod_key, None)

            configured_params = protocol_info.get("configured_params", {})
            exec_info = protocol_info.get("execution_info", {})
            exec_type = exec_info.get("type", "exec_module")
            result = {}

            if exec_type == "module_function":
                func_name = exec_info.get("function", "main")
                run_func = getattr(module, func_name, None)
                if run_func:
                    self.log_message(f"  Running {func_name}()...")
                    try:
                        result = run_func(**configured_params)
                    except TypeError as e:
                        if "required positional argument" in str(e):
                            self.log_message(f"  Function {func_name} requires specific arguments - skipping")
                            result = {
                                "status": "SKIPPED",
                                "message": f"Function {func_name} requires data arguments",
                            }
                        else:
                            try:
                                result = run_func()
                            except Exception as e2:
                                self.log_message(f"  ERROR calling {func_name}: {str(e2)}")
                                result = {
                                    "status": "ERROR",
                                    "message": f"Function {func_name} failed: {str(e2)}",
                                }
                    except Exception as e:
                        self.log_message(f"  ERROR calling {func_name}: {str(e)}")
                        result = {
                            "status": "ERROR",
                            "message": f"Function {func_name} failed: {str(e)}",
                        }
                else:
                    self.log_message(f"  Function {func_name} not found")
                    result = {
                        "status": "ERROR",
                        "message": f"Function {func_name} not found",
                    }

            elif exec_type == "class_method":
                class_name = exec_info.get("class")
                method_name = exec_info.get("method", "run_validation")
                if class_name:
                    cls = getattr(module, class_name)
                    self.log_message(f"  Instantiating {class_name}...")
                    try:
                        instance = cls(**configured_params)
                    except (TypeError, ValueError):
                        instance = cls()
                    method = getattr(instance, method_name)
                    self.log_message(f"  Calling {method_name}()...")
                    result = method()
                else:
                    result = {"status": "ERROR", "message": "No class specified"}

            else:
                self.log_message("  Executing module...")
                result = {
                    "status": "Executed",
                    "module": protocol_info.get("module_name"),
                }

            self.log_message("  Script completed successfully")
            return result

        except Exception as e:
            self.log_message(f"  ERROR: {str(e)}")
            logger.error(f"Error in {protocol_info.get('file', 'unknown')}: {e}")
            return {"status": "ERROR", "message": str(e)}

    def run_selected_protocol(self):
        """Run the currently selected protocol with configured parameters."""
        if not self.selected_protocol:
            messagebox.showwarning("Warning", "No protocol selected")
            return

        protocol_info = self.protocols[self.selected_protocol]
        params = {}
        if hasattr(self, "parameter_widgets"):
            for param_name, widget_info in self.parameter_widgets.items():
                try:
                    value = widget_info["var"].get()
                    params[param_name] = value
                except Exception as e:
                    logger.warning(
                        f"Could not read parameter widget '{param_name}': {e}",
                        exc_info=True,
                    )

        protocol_info_with_params = protocol_info.copy()
        protocol_info_with_params["configured_params"] = params
        self.run_protocol(protocol_info_with_params)

    # ── Core Protocol Execution ───────────────────────────────────────────────

    def run_protocol(self, protocol_info):
        """Run selected protocol — on macOS run synchronously to avoid threading issues."""
        import platform

        is_macos = platform.system() == "Darwin"

        def protocol_execution():
            try:
                self.set_status(f"Running {protocol_info['file']}...")
                self.log_message(f"=== Running {protocol_info['file']} ===")

                project_root = str(_PROJECT_ROOT)
                if project_root not in sys.path:
                    sys.path.insert(0, project_root)

                file_path = protocol_info.get("file_path")
                if not file_path or not os.path.exists(file_path):
                    file_path = str(_PROJECT_ROOT / "Theory" / protocol_info["file"])

                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"Script file not found: {file_path}")

                _mod_key = protocol_info.get("module_name", protocol_info["file"].replace(".py", ""))
                _fp2 = Path(file_path)
                if _verify_protocol is not None and not _verify_protocol(_fp2, "Theory"):
                    raise SecurityError(f"Protocol {_fp2.name} failed manifest integrity check")
                spec = importlib.util.spec_from_file_location(_mod_key, file_path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[_mod_key] = module
                try:
                    spec.loader.exec_module(module)
                finally:
                    sys.modules.pop(_mod_key, None)
                self.module = module

                configured_params = protocol_info.get("configured_params", {})
                exec_info = protocol_info.get("execution_info", {})

                validated_params: dict[str, int | float] = {}
                for key, value in configured_params.items():
                    try:
                        num_value = float(value)
                        if "dim" in key or "n_" in key:
                            if num_value <= 0 or num_value != int(num_value):
                                raise ValueError(f"{key} must be a positive integer")
                            validated_params[key] = int(num_value)
                        elif "lr" in key:
                            if num_value <= 0 or num_value > 1.0:
                                raise ValueError(f"{key} must be between 0 and 1")
                            validated_params[key] = num_value
                        else:
                            validated_params[key] = num_value
                    except (ValueError, TypeError) as e:
                        self.log_message(f"Warning: Invalid value for {key}: {value}. Error: {e}. Using default.")

                exec_type = exec_info.get("type", "exec_module")

                if exec_type == "module_function":
                    func_name = exec_info.get("function", "main")
                    run_func = getattr(module, func_name, None)
                    if run_func:
                        self.log_message(f"Running module function: {func_name}()")
                        try:
                            results = run_func(**validated_params)
                        except TypeError:
                            results = run_func()
                    else:
                        raise AttributeError(f"Function {func_name} not found in module")

                elif exec_type == "class_method":
                    class_name = exec_info.get("class")
                    method_name = exec_info.get("method", "run_validation")
                    if not class_name:
                        raise ValueError("No class specified for class_method execution")
                    cls = getattr(module, class_name)
                    self.log_message(f"Instantiating {class_name}...")
                    try:
                        instance = cls(**validated_params)
                    except (TypeError, ValueError):
                        instance = cls()
                        if validated_params:
                            self.log_message("Using default parameters (custom params not supported)")
                    method = getattr(instance, method_name)
                    self.log_message(f"Calling {class_name}.{method_name}()...")
                    results = method()

                else:
                    self.log_message("Executing module-level code...")
                    results = {
                        "status": "Module executed",
                        "module": protocol_info.get("module_name"),
                    }

                self._save_results(results, protocol_info["file"])
                self.log_message("=== Script completed successfully ===")
                self.set_status("Ready")

                if is_macos:
                    self.stop_btn.config(state=tk.DISABLED)
                    self.console_status.config(text="Idle", foreground=COLORS["text_secondary"])
                    self.stat_ready_card.lbl_value.config(text="Ready")
                else:
                    self._schedule_ui(0, lambda: self.stop_btn.config(state=tk.DISABLED))
                    self._schedule_ui(
                        0,
                        lambda: self.console_status.config(text="Idle", foreground=COLORS["text_secondary"]),
                    )
                    self._schedule_ui(0, lambda: self.stat_ready_card.lbl_value.config(text="Ready"))

            except (
                ImportError,
                ModuleNotFoundError,
                AttributeError,
                RuntimeError,
                ValueError,
                KeyError,
                TypeError,
            ) as e:
                error_msg = f"Error running {protocol_info['file']}: {str(e)}"
                logger.warning(error_msg)
                if is_macos:
                    messagebox.showerror("Error", error_msg)
                    self.stop_btn.config(state=tk.DISABLED)
                    self.console_status.config(text="[X] Error", foreground=COLORS["alert"])
                else:
                    self._schedule_ui(0, lambda: messagebox.showerror("Error", error_msg))
                    self._schedule_ui(0, lambda: self.stop_btn.config(state=tk.DISABLED))
                    self._schedule_ui(
                        0,
                        lambda: self.console_status.config(text="[X] Error", foreground=COLORS["alert"]),
                    )
                self.set_status("Error")
            except (Exception, SystemExit) as e:
                logger.error(f"Unexpected error in {protocol_info['file']}: {str(e)}")
                error_message = f"Unexpected error: {str(e)}"
                if is_macos:
                    messagebox.showerror("Error", error_message)
                    self.stop_btn.config(state=tk.DISABLED)
                    self.console_status.config(text="[X] Error", foreground=COLORS["alert"])
                else:
                    self._schedule_ui(0, lambda: messagebox.showerror("Error", error_message))
                    self._schedule_ui(0, lambda: self.stop_btn.config(state=tk.DISABLED))
                    self._schedule_ui(
                        0,
                        lambda: self.console_status.config(text="[X] Error", foreground=COLORS["alert"]),
                    )
                self.set_status("Error")

        if is_macos:
            self.stop_event.clear()
            self.stop_btn.config(state=tk.NORMAL)
            self.console_status.config(text="Running", foreground=COLORS["primary"])
            self.stat_ready_card.lbl_value.config(text="Running")
            protocol_execution()
        else:
            self.stop_event.clear()
            self.running_thread = None
            thread = threading.Thread(target=protocol_execution)
            thread.daemon = True
            self.running_thread = thread
            self.stop_btn.config(state=tk.NORMAL)
            self._schedule_ui(
                0,
                lambda: self.console_status.config(text="Running", foreground=COLORS["primary"]),
            )
            self._schedule_ui(0, lambda: self.stat_ready_card.lbl_value.config(text="Running"))
            thread.start()

    # ── Specialized Handlers ──────────────────────────────────────────────────

    def _handle_framework_aggregator(self, module):
        """Handle FP_ALL_Aggregator: collect saved result files and run aggregation."""
        validation_dir = _PROJECT_ROOT / "validation_results"
        result_files = [str(f) for f in sorted(validation_dir.glob("*.json"))] if validation_dir.exists() else []
        self.log_message(f"Framework Aggregator: found {len(result_files)} result file(s) in {validation_dir}")

        run_fn = getattr(module, "run_framework_falsification", None)
        if run_fn is None:
            aggregator_cls = getattr(module, "FalsificationAggregator")
            agg = aggregator_cls()
            result = (
                agg.run_full_analysis(result_files)
                if result_files
                else {
                    "status": "NO_RESULTS",
                    "message": "No previous validation results found. Run individual protocols first.",
                }
            )
        else:
            result = (
                run_fn(result_files)
                if result_files
                else {
                    "status": "NO_RESULTS",
                    "message": "No previous validation results found. Run individual protocols first.",
                }
            )

        self.log_message(f"Framework Aggregator completed: {result.get('status', 'UNKNOWN')}")
        return result

    def _handle_network_comparison(self, cls, params):
        """Handle NetworkComparisonExperiment with configured parameters."""
        config = {
            "extero_dim": params.get("extero_dim", 32),
            "intero_dim": params.get("intero_dim", 16),
            "action_dim": params.get("action_dim", 4),
            "context_dim": params.get("context_dim", 8),
            "n_episodes": params.get("n_episodes", 50),
        }
        instance = cls(config)
        result = instance.run_full_experiment()
        self.log_message("Network Comparison Experiment completed")
        self.log_message(f"Results: {type(result)}")
        return result

    def _handle_apgi_agent(self, cls, module, params):
        """Run the full falsification protocol for APGI agent with configured parameters."""
        try:
            run_func = getattr(module, "run_falsification", None)
            if run_func:
                result = run_func()
                self.log_message(f"APGI Agent falsification completed: {result}")
                return result
            else:
                config = {
                    "lr_extero": params.get("lr_extero", 0.01),
                    "lr_intero": params.get("lr_intero", 0.01),
                    "lr_precision": params.get("lr_precision", 0.05),
                    "lr_somatic": params.get("lr_somatic", 0.1),
                    "n_actions": params.get("n_actions", 4),
                    "theta_init": params.get("theta_init", 0.5),
                    "theta_baseline": params.get("theta_baseline", 0.5),
                    "alpha": params.get("alpha", 8.0),
                    "tau_S": params.get("tau_S", 0.3),
                    "tau_theta": params.get("tau_theta", 10.0),
                    "eta_theta": params.get("eta_theta", 0.01),
                    "beta": params.get("beta", 1.2),
                    "rho": params.get("rho", 0.7),
                }
                _ = cls(config)
                self.log_message("APGI Agent created successfully (fallback)")
                self.log_message(f"Agent config: {config}")
                return {
                    "result": {"config": config},
                    "type": "APGIActiveInferenceAgent",
                }
        except Exception as e:
            self.log_message(f"Error in APGI agent protocol: {str(e)}")
            raise

    def _handle_iowa_gambling(self, cls, module, params):
        """Run the full falsification protocol for Iowa Gambling Task with configured parameters."""
        try:
            run_func = getattr(module, "run_falsification", None)
            if run_func:
                result = run_func()
                self.log_message(f"Iowa Gambling Task falsification completed: {result}")
                return result
            else:
                n_trials = params.get("n_trials", 100)
                env = cls(n_trials=n_trials)
                self.log_message("Iowa Gambling Task Environment created (fallback)")
                n_demo_trials = min(5, n_trials)
                total_reward = 0
                for trial in range(n_demo_trials):
                    action = 0
                    reward, intero_cost, obs, done = env.step(action)
                    total_reward += reward
                    self.log_message(
                        f"Trial {trial + 1}: Action={action}, Reward={reward:.2f}, InteroCost={intero_cost:.2f}"
                    )
                self.log_message(f"Demo completed. Total reward: {total_reward:.2f}")
                return {
                    "total_reward": total_reward,
                    "type": "IowaGamblingTaskEnvironment",
                }
        except Exception as e:
            self.log_message(f"Error in Iowa Gambling protocol: {str(e)}")
            raise

    def _handle_run_full_experiment(self, cls, params):
        """Handle protocols with run_full_experiment method using configured parameters."""
        result = {}
        try:
            try:
                instance = cls(**params)
            except (TypeError, ValueError) as e:
                logger.warning(f"Parameter mismatch for {cls.__name__}: {e}")
                instance = cls()
                self.log_message("Warning: Could not apply configured parameters, using defaults")
            except Exception as e:
                logger.warning(f"Unexpected error in application: {e}")
                instance = cls()
                self.log_message("Warning: Could not apply configured parameters, using defaults")
            result = instance.run_full_experiment()
            self.log_message(f"Experiment completed: {type(result)}")
        except ValueError as ve:
            if "broadcast" in str(ve):
                self.log_message("Broadcasting error in Script-3 - this is expected due to observation size mismatches")
                self.log_message("Script-3 needs observation size alignment")
            else:
                raise
        return result

    def _handle_phase_transition(self, cls, module, params):
        """Handle phase transition analysis with configured parameters."""
        surprise_system = module.SurpriseIgnitionSystem()
        for param_name, value in params.items():
            if hasattr(surprise_system, param_name):
                try:
                    setattr(surprise_system, param_name, value)
                except (AttributeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "Failed to set %s on SurpriseIgnitionSystem: %s",
                        param_name,
                        exc,
                    )
        instance = cls(surprise_system)
        result = instance.run_phase_transition_analysis()
        self.log_message(f"Phase transition analysis completed: {type(result)}")
        return result

    def _handle_evolution(self, cls, params):
        """Handle evolutionary protocols with configured parameters."""
        result = None
        try:
            config = {
                "population_size": params.get("population_size", 50),
                "n_generations": params.get("n_generations", 100),
                "mutation_rate": params.get("mutation_rate", 0.1),
                "selection_pressure": params.get("selection_pressure", 2.0),
            }
            instance = cls(stop_event=self.stop_event, **config)
            self.log_message("Starting evolutionary simulation (this may take time)...")
            result = instance.run_evolution()
            self.log_message(f"Evolution completed: {type(result)}")
        except KeyboardInterrupt:
            self.log_message("Evolution interrupted by user")
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError) as e:
            self.log_message(f"Error in evolution: {str(e)}")
            self.log_message("EvolutionaryAPGIEmergence instance creation failed")
        return result

    def _handle_default(self, cls, module, params):
        """Handle default protocol execution with configured parameters."""
        try:
            instance = cls(**params)
            self.log_message(f"Created {cls.__name__} instance with parameters")
        except TypeError:
            instance = cls()
            self.log_message("Warning: Could not apply configured parameters, using defaults")
        self.log_message(f"Attempting to run {cls.__name__}...")
        if hasattr(instance, "run_validation"):
            return instance.run_validation()
        elif hasattr(module, "run_validation"):
            return module.run_validation()
        elif hasattr(instance, "run_falsification"):
            return instance.run_falsification()
        else:
            self.log_message(f"No standard run method found for {cls.__name__}")
            return {"status": "Completed (No Test)", "instance": str(instance)}

    # ── Utilities ─────────────────────────────────────────────────────────────

    def _save_results(self, results, protocol_file):
        """Save validation results to a JSON file."""
        try:
            validation_dir = _PROJECT_ROOT / "validation_results"
            validation_dir.mkdir(parents=True, exist_ok=True)
            unique_id = str(uuid.uuid4())[:8]
            filename = f"validation_results_{unique_id}.json"
            filepath = validation_dir / filename

            named_predictions = {}
            if isinstance(results, dict):
                if "named_predictions" in results:
                    named_predictions = results["named_predictions"]
                elif "results" in results and isinstance(results["results"], dict):
                    if "named_predictions" in results["results"]:
                        named_predictions = results["results"]["named_predictions"]

            bic_values = {}
            if isinstance(results, dict):
                if "bic_values" in results:
                    bic_values = results["bic_values"]
                elif "model_comparison" in results:
                    mc = results["model_comparison"]
                    if isinstance(mc, dict) and "apgi" in mc:
                        bic_values = {"IGT": mc}

            results_with_metadata = {
                "metadata": {
                    "protocol_file": protocol_file,
                    "timestamp": datetime.now().isoformat(),
                    "id": unique_id,
                },
                "named_predictions": named_predictions,
                "bic_values": bic_values,
                "results": results,
            }
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(results_with_metadata, f, indent=2, default=str)
            self.log_message(f"Results saved to {filepath}")
        except Exception as e:
            self.log_message(f"Error saving results: {e}")

    def _validate_spinbox_float(self, value, min_val, max_val):
        if value == "":
            return True
        try:
            val = float(value)
            return float(min_val) <= val <= float(max_val)
        except ValueError:
            return False

    def _validate_spinbox_int(self, value, min_val, max_val):
        if value == "":
            return True
        try:
            val = int(float(value))
            return int(min_val) <= val <= int(max_val)
        except ValueError:
            return False

    def create_tooltip(self, widget, text):
        """Create tooltip for widget (macOS thread-safe)."""

        def on_enter(event):
            def show_tooltip():
                try:
                    tooltip = tk.Toplevel()
                    tooltip.wm_overrideredirect(True)
                    tooltip.wm_geometry(f"+{event.x_root + 10}+{event.y_root + 10}")
                    tk.Label(
                        tooltip,
                        text=text,
                        background=COLORS["soft_gray"],
                        relief=tk.SOLID,
                        borderwidth=1,
                        font=(FONTS["primary"], 9),
                        foreground=COLORS["text_primary"],
                    ).pack()
                    widget.tooltip = tooltip
                except tk.TclError as exc:
                    logger.debug("Failed to show tooltip: %s", exc)

            self._schedule_ui(0, show_tooltip)

        def on_leave(event):
            def hide_tooltip():
                if hasattr(widget, "tooltip"):
                    try:
                        widget.tooltip.destroy()
                        del widget.tooltip
                    except tk.TclError as exc:
                        logger.debug("Failed to hide tooltip: %s", exc)

            self._schedule_ui(0, hide_tooltip)

        widget.bind("<Enter>", on_enter)
        widget.bind("<Leave>", on_leave)

    def clear_console(self):
        """Clear the console output."""
        if hasattr(self, "output_console"):
            self.output_console.delete(1.0, tk.END)

    def _setup_tab_order(self) -> None:
        """Configure tab order for consistent keyboard navigation."""
        self._tab_widgets: List[tk.Widget] = []
        for attr in (
            "protocol_selector",
            "run_all_button",
            "stop_btn",
            "output_console",
        ):
            widget = getattr(self, attr, None)
            if widget is not None:
                self._tab_widgets.append(widget)
        for i, widget in enumerate(self._tab_widgets):
            next_widget = self._tab_widgets[(i + 1) % len(self._tab_widgets)]
            try:
                widget.bind("<Tab>", lambda e, nw=next_widget: (nw.focus_set(), "break")[1])  # type: ignore[misc]
            except Exception as e:
                logger.debug(f"Could not bind tab navigation to widget: {e}")

    def stop_protocol(self):
        """Stop the currently running protocol if any."""
        if self.stop_event:
            self.stop_event.set()
            self.log_message("Stop signal sent to protocol...")
            self.set_status("Stopping...")
            self.console_status.config(text="Stopping", foreground=COLORS["info"])

    def set_status(self, message):
        """Set status bar message (thread-safe)."""
        self._schedule_ui(
            0,
            lambda: self.system_status_label.config(text=message, foreground=COLORS["primary"]),
        )

    def log_message(self, message):
        """Add message to output console (thread-safe)."""

        def _update():
            self.output_console.insert(tk.END, message + "\n")
            self.output_console.see(tk.END)
            max_lines = 1000
            lines = self.output_console.get("1.0", tk.END).splitlines()
            if len(lines) > max_lines:
                self.output_console.delete("1.0", tk.END)
                self.output_console.insert(tk.END, "\n".join(lines[-max_lines:]) + "\n")

        self._schedule_ui(0, _update)
