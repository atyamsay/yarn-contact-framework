"""
gui.py
======
Handles all user interaction and display.

Responsibilities:
  - File browsing and selection
  - Parameter input (sub-nodes, d_min, algorithm selection)
  - Triggering analysis via callback to main.py
  - Displaying 3D/2D yarn plots with contact highlights
  - Displaying performance and comparison results
  - NEW: "Analyze All" button (full timestep sweep, selected algos only)
  - NEW: Playback (▶/⏸ + speed) that auto-advances the timestep slider
  - NEW: Time History window  — 2D plot, metric selectable on Y axis,
         one colored line per algorithm, vertical cursor synced to slider
  - NEW: Contact Matrix window — adaptive matrix of ONLY the touching
         nodes at the current timestep, synced to slider

What this module does NOT do:
  - Parse files  (→ io_handler.py)
  - Run algorithms  (→ algorithms.py)
  - Compute metrics  (→ analysis.py)
  - Any contact search logic

The GUI communicates with main.py exclusively through callbacks
(on_load_yarn, on_run, on_export, on_analyze_all) and the public
update_*() methods called by main.py.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np

try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
except ImportError as e:
    raise SystemExit(f"matplotlib not found: {e}")

# ── Colour palette ────────────────────────────────────────────────────────────
C = {
    'bg'     : '#0F172A',
    'panel'  : '#1E293B',
    'text'   : '#E2E8F0',
    'accent' : '#38BDF8',
    'muted'  : '#64748B',
    'y1'     : '#3B82F6',
    'y1s'    : '#1D4ED8',
    'y2'     : '#F97316',
    'y2s'    : '#C2410C',
    'contact': '#EF4444',
    'green'  : '#4ADE80',
    'yellow' : '#FBBF24',
    'red'    : '#F87171',
}
FN = ('Consolas', 9)
FL = ('Segoe UI', 9)
FT = ('Segoe UI', 10, 'bold')

ALGO_COLORS = {
    'Brute Force' : '#60A5FA',
    'Spatial Hash': '#34D399',
    'Capsule'     : '#FBBF24',
}
# Fallback colors for algorithms added later to the REGISTRY
EXTRA_COLORS = ['#F472B6', '#A78BFA', '#2DD4BF', '#FB923C', '#E879F9']

# Line styles for the Time History plot, assigned in drawing order.
# Identical results (e.g. Brute Force vs Spatial Hash) would otherwise
# eclipse each other completely — different styles + decreasing line
# width make overlapping lines visible as e.g. "dashed riding on solid".
LINE_STYLES = ['-', '--', '-.', ':']


def _algo_color(name, idx=0):
    """Color for an algorithm line — known names get their fixed color,
    new/unknown algorithms get one from the fallback palette."""
    return ALGO_COLORS.get(name, EXTRA_COLORS[idx % len(EXTRA_COLORS)])


# ── Time History window: Y-axis options ──────────────────────────────────────
# label shown in dropdown  →  (key in history dict, axis label)
HISTORY_METRICS = {
    'Number of contacts'    : ('n_contacts', 'Number of contacts'),
    'Max penetration (mm)'  : ('max_pen_mm', 'Max penetration [mm]'),
    'Avg penetration (mm)'  : ('avg_pen_mm', 'Avg penetration [mm]'),
    'Computation time (ms)' : ('time_ms',    'Computation time [ms]'),
    'Memory (KB)'           : ('memory_kb',  'Peak memory [KB]'),
}

# Playback speed → milliseconds between steps
PLAY_SPEEDS = {'1×': 100, '2×': 50, '5×': 20}


class ContactGUI:
    """
    Main application window.

    Parameters
    ----------
    root           : tk.Tk
    algo_names     : list[str]   algorithm names from REGISTRY (algorithms.py)
    on_load_yarn   : callable(idx, filepath)   called when user picks a file
    on_run         : callable(params_dict)     called when user clicks Run
    on_export      : callable(filepath)        called when user clicks Export
    on_analyze_all : callable(params_dict)     called when user clicks Analyze All
    """

    def __init__(self, root, algo_names, on_load_yarn, on_run, on_export,
                 on_analyze_all):
        self.root           = root
        self.algo_names     = algo_names
        self.on_load_yarn   = on_load_yarn
        self.on_run         = on_run
        self.on_export      = on_export
        self.on_analyze_all = on_analyze_all

        # Internal display state
        self.time_step      = tk.IntVar(value=0)
        self.max_steps      = 1
        self.plane_2d       = tk.StringVar(value='XY')
        self.aspect_equal   = False     # 2D plot: False = Fit, True = 1:1 true scale
        self.global_bounds  = {'x': (-0.1, 0.1), 'y': (-0.1, 0.1), 'z': (-0.1, 0.1)}
        self.n_subnodes     = tk.IntVar(value=300)
        self.d_min_mm       = tk.DoubleVar(value=0.370)
        self.algo_vars      = {n: tk.BooleanVar(value=True) for n in algo_names}

        # Current display data — set by update_*() methods
        self._splines   = [None, None]
        self._yarn_data = [None, None]
        self._results   = {}        # single-step results (Run Analysis)

        # History cache — set by update_history() after Analyze All
        self._history       = {}    # algo_name → per-timestep lists
        self._history_d_min = None

        # Playback state
        self._playing    = False
        self.play_speed  = tk.StringVar(value='1×')

        # Secondary windows (None = closed)
        self._hist_win    = None    # Time History window widgets
        self._matrix_win  = None    # Contact Matrix window widgets

        self.root.title("Yarn Contact Search Framework")
        self.root.configure(bg=C['bg'])
        self._build()

    # ── BUILD UI ─────────────────────────────────────────────────────────────

    def _build(self):
        self._build_toolbar()
        self._build_timebar()
        self._build_main()

    def _build_toolbar(self):
        bar = tk.Frame(self.root, bg=C['panel'], pady=5)
        bar.pack(side=tk.TOP, fill=tk.X, padx=4, pady=(4, 0))

        # File loading
        for i, col in enumerate(['#1D4ED8', '#C2410C']):
            tk.Button(bar, text=f"Load Yarn {i+1}",
                      command=lambda idx=i: self._browse_file(idx),
                      bg=col, fg='white', font=FL,
                      relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=3)

        self.file_labels = []
        for i in range(2):
            lbl = tk.Label(bar, text="(no file)", bg=C['panel'],
                           fg=C['muted'], font=('Consolas', 8))
            lbl.pack(side=tk.LEFT, padx=2)
            self.file_labels.append(lbl)

        _sep(bar)

        # Parameters
        tk.Label(bar, text="Sub-nodes:", bg=C['panel'],
                 fg=C['text'], font=FL).pack(side=tk.LEFT)
        tk.Spinbox(bar, from_=50, to=2000, increment=50,
                   textvariable=self.n_subnodes,
                   width=5, font=FL).pack(side=tk.LEFT, padx=2)

        tk.Label(bar, text="  d_min (mm):", bg=C['panel'],
                 fg=C['text'], font=FL).pack(side=tk.LEFT)
        tk.Spinbox(bar, from_=0.010, to=10.0, increment=0.050,
                   format="%.3f", textvariable=self.d_min_mm,
                   width=6, font=FL).pack(side=tk.LEFT, padx=2)

        _sep(bar)

        # Algorithm checkboxes
        tk.Label(bar, text="Algorithms:", bg=C['panel'],
                 fg=C['text'], font=FL).pack(side=tk.LEFT, padx=(0, 4))
        for name in self.algo_names:
            tk.Checkbutton(bar, text=name,
                           variable=self.algo_vars[name],
                           bg=C['panel'],
                           fg=_algo_color(name),
                           selectcolor=C['bg'],
                           activebackground=C['panel'],
                           font=FL).pack(side=tk.LEFT, padx=2)

        _sep(bar)

        tk.Button(bar, text="▶  Run Analysis",
                  command=self._on_run_clicked,
                  bg='#059669', fg='white',
                  font=('Segoe UI', 9, 'bold'),
                  relief=tk.FLAT, padx=10).pack(side=tk.LEFT, padx=4)

        tk.Button(bar, text="⚡ Analyze All",
                  command=self._on_analyze_all_clicked,
                  bg='#7C3AED', fg='white',
                  font=('Segoe UI', 9, 'bold'),
                  relief=tk.FLAT, padx=10).pack(side=tk.LEFT, padx=4)

        tk.Button(bar, text="Export CSV",
                  command=self._on_export_clicked,
                  bg=C['panel'], fg=C['accent'], font=FL,
                  relief=tk.FLAT, padx=6).pack(side=tk.RIGHT, padx=4)

        tk.Button(bar, text="Contact Matrix",
                  command=self._open_matrix_window,
                  bg=C['panel'], fg=C['accent'], font=FL,
                  relief=tk.FLAT, padx=6).pack(side=tk.RIGHT, padx=4)

        tk.Button(bar, text="Time History",
                  command=self._open_history_window,
                  bg=C['panel'], fg=C['accent'], font=FL,
                  relief=tk.FLAT, padx=6).pack(side=tk.RIGHT, padx=4)

    def _build_timebar(self):
        bar = tk.Frame(self.root, bg=C['panel'], pady=3)
        bar.pack(side=tk.TOP, fill=tk.X, padx=4)

        tk.Label(bar, text="Timestep:", bg=C['panel'],
                 fg=C['text'], font=FL).pack(side=tk.LEFT, padx=6)

        self.time_slider = tk.Scale(
            bar, from_=0, to=0, orient=tk.HORIZONTAL,
            variable=self.time_step,
            command=self._on_slider,
            bg=C['panel'], fg=C['text'],
            troughcolor=C['bg'],
            highlightthickness=0, length=380,
        )
        self.time_slider.pack(side=tk.LEFT, padx=4)

        self.time_label = tk.Label(bar, text="t = 0.0000 s",
                                   bg=C['panel'], fg=C['accent'], font=FN)
        self.time_label.pack(side=tk.LEFT, padx=8)

        _sep(bar)

        # ── Playback controls ────────────────────────────────────────────
        self.play_btn = tk.Button(bar, text="▶ Play",
                                  command=self._toggle_play,
                                  bg=C['bg'], fg=C['green'],
                                  font=FL, relief=tk.FLAT, padx=8)
        self.play_btn.pack(side=tk.LEFT, padx=2)

        tk.Label(bar, text="Speed:", bg=C['panel'],
                 fg=C['text'], font=FL).pack(side=tk.LEFT, padx=(6, 2))
        speed_box = ttk.Combobox(bar, textvariable=self.play_speed,
                                 values=list(PLAY_SPEEDS.keys()),
                                 width=4, state='readonly')
        speed_box.pack(side=tk.LEFT, padx=2)

        _sep(bar)
        tk.Label(bar, text="2D:", bg=C['panel'],
                 fg=C['text'], font=FL).pack(side=tk.LEFT)
        for plane in ('XY', 'XZ', 'YZ'):
            tk.Button(bar, text=plane,
                      command=lambda p=plane: self._set_plane(p),
                      bg=C['bg'], fg=C['accent'],
                      font=FL, relief=tk.FLAT, padx=5
                      ).pack(side=tk.LEFT, padx=2)

        # Aspect toggle: Fit (fills window, may distort) vs 1:1 (true scale)
        self.aspect_btn = tk.Button(bar, text="Aspect: Fit",
                                    command=self._toggle_aspect,
                                    bg=C['bg'], fg=C['yellow'],
                                    font=FL, relief=tk.FLAT, padx=5)
        self.aspect_btn.pack(side=tk.LEFT, padx=(8, 2))

    def _build_main(self):
        main = tk.Frame(self.root, bg=C['bg'])
        main.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # ── Plots (left) ──────────────────────────────────────────────────
        plot_frame = tk.Frame(main, bg=C['bg'])
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig = plt.Figure(figsize=(10, 5), facecolor=C['bg'])
        self.ax3d = self.fig.add_subplot(121, projection='3d')
        self.ax2d = self.fig.add_subplot(122)
        self._style_axes()

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # ── Results panel (right) ─────────────────────────────────────────
        right = tk.Frame(main, bg=C['panel'], width=285)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 0))
        right.pack_propagate(False)

        tk.Label(right, text="PERFORMANCE & RESULTS",
                 bg=C['panel'], fg=C['accent'],
                 font=FT).pack(pady=(8, 3), padx=8, anchor='w')
        ttk.Separator(right).pack(fill=tk.X, padx=8, pady=2)

        txt_frame = tk.Frame(right, bg=C['panel'])
        txt_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        sb = tk.Scrollbar(txt_frame)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        self.results_text = tk.Text(
            txt_frame, bg=C['bg'], fg=C['text'],
            font=FN, relief=tk.FLAT, wrap=tk.WORD,
            yscrollcommand=sb.set, width=33,
        )
        self.results_text.pack(fill=tk.BOTH, expand=True)
        sb.config(command=self.results_text.yview)

        for tag, fg in [('head', C['accent']), ('ok', C['green']),
                        ('warn', C['yellow']), ('err', C['red']),
                        ('val', '#CBD5E1'), ('label', '#94A3B8'),
                        ('sep', '#334155')]:
            kw = {'foreground': fg}
            if tag == 'head':
                kw['font'] = ('Consolas', 9, 'bold')
            self.results_text.tag_config(tag, **kw)

        # Status bar
        self.status_var = tk.StringVar(value="Load two yarn files to begin.")
        tk.Label(self.root, textvariable=self.status_var,
                 bg='#0F172A', fg=C['muted'],
                 font=('Consolas', 8), anchor='w').pack(
            side=tk.BOTTOM, fill=tk.X, padx=6, pady=2)

        self._write("Load two yarn files, select algorithms,\n"
                    "then click ▶ Run Analysis (one timestep)\n"
                    "or ⚡ Analyze All (full sweep).\n")

    # ── EVENT HANDLERS ───────────────────────────────────────────────────────

    def _browse_file(self, idx):
        path = filedialog.askopenfilename(
            title=f"Select Yarn {idx+1} position file",
            filetypes=[("Text files", "*.txt"),
                       ("CSV files", "*.csv"),
                       ("All files", "*.*")]
        )
        if path:
            short = path.split('/')[-1]
            self.file_labels[idx].config(text=short, fg=C['text'])
            self.on_load_yarn(idx, path)   # ← tells main.py

    def _collect_params(self):
        """Collects current GUI parameters. Returns None if no algo selected."""
        selected = [n for n, v in self.algo_vars.items() if v.get()]
        if not selected:
            messagebox.showwarning("No Algorithm",
                                   "Select at least one algorithm.")
            return None
        return {
            'step'      : self.time_step.get(),
            'd_min'     : self.d_min_mm.get() * 1e-3,   # mm → m
            'algorithms': selected,
            'n_subnodes': self.n_subnodes.get(),
        }

    def _on_run_clicked(self):
        params = self._collect_params()
        if params:
            self.on_run(params)            # ← tells main.py

    def _on_analyze_all_clicked(self):
        params = self._collect_params()
        if params:
            self.on_analyze_all(params)    # ← tells main.py

    def _on_export_clicked(self):
        if not self._results:
            messagebox.showinfo("Nothing to export", "Run analysis first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            title="Export contact results"
        )
        if path:
            self.on_export(path)   # ← tells main.py

    def _on_slider(self, _=None):
        """
        Called on every slider move (manual drag OR playback tick).

        If the history cache exists, contact highlights for the new
        timestep come from the cache instantly — no re-running.
        Also keeps the Time History cursor and Contact Matrix in sync.
        """
        step = self.time_step.get()

        if self._history:
            # Build lightweight per-algo results from the cache so the
            # plot can show contact highlights without recomputing.
            self._results = {
                name: {'contacts': h['contacts'][step]}
                for name, h in self._history.items()
                if step < len(h['contacts'])
            }
        else:
            self._results = {}    # no cache → clear highlights (old behavior)

        self._refresh_plot()
        self._sync_windows()

    def _set_plane(self, plane):
        self.plane_2d.set(plane)
        self._refresh_plot()

    def _toggle_aspect(self):
        """Switches the 2D plot between 'Fit' (auto aspect — always fills
        the window, but geometry may look stretched) and '1:1' (true
        scale — honest geometry, but very elongated views become thin
        strips)."""
        self.aspect_equal = not self.aspect_equal
        self.aspect_btn.config(
            text="Aspect: 1:1" if self.aspect_equal else "Aspect: Fit")
        self._refresh_plot()

    # ── PLAYBACK ─────────────────────────────────────────────────────────────

    def _toggle_play(self):
        self._playing = not self._playing
        self.play_btn.config(text="⏸ Pause" if self._playing else "▶ Play",
                             fg=C['yellow'] if self._playing else C['green'])
        if self._playing:
            self._play_tick()

    def _play_tick(self):
        """Advances the slider one step, then schedules the next tick.
        Everything that follows the slider (3D/2D plot, cursor line,
        contact matrix) animates automatically. Loops back to step 0."""
        if not self._playing:
            return

        nxt = self.time_step.get() + 1
        if nxt >= self.max_steps:
            nxt = 0                       # loop back to start
        self.time_step.set(nxt)
        self._on_slider()

        delay = PLAY_SPEEDS.get(self.play_speed.get(), 100)
        self.root.after(delay, self._play_tick)

    # ── PUBLIC: called by main.py ─────────────────────────────────────────────

    def set_yarn_loaded(self, idx, n_steps, n_markers):
        """Called by main after successful file load."""
        # Keep slider to minimum of loaded yarns
        self.max_steps = n_steps
        self.time_slider.config(to=n_steps - 1)
        self.set_status(
            f"Yarn {idx+1} loaded — {n_steps} timesteps, {n_markers} markers"
        )

    def update_bounds(self, bounds):
        """Called by main with {'x': (min,max), 'y':..., 'z':...}"""
        self.global_bounds = bounds

    def update_splines(self, splines_list):
        """Called by main with prebuilt splines for both yarns."""
        self._splines = splines_list

    def update_yarn_data(self, yarn_data_list):
        """Called by main with raw (times, X, Y, Z, names) for both yarns."""
        self._yarn_data = yarn_data_list

    def update_history(self, history, d_min):
        """
        Called by main.py after Analyze All completes (or with {} when
        new data is loaded and the old cache is invalid).

        Stores the cache, writes a summary to the results panel, and
        refreshes both secondary windows if they are open.
        """
        self._history       = history
        self._history_d_min = d_min

        if history:
            self._write_history_summary()
            self._on_slider()             # show cached highlights right away

        # Refresh / reset open windows
        if self._hist_win:
            self._redraw_history_window()
        if self._matrix_win:
            self._update_matrix_algo_choices()
            self._redraw_matrix_window()

    def update_results(self, results, comparison):
        """
        Called by main.py after single-step analysis is complete.
        Populates the results panel and refreshes the plot.
        """
        self._results = results
        self._clear_results()

        step = self.time_step.get()
        t_val = 0.0
        if self._yarn_data[0] is not None:
            t_val = self._yarn_data[0][0][step]

        self._write(f"t = {t_val:.4f} s  |  step {step}\n", 'head')
        self._write(f"d_min = {self._current_d_min()*1e3:.3f} mm  |  "
                    f"{self._current_n_subnodes()} sub-nodes\n", 'label')
        self._write("─" * 33 + "\n", 'sep')

        for name, res in results.items():
            self._write(f"\n{name}\n", 'head')
            self._write("  Time:     ", 'label')
            self._write(f"{res['time_s']*1000:.2f} ms\n", 'val')
            self._write("  Memory:   ", 'label')
            self._write(f"{res['memory_kb']:.1f} KB\n", 'val')
            self._write("  Contacts: ", 'label')
            self._write(f"{res['n_contacts']}\n",
                        'err' if res['has_contact'] else 'ok')
            if res['has_contact']:
                self._write("  Max pen:  ", 'label')
                self._write(f"{res['max_pen_m']*1e3:.4f} mm\n", 'warn')
                self._write("  Avg pen:  ", 'label')
                self._write(f"{res['avg_pen_m']*1e3:.4f} mm\n", 'warn')

        if len(results) > 1 and 'Brute Force' in results:
            self._write("\n── vs Brute Force ──────────────\n", 'sep')
            for name, s in comparison.items():
                if name == 'Brute Force':
                    continue
                self._write(f"  {name}:\n", 'label')
                if s['matches_gt']:
                    self._write("    ✓ Matches\n", 'ok')
                else:
                    self._write(f"    ✗ missed {s['missed']}  "
                                f"extra {s['extra']}\n", 'err')
                self._write(f"    Speedup:  ", 'label')
                tag = 'ok' if s['speedup'] > 1 else 'warn'
                self._write(f"{s['speedup']:.2f}×\n", tag)
                self._write(f"    Mem ratio:", 'label')
                tag2 = 'ok' if s['mem_ratio'] > 1 else 'warn'
                self._write(f"{s['mem_ratio']:.2f}×\n", tag2)

        self._refresh_plot()

    def set_status(self, msg):
        self.status_var.set(msg)
        self.root.update_idletasks()

    def show_error(self, title, msg):
        messagebox.showerror(title, msg)

    # ── HISTORY SUMMARY (results panel) ──────────────────────────────────────

    def _write_history_summary(self):
        """Writes a short Analyze-All summary into the results panel."""
        self._clear_results()
        self._write("ANALYZE ALL — summary\n", 'head')
        self._write(f"d_min = {self._history_d_min*1e3:.3f} mm\n", 'label')
        self._write("─" * 33 + "\n", 'sep')

        times = None
        if self._yarn_data[0] is not None:
            times = self._yarn_data[0][0]

        for name, h in self._history.items():
            n_steps   = len(h['n_contacts'])
            steps_in_contact = sum(1 for n in h['n_contacts'] if n > 0)
            total_ms  = sum(h['time_ms'])

            self._write(f"\n{name}\n", 'head')
            self._write("  Steps w/ contact: ", 'label')
            self._write(f"{steps_in_contact}/{n_steps}\n",
                        'err' if steps_in_contact else 'ok')

            # First contact moment
            first = next((i for i, n in enumerate(h['n_contacts']) if n > 0),
                         None)
            if first is not None:
                self._write("  First contact:   ", 'label')
                if times is not None and first < len(times):
                    self._write(f"step {first} (t={times[first]:.4f} s)\n",
                                'warn')
                else:
                    self._write(f"step {first}\n", 'warn')

            peak = max(h['max_pen_mm']) if h['max_pen_mm'] else 0.0
            self._write("  Peak penetration:", 'label')
            self._write(f" {peak:.4f} mm\n", 'warn')
            self._write("  Total sweep time:", 'label')
            self._write(f" {total_ms/1000:.1f} s\n", 'val')

        self._write("\nOpen Time History / Contact Matrix\n"
                    "windows, or drag the slider.\n", 'label')

    # ─────────────────────────────────────────────────────────────────────────
    # TIME HISTORY WINDOW
    # ─────────────────────────────────────────────────────────────────────────

    def _open_history_window(self):
        if not self._history:
            messagebox.showinfo("No data",
                                "Click ⚡ Analyze All first to build the "
                                "time history.")
            return
        if self._hist_win:
            self._hist_win['top'].lift()     # already open → bring to front
            return

        top = tk.Toplevel(self.root)
        top.title("Time History — all timesteps")
        top.geometry("820x560")
        top.configure(bg=C['bg'])
        top.protocol("WM_DELETE_WINDOW", self._close_history_window)

        # Controls row: Y-axis metric selector
        ctrl = tk.Frame(top, bg=C['panel'], pady=4)
        ctrl.pack(side=tk.TOP, fill=tk.X, padx=4, pady=(4, 0))
        tk.Label(ctrl, text="Y axis:", bg=C['panel'],
                 fg=C['text'], font=FL).pack(side=tk.LEFT, padx=(8, 4))

        metric_var = tk.StringVar(value='Number of contacts')
        box = ttk.Combobox(ctrl, textvariable=metric_var,
                           values=list(HISTORY_METRICS.keys()),
                           width=24, state='readonly')
        box.pack(side=tk.LEFT, padx=4)
        box.bind('<<ComboboxSelected>>',
                 lambda e: self._redraw_history_window())

        tk.Label(ctrl,
                 text=f"d_min = {self._history_d_min*1e3:.3f} mm",
                 bg=C['panel'], fg=C['muted'],
                 font=('Consolas', 8)).pack(side=tk.RIGHT, padx=8)

        # Plot
        fig = plt.Figure(figsize=(8, 4.6), facecolor=C['bg'])
        canvas = FigureCanvasTkAgg(fig, master=top)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self._hist_win = {
            'top'    : top,
            'fig'    : fig,
            'canvas' : canvas,
            'metric' : metric_var,
            'cursor' : None,     # vertical cursor line artist
            'ax'     : None,
        }
        self._redraw_history_window()

    def _close_history_window(self):
        if self._hist_win:
            self._hist_win['top'].destroy()
            self._hist_win = None

    def _history_x_axis(self):
        """X values for history plots: simulation time if available,
        otherwise the timestep index. Returns (x_array, axis_label)."""
        T = min(len(h['n_contacts']) for h in self._history.values())
        if self._yarn_data[0] is not None:
            times = self._yarn_data[0][0]
            if len(times) >= T:
                return np.asarray(times[:T]), "Simulation time [s]"
        return np.arange(T), "Timestep index"

    def _redraw_history_window(self):
        """Full redraw of the Time History plot (metric change, new cache)."""
        if not self._hist_win or not self._history:
            return

        w   = self._hist_win
        fig = w['fig']
        fig.clf()
        ax = fig.add_subplot(111)
        w['ax'] = ax

        key, ylabel = HISTORY_METRICS[w['metric'].get()]
        x, xlabel = self._history_x_axis()

        for i, (name, h) in enumerate(self._history.items()):
            vals = h[key][:len(x)]
            # 1st algo: thick solid. Later algos: thinner + dashed/dash-dot,
            # drawn on top — so perfectly overlapping lines stay visible.
            style = LINE_STYLES[i % len(LINE_STYLES)]
            width = max(2.8 - 0.7 * i, 1.0)
            ax.plot(x, vals, linestyle=style, lw=width, alpha=0.95,
                    color=_algo_color(name, i), label=name)

        # Vertical cursor at current timestep
        step  = min(self.time_step.get(), len(x) - 1)
        w['cursor'] = ax.axvline(x[step], color=C['contact'],
                                 lw=1.0, ls='--', alpha=0.8)

        # Styling
        ax.set_facecolor(C['bg'])
        ax.set_xlabel(xlabel, color=C['text'], fontsize=8)
        ax.set_ylabel(ylabel, color=C['text'], fontsize=8)
        ax.tick_params(colors=C['text'], labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor('#334155')
        ax.grid(True, color='#1E293B', linewidth=0.5)
        ax.legend(fontsize=7, loc='upper left',
                  facecolor=C['panel'], labelcolor=C['text'])
        fig.tight_layout()
        w['canvas'].draw_idle()

    def _update_history_cursor(self):
        """Cheap update — only moves the vertical cursor line.
        Called on every slider move / playback tick."""
        if not self._hist_win or not self._history:
            return
        w = self._hist_win
        if w['cursor'] is None:
            return
        x, _ = self._history_x_axis()
        step = min(self.time_step.get(), len(x) - 1)
        w['cursor'].set_xdata([x[step], x[step]])
        w['canvas'].draw_idle()

    # ─────────────────────────────────────────────────────────────────────────
    # CONTACT MATRIX WINDOW
    # ─────────────────────────────────────────────────────────────────────────

    def _open_matrix_window(self):
        if not self._history:
            messagebox.showinfo("No data",
                                "Click ⚡ Analyze All first to build the "
                                "contact cache.")
            return
        if self._matrix_win:
            self._matrix_win['top'].lift()
            return

        top = tk.Toplevel(self.root)
        top.title("Contact Matrix — touching nodes only")
        top.geometry("640x600")
        top.configure(bg=C['bg'])
        top.protocol("WM_DELETE_WINDOW", self._close_matrix_window)

        # Controls row: algorithm selector
        ctrl = tk.Frame(top, bg=C['panel'], pady=4)
        ctrl.pack(side=tk.TOP, fill=tk.X, padx=4, pady=(4, 0))
        tk.Label(ctrl, text="Algorithm:", bg=C['panel'],
                 fg=C['text'], font=FL).pack(side=tk.LEFT, padx=(8, 4))

        algo_var = tk.StringVar(value=list(self._history.keys())[0])
        box = ttk.Combobox(ctrl, textvariable=algo_var,
                           values=list(self._history.keys()),
                           width=18, state='readonly')
        box.pack(side=tk.LEFT, padx=4)
        box.bind('<<ComboboxSelected>>',
                 lambda e: self._redraw_matrix_window())

        tk.Label(ctrl,
                 text="rows = yarn 1 nodes · cols = yarn 2 nodes",
                 bg=C['panel'], fg=C['muted'],
                 font=('Consolas', 8)).pack(side=tk.RIGHT, padx=8)

        fig = plt.Figure(figsize=(6, 5.4), facecolor=C['bg'])
        canvas = FigureCanvasTkAgg(fig, master=top)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self._matrix_win = {
            'top'      : top,
            'fig'      : fig,
            'canvas'   : canvas,
            'algo'     : algo_var,
            'algo_box' : box,
        }
        self._redraw_matrix_window()

    def _close_matrix_window(self):
        if self._matrix_win:
            self._matrix_win['top'].destroy()
            self._matrix_win = None

    def _update_matrix_algo_choices(self):
        """Refreshes the algorithm dropdown after a new Analyze All run."""
        if not self._matrix_win:
            return
        names = list(self._history.keys())
        self._matrix_win['algo_box'].config(values=names)
        if self._matrix_win['algo'].get() not in names and names:
            self._matrix_win['algo'].set(names[0])

    def _redraw_matrix_window(self):
        """
        Draws the ADAPTIVE contact matrix for the current timestep:
        only nodes that are touching appear — rows are the yarn-1
        node indices involved in contact, columns the yarn-2 indices.
        Cell color = penetration depth (darker red = deeper).
        Matrix size changes from timestep to timestep automatically.
        """
        if not self._matrix_win or not self._history:
            return

        w    = self._matrix_win
        fig  = w['fig']
        fig.clf()
        ax = fig.add_subplot(111)
        ax.set_facecolor(C['bg'])

        name = w['algo'].get()
        step = self.time_step.get()

        # Window title shows step + time
        t_txt = f"step {step}"
        if self._yarn_data[0] is not None:
            times = self._yarn_data[0][0]
            if step < len(times):
                t_txt += f"  ·  t = {times[step]:.4f} s"

        h = self._history.get(name)
        contacts = (h['contacts'][step]
                    if h and step < len(h['contacts']) else [])

        if not contacts:
            ax.text(0.5, 0.5, f"No contact\n{t_txt}",
                    transform=ax.transAxes, ha='center', va='center',
                    color=C['muted'], fontsize=13)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor('#334155')
            w['canvas'].draw_idle()
            return

        # Unique touching node indices (sorted) → adaptive matrix axes
        js = sorted({c['j'] for c in contacts})    # yarn 1 (rows)
        ks = sorted({c['k'] for c in contacts})    # yarn 2 (cols)
        j_pos = {j: r for r, j in enumerate(js)}
        k_pos = {k: c for c, k in enumerate(ks)}

        M = np.full((len(js), len(ks)), np.nan)
        for c in contacts:
            M[j_pos[c['j']], k_pos[c['k']]] = c['penetration'] * 1e3  # mm

        cmap = plt.get_cmap('Reds').copy()
        cmap.set_bad(color=C['bg'])                # non-touching pairs = bg
        im = ax.imshow(M, cmap=cmap, aspect='auto',
                       interpolation='nearest')

        # Tick labels = real node indices (thin out if too many)
        def _ticks(idx_list):
            n = len(idx_list)
            stride = max(1, n // 20)
            return (range(0, n, stride),
                    [str(idx_list[i]) for i in range(0, n, stride)])

        xt, xl = _ticks(ks)
        yt, yl = _ticks(js)
        ax.set_xticks(list(xt)); ax.set_xticklabels(xl, fontsize=6)
        ax.set_yticks(list(yt)); ax.set_yticklabels(yl, fontsize=6)

        ax.set_xlabel("Yarn 2 node index", color=C['text'], fontsize=8)
        ax.set_ylabel("Yarn 1 node index", color=C['text'], fontsize=8)
        ax.set_title(f"{name}  ·  {len(contacts)} contact(s)  ·  {t_txt}",
                     color=C['text'], fontsize=9)
        ax.tick_params(colors=C['text'])
        for spine in ax.spines.values():
            spine.set_edgecolor('#334155')

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Penetration [mm]", color=C['text'], fontsize=7)
        cbar.ax.tick_params(colors=C['text'], labelsize=6)

        fig.tight_layout()
        w['canvas'].draw_idle()

    # ── WINDOW SYNC (slider / playback) ──────────────────────────────────────

    def _sync_windows(self):
        """Keeps both secondary windows in step with the main slider."""
        self._update_history_cursor()      # cheap: just moves the line
        if self._matrix_win:
            self._redraw_matrix_window()   # matrix must be redrawn fully

    # ── PLOTTING ─────────────────────────────────────────────────────────────

    def _refresh_plot(self):
        self.ax3d.clear()
        self.ax2d.clear()
        self._style_axes()

        step = self.time_step.get()

        # Time label
        if self._yarn_data[0] is not None:
            t = self._yarn_data[0][0]
            if step < len(t):
                self.time_label.config(text=f"t = {t[step]:.4f} s")

        # Axis setup
        self.ax3d.set_title("3D View", color=C['text'], fontsize=9)
        self.ax3d.set_xlabel("X (m)", fontsize=7)
        self.ax3d.set_ylabel("Y (m)", fontsize=7)
        self.ax3d.set_zlabel("Z (m)", fontsize=7)
        self.ax3d.set_xlim(self.global_bounds['x'])
        self.ax3d.set_ylim(self.global_bounds['y'])
        self.ax3d.set_zlim(self.global_bounds['z'])

        plane = self.plane_2d.get()
        _2d_cfg = {
            'XY': ('X (m)', 'Y (m)', 0, 1, 'x', 'y'),
            'XZ': ('X (m)', 'Z (m)', 0, 2, 'x', 'z'),
            'YZ': ('Y (m)', 'Z (m)', 1, 2, 'y', 'z'),
        }
        xl, yl, ix, iy, bx, by = _2d_cfg[plane]
        self.ax2d.set_title(f"2D — {plane}", color=C['text'], fontsize=9)
        self.ax2d.set_xlabel(xl, color=C['text'], fontsize=7)
        self.ax2d.set_ylabel(yl, color=C['text'], fontsize=7)
        self.ax2d.set_xlim(self.global_bounds[bx])
        self.ax2d.set_ylim(self.global_bounds[by])
        self.ax2d.set_aspect('equal' if self.aspect_equal else 'auto')
        self.ax2d.locator_params(axis='y', nbins=5)   # fewer y-ticks → no
        self.ax2d.locator_params(axis='x', nbins=6)   # label pile-up in 1:1
        self.ax2d.grid(True, color='#1E293B', linewidth=0.5)

        # Draw yarns
        yarn_cfg = [
            (C['y1'], C['y1s'], 'Yarn 1'),
            (C['y2'], C['y2s'], 'Yarn 2'),
        ]
        for i, (nc, sc, label) in enumerate(yarn_cfg):
            if self._splines[i] is None or step >= len(self._splines[i]):
                continue
            sx, sy, sz, _ = self._splines[i][step]
            pts_s = np.stack([sx, sy, sz], axis=1)

            # Raw marker nodes
            if self._yarn_data[i] is not None:
                _, X, Y, Z, _ = self._yarn_data[i]
                if step < X.shape[0]:
                    mx, my, mz = X[step], Y[step], Z[step]
                    self.ax3d.scatter(mx, my, mz, s=14, color=nc, zorder=5,
                                      label=f"{label} nodes")
                    pts_m = np.stack([mx, my, mz], axis=1)
                    self.ax2d.scatter(pts_m[:, ix], pts_m[:, iy],
                                      s=14, color=nc, zorder=5,
                                      label=f"{label} nodes")

            # Spline curve
            self.ax3d.plot(sx, sy, sz, '-', color=sc, lw=1.5,
                           label=f"{label} spline")
            self.ax2d.plot(pts_s[:, ix], pts_s[:, iy], '-', color=sc,
                           lw=1.5, label=f"{label} spline")

        # Contact highlights — from first available algorithm
        if self._results:
            first = next(iter(self._results.values()))
            ctcts = first['contacts']
            if ctcts:
                c1 = np.array([c['pos1'] for c in ctcts])
                c2 = np.array([c['pos2'] for c in ctcts])
                all_c = np.vstack([c1, c2])

                self.ax3d.scatter(all_c[:, 0], all_c[:, 1], all_c[:, 2],
                                  s=28, color=C['contact'], zorder=10,
                                  marker='x', label='Contact')
                self.ax2d.scatter(all_c[:, ix], all_c[:, iy],
                                  s=28, color=C['contact'], zorder=10,
                                  marker='x', label='Contact')

                # Contact pair lines (cap at 80 for performance)
                for c in ctcts[:80]:
                    self.ax3d.plot([c['pos1'][0], c['pos2'][0]],
                                   [c['pos1'][1], c['pos2'][1]],
                                   [c['pos1'][2], c['pos2'][2]],
                                   '-', color=C['contact'], lw=0.5, alpha=0.35)

        for ax in (self.ax3d, self.ax2d):
            ax.legend(fontsize=6, loc='upper left',
                      facecolor=C['panel'], labelcolor=C['text'])

        try:
            self.fig.tight_layout()    # keep labels inside the figure
        except Exception:
            pass                       # (3D axes occasionally complain)

        self.canvas.draw_idle()

    def _style_axes(self):
        self.fig.patch.set_facecolor(C['bg'])
        for ax in (self.ax3d, self.ax2d):
            ax.set_facecolor(C['bg'])
        self.ax3d.tick_params(colors=C['text'])
        self.ax2d.tick_params(colors=C['text'])
        for spine in self.ax2d.spines.values():
            spine.set_edgecolor('#334155')

    # ── HELPERS ──────────────────────────────────────────────────────────────

    def _write(self, text, tag=None):
        self.results_text.config(state=tk.NORMAL)
        if tag:
            self.results_text.insert(tk.END, text, tag)
        else:
            self.results_text.insert(tk.END, text)
        self.results_text.see(tk.END)

    def _clear_results(self):
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete('1.0', tk.END)

    def _current_d_min(self):
        return self.d_min_mm.get() * 1e-3

    def _current_n_subnodes(self):
        return self.n_subnodes.get()


def _sep(parent):
    ttk.Separator(parent, orient=tk.VERTICAL).pack(
        side=tk.LEFT, fill=tk.Y, padx=8)
