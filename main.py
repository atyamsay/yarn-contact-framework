"""
main.py
=======
Orchestrator — the only file that knows about all other modules.

Flow (matches supervisor's architecture diagram):
─────────────────────────────────────────────────
  1. Starts the GUI
  2. User loads yarn files → main calls io_handler.parse_yarn_file()
     and io_handler.build_all_splines(), stores results
  3. User clicks Run → GUI passes params to main
  4. main calls each selected algorithm via algorithms.REGISTRY
     wrapped in analysis.run_with_metrics()
  5. main calls analysis.compare_results()
  6. main passes all results back to GUI for display
  7. User clicks Export → main calls analysis.export_to_csv()

  NEW — Analyze All:
  8. User clicks "Analyze All" → main runs every SELECTED algorithm
     over ALL timesteps via analysis.run_all_timesteps() and stores
     everything in self.history (the cache).
  9. main passes the cache to the GUI. From then on, dragging the
     timestep slider shows cached contacts instantly, and the
     Time History / Contact Matrix windows feed off the same cache.

To add a new algorithm: edit algorithms.py only.
To change the GUI layout: edit gui.py only.
To change file parsing: edit io_handler.py only.
To change metrics: edit analysis.py only.
main.py never needs to change.
"""

import tkinter as tk
import numpy as np

from io_handler  import parse_yarn_file, build_all_splines
from algorithms  import REGISTRY
from analysis    import (run_with_metrics, run_all_timesteps,
                         compare_results, export_to_csv)
from gui         import ContactGUI


class ContactFrameworkApp:
    """
    Main application controller.
    Owns all data, calls all logic modules, passes results to GUI.
    """

    def __init__(self, root: tk.Tk):
        self.root = root
        root.geometry("1300x760")

        # ── Data state ──────────────────────────────────────────────────────
        self.yarn_data = [None, None]   # (times, X, Y, Z, names) per yarn
        self.splines   = [None, None]   # list of (sx,sy,sz,arc_s) per timestep
        self.last_results    = {}       # algo_name → metrics dict (single step)
        self.last_comparison = {}       # algo_name → comparison dict
        self.last_params     = {}       # params from last Run call

        # ── History cache (filled by Analyze All) ───────────────────────────
        # algo_name → dict of per-timestep lists, see analysis.run_all_timesteps
        self.history        = {}
        self.history_d_min  = None      # d_min the cache was built with

        # ── GUI ─────────────────────────────────────────────────────────────
        self.gui = ContactGUI(
            root           = root,
            algo_names     = list(REGISTRY.keys()),
            on_load_yarn   = self._on_load_yarn,
            on_run         = self._on_run,
            on_export      = self._on_export,
            on_analyze_all = self._on_analyze_all,
        )

    # ── STEP 2: FILE LOADING ─────────────────────────────────────────────────

    def _on_load_yarn(self, idx: int, filepath: str):
        """
        Called by GUI when user selects a file.
        Parses the file, builds splines, updates GUI.
        """
        self.gui.set_status(f"Loading yarn {idx+1}...")

        try:
            data = parse_yarn_file(filepath)
        except Exception as e:
            self.gui.show_error("Load Error", str(e))
            return

        self.yarn_data[idx] = data
        times, X, Y, Z, names = data

        # New data invalidates any old cache
        self.history       = {}
        self.history_d_min = None
        self.gui.update_history({}, None)

        # Notify GUI of load success
        self.gui.set_yarn_loaded(idx,
                                 n_steps   = len(times),
                                 n_markers = X.shape[1])
        self.gui.update_yarn_data(self.yarn_data)

        # Recalculate global bounds for plot axes
        self._update_bounds()

        # Pre-build splines for all timesteps
        n_sub = self.gui.n_subnodes.get()
        self.gui.set_status(f"Building splines for yarn {idx+1} "
                            f"({len(times)} timesteps × {n_sub} sub-nodes)...")

        def progress(current, total):
            if current % 50 == 0 or current == total:
                self.gui.set_status(
                    f"Building splines yarn {idx+1}: {current}/{total}...")
                self.root.update_idletasks()

        try:
            self.splines[idx] = build_all_splines(
                X, Y, Z,
                n_subnodes  = n_sub,
                progress_cb = progress,
            )
        except Exception as e:
            self.gui.show_error("Spline Error", str(e))
            return

        self.gui.update_splines(self.splines)
        self.gui.set_status(
            f"Yarn {idx+1} ready — {len(times)} timesteps, "
            f"{X.shape[1]} markers, {n_sub} sub-nodes each."
        )

    # ── STEP 4–6: RUN ANALYSIS (single timestep) ─────────────────────────────

    def _on_run(self, params: dict):
        """
        Called by GUI when user clicks Run Analysis.

        params keys:
            step       : int     timestep index
            d_min      : float   contact threshold  [metres]
            algorithms : list    names of selected algorithms
            n_subnodes : int     sub-nodes (used if rebuild needed)
        """
        # Validate
        if any(s is None for s in self.splines):
            self.gui.show_error("Not Ready", "Load both yarn files first.")
            return

        step   = params['step']
        d_min  = params['d_min']
        algos  = params['algorithms']

        # Get splines for this timestep
        sp1 = self.splines[0][step]
        sp2 = self.splines[1][step]

        self.last_params  = params
        self.last_results = {}

        # ── Step 4: Run each selected algorithm ──────────────────────────
        for name in algos:
            self.gui.set_status(f"Running {name}...")
            self.root.update_idletasks()

            algo_fn = REGISTRY[name]
            result  = run_with_metrics(algo_fn, sp1, sp2, d_min)
            self.last_results[name] = result

        # ── Step 5: Compare results ───────────────────────────────────────
        self.last_comparison = compare_results(self.last_results)

        # ── Step 6: Pass to GUI for display ──────────────────────────────
        self.gui.update_results(self.last_results, self.last_comparison)
        self.gui.set_status(
            f"Done — {len(algos)} algorithm(s) ran on timestep {step}."
        )

    # ── STEP 8–9: ANALYZE ALL TIMESTEPS ──────────────────────────────────────

    def _on_analyze_all(self, params: dict):
        """
        Called by GUI when user clicks "Analyze All".

        Runs every SELECTED algorithm over ALL timesteps and stores
        the results in self.history. Then hands the cache to the GUI
        so the slider, Time History window and Contact Matrix window
        can use it instantly.
        """
        if any(s is None for s in self.splines):
            self.gui.show_error("Not Ready", "Load both yarn files first.")
            return

        d_min = params['d_min']
        algos = params['algorithms']
        T     = min(len(self.splines[0]), len(self.splines[1]))

        self.history       = {}
        self.history_d_min = d_min
        n_algos = len(algos)

        for a_idx, name in enumerate(algos):
            algo_fn = REGISTRY[name]

            def progress(current, total, name=name, a_idx=a_idx):
                if current % 20 == 0 or current == total:
                    self.gui.set_status(
                        f"Analyze All [{a_idx+1}/{n_algos}] {name}: "
                        f"timestep {current}/{total}...")
                    self.root.update_idletasks()

            self.history[name] = run_all_timesteps(
                algo_fn, self.splines[0], self.splines[1],
                d_min, progress_cb=progress,
            )

        # Hand the cache to the GUI (it refreshes plots + open windows)
        self.gui.update_history(self.history, d_min)
        self.gui.set_status(
            f"Analyze All done — {n_algos} algorithm(s) × {T} timesteps "
            f"cached. Drag the slider or open the result windows."
        )

    # ── STEP 7: EXPORT ───────────────────────────────────────────────────────

    def _on_export(self, filepath: str):
        """Called by GUI when user picks an export path."""
        if not self.last_results:
            return

        step   = self.last_params.get('step', 0)
        d_min  = self.last_params.get('d_min', 0.37e-3)
        t_val  = 0.0
        if self.yarn_data[0] is not None:
            times = self.yarn_data[0][0]
            if step < len(times):
                t_val = float(times[step])

        try:
            export_to_csv(filepath, self.last_results, step, t_val, d_min)
            self.gui.set_status(f"Exported to {filepath.split('/')[-1]}")
        except Exception as e:
            self.gui.show_error("Export Error", str(e))

    # ── HELPER ───────────────────────────────────────────────────────────────

    def _update_bounds(self):
        """Scans all loaded yarn data for global axis bounds."""
        all_coords = {'x': [], 'y': [], 'z': []}
        for data in self.yarn_data:
            if data is None:
                continue
            _, X, Y, Z, _ = data
            all_coords['x'].append(X.flatten())
            all_coords['y'].append(Y.flatten())
            all_coords['z'].append(Z.flatten())

        if not all_coords['x']:
            return

        bounds = {}
        for ax in ('x', 'y', 'z'):
            arr  = np.concatenate(all_coords[ax])
            lo, hi = arr.min(), arr.max()
            span = hi - lo or 1.0
            bounds[ax] = (lo - span * 0.15, hi + span * 0.15)

        self.gui.update_bounds(bounds)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    app  = ContactFrameworkApp(root)
    root.mainloop()
