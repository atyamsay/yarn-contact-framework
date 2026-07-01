"""
analysis.py
===========
Responsible for:
  - Running an algorithm and recording performance metrics
  - Running an algorithm over ALL timesteps (for the time-history cache)
  - Comparing results across multiple algorithms
  - Exporting results to CSV

No GUI dependency. Called by main.py only.
"""

import time
import tracemalloc
import csv
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# CSV SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
# German Excel uses ';' as the column separator (',' is the decimal sign there).
# If a colleague with English Excel needs the file, change this to ','.
CSV_DELIMITER = ';'


# ─────────────────────────────────────────────────────────────────────────────
# PERFORMANCE MEASUREMENT  (single timestep)
# ─────────────────────────────────────────────────────────────────────────────

def run_with_metrics(algo_fn, spline1, spline2, d_min):
    """
    Runs a contact algorithm once and records performance metrics.

    Parameters
    ----------
    algo_fn  : callable   one of the functions from algorithms.py
    spline1  : tuple      (sub_x, sub_y, sub_z, arc_s) for yarn 1
    spline2  : tuple      (sub_x, sub_y, sub_z, arc_s) for yarn 2
    d_min    : float      contact distance threshold  [metres]

    Returns
    -------
    dict with keys:
        contacts    : list of contact dicts  (j, k, dist, penetration, pos1, pos2)
        matrix      : np.ndarray bool  contact matrix
        time_s      : float   wall-clock time in seconds
        memory_kb   : float   peak memory usage in kilobytes
        n_contacts  : int     total number of contact events found
        has_contact : bool    True if any contact found
        max_pen_m   : float   maximum penetration depth  [metres]
        avg_pen_m   : float   mean penetration depth  [metres]
    """
    tracemalloc.start()
    t0 = time.perf_counter()

    contacts, matrix = algo_fn(spline1, spline2, d_min)

    t1 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    penetrations = [c['penetration'] for c in contacts] if contacts else [0.0]

    return {
        'contacts'   : contacts,
        'matrix'     : matrix,
        'time_s'     : t1 - t0,
        'memory_kb'  : peak / 1024,
        'n_contacts' : len(contacts),
        'has_contact': len(contacts) > 0,
        'max_pen_m'  : float(max(penetrations)),
        'avg_pen_m'  : float(np.mean(penetrations)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# ALL-TIMESTEPS SWEEP  (builds the time-history cache)
# ─────────────────────────────────────────────────────────────────────────────

def run_all_timesteps(algo_fn, splines1, splines2, d_min, progress_cb=None):
    """
    Runs ONE algorithm over EVERY timestep and collects the results.

    This builds the "history" used by the Time History plot, the
    Contact Matrix window, and the instant slider highlights.

    NOTE on memory: the full True/False contact matrix is NOT stored
    per timestep (that would be huge). Only the contacts list and the
    summary numbers are kept — the adaptive matrix display is rebuilt
    from the contacts list when needed.

    Parameters
    ----------
    algo_fn     : callable   one function from algorithms.py
    splines1    : list       splines for yarn 1, one tuple per timestep
    splines2    : list       splines for yarn 2, one tuple per timestep
    d_min       : float      contact threshold  [metres]
    progress_cb : callable(current, total)  optional, for GUI progress

    Returns
    -------
    dict with keys (each a list of length T, one entry per timestep):
        contacts    : list of contact-dict lists
        n_contacts  : list of int
        max_pen_mm  : list of float   max penetration  [millimetres]
        avg_pen_mm  : list of float   avg penetration  [millimetres]
        time_ms     : list of float   computation time [milliseconds]
        memory_kb   : list of float   peak memory      [kilobytes]
    """
    T = min(len(splines1), len(splines2))

    hist = {
        'contacts'  : [],
        'n_contacts': [],
        'max_pen_mm': [],
        'avg_pen_mm': [],
        'time_ms'   : [],
        'memory_kb' : [],
    }

    for t in range(T):
        res = run_with_metrics(algo_fn, splines1[t], splines2[t], d_min)
        hist['contacts'].append(res['contacts'])
        hist['n_contacts'].append(res['n_contacts'])
        hist['max_pen_mm'].append(res['max_pen_m'] * 1e3)
        hist['avg_pen_mm'].append(res['avg_pen_m'] * 1e3)
        hist['time_ms'].append(res['time_s'] * 1000.0)
        hist['memory_kb'].append(res['memory_kb'])

        if progress_cb:
            progress_cb(t + 1, T)

    return hist


# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def compare_results(results: dict):
    """
    Compares algorithm results against Brute Force as ground truth.

    Parameters
    ----------
    results : dict   algorithm_name → result dict from run_with_metrics()

    Returns
    -------
    dict  algorithm_name → comparison summary:
        matches_gt   : bool    True if exactly matches brute force
        missed       : int     contacts in brute force but not this algo
        extra        : int     contacts in this algo but not brute force
        speedup      : float   brute force time / this algo time
        mem_ratio    : float   brute force memory / this algo memory
    """
    if 'Brute Force' not in results:
        return {}

    bf = results['Brute Force']
    gt_set = set((c['j'], c['k']) for c in bf['contacts'])
    summary = {}

    for name, res in results.items():
        this_set = set((c['j'], c['k']) for c in res['contacts'])
        missed   = len(gt_set - this_set)
        extra    = len(this_set - gt_set)
        speedup  = bf['time_s'] / res['time_s'] if res['time_s'] > 0 else float('inf')
        mem_r    = bf['memory_kb'] / res['memory_kb'] if res['memory_kb'] > 0 else float('inf')

        summary[name] = {
            'matches_gt': missed == 0 and extra == 0,
            'missed'    : missed,
            'extra'     : extra,
            'speedup'   : speedup,
            'mem_ratio' : mem_r,
        }

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# EXPORT
# ─────────────────────────────────────────────────────────────────────────────

def export_to_csv(filepath: str, results: dict, timestep: int, time_val: float,
                  d_min: float):
    """
    Exports contact results to a CSV file.

    Uses CSV_DELIMITER (';' by default) so German Excel opens it
    with proper columns instead of one cell per row.

    One row per contact event per algorithm.
    If an algorithm found no contacts, one summary row is written.

    Parameters
    ----------
    filepath  : str    output file path
    results   : dict   algorithm_name → result dict
    timestep  : int    timestep index
    time_val  : float  simulation time  [s]
    d_min     : float  threshold used  [m]
    """
    header = [
        'algorithm', 'timestep', 'sim_time_s', 'd_min_mm',
        'algo_time_ms', 'memory_kb', 'n_contacts',
        'j', 'k', 'dist_m', 'penetration_m',
        'pos1_x', 'pos1_y', 'pos1_z',
        'pos2_x', 'pos2_y', 'pos2_z',
    ]

    with open(filepath, 'w', newline='') as f:
        w = csv.writer(f, delimiter=CSV_DELIMITER)
        w.writerow(header)

        for name, res in results.items():
            base = [
                name, timestep, f"{time_val:.6f}", f"{d_min*1e3:.4f}",
                f"{res['time_s']*1000:.3f}", f"{res['memory_kb']:.1f}",
                res['n_contacts'],
            ]
            if not res['contacts']:
                w.writerow(base + [''] * 10)
                continue
            for c in res['contacts']:
                w.writerow(base + [
                    c['j'], c['k'],
                    f"{c['dist']:.6e}", f"{c['penetration']:.6e}",
                    f"{c['pos1'][0]:.6e}", f"{c['pos1'][1]:.6e}", f"{c['pos1'][2]:.6e}",
                    f"{c['pos2'][0]:.6e}", f"{c['pos2'][1]:.6e}", f"{c['pos2'][2]:.6e}",
                ])
