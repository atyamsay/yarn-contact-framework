"""
io_handler.py
=============
Responsible for:
  - Parsing yarn position files (Simpack grouped export format)
  - Building arc-length cubic splines from marker positions
  - Pre-computing splines for all timesteps

This module has no GUI dependency and no algorithm dependency.
It is called by main.py only.
"""

import io
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


# ─────────────────────────────────────────────────────────────────────────────
# FILE PARSING
# ─────────────────────────────────────────────────────────────────────────────

def parse_yarn_file(filepath: str):
    """
    Parses a Simpack yarn position export file.

    Supported format (grouped, tab-separated):
    -------------------------------------------
    Lines 1–5 : Simpack metadata headers
    Line  6   : Column names  (Time | X cols | Time | Y cols | Time | Z cols)
    Line  7+  : Numeric data rows

    Column layout:
        Col 0       : Time  [s]
        Cols 1..w   : X positions of markers 1..w  [m]
        Col w+1     : Time  (repeated — Simpack export quirk)
        Cols w+2..2w+1 : Y positions
        Col 2w+2    : Time  (repeated again)
        Cols 2w+3.. : Z positions

    where w = number of markers (auto-detected from column count).

    Parameters
    ----------
    filepath : str   path to .txt or .csv file

    Returns
    -------
    times        : np.ndarray  shape (T,)          time values in seconds
    X            : np.ndarray  shape (T, w)         X positions
    Y            : np.ndarray  shape (T, w)         Y positions
    Z            : np.ndarray  shape (T, w)         Z positions
    marker_names : list[str]   length w             sensor names from header

    Raises
    ------
    ValueError  if file cannot be parsed or has fewer than 2 markers
    """
    with open(filepath, "r") as f:
        lines = f.readlines()

    # Find first line of numeric data (starts with digit or minus)
    data_start = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped and (stripped[0].isdigit() or stripped[0] == '-'):
            data_start = idx
            break

    if data_start is None:
        raise ValueError(f"No numeric data found in file: {filepath}")

    # Parse column names from the header line just before data
    # (typically line 5, index 4)
    marker_names = []
    header_idx = data_start - 2  # line before units line
    if header_idx >= 0:
        raw = lines[header_idx].strip()
        parts = [p.strip().strip('"') for p in raw.split('\t')]
        # parts[0] = 'Time', parts[1..w] = X sensor names
        # We'll figure out w after parsing, so store all parts for now
        raw_parts = parts
    else:
        raw_parts = []

    # Parse numeric data
    data_text = "".join(lines[data_start:])
    df = pd.read_csv(io.StringIO(data_text), sep='\t', header=None)
    df = df.dropna(how='all').reset_index(drop=True)

    total_cols = df.shape[1]
    # Layout: Time(1) + X(w) + Time(1) + Y(w) + Time(1) + Z(w) = 3 + 3w
    w = (total_cols - 3) // 3

    if w < 2:
        raise ValueError(
            f"Only {w} marker column(s) found in {filepath}. Need at least 2."
        )

    times = df.iloc[:, 0].values.astype(float)
    X     = df.iloc[:, 1       : 1 + w    ].values.astype(float)
    Y     = df.iloc[:, 2 + w   : 2 + 2*w  ].values.astype(float)
    Z     = df.iloc[:, 3 + 2*w : 3 + 3*w  ].values.astype(float)

    # Extract marker names (X-column headers, strip /x suffix)
    try:
        marker_names = [raw_parts[i].replace('/x', '').replace('/y', '')
                        .replace('/z', '') for i in range(1, w + 1)]
    except Exception:
        marker_names = [f"Marker_{i+1}" for i in range(w)]

    return times, X, Y, Z, marker_names


# ─────────────────────────────────────────────────────────────────────────────
# SPLINE BUILDING
# ─────────────────────────────────────────────────────────────────────────────

def build_spline(x_markers, y_markers, z_markers, n_subnodes=300):
    """
    Fits a natural cubic spline through marker positions using
    arc-length parameterisation, then resamples at n_subnodes points.

    Arc-length parameterisation
    ---------------------------
    The spline parameter is the cumulative physical distance along the
    yarn from marker 1 to marker w — not the marker index number.

    This ensures the spline correctly represents the yarn geometry even
    when markers are unevenly spaced: a large gap between two markers
    gets proportionally more curve length than a small gap.

    Parameters
    ----------
    x_markers, y_markers, z_markers : array-like  shape (w,)
        3D positions of the w markers at one timestep
    n_subnodes : int
        Number of evenly-spaced points to sample along the spline

    Returns
    -------
    sub_x, sub_y, sub_z : np.ndarray  shape (n_subnodes,)
        Resampled spline coordinates — the "sub-nodes" used by algorithms
    arc_s : np.ndarray  shape (n_subnodes,)
        Arc-length parameter values at each sub-node (metres from start)

    Raises
    ------
    ValueError  if all markers are coincident (zero arc-length)
    """
    x = np.asarray(x_markers, dtype=float)
    y = np.asarray(y_markers, dtype=float)
    z = np.asarray(z_markers, dtype=float)

    # Arc-length parameter: cumulative distance between consecutive markers
    dx = np.diff(x); dy = np.diff(y); dz = np.diff(z)
    seg_lengths = np.sqrt(dx**2 + dy**2 + dz**2)
    s = np.concatenate([[0.0], np.cumsum(seg_lengths)])

    # Remove duplicates (safeguard for coincident markers)
    s_u, idx_u = np.unique(s, return_index=True)
    if len(s_u) < 2:
        raise ValueError("All markers are at the same position.")

    x_c = x[idx_u]; y_c = y[idx_u]; z_c = z[idx_u]

    # Fit three independent natural cubic splines: x(s), y(s), z(s)
    cs_x = CubicSpline(s_u, x_c, bc_type='natural')
    cs_y = CubicSpline(s_u, y_c, bc_type='natural')
    cs_z = CubicSpline(s_u, z_c, bc_type='natural')

    # Evaluate at evenly spaced arc-length positions
    arc_s = np.linspace(s_u[0], s_u[-1], n_subnodes)
    return cs_x(arc_s), cs_y(arc_s), cs_z(arc_s), arc_s


def build_all_splines(X, Y, Z, n_subnodes=300, progress_cb=None):
    """
    Pre-builds splines for all timesteps.

    Parameters
    ----------
    X, Y, Z      : np.ndarray  shape (T, w)   marker positions over time
    n_subnodes   : int         sub-nodes per spline
    progress_cb  : callable(int, int) optional   called with (current, total)
                   for progress reporting to GUI

    Returns
    -------
    splines : list of tuples  length T
        Each element: (sub_x, sub_y, sub_z, arc_s)  — see build_spline()
    """
    T = X.shape[0]
    splines = []
    for t in range(T):
        sx, sy, sz, sa = build_spline(X[t], Y[t], Z[t], n_subnodes)
        splines.append((sx, sy, sz, sa))
        if progress_cb:
            progress_cb(t + 1, T)
    return splines
