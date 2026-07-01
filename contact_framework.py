"""
Contact Search Framework
========================
Loads two yarn position files, builds arc-length splines,
runs selected contact search algorithms, and visualises results
with performance metrics side by side.

Algorithms implemented:
  1. Brute Force   – O(N²) pairwise distance (CCM baseline)
  2. Spatial Hash  – O(N) build, O(1) lookup per node
  3. Capsule       – Segment-to-segment analytical distance

Usage:
  python contact_framework.py
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from scipy.interpolate import CubicSpline
import time
import tracemalloc
import warnings
warnings.filterwarnings("ignore")

try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
except ImportError as e:
    raise SystemExit(f"Missing dependency: {e}\nRun: pip install matplotlib")

# ─────────────────────────────────────────────────────────────
# SECTION 1 — FILE PARSING
# ─────────────────────────────────────────────────────────────

def parse_yarn_file(filepath: str):
    """
    Parses a Simpack yarn position export (.txt, tab-separated).

    File structure (grouped format):
        Row 1-5 : Simpack metadata headers
        Row 6   : Column names
        Row 7+  : Data rows

    Columns: Time | X1..Xw | Time | Y1..Yw | Time | Z1..Zw
    where w = number of markers.

    Returns
    -------
    times : np.ndarray  shape (T,)
    X     : np.ndarray  shape (T, w)
    Y     : np.ndarray  shape (T, w)
    Z     : np.ndarray  shape (T, w)
    marker_names : list[str]
    """
    with open(filepath, "r") as f:
        lines = f.readlines()

    # Find where numeric data starts
    data_start = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped and (stripped[0].isdigit() or stripped[0] == '-'):
            data_start = idx
            break

    if data_start is None:
        raise ValueError("Could not find data rows in file.")

    # Parse header for marker names (line 5, 0-indexed = line index 4)
    marker_names = []
    if data_start >= 5:
        header_line = lines[4].strip().strip('"')
        parts = [p.strip().strip('"') for p in header_line.split('\t')]
        # Extract X marker names (columns 1 to w)
        # We'll figure out w after parsing data
        raw_header_parts = parts

    # Parse data
    import io
    data_text = "".join(lines[data_start:])
    import pandas as pd
    df = pd.read_csv(io.StringIO(data_text), sep='\t', header=None)

    # Drop any all-NaN rows
    df = df.dropna(how='all').reset_index(drop=True)

    total_cols = df.shape[1]
    # Structure: Time | X*w | Time | Y*w | Time | Z*w  →  3 + 3w = total
    w = (total_cols - 3) // 3

    if w < 2:
        raise ValueError(
            f"File has only {w} marker(s). Need at least 2 for a spline."
        )

    times = df.iloc[:, 0].values.astype(float)

    # Grouped format: X block, then Y block, then Z block
    X = df.iloc[:, 1       : 1 + w    ].values.astype(float)
    Y = df.iloc[:, 2 + w   : 2 + 2*w  ].values.astype(float)
    Z = df.iloc[:, 3 + 2*w : 3 + 3*w  ].values.astype(float)

    # Marker names from header
    try:
        # parts[1:w+1] are the X column names
        marker_names = [raw_header_parts[i] for i in range(1, w + 1)]
        # Strip /x suffix if present
        marker_names = [n.replace('/x', '').replace('/y', '').replace('/z', '')
                        for n in marker_names]
    except Exception:
        marker_names = [f"M{i+1}" for i in range(w)]

    return times, X, Y, Z, marker_names


# ─────────────────────────────────────────────────────────────
# SECTION 2 — SPLINE BUILDING
# ─────────────────────────────────────────────────────────────

def build_spline(x_markers: np.ndarray,
                 y_markers: np.ndarray,
                 z_markers: np.ndarray,
                 n_subnodes: int = 500):
    """
    Fits a natural cubic spline through marker positions using
    arc-length parameterisation, then resamples at n_subnodes points.

    Arc-length parameterisation: the spline parameter is the cumulative
    physical distance along the yarn, not the marker index. This ensures
    the spline respects uneven marker spacing.

    Returns
    -------
    sub_x, sub_y, sub_z : np.ndarray  shape (n_subnodes,)
    arc_lengths          : np.ndarray  shape (n_subnodes,)  — parameter values
    """
    # Compute segment lengths between consecutive markers
    dx = np.diff(x_markers)
    dy = np.diff(y_markers)
    dz = np.diff(z_markers)
    seg_lengths = np.sqrt(dx**2 + dy**2 + dz**2)

    # Arc-length parameter: cumulative sum, starting at 0
    s = np.concatenate([[0.0], np.cumsum(seg_lengths)])

    # Remove duplicate arc-length values (safeguard for coincident markers)
    s_unique, idx_unique = np.unique(s, return_index=True)
    x_clean = x_markers[idx_unique]
    y_clean = y_markers[idx_unique]
    z_clean = z_markers[idx_unique]

    if len(s_unique) < 2:
        raise ValueError("All markers are at the same position — cannot build spline.")

    # Fit three independent cubic splines: x(s), y(s), z(s)
    cs_x = CubicSpline(s_unique, x_clean, bc_type='natural')
    cs_y = CubicSpline(s_unique, y_clean, bc_type='natural')
    cs_z = CubicSpline(s_unique, z_clean, bc_type='natural')

    # Evaluate at evenly spaced arc-length positions
    s_eval = np.linspace(s_unique[0], s_unique[-1], n_subnodes)
    return cs_x(s_eval), cs_y(s_eval), cs_z(s_eval), s_eval


def build_all_splines(X, Y, Z, n_subnodes=500):
    """
    Pre-builds splines for all timesteps.
    Returns list of (sub_x, sub_y, sub_z, arc_s) per timestep.
    """
    splines = []
    T = X.shape[0]
    for t in range(T):
        sx, sy, sz, sa = build_spline(X[t], Y[t], Z[t], n_subnodes)
        splines.append((sx, sy, sz, sa))
    return splines


# ─────────────────────────────────────────────────────────────
# SECTION 3 — CONTACT SEARCH ALGORITHMS
# ─────────────────────────────────────────────────────────────

YARN_RADIUS = 0.185e-3   # metres — from preprint
D_MIN       = 2 * YARN_RADIUS  # contact threshold = one full diameter


def algo_brute_force(spline1, spline2, d_min=D_MIN):
    """
    Algorithm 1: Brute-Force O(N²)
    --------------------------------
    Compares every sub-node of yarn 1 against every sub-node of yarn 2.
    Vectorised using numpy broadcasting — equivalent to the MATLAB parfor
    loop but in one matrix operation.

    Returns
    -------
    contacts : list of dict  {j, k, dist, penetration, pos1, pos2}
    contact_matrix : np.ndarray bool  shape (N, N)
    """
    sx1, sy1, sz1, _ = spline1
    sx2, sy2, sz2, _ = spline2

    # Build difference matrices via broadcasting: (N,1) - (1,M) → (N,M)
    dx = sx1[:, None] - sx2[None, :]
    dy = sy1[:, None] - sy2[None, :]
    dz = sz1[:, None] - sz2[None, :]
    D = np.sqrt(dx**2 + dy**2 + dz**2)

    contact_matrix = D <= d_min
    js, ks = np.where(contact_matrix)

    contacts = []
    for j, k in zip(js, ks):
        contacts.append({
            'j': int(j), 'k': int(k),
            'dist': float(D[j, k]),
            'penetration': float(d_min - D[j, k]),
            'pos1': np.array([sx1[j], sy1[j], sz1[j]]),
            'pos2': np.array([sx2[k], sy2[k], sz2[k]]),
        })

    return contacts, contact_matrix


def algo_spatial_hash(spline1, spline2, d_min=D_MIN):
    """
    Algorithm 2: Spatial Hashing  O(N) build, O(1) lookup
    -------------------------------------------------------
    Divides 3D space into cells of size d_min. Each sub-node of yarn 2
    is hashed into a cell. For each sub-node of yarn 1, only the 27
    neighbouring cells (3×3×3 cube) are checked.

    For yarns that are mostly not in contact, this skips the vast majority
    of distance calculations.

    Cell size = d_min ensures any contact can only occur between nodes
    in the same or adjacent cells.

    Returns
    -------
    contacts : list of dict
    contact_matrix : np.ndarray bool  shape (N, N)
    """
    sx1, sy1, sz1, _ = spline1
    sx2, sy2, sz2, _ = spline2
    N = len(sx1)
    M = len(sx2)

    cell_size = d_min

    # --- Build hash table from yarn 2 sub-nodes ---
    hash_table = {}
    for k in range(M):
        # Integer cell index for this sub-node
        cx = int(np.floor(sx2[k] / cell_size))
        cy = int(np.floor(sy2[k] / cell_size))
        cz = int(np.floor(sz2[k] / cell_size))
        key = (cx, cy, cz)
        if key not in hash_table:
            hash_table[key] = []
        hash_table[key].append(k)

    # --- Query: for each yarn 1 sub-node, check 27 neighbouring cells ---
    contact_matrix = np.zeros((N, M), dtype=bool)
    contacts = []

    for j in range(N):
        cx = int(np.floor(sx1[j] / cell_size))
        cy = int(np.floor(sy1[j] / cell_size))
        cz = int(np.floor(sz1[j] / cell_size))

        # Check all 27 cells in 3×3×3 neighbourhood
        for dcx in (-1, 0, 1):
            for dcy in (-1, 0, 1):
                for dcz in (-1, 0, 1):
                    neighbours = hash_table.get(
                        (cx + dcx, cy + dcy, cz + dcz), []
                    )
                    for k in neighbours:
                        dx = sx1[j] - sx2[k]
                        dy = sy1[j] - sy2[k]
                        dz = sz1[j] - sz2[k]
                        dist = (dx**2 + dy**2 + dz**2) ** 0.5
                        if dist <= d_min:
                            contact_matrix[j, k] = True
                            contacts.append({
                                'j': j, 'k': k,
                                'dist': float(dist),
                                'penetration': float(d_min - dist),
                                'pos1': np.array([sx1[j], sy1[j], sz1[j]]),
                                'pos2': np.array([sx2[k], sy2[k], sz2[k]]),
                            })

    return contacts, contact_matrix


def _segment_segment_distance(p1, p2, q1, q2):
    """
    Computes minimum distance between line segment P1→P2 and Q1→Q2.
    Analytical closed-form solution.
    Returns (distance, t_p, t_q) where t_p, t_q ∈ [0,1] are the
    parameter values of the closest points on each segment.
    """
    d1 = p2 - p1   # direction of segment 1
    d2 = q2 - q1   # direction of segment 2
    r  = p1 - q1

    a = np.dot(d1, d1)  # squared length of segment 1
    e = np.dot(d2, d2)  # squared length of segment 2
    f = np.dot(d2, r)

    EPS = 1e-10

    if a <= EPS and e <= EPS:
        # Both segments are points
        return np.linalg.norm(r), 0.0, 0.0

    if a <= EPS:
        # Segment 1 is a point
        tp = 0.0
        tq = np.clip(f / e, 0.0, 1.0)
    else:
        c = np.dot(d1, r)
        if e <= EPS:
            # Segment 2 is a point
            tq = 0.0
            tp = np.clip(-c / a, 0.0, 1.0)
        else:
            b  = np.dot(d1, d2)
            denom = a * e - b * b
            if abs(denom) > EPS:
                tp = np.clip((b * f - c * e) / denom, 0.0, 1.0)
            else:
                tp = 0.0  # parallel segments

            tq = (b * tp + f) / e
            if tq < 0.0:
                tq = 0.0
                tp = np.clip(-c / a, 0.0, 1.0)
            elif tq > 1.0:
                tq = 1.0
                tp = np.clip((b - c) / a, 0.0, 1.0)

    closest_p = p1 + tp * d1
    closest_q = q1 + tq * d2
    dist = np.linalg.norm(closest_p - closest_q)
    return dist, tp, tq


def algo_capsule(spline1, spline2, d_min=D_MIN):
    """
    Algorithm 3: Capsule / Segment-to-Segment
    ------------------------------------------
    Treats each consecutive pair of sub-nodes as a line segment (capsule
    centreline). Computes the analytical minimum distance between every
    pair of segments from yarn 1 and yarn 2.

    Contact: distance ≤ d_min (sum of yarn radii).

    Complexity: O(S²) where S = number of segments = N-1.
    For typical splines, S ~ N so this is still O(N²) in the worst case,
    but with a much smaller constant factor than brute force because each
    segment-segment test replaces ~(N/S)² node-node tests.

    Returns
    -------
    contacts : list of dict  (contact at closest point on segment, not node)
    contact_matrix : np.ndarray bool  shape (N-1, N-1)
    """
    sx1, sy1, sz1, _ = spline1
    sx2, sy2, sz2, _ = spline2

    pts1 = np.stack([sx1, sy1, sz1], axis=1)  # (N, 3)
    pts2 = np.stack([sx2, sy2, sz2], axis=1)  # (M, 3)

    S1 = len(pts1) - 1  # number of segments in yarn 1
    S2 = len(pts2) - 1  # number of segments in yarn 2

    contact_matrix = np.zeros((S1, S2), dtype=bool)
    contacts = []

    for i in range(S1):
        p1, p2 = pts1[i], pts1[i + 1]
        for j in range(S2):
            q1, q2 = pts2[j], pts2[j + 1]
            dist, tp, tq = _segment_segment_distance(p1, p2, q1, q2)
            if dist <= d_min:
                contact_matrix[i, j] = True
                # Closest points on each segment
                closest1 = p1 + tp * (p2 - p1)
                closest2 = q1 + tq * (q2 - q1)
                contacts.append({
                    'j': i, 'k': j,
                    'dist': float(dist),
                    'penetration': float(d_min - dist),
                    'pos1': closest1,
                    'pos2': closest2,
                    'tp': float(tp),
                    'tq': float(tq),
                })

    return contacts, contact_matrix


# ─────────────────────────────────────────────────────────────
# SECTION 4 — PERFORMANCE MEASUREMENT
# ─────────────────────────────────────────────────────────────

def run_algorithm_with_metrics(algo_fn, spline1, spline2, d_min=D_MIN):
    """
    Runs a contact algorithm and records:
    - Wall clock time (seconds)
    - Peak memory usage (KB)
    - Number of contacts found
    - Contact list and matrix

    Returns dict with all metrics.
    """
    tracemalloc.start()
    t_start = time.perf_counter()

    contacts, matrix = algo_fn(spline1, spline2, d_min)

    t_end = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        'contacts':      contacts,
        'matrix':        matrix,
        'time_s':        t_end - t_start,
        'memory_kb':     peak_mem / 1024,
        'n_contacts':    len(contacts),
        'has_contact':   len(contacts) > 0,
    }


def compare_algorithms(results: dict):
    """
    Compares results from multiple algorithms.
    Brute force is used as ground truth.
    Returns comparison summary dict.
    """
    summary = {}
    algo_names = list(results.keys())

    if 'Brute Force' not in results:
        return summary

    gt_contacts = set(
        (c['j'], c['k']) for c in results['Brute Force']['contacts']
    )

    for name in algo_names:
        if name == 'Brute Force':
            summary[name] = {'matches_ground_truth': True, 'missed': 0, 'extra': 0}
            continue
        this_contacts = set(
            (c['j'], c['k']) for c in results[name]['contacts']
        )
        missed = len(gt_contacts - this_contacts)
        extra  = len(this_contacts - gt_contacts)
        summary[name] = {
            'matches_ground_truth': missed == 0 and extra == 0,
            'missed': missed,
            'extra':  extra,
        }

    return summary


# ─────────────────────────────────────────────────────────────
# SECTION 5 — GUI APPLICATION
# ─────────────────────────────────────────────────────────────

ALGO_MAP = {
    'Brute Force':    algo_brute_force,
    'Spatial Hash':   algo_spatial_hash,
    'Capsule':        algo_capsule,
}

COLORS = {
    'yarn1_nodes':   '#3B82F6',  # blue
    'yarn1_spline':  '#1D4ED8',
    'yarn2_nodes':   '#F97316',  # orange
    'yarn2_spline':  '#C2410C',
    'contact':       '#EF4444',  # red
    'bg':            '#0F172A',  # near-black
    'panel':         '#1E293B',
    'text':          '#E2E8F0',
    'accent':        '#38BDF8',
    'green':         '#4ADE80',
    'yellow':        '#FBBF24',
}

FONT_MONO  = ('Consolas', 9)
FONT_LABEL = ('Segoe UI', 9)
FONT_TITLE = ('Segoe UI', 11, 'bold')


class ContactFramework:

    def __init__(self, root):
        self.root = root
        self.root.title("Yarn Contact Search Framework")
        self.root.configure(bg=COLORS['bg'])

        # ── state ──────────────────────────────────────────
        self.yarn_data  = [None, None]        # (times, X, Y, Z, names) per yarn
        self.splines    = [None, None]        # prebuilt splines per yarn
        self.last_results  = {}               # algo name → metrics dict
        self.time_step  = tk.IntVar(value=0)
        self.max_steps  = 1
        self.plane_2d   = tk.StringVar(value='XY')
        self.global_bounds = {'x': (0,1), 'y': (0,1), 'z': (0,1)}
        self.n_subnodes = tk.IntVar(value=300)
        self.d_min_var  = tk.DoubleVar(value=D_MIN * 1e3)  # show in mm
        self.algo_vars  = {name: tk.BooleanVar(value=True) for name in ALGO_MAP}

        self._build_ui()

    # ── UI CONSTRUCTION ─────────────────────────────────────

    def _build_ui(self):
        root = self.root

        # ── Top control bar ─────────────────────────────────
        top = tk.Frame(root, bg=COLORS['panel'], pady=6)
        top.pack(side=tk.TOP, fill=tk.X, padx=4, pady=(4, 0))

        tk.Button(top, text="Load Yarn 1", command=lambda: self._load(0),
                  bg='#1D4ED8', fg='white', font=FONT_LABEL,
                  relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=4)

        tk.Button(top, text="Load Yarn 2", command=lambda: self._load(1),
                  bg='#C2410C', fg='white', font=FONT_LABEL,
                  relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=4)

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        tk.Label(top, text="Sub-nodes:", bg=COLORS['panel'],
                 fg=COLORS['text'], font=FONT_LABEL).pack(side=tk.LEFT)
        tk.Spinbox(top, from_=50, to=2000, increment=50,
                   textvariable=self.n_subnodes, width=5,
                   font=FONT_LABEL).pack(side=tk.LEFT, padx=2)

        tk.Label(top, text="d_min (mm):", bg=COLORS['panel'],
                 fg=COLORS['text'], font=FONT_LABEL).pack(side=tk.LEFT, padx=(8,0))
        tk.Spinbox(top, from_=0.01, to=10.0, increment=0.05, format="%.3f",
                   textvariable=self.d_min_var, width=6,
                   font=FONT_LABEL).pack(side=tk.LEFT, padx=2)

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        # Algorithm checkboxes
        tk.Label(top, text="Algorithms:", bg=COLORS['panel'],
                 fg=COLORS['text'], font=FONT_LABEL).pack(side=tk.LEFT)
        self._algo_cb_colors = {
            'Brute Force':  '#60A5FA',
            'Spatial Hash': '#34D399',
            'Capsule':      '#FBBF24',
        }
        for name in ALGO_MAP:
            cb = tk.Checkbutton(top, text=name, variable=self.algo_vars[name],
                                bg=COLORS['panel'],
                                fg=self._algo_cb_colors[name],
                                selectcolor=COLORS['bg'],
                                activebackground=COLORS['panel'],
                                font=FONT_LABEL)
            cb.pack(side=tk.LEFT, padx=3)

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        tk.Button(top, text="▶  Run Analysis", command=self._run_analysis,
                  bg='#059669', fg='white', font=('Segoe UI', 9, 'bold'),
                  relief=tk.FLAT, padx=10).pack(side=tk.LEFT, padx=4)

        tk.Button(top, text="Export CSV", command=self._export_csv,
                  bg=COLORS['panel'], fg=COLORS['accent'], font=FONT_LABEL,
                  relief=tk.FLAT, padx=6).pack(side=tk.RIGHT, padx=4)

        # ── Time slider bar ──────────────────────────────────
        tbar = tk.Frame(root, bg=COLORS['panel'], pady=4)
        tbar.pack(side=tk.TOP, fill=tk.X, padx=4)

        tk.Label(tbar, text="Timestep:", bg=COLORS['panel'],
                 fg=COLORS['text'], font=FONT_LABEL).pack(side=tk.LEFT, padx=6)
        self.time_slider = tk.Scale(
            tbar, from_=0, to=0, orient=tk.HORIZONTAL,
            variable=self.time_step, command=self._on_slider,
            bg=COLORS['panel'], fg=COLORS['text'],
            troughcolor=COLORS['bg'], highlightthickness=0,
            length=400
        )
        self.time_slider.pack(side=tk.LEFT, padx=4)

        self.time_label = tk.Label(tbar, text="t = 0.000 s",
                                   bg=COLORS['panel'], fg=COLORS['accent'],
                                   font=FONT_MONO)
        self.time_label.pack(side=tk.LEFT, padx=8)

        # 2D plane buttons
        ttk.Separator(tbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        tk.Label(tbar, text="2D Plane:", bg=COLORS['panel'],
                 fg=COLORS['text'], font=FONT_LABEL).pack(side=tk.LEFT)
        for plane in ('XY', 'XZ', 'YZ'):
            tk.Button(tbar, text=plane,
                      command=lambda p=plane: self._set_plane(p),
                      bg=COLORS['bg'], fg=COLORS['accent'], font=FONT_LABEL,
                      relief=tk.FLAT, padx=6).pack(side=tk.LEFT, padx=2)

        # ── Main content area ────────────────────────────────
        main = tk.Frame(root, bg=COLORS['bg'])
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Left: plots (3D + 2D)
        plot_frame = tk.Frame(main, bg=COLORS['bg'])
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig = plt.Figure(figsize=(10, 5), facecolor=COLORS['bg'])
        self.ax3d = self.fig.add_subplot(121, projection='3d')
        self.ax2d = self.fig.add_subplot(122)
        self._style_axes()

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Right: results panel
        right = tk.Frame(main, bg=COLORS['panel'], width=280)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 0))
        right.pack_propagate(False)

        tk.Label(right, text="PERFORMANCE & RESULTS",
                 bg=COLORS['panel'], fg=COLORS['accent'],
                 font=FONT_TITLE).pack(pady=(10, 4), padx=8, anchor='w')

        ttk.Separator(right).pack(fill=tk.X, padx=8, pady=2)

        # Scrollable results text
        txt_frame = tk.Frame(right, bg=COLORS['panel'])
        txt_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

        scrollbar = tk.Scrollbar(txt_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.results_text = tk.Text(
            txt_frame, bg=COLORS['bg'], fg=COLORS['text'],
            font=FONT_MONO, relief=tk.FLAT, wrap=tk.WORD,
            yscrollcommand=scrollbar.set, width=32
        )
        self.results_text.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.results_text.yview)

        # Tag colours for results text
        self.results_text.tag_config('head',   foreground=COLORS['accent'],
                                     font=('Consolas', 9, 'bold'))
        self.results_text.tag_config('ok',     foreground=COLORS['green'])
        self.results_text.tag_config('warn',   foreground=COLORS['yellow'])
        self.results_text.tag_config('err',    foreground='#F87171')
        self.results_text.tag_config('val',    foreground='#CBD5E1')
        self.results_text.tag_config('label',  foreground='#94A3B8')
        self.results_text.tag_config('sep',    foreground='#334155')

        # Status bar
        self.status_var = tk.StringVar(value="Load two yarn files to begin.")
        tk.Label(root, textvariable=self.status_var,
                 bg='#0F172A', fg='#64748B',
                 font=('Consolas', 8), anchor='w').pack(
            side=tk.BOTTOM, fill=tk.X, padx=6, pady=2)

        self._write_results("Load two yarn files,\nselect algorithms, set parameters,\nthen click Run Analysis.\n")

    def _style_axes(self):
        for ax in (self.ax3d, self.ax2d):
            ax.set_facecolor(COLORS['bg'])
        self.fig.patch.set_facecolor(COLORS['bg'])
        for ax in (self.ax2d,):
            ax.tick_params(colors=COLORS['text'])
            ax.xaxis.label.set_color(COLORS['text'])
            ax.yaxis.label.set_color(COLORS['text'])
            for spine in ax.spines.values():
                spine.set_edgecolor('#334155')
        self.ax3d.tick_params(colors=COLORS['text'])
        self.ax3d.xaxis.label.set_color(COLORS['text'])
        self.ax3d.yaxis.label.set_color(COLORS['text'])
        self.ax3d.zaxis.label.set_color(COLORS['text'])

    # ── FILE LOADING ─────────────────────────────────────────

    def _load(self, idx):
        path = filedialog.askopenfilename(
            title=f"Load Yarn {idx+1} position file",
            filetypes=[("Text files", "*.txt"), ("CSV files", "*.csv"),
                       ("All files", "*.*")]
        )
        if not path:
            return
        try:
            data = parse_yarn_file(path)
            self.yarn_data[idx] = data
            times = data[0]

            # Update slider
            valid = [d[0].shape[0] for d in self.yarn_data if d is not None]
            if valid:
                self.max_steps = min(valid)
                self.time_slider.config(to=self.max_steps - 1)

            self._set_status(f"Yarn {idx+1} loaded: {len(times)} timesteps, "
                             f"{data[1].shape[1]} markers — {path.split('/')[-1]}")
            self._recalc_bounds()
            self._rebuild_splines()
            self._update_plot()

        except Exception as e:
            messagebox.showerror("Load Error", str(e))

    def _rebuild_splines(self):
        """Pre-builds splines for all timesteps for loaded yarns."""
        n = self.n_subnodes.get()
        for i in range(2):
            if self.yarn_data[i] is None:
                self.splines[i] = None
                continue
            _, X, Y, Z, _ = self.yarn_data[i]
            self._set_status(f"Building splines for yarn {i+1}...")
            self.root.update_idletasks()
            try:
                self.splines[i] = build_all_splines(X, Y, Z, n_subnodes=n)
            except Exception as e:
                messagebox.showerror("Spline Error", str(e))
                self.splines[i] = None
        self._set_status("Splines ready. Click Run Analysis.")

    def _recalc_bounds(self):
        all_x, all_y, all_z = [], [], []
        for d in self.yarn_data:
            if d is None:
                continue
            _, X, Y, Z, _ = d
            all_x.append(X.flatten())
            all_y.append(Y.flatten())
            all_z.append(Z.flatten())
        if not all_x:
            return
        bx = np.concatenate(all_x)
        by = np.concatenate(all_y)
        bz = np.concatenate(all_z)

        def pad(a, b, f=0.15):
            span = b - a or 1.0
            return a - span * f, b + span * f

        self.global_bounds = {
            'x': pad(bx.min(), bx.max()),
            'y': pad(by.min(), by.max()),
            'z': pad(bz.min(), bz.max()),
        }

    # ── ANALYSIS ─────────────────────────────────────────────

    def _run_analysis(self):
        if any(s is None for s in self.splines):
            messagebox.showwarning("Not Ready",
                                   "Load both yarn files first.")
            return

        step = self.time_step.get()
        d_min = self.d_min_var.get() * 1e-3  # mm → m

        selected = [name for name, var in self.algo_vars.items() if var.get()]
        if not selected:
            messagebox.showwarning("No Algorithm", "Select at least one algorithm.")
            return

        sp1 = self.splines[0][step]
        sp2 = self.splines[1][step]

        self.last_results = {}
        self._clear_results()
        self._write_results(f"Timestep: {step}  |  d_min: {d_min*1e3:.3f} mm\n", 'head')
        self._write_results(f"Sub-nodes per yarn: {self.n_subnodes.get()}\n", 'label')
        self._write_results("─" * 34 + "\n", 'sep')

        for name in selected:
            self._set_status(f"Running {name}...")
            self.root.update_idletasks()
            fn = ALGO_MAP[name]
            result = run_algorithm_with_metrics(fn, sp1, sp2, d_min)
            self.last_results[name] = result

            self._write_results(f"\n{name}\n", 'head')
            self._write_results(f"  Time:     ", 'label')
            self._write_results(f"{result['time_s']*1000:.2f} ms\n", 'val')
            self._write_results(f"  Memory:   ", 'label')
            self._write_results(f"{result['memory_kb']:.1f} KB\n", 'val')
            self._write_results(f"  Contacts: ", 'label')
            tag = 'err' if result['has_contact'] else 'ok'
            self._write_results(f"{result['n_contacts']}\n", tag)

            if result['has_contact']:
                penetrations = [c['penetration'] for c in result['contacts']]
                self._write_results(f"  Max pen:  ", 'label')
                self._write_results(f"{max(penetrations)*1e3:.4f} mm\n", 'warn')
                self._write_results(f"  Avg pen:  ", 'label')
                self._write_results(
                    f"{np.mean(penetrations)*1e3:.4f} mm\n", 'warn')

        # Comparison
        if len(selected) > 1 and 'Brute Force' in selected:
            comp = compare_algorithms(self.last_results)
            self._write_results("\n─── Validation vs Brute Force ───\n", 'sep')
            for name, s in comp.items():
                if name == 'Brute Force':
                    continue
                self._write_results(f"  {name}:\n", 'label')
                if s['matches_ground_truth']:
                    self._write_results("    ✓ Matches ground truth\n", 'ok')
                else:
                    self._write_results(
                        f"    ✗ Missed: {s['missed']}  Extra: {s['extra']}\n",
                        'err')

        # Speedup table
        if 'Brute Force' in self.last_results and len(selected) > 1:
            bf_t = self.last_results['Brute Force']['time_s']
            self._write_results("\n─── Speedup vs Brute Force ───\n", 'sep')
            for name in selected:
                if name == 'Brute Force':
                    continue
                t = self.last_results[name]['time_s']
                speedup = bf_t / t if t > 0 else float('inf')
                tag = 'ok' if speedup > 1 else 'warn'
                self._write_results(f"  {name}: ", 'label')
                self._write_results(f"{speedup:.1f}×\n", tag)

        self._set_status("Analysis complete.")
        self._update_plot()

    # ── PLOTTING ─────────────────────────────────────────────

    def _update_plot(self, _=None):
        self.ax3d.clear()
        self.ax2d.clear()
        self._style_axes()

        step = self.time_step.get()

        # Update time label
        if self.yarn_data[0] is not None:
            times = self.yarn_data[0][0]
            if step < len(times):
                self.time_label.config(text=f"t = {times[step]:.4f} s")

        # Axes setup
        self.ax3d.set_title("3D View", color=COLORS['text'], fontsize=9)
        self.ax3d.set_xlabel("X (m)", fontsize=7)
        self.ax3d.set_ylabel("Y (m)", fontsize=7)
        self.ax3d.set_zlabel("Z (m)", fontsize=7)
        self.ax3d.set_xlim(self.global_bounds['x'])
        self.ax3d.set_ylim(self.global_bounds['y'])
        self.ax3d.set_zlim(self.global_bounds['z'])

        plane = self.plane_2d.get()
        axis_labels = {'XY': ('X (m)', 'Y (m)', 0, 1),
                       'XZ': ('X (m)', 'Z (m)', 0, 2),
                       'YZ': ('Y (m)', 'Z (m)', 1, 2)}
        xl, yl, ix, iy = axis_labels[plane]
        bound_keys = {0: 'x', 1: 'y', 2: 'z'}
        self.ax2d.set_title(f"2D View — {plane} Plane",
                            color=COLORS['text'], fontsize=9)
        self.ax2d.set_xlabel(xl, color=COLORS['text'], fontsize=7)
        self.ax2d.set_ylabel(yl, color=COLORS['text'], fontsize=7)
        self.ax2d.set_xlim(self.global_bounds[bound_keys[ix]])
        self.ax2d.set_ylim(self.global_bounds[bound_keys[iy]])
        self.ax2d.set_aspect('equal')
        self.ax2d.grid(True, color='#1E293B', linewidth=0.5)

        yarn_styles = [
            (COLORS['yarn1_nodes'], COLORS['yarn1_spline'], 'Yarn 1'),
            (COLORS['yarn2_nodes'], COLORS['yarn2_spline'], 'Yarn 2'),
        ]

        for i, (splines, (nc, sc, label)) in enumerate(
                zip(self.splines, yarn_styles)):
            if splines is None:
                continue
            sx, sy, sz, _ = splines[step]
            # Marker positions
            data = self.yarn_data[i]
            if data:
                _, X, Y, Z, _ = data
                mx, my, mz = X[step], Y[step], Z[step]
                pts = np.stack([mx, my, mz], axis=1)
                self.ax3d.scatter(mx, my, mz, s=15, color=nc, zorder=5,
                                  label=f"{label} nodes")
                self.ax2d.scatter(pts[:, ix], pts[:, iy], s=15, color=nc,
                                  zorder=5, label=f"{label} nodes")

            # Spline curve
            self.ax3d.plot(sx, sy, sz, '-', color=sc, lw=1.5,
                           label=f"{label} spline")
            pts_s = np.stack([sx, sy, sz], axis=1)
            self.ax2d.plot(pts_s[:, ix], pts_s[:, iy], '-', color=sc,
                           lw=1.5, label=f"{label} spline")

        # Contact highlights — use first available algorithm's results
        if self.last_results:
            first_result = next(iter(self.last_results.values()))
            contacts = first_result['contacts']
            if contacts:
                c_pts1 = np.array([c['pos1'] for c in contacts])
                c_pts2 = np.array([c['pos2'] for c in contacts])
                all_c  = np.vstack([c_pts1, c_pts2])

                # 3D
                self.ax3d.scatter(all_c[:, 0], all_c[:, 1], all_c[:, 2],
                                  s=30, color=COLORS['contact'], zorder=10,
                                  label='Contact', marker='x')
                # Draw lines between contact pairs
                for c in contacts[:50]:  # cap at 50 for performance
                    xs = [c['pos1'][0], c['pos2'][0]]
                    ys = [c['pos1'][1], c['pos2'][1]]
                    zs = [c['pos1'][2], c['pos2'][2]]
                    self.ax3d.plot(xs, ys, zs, '-',
                                   color=COLORS['contact'], lw=0.5,
                                   alpha=0.4)

                # 2D
                self.ax2d.scatter(all_c[:, ix], all_c[:, iy], s=30,
                                  color=COLORS['contact'], zorder=10,
                                  label='Contact', marker='x')

        self.ax3d.legend(fontsize=6, loc='upper left',
                         facecolor=COLORS['panel'], labelcolor=COLORS['text'])
        self.ax2d.legend(fontsize=6, loc='upper left',
                         facecolor=COLORS['panel'], labelcolor=COLORS['text'])

        self.canvas.draw_idle()

    # ── HELPERS ──────────────────────────────────────────────

    def _on_slider(self, _=None):
        self.last_results = {}   # clear old contact highlights
        self._update_plot()

    def _set_plane(self, plane):
        self.plane_2d.set(plane)
        self._update_plot()

    def _set_status(self, msg):
        self.status_var.set(msg)
        self.root.update_idletasks()

    def _clear_results(self):
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete('1.0', tk.END)
        self.results_text.config(state=tk.NORMAL)

    def _write_results(self, text, tag=None):
        self.results_text.config(state=tk.NORMAL)
        if tag:
            self.results_text.insert(tk.END, text, tag)
        else:
            self.results_text.insert(tk.END, text)
        self.results_text.see(tk.END)

    def _export_csv(self):
        if not self.last_results:
            messagebox.showinfo("Nothing to export",
                                "Run analysis first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            title="Export contact results"
        )
        if not path:
            return

        import csv
        step = self.time_step.get()
        t_val = self.yarn_data[0][0][step] if self.yarn_data[0] else step

        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['algorithm', 'timestep', 'time_s',
                             'time_ms', 'memory_kb', 'n_contacts',
                             'j', 'k', 'dist_m', 'penetration_m',
                             'pos1_x', 'pos1_y', 'pos1_z',
                             'pos2_x', 'pos2_y', 'pos2_z'])
            for name, res in self.last_results.items():
                if not res['contacts']:
                    writer.writerow([name, t_val,
                                     f"{res['time_s']:.6f}",
                                     f"{res['time_s']*1000:.3f}",
                                     f"{res['memory_kb']:.1f}",
                                     0] + [''] * 10)
                for c in res['contacts']:
                    writer.writerow([
                        name, t_val,
                        f"{res['time_s']:.6f}",
                        f"{res['time_s']*1000:.3f}",
                        f"{res['memory_kb']:.1f}",
                        res['n_contacts'],
                        c['j'], c['k'],
                        f"{c['dist']:.6e}",
                        f"{c['penetration']:.6e}",
                        f"{c['pos1'][0]:.6e}",
                        f"{c['pos1'][1]:.6e}",
                        f"{c['pos1'][2]:.6e}",
                        f"{c['pos2'][0]:.6e}",
                        f"{c['pos2'][1]:.6e}",
                        f"{c['pos2'][2]:.6e}",
                    ])

        messagebox.showinfo("Exported", f"Results saved to {path}")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1280x750")
    app = ContactFramework(root)
    root.mainloop()
