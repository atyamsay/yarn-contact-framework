"""
algorithms.py
=============
Contact search algorithm implementations.

HOW TO ADD A NEW ALGORITHM
---------------------------
1. Write a function with this exact signature:

       def algo_myname(spline1, spline2, d_min) -> tuple[list, np.ndarray]:

   where:
       spline1, spline2  = tuple (sub_x, sub_y, sub_z, arc_s)  — from spline builder
       d_min             = float  contact distance threshold in metres
       returns           = (contacts_list, contact_matrix)

   contacts_list: list of dicts, each with keys:
       j, k             — indices into spline1 and spline2 sub-nodes (or segments)
       dist             — float, actual distance in metres
       penetration      — float, d_min - dist  in metres  (> 0 means overlap)
       pos1, pos2       — np.ndarray shape (3,)  contact location on each yarn

   contact_matrix: np.ndarray bool, shape (N, M) or (S1, S2)
       True where contact detected

2. Add one entry to REGISTRY at the bottom of this file:
       "My Algorithm Name": algo_myname

That's it. The framework picks it up automatically.
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# ALGORITHM 1 — BRUTE FORCE  O(N²)
# ─────────────────────────────────────────────────────────────────────────────

def algo_brute_force(spline1, spline2, d_min):
    """
    Brute-Force pairwise distance check.

    Checks every sub-node of yarn 1 against every sub-node of yarn 2.
    Vectorised using numpy broadcasting so no Python loops —
    the full (N×M) distance matrix is computed in one operation.

    This is the reference/ground-truth algorithm.
    All other algorithms are validated against this one.

    Complexity : O(N * M)  where N, M = number of sub-nodes per yarn
    Memory     : O(N * M)  for the distance matrix
    """
    sx1, sy1, sz1, _ = spline1
    sx2, sy2, sz2, _ = spline2

    # Broadcasting: (N,1) minus (1,M) gives (N,M) difference matrix
    dx = sx1[:, None] - sx2[None, :]
    dy = sy1[:, None] - sy2[None, :]
    dz = sz1[:, None] - sz2[None, :]
    D  = np.sqrt(dx**2 + dy**2 + dz**2)

    contact_matrix = D <= d_min
    js, ks = np.where(contact_matrix)

    contacts = []
    for j, k in zip(js, ks):
        contacts.append({
            'j'          : int(j),
            'k'          : int(k),
            'dist'       : float(D[j, k]),
            'penetration': float(d_min - D[j, k]),
            'pos1'       : np.array([sx1[j], sy1[j], sz1[j]]),
            'pos2'       : np.array([sx2[k], sy2[k], sz2[k]]),
        })

    return contacts, contact_matrix


# ─────────────────────────────────────────────────────────────────────────────
# ALGORITHM 2 — SPATIAL HASHING  O(N) build, O(1) lookup
# ─────────────────────────────────────────────────────────────────────────────

def _spatial_hash_reference(spline1, spline2, d_min):
    """
    ORIGINAL loop-based Spatial Hash — kept as the readable reference.
    No longer used by the framework (algo_spatial_hash below replaces
    it), but useful for understanding the idea line by line, and for
    validating that the fast version gives identical results.
    """
    sx1, sy1, sz1, _ = spline1
    sx2, sy2, sz2, _ = spline2
    N = len(sx1)
    M = len(sx2)
    cell = d_min  # cell size = contact threshold

    # --- Build: hash every yarn-2 sub-node into a cell ---
    table = {}
    for k in range(M):
        key = (int(np.floor(sx2[k] / cell)),
               int(np.floor(sy2[k] / cell)),
               int(np.floor(sz2[k] / cell)))
        if key not in table:
            table[key] = []
        table[key].append(k)

    # --- Query: for each yarn-1 sub-node, check 27 neighbour cells ---
    contact_matrix = np.zeros((N, M), dtype=bool)
    contacts = []

    offsets = (-1, 0, 1)
    for j in range(N):
        cx = int(np.floor(sx1[j] / cell))
        cy = int(np.floor(sy1[j] / cell))
        cz = int(np.floor(sz1[j] / cell))

        for dcx in offsets:
            for dcy in offsets:
                for dcz in offsets:
                    for k in table.get((cx+dcx, cy+dcy, cz+dcz), []):
                        dx = sx1[j] - sx2[k]
                        dy = sy1[j] - sy2[k]
                        dz = sz1[j] - sz2[k]
                        dist = (dx*dx + dy*dy + dz*dz) ** 0.5
                        if dist <= d_min:
                            contact_matrix[j, k] = True
                            contacts.append({
                                'j'          : j,
                                'k'          : k,
                                'dist'       : float(dist),
                                'penetration': float(d_min - dist),
                                'pos1'       : np.array([sx1[j], sy1[j], sz1[j]]),
                                'pos2'       : np.array([sx2[k], sy2[k], sz2[k]]),
                            })

    return contacts, contact_matrix


def algo_spatial_hash(spline1, spline2, d_min):
    """
    Spatial Hashing contact search.  (VECTORISED)

    Same idea as the reference version above: divide 3D space into
    cubic cells of side length d_min. Two points closer than d_min
    MUST be in the same cell or in directly neighbouring cells —
    points in far-apart cells are never compared at all.

    Best case: yarns far apart → few candidate pairs → very fast.
    Worst case: yarns fully overlapping → many candidates → ~O(N²).

    What changed vs the reference: the old version walked through
    everything one point at a time with Python loops. This version
    performs the same steps, but each step runs on ALL points at once:

      1. Cell coordinates of every point        → one array operation
      2. Each 3D cell → one ID number (a code)  → one array operation
      3. Sort yarn-2 points by cell code        → one argsort
      4. For each of the 27 neighbour offsets   → binary search
         (searchsorted) finds, for ALL yarn-1 points simultaneously,
         which yarn-2 points sit in that neighbour cell
      5. Candidate pairs collected into flat index arrays
      6. ONE vectorised distance computation over all candidates

    The only remaining loop runs exactly 27 times (neighbour offsets)
    — independent of the number of points. Results are identical to
    the reference implementation.

    Complexity : O((N+M) log M) sort/search + O(C) distances,
                 C = number of candidate pairs
    Memory     : O(N + M + C)

    Reference: Teschner et al., "Optimized Spatial Hashing for Collision
               Detection of Deformable Objects", SCA 2003.
    """
    sx1, sy1, sz1, _ = spline1
    sx2, sy2, sz2, _ = spline2
    N = len(sx1)
    M = len(sx2)
    cell = d_min  # cell size = contact threshold

    pts1 = np.stack([sx1, sy1, sz1], axis=1)            # (N, 3)
    pts2 = np.stack([sx2, sy2, sz2], axis=1)            # (M, 3)

    # ── Step 1: integer cell coordinates of every point, all at once ──
    keys1 = np.floor(pts1 / cell).astype(np.int64)      # (N, 3)
    keys2 = np.floor(pts2 / cell).astype(np.int64)      # (M, 3)

    # ── Step 2: encode each 3D cell (ix,iy,iz) into ONE unique number ──
    # (so cells can be sorted and binary-searched like a phone book).
    # Shift so all coordinates are ≥ 0, then pack: ((ix*Sy)+iy)*Sz+iz.
    lo   = np.minimum(keys1.min(axis=0), keys2.min(axis=0)) - 1
    hi   = np.maximum(keys1.max(axis=0), keys2.max(axis=0)) + 1
    span = hi - lo + 1                                   # cells per axis

    def encode(keys):
        k = keys - lo
        return (k[:, 0] * span[1] + k[:, 1]) * span[2] + k[:, 2]

    codes1 = encode(keys1)                               # (N,)
    codes2 = encode(keys2)                               # (M,)

    # ── Step 3: group yarn-2 points by cell, via ONE sort ─────────────
    order2        = np.argsort(codes2, kind='stable')    # yarn-2 indices,
    codes2_sorted = codes2[order2]                       # sorted by cell

    # ── Step 4: for each of the 27 neighbour offsets, find candidates ─
    # An offset (dx,dy,dz) in cell space = a fixed number added to the code.
    js_parts, ks_parts = [], []
    for dcx in (-1, 0, 1):
        for dcy in (-1, 0, 1):
            for dcz in (-1, 0, 1):
                code_shift = (dcx * span[1] + dcy) * span[2] + dcz
                target = codes1 + code_shift             # (N,) cell to look in

                # Binary search: where does each target cell's group
                # start and end in the sorted yarn-2 list?
                left  = np.searchsorted(codes2_sorted, target, side='left')
                right = np.searchsorted(codes2_sorted, target, side='right')
                counts = right - left                    # candidates per j
                total  = int(counts.sum())
                if total == 0:
                    continue

                # ── Step 5: expand groups into flat (j, k) pair arrays ─
                js = np.repeat(np.arange(N), counts)
                # position of each pair inside its own group: 0,1,2,...
                grp_start = np.repeat(np.cumsum(counts) - counts, counts)
                within    = np.arange(total) - grp_start
                ks = order2[np.repeat(left, counts) + within]

                js_parts.append(js)
                ks_parts.append(ks)

    if not js_parts:           # yarns nowhere near each other
        return [], np.zeros((N, M), dtype=bool)

    js_all = np.concatenate(js_parts)
    ks_all = np.concatenate(ks_parts)

    # ── Step 6: ONE distance computation for ALL candidate pairs ──────
    diff = pts1[js_all] - pts2[ks_all]                   # (C, 3)
    dist = np.linalg.norm(diff, axis=1)                  # (C,)

    hit  = dist <= d_min
    js_h = js_all[hit]
    ks_h = ks_all[hit]
    d_h  = dist[hit]

    contact_matrix = np.zeros((N, M), dtype=bool)
    contact_matrix[js_h, ks_h] = True

    contacts = []
    for j, k, d in zip(js_h, ks_h, d_h):
        contacts.append({
            'j'          : int(j),
            'k'          : int(k),
            'dist'       : float(d),
            'penetration': float(d_min - d),
            'pos1'       : pts1[j].copy(),
            'pos2'       : pts2[k].copy(),
        })

    return contacts, contact_matrix


# ─────────────────────────────────────────────────────────────────────────────
# ALGORITHM 3 — CAPSULE / SEGMENT-TO-SEGMENT
# ─────────────────────────────────────────────────────────────────────────────

def _segment_segment_dist(p1, p2, q1, q2):
    """
    Minimum distance between line segment P1→P2 and Q1→Q2.
    Closed-form analytical solution.

    Returns (distance, t_p, t_q) where t_p, t_q in [0,1] are the
    parameter values of the closest points on each segment.
    """
    d1 = p2 - p1
    d2 = q2 - q1
    r  = p1 - q1
    a  = np.dot(d1, d1)
    e  = np.dot(d2, d2)
    f  = np.dot(d2, r)
    EPS = 1e-10

    if a <= EPS and e <= EPS:
        return np.linalg.norm(r), 0.0, 0.0

    if a <= EPS:
        tp = 0.0
        tq = np.clip(f / e, 0.0, 1.0)
    else:
        c = np.dot(d1, r)
        if e <= EPS:
            tq = 0.0
            tp = np.clip(-c / a, 0.0, 1.0)
        else:
            b     = np.dot(d1, d2)
            denom = a * e - b * b
            tp    = np.clip((b*f - c*e) / denom, 0.0, 1.0) \
                    if abs(denom) > EPS else 0.0
            tq = (b * tp + f) / e
            if tq < 0.0:
                tq = 0.0
                tp = np.clip(-c / a, 0.0, 1.0)
            elif tq > 1.0:
                tq = 1.0
                tp = np.clip((b - c) / a, 0.0, 1.0)

    cp = p1 + tp * d1
    cq = q1 + tq * d2
    return float(np.linalg.norm(cp - cq)), float(tp), float(tq)


def algo_capsule(spline1, spline2, d_min):
    """
    Capsule / Segment-to-Segment contact search.  (VECTORISED)

    Treats the yarn as a chain of cylindrical capsules — one capsule
    per consecutive pair of sub-nodes. Computes the analytical minimum
    distance between every pair of segments (one from each yarn).

    Contact: distance ≤ d_min  (= sum of yarn radii).

    Unlike brute force (which samples at discrete node positions),
    this checks the continuous geometry between nodes, so it can
    detect contacts that fall between two sample points.

    Implementation note: this used to loop over all S1×S2 segment
    pairs in Python (~36 million function calls for a full Analyze All
    sweep → several minutes). It now computes ALL pairs at once with
    numpy broadcasting — same mathematics, same results, ~100× faster.
    The old single-pair function _segment_segment_dist() is kept above
    as the readable reference version.

    Complexity : O(S1 * S2)  where S = N-1 segments ≈ N
    Memory     : O(S1 * S2)

    Note: because this checks segment geometry rather than node positions,
    the contact locations and count will differ slightly from brute force.
    This is physically more correct, not an error.

    Reference: Ericson, "Real-Time Collision Detection", Ch.5, 2004.
    """
    sx1, sy1, sz1, _ = spline1
    sx2, sy2, sz2, _ = spline2

    pts1 = np.stack([sx1, sy1, sz1], axis=1)   # (N, 3)
    pts2 = np.stack([sx2, sy2, sz2], axis=1)   # (M, 3)

    P1 = pts1[:-1]                 # (S1, 3) segment start points, yarn 1
    D1 = pts1[1:] - pts1[:-1]      # (S1, 3) segment direction vectors
    Q1 = pts2[:-1]                 # (S2, 3) segment start points, yarn 2
    D2 = pts2[1:] - pts2[:-1]      # (S2, 3)

    S1 = len(P1)
    S2 = len(Q1)
    EPS = 1e-10

    # Scalars per segment / per pair (names match _segment_segment_dist)
    a = np.einsum('ij,ij->i', D1, D1)            # (S1,)   |d1|²
    e = np.einsum('ij,ij->i', D2, D2)            # (S2,)   |d2|²
    b = D1 @ D2.T                                # (S1,S2) d1·d2

    r = P1[:, None, :] - Q1[None, :, :]          # (S1,S2,3) p1 - q1
    c = np.einsum('ik,ijk->ij', D1, r)           # (S1,S2) d1·r
    f = np.einsum('jk,ijk->ij', D2, r)           # (S1,S2) d2·r

    A = a[:, None]                               # broadcast to (S1,S2)
    E = e[None, :]
    A_safe = np.maximum(A, EPS)                  # avoid divide-by-zero for
    E_safe = np.maximum(E, EPS)                  # degenerate (point) segments

    # First guess for tp from the unclamped closest-point solution
    denom = A * E - b * b
    tp = np.where(np.abs(denom) > EPS,
                  np.clip((b * f - c * E) / np.where(np.abs(denom) > EPS,
                                                     denom, 1.0), 0.0, 1.0),
                  0.0)

    # tq from tp, then clamp tq to [0,1] and recompute tp where clamped
    tq = (b * tp + f) / E_safe

    low  = tq < 0.0
    high = tq > 1.0
    tq = np.clip(tq, 0.0, 1.0)
    tp = np.where(low,  np.clip(-c / A_safe, 0.0, 1.0), tp)
    tp = np.where(high, np.clip((b - c) / A_safe, 0.0, 1.0), tp)

    # Closest points on each segment, then pairwise distance
    CP = P1[:, None, :] + tp[..., None] * D1[:, None, :]   # (S1,S2,3)
    CQ = Q1[None, :, :] + tq[..., None] * D2[None, :, :]   # (S1,S2,3)
    dist = np.linalg.norm(CP - CQ, axis=2)                 # (S1,S2)

    contact_matrix = dist <= d_min
    iis, jjs = np.where(contact_matrix)

    contacts = []
    for i, j in zip(iis, jjs):
        contacts.append({
            'j'          : int(i),
            'k'          : int(j),
            'dist'       : float(dist[i, j]),
            'penetration': float(d_min - dist[i, j]),
            'pos1'       : CP[i, j].copy(),
            'pos2'       : CQ[i, j].copy(),
        })

    return contacts, contact_matrix


# ─────────────────────────────────────────────────────────────────────────────
# REGISTRY  —  add new algorithms here
# ─────────────────────────────────────────────────────────────────────────────

REGISTRY = {
    "Brute Force"  : algo_brute_force,
    "Spatial Hash" : algo_spatial_hash,
    "Capsule"      : algo_capsule,
    # "My New Algo" : algo_myname,   ← add here
}
