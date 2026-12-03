"""
CNG -> CCF SWC back-conversion with automatic scale reconciliation (converter version 9.2).

Pipeline:
  0. Detect the scale factor between Source and CNG (e.g. nm vs um, voxel vs um)
     and convert the Source to CNG units (microns).
     CNG unit check (9.2): CNG files are in micrometers, but a few are not (two FlyWire
     CNG files were in millimeters). When the Source unit is known (declared in its
     header, or given with --scale) and the CNG is 1000 times smaller or larger than that
     unit implies, the CNG is taken to be in millimeters (or nanometers), but only if,
     read in micrometers, it would not be neuron-sized (its farthest node less than 1 um
     or more than 10 cm from its root) while rescaled it would be. Its coordinates and
     radii are then multiplied by 1000 (or 0.001) before the fit, the output is in
     micrometers as always, and the header and the log say so. Every other pair is
     converted exactly as in 9.1.
  1. Pin the roots: the CNG root goes to the Source root (exact translation).
  2. First estimate: 3 anchors (root, furthest tip, furthest branch point), Kabsch.
  3. Whole-tree fit: every CNG node is fitted to the nearest Source segment by a
     root-pinned trimmed ICP, starting from the anchor estimate. The better of the two
     is kept, so the result is never worse than the anchor estimate.
  4. Consensus fit (v9), only if the fit is still outside the tolerance: nodes (or
     branches) of the two trees are paired without any placement, and the rigid placement
     on which most pairs agree is taken. Edited nodes take no part, so one step covers a
     rotation, a moved soma point and a mirror image.
  5. Local fit with the root free, if still outside the tolerance: a trimmed ICP from the
     current placement with the translation free, as it is and refitted on the nodes that
     already lie on the Source (within the tolerance, then within 0.1 um).
  6. 24-start searches, only if the placement is then neither within the tolerance nor
     confirmed and fewer than 80% of the nodes are within the tolerance: 24 principal-axis
     starts with the root pinned, the same with the translation free, and the whole fit on
     the mirrored CNG.
  One rule at every step. A later placement replaces the current one only when (a) it is
  decisively better by the 95th percentile (within the tolerance and at most half the
  current value, or at least a 90% cut; outside the tolerance not if the current placement
  has clearly more coinciding nodes), or (b) it puts clearly more nodes exactly on the
  Source: at least 10 percentage points more nodes within 0.1 um, and at least 8 nodes.
  A placement within the tolerance that keeps the soma point within the tolerance of the
  Source root is also taken.
  Two measures are written in the header: the node p95, and the number of coinciding
  nodes (within 0.1 um of the Source). A placement is confirmed when the p95 is within
  the tolerance, or when at least half of the nodes coincide (the others were edited).
  A soma shift or a mirror image is written in the header.
  7. Apply the transform (rigid; with a mirror when one was found) to the CNG tree;
     nothing else is changed.
Node distances are summarized by the nearest-rank 95th percentile over every node except
the soma point and NMO's two artificial soma points, the same as the validator.
Output is always in microns (CNG units).

Contact: NeuroMorpho.Org / Sumit Nanda (snanda@mednet.ucla.edu)
"""
import itertools
import os
import re

import numpy as np
from scipy.spatial import cKDTree

# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def read_swc(file_path):
    """Return (points array Nx7, header lines)."""
    points, header = [], []
    with open(file_path, "r", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                header.append(s)
                continue
            p = s.split()
            if len(p) < 7:
                continue
            points.append([int(float(p[0])), int(float(p[1])),
                           float(p[2]), float(p[3]), float(p[4]),
                           float(p[5]), int(float(p[6]))])
    if not points:
        raise ValueError(f"No SWC nodes found in {os.path.basename(file_path)}")
    return np.array(points, dtype=float), header


def header_units(header):
    """Look for a declared unit in the header (e.g. navis/FlyWire: 'units': '1 nanometer')."""
    txt = " ".join(header).lower()
    if re.search(r"nanomet|\bnm\b", txt):
        return "nm"
    if re.search(r"micromet|micron|\bum\b|µm", txt):
        return "um"
    return None


def root_index(points):
    idx = np.where(points[:, 6] == -1)[0]
    return int(idx[0]) if len(idx) else 0


# --------------------------------------------------------------------------
# Step 0: scale detection
# --------------------------------------------------------------------------
def _size_metrics(points):
    """Rotation/translation-invariant size measures. NMO's two artificial soma points are
    left out: in a 20-node neuron they alone can add 10-15% to the cable length."""
    keep = ~artificial_soma_mask(points)
    root = points[root_index(points), 2:5]
    xyz = points[keep, 2:5]
    max_reach = np.linalg.norm(xyz - root, axis=1).max()              # furthest point from root
    rg = np.sqrt(((xyz - xyz.mean(axis=0)) ** 2).sum(axis=1).mean())  # radius of gyration
    a, b = _segments(points)
    cable = float(np.linalg.norm(b - a, axis=1).sum())
    return np.array([max_reach, rg, cable])


def detect_scale(source_points, cng_points, header=None, snap_window=2.0):
    """
    Returns (factor, info) where source_um = source / factor.

    Unit conventions differ by powers of ten (nm, um, mm) or by a voxel size, while NMO
    edits and the three-point soma change the size of a small tree by tens of percent.
    So the measured Source/CNG size ratio is snapped to the nearest power of ten when it
    is within a factor of `snap_window` (2) of it: 0.5 to 2 means same units, 500 to 2000
    means nanometers. Only a ratio more than 2x from every power of ten (for example
    3.3 for 0.3 um voxels) is applied as a measured, isotropic voxel scale. Voxel sizes
    between 0.5 and 2 um cannot be told apart from edits: pass --scale for those.
    """
    ms, mc = _size_metrics(source_points), _size_metrics(cng_points)
    valid = (mc > 0) & (ms > 0)
    if not valid.any():
        raise ValueError("cannot measure tree size (no cable)")
    ratios = ms[valid] / mc[valid]
    raw = float(np.median(ratios))
    spread = float(ratios.max() / ratios.min()) if len(ratios) > 1 else 1.0
    warnings = []

    k = int(round(np.log10(raw)))
    if abs(np.log10(raw) - k) <= np.log10(snap_window):
        factor = float(10.0 ** k)
        kind = {0: "same units", 3: "nanometers -> microns", -3: "millimeters -> microns"}.get(
            k, f"power of ten (10^{k})")
        if abs(raw / factor - 1) > 0.25:
            warnings.append(f"Measured size ratio {raw:.4g} was taken as {factor:g} ({kind}); "
                            "if the Source is in voxel units, pass --scale.")
    else:
        factor, kind = raw, "non-standard (e.g. voxel -> micron), isotropic"
        warnings.append(f"Applied a measured scale of {raw:.4g}; pass --scale to set it exactly.")

    declared = header_units(header or [])
    if declared == "nm" and factor != 1000:
        warnings.append(f"Header says nanometers but measured ratio is {raw:.4g}.")
    if declared == "um" and factor != 1:                                   # 9.2
        warnings.append(f"Header says micrometers but measured ratio is {raw:.4g}.")
    if spread > 1.15:
        warnings.append(f"Size metrics disagree (spread {spread:.2f}x): trees may differ "
                        "substantially or scaling may be anisotropic; check the output.")
    return factor, {"raw_ratio": raw, "factor": factor, "kind": kind, "metric_ratios": ratios.tolist(),
                    "metric_spread": spread, "declared_units": declared, "warnings": warnings}


DECLARED_FACTOR = {"nm": 1000.0, "um": 1.0}       # Source units per micron for a unit declared in a header
NEURON_REACH_UM = (1.0, 1.0e5)                    # root to farthest node of any neuron: 1 um to 10 cm
CNG_UNITS = {3: ("millimeters", 1000.0), -3: ("nanometers", 0.001)}   # 10^k: name, um per CNG unit


def check_cng_unit(cng_points, source_per_um, raw_ratio):
    """CNG unit check (9.2). source_per_um: the known Source unit (from its header or from
    --scale); raw_ratio: measured Source/CNG size ratio. Returns (um per CNG unit, name, reach):
    (1.0, None, reach) unless the CNG is 1000 times off from micrometers AND, read in
    micrometers, its farthest node would be less than 1 um or more than 10 cm from its root
    while rescaled it would not. A CNG that looks neuron-sized in micrometers is never
    rescaled: then the declared Source unit is the one in doubt, and the measured ratio is
    used as in 9.1 (with a warning)."""
    reach = float(_size_metrics(cng_points)[0])
    if not (source_per_um and raw_ratio > 0 and np.isfinite(raw_ratio)):
        return 1.0, None, reach
    implied = raw_ratio / source_per_um             # micrometers per CNG unit, if the Source unit is right
    k = int(round(np.log10(implied)))
    if k not in CNG_UNITS or abs(np.log10(implied) - k) > np.log10(2.0):
        return 1.0, None, reach
    name, um_per_unit = CNG_UNITS[k]
    lo, hi = NEURON_REACH_UM
    if lo <= reach <= hi or not lo <= reach * um_per_unit <= hi:
        return 1.0, None, reach
    return um_per_unit, name, reach


# --------------------------------------------------------------------------
# Steps 1-3 (original method)
# --------------------------------------------------------------------------
def find_key_points(points):
    ri = root_index(points)
    root = points[ri, 2:5]
    all_ids, parent_ids = set(points[:, 0]), set(points[:, 6])

    tip_ids = all_ids - parent_ids
    tips = points[np.isin(points[:, 0], list(tip_ids))]
    order = np.argsort(np.linalg.norm(tips[:, 2:5] - root, axis=1))[::-1]
    furthest_tip = tips[order[0], 2:5]

    counts = {}
    for pid in points[:, 6]:
        counts[pid] = counts.get(pid, 0) + 1
    branch_ids = [pid for pid, c in counts.items() if c > 1 and pid != -1]
    branches = points[np.isin(points[:, 0], branch_ids)]

    if branches.shape[0] > 0:
        furthest_branch = branches[np.argmax(np.linalg.norm(branches[:, 2:5] - root, axis=1)), 2:5]
    else:
        id2i = {int(r[0]): i for i, r in enumerate(points)}
        path, cur = [], int(tips[order[0], 0])
        while cur != -1 and cur in id2i:
            i = id2i[cur]
            path.append(points[i, 2:5])
            cur = int(points[i, 6])
        furthest_branch = path[len(path) // 2] if path else root
    return root, furthest_tip, furthest_branch


def compute_svd_rotation(source, target):
    cs, ct = source - source.mean(axis=0), target - target.mean(axis=0)
    U, _, Vt = np.linalg.svd(cs.T @ ct)
    Rm = Vt.T @ U.T
    if np.linalg.det(Rm) < 0:
        Vt[-1, :] *= -1
        Rm = Vt.T @ U.T
    return Rm


def apply_transformation(points, rotation_matrix, translation):
    out = points.copy()
    out[:, 2:5] = points[:, 2:5] @ rotation_matrix.T + translation
    return out


# --------------------------------------------------------------------------
# Whole-tree fit (row-vector convention inside: x @ r maps CNG onto Source)
# --------------------------------------------------------------------------
def _parent_index(points):
    ids = points[:, 0].astype(np.int64)
    pos = {int(v): i for i, v in enumerate(ids)}
    return np.array([pos.get(int(p), -1) for p in points[:, 6]], dtype=np.int64)


def artificial_soma_mask(points):
    """True for NMO's two artificial soma points: type-1 leaf children of the root with
    the root's radius, one radius from it and antipodal (5% tolerance)."""
    mask = np.zeros(len(points), bool)
    ri = root_index(points)
    r = points[ri, 5]
    if points[ri, 1] != 1 or r <= 0:
        return mask
    parents = set(points[:, 6].astype(np.int64).tolist())
    root_id, root_xyz = points[ri, 0], points[ri, 2:5]
    cand = [i for i in np.flatnonzero(points[:, 6] == root_id)
            if points[i, 1] == 1 and int(points[i, 0]) not in parents
            and abs(points[i, 5] - r) <= 0.05 * r
            and abs(np.linalg.norm(points[i, 2:5] - root_xyz) - r) <= 0.05 * r]
    if len(cand) == 2 and np.linalg.norm(points[cand, 2:5].sum(axis=0) - 2 * root_xyz) <= 0.05 * r:
        mask[cand] = True
    return mask


def _segments(points):
    """(parent point, child point) for every edge, without the artificial soma pair."""
    par = _parent_index(points)
    keep = (par >= 0) & ~artificial_soma_mask(points)
    return points[par[keep], 2:5], points[keep, 2:5]


class SegmentIndex:
    """Exact nearest-segment distance; segments are cut into pieces of at most
    max_piece um so the search stays local. Points farther than near_cap get the
    distance to the nearest piece midpoint (at most max_piece/2 too high)."""

    def __init__(self, a, b, max_piece=1.0, near_cap=10.0):
        v = b - a
        n = np.maximum(1, np.ceil(np.linalg.norm(v, axis=1) / max_piece).astype(int))
        seg = np.repeat(np.arange(len(a)), n)
        k = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        self.a = a[seg] + (k / n[seg])[:, None] * v[seg]
        self.v = v[seg] / n[seg][:, None]
        self.l2 = np.sum(self.v * self.v, axis=1)
        self.mid = self.a + self.v / 2
        self.reach = float(np.sqrt(self.l2.max()) / 2) if len(self.l2) else 0.0
        self.near_cap = near_cap
        self.tree = cKDTree(self.mid)

    def query(self, points, closest=False, chunk=4096):
        d0, j0 = self.tree.query(points)
        dist = d0.copy()
        near_pts = self.mid[j0].copy() if closest else None
        idx = np.flatnonzero(d0 <= self.near_cap)
        for s in range(0, len(idx), chunk):
            ii = idx[s:s + chunk]
            q = points[ii]
            cand = self.tree.query_ball_point(q, d0[ii] + self.reach + 1e-9, return_sorted=False)
            cnt = np.fromiter((len(c) for c in cand), int, len(cand))
            qi = np.repeat(np.arange(len(q)), cnt)
            si = np.fromiter(itertools.chain.from_iterable(cand), int, int(cnt.sum()))
            t = np.clip(np.divide(np.sum((q[qi] - self.a[si]) * self.v[si], axis=1), self.l2[si],
                                  out=np.zeros(len(si)), where=self.l2[si] > 0), 0, 1)
            proj = self.a[si] + t[:, None] * self.v[si]
            dd = np.linalg.norm(q[qi] - proj, axis=1)
            best = np.full(len(q), np.inf)
            np.minimum.at(best, qi, dd)
            dist[ii] = np.minimum(best, d0[ii])
            if closest:
                order = np.lexsort((dd, qi))
                first = order[np.r_[True, qi[order][1:] != qi[order][:-1]]]
                near_pts[ii[qi[first]]] = proj[first]
        return (dist, near_pts) if closest else dist


def _kabsch_rows(x, y):
    """Proper rotation r minimising |x @ r - y|, about the origin (no centring)."""
    u, _, vt = np.linalg.svd(x.T @ y)
    return u @ np.diag([1.0, 1.0, 1.0 if np.linalg.det(u @ vt) > 0 else -1.0]) @ vt


def _angle(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def _pinned_icp(x, index, r, iters=50, trim=0.8):
    """Root-pinned trimmed ICP: root-centred CNG nodes x onto the root-centred Source polyline."""
    for _ in range(iters):
        d, c = index.query(x @ r, closest=True)
        keep = d <= np.quantile(d, trim)
        new = _kabsch_rows(x[keep], c[keep])
        step = float(np.abs(new - r).max())
        r = new
        if step < 1e-10:
            break
    return r


def _even(points, n):
    return points if len(points) <= n else points[np.linspace(0, len(points) - 1, n).astype(int)]


def _objective(d):
    """Mean of the closest 80% of node distances: robust to nodes NMO edited."""
    k = max(1, int(np.ceil(0.8 * len(d))))
    return float(np.mean(np.partition(d, k - 1)[:k]))


def _p95(d):
    """95th percentile by nearest rank, exactly as the validator computes it."""
    d = np.sort(np.asarray(d, float))
    n = len(d)
    return float(d[min(int(np.searchsorted(np.arange(1.0, n + 1.0), 0.95 * n)), n - 1)])


def decisively_better(new_p95, old_p95, tolerance):
    """First way a later placement replaces an earlier one: it must make the tree coincide
    with the Source (95th percentile within the tolerance, and at most half the earlier
    value), or remove at least 90% of the earlier 95th percentile. A free translation lets
    small or edited trees slide along the Source, so anything weaker is not accepted. The
    validator uses the same rule."""
    return (new_p95 <= tolerance and new_p95 <= 0.5 * old_p95) or new_p95 <= 0.1 * old_p95


VERSION = "9.2"

COINCIDE_UM = 0.1        # um; a node this close to the Source is unchanged (coordinates are rounded to 0.01 um)
COINCIDE_GAIN = 0.10     # a later placement needs a share of coinciding nodes larger by this much ...
COINCIDE_MIN = 8         # ... and at least this many coinciding nodes
CONFIRMED_SHARE = 0.50   # placement confirmed: at least half of the nodes coincide with the Source
ORIENTED_SHARE = 0.80    # orientation not in doubt: this share of the nodes within the tolerance


def coincide_better(new, old):
    """Second way a later placement replaces an earlier one (v9, the second measure of
    success). NMO leaves most nodes of a tree untouched, and an untouched node returns to
    its Source position to within rounding. A placement that puts clearly more nodes
    exactly on the Source (within 0.1 um; at least 10 percentage points more, and at least
    8 nodes) is therefore the right one, even when the edited nodes keep the 95th
    percentile where it was. new, old: dicts with exact (fraction) and exact_n."""
    return (new["exact_n"] >= COINCIDE_MIN
            and (new["exact_n"] - old["exact_n"]) / max(new["scored_n"], 1) >= COINCIDE_GAIN - 1e-9)


def placement_confirmed(c):
    """At least half of the nodes (and at least 8) coincide with the Source."""
    return c["exact_n"] >= COINCIDE_MIN and c["exact"] >= CONFIRMED_SHARE


def p95_better(new, old, tolerance):
    """Decisively better by the 95th percentile. Outside the tolerance this does not count
    when the earlier placement has clearly more coinciding nodes: a placement that puts
    most of the tree exactly on the Source is not given up for one that only brings the
    edited nodes closer."""
    return (decisively_better(new["p95"], old["p95"], tolerance)
            and not (new["p95"] > tolerance and coincide_better(old, new)))


def placement_better(new, old, tolerance):
    """new, old: dicts with p95, exact_n (scored nodes within 0.1 um) and scored_n."""
    return p95_better(new, old, tolerance) or coincide_better(new, old)


def _free_icp(x, index, r, t, iters=100, trim=0.8):
    """Trimmed ICP with a free translation: x @ r + t onto the Source polyline."""
    for _ in range(iters):
        d, c = index.query(x @ r + t, closest=True)
        keep = d <= np.quantile(d, trim)
        xm, cm = x[keep].mean(axis=0), c[keep].mean(axis=0)
        new_r = _kabsch_rows(x[keep] - xm, c[keep] - cm)
        new_t = cm - xm @ new_r
        step = max(float(np.abs(new_r - r).max()), float(np.abs(new_t - t).max()))
        r, t = new_r, new_t
        if step < 1e-10:
            break
    return r, t


# --------------------------------------------------------------------------
# Consensus fit (v9): place the tree from the nodes NMO left unchanged
# --------------------------------------------------------------------------
# Every other step matches a CNG node to the nearest point of the Source, so it needs a
# placement before it can tell which nodes agree. The consensus fit first finds
# correspondences that do not depend on any placement, then the rigid placement (rotation,
# translation, and a mirror image if that is what fits) on which the largest number of
# corresponding points agree. Edited nodes take no part in the fit, so the unchanged part
# of the tree is placed exactly, even when the soma point was moved or much of the tree
# was edited. Three kinds of correspondence, from the most specific to the most general:
#   structure     both trees have the same branching structure node for node (NMO moved
#                 nodes but added and removed none): nodes are paired by tree isomorphism.
#   fingerprints  every node with a parent and a child has a triangle parent-node-child;
#                 its three side lengths do not change under rotation, translation or
#                 mirroring, and an unedited stretch keeps them to within rounding.
#   branches      the tree is cut into branches by the elder rule of topological
#                 persistence (at each branch point the longest path to a tip continues,
#                 the others start a branch). The straight distance from the start of a
#                 branch to its tip survives resampling of the nodes in between, so
#                 branches are paired by that distance and by their path length.
FINGERPRINT_TOL = 0.04   # um; side lengths of matching triangles agree within this (rounding is 0.01)
MIN_SIDE = 0.2           # um; shorter triangle sides are not used as fingerprints
MIN_CHORD = 3.0          # um; shorter branches give no lever arm
PATH_TOL = 0.10          # relative; the path length of a branch changes with resampling and node moves
CONSENSUS_TRIALS = 4000
_FLIP = np.diag([-1.0, 1.0, 1.0])   # one mirrored axis; with any rotation, any mirror plane


def _tree(points, drop_artificial):
    keep = ~artificial_soma_mask(points) if drop_artificial else np.ones(len(points), bool)
    par = _parent_index(points)
    kids = [[] for _ in points]
    for k, p in enumerate(par):
        if p >= 0 and keep[k]:
            kids[p].append(k)
    return points[:, 2:5], par, kids, int(root_index(points)), keep


def _preorder(kids, root):
    order, stack = [], [root]
    while stack:
        u = stack.pop()
        order.append(u)
        stack.extend(kids[u])
    return order


def structural_pairs(S, C):
    """Node pairs (cng index, source index) from structure alone, or None if the trees differ."""
    xs, _, ks, rs, _ = S
    xc, _, kc, rc, _ = C

    def label(kids, root, xyz, table):
        lab, below = {}, {}
        for u in reversed(_preorder(kids, root)):
            lab[u] = table.setdefault(tuple(sorted(lab[c] for c in kids[u])), len(table))
            below[u] = sum(below[c] + float(np.linalg.norm(xyz[c] - xyz[u])) for c in kids[u])
        return lab, below

    table = {}
    lab_s, below_s = label(ks, rs, xs, table)
    lab_c, below_c = label(kc, rc, xc, table)
    if lab_s[rs] != lab_c[rc]:
        return None
    pairs, stack = [(rc, rs)], [(rc, rs)]
    while stack:
        v, u = stack.pop()
        a = sorted(kc[v], key=lambda c: (lab_c[c], below_c[c] + float(np.linalg.norm(xc[c] - xc[v]))))
        b = sorted(ks[u], key=lambda c: (lab_s[c], below_s[c] + float(np.linalg.norm(xs[c] - xs[u]))))
        for ca, sb in zip(a, b):
            pairs.append((ca, sb))
            stack.append((ca, sb))
    return np.array(pairs)


def _fingerprints(xyz, par, kids, keep):
    """(node, parent, child) triangles and their three side lengths."""
    tri, key = [], []
    for u in range(len(xyz)):
        p = par[u]
        if p < 0 or not keep[u]:
            continue
        for c in kids[u]:
            d1 = np.linalg.norm(xyz[u] - xyz[p])
            d2 = np.linalg.norm(xyz[c] - xyz[u])
            d3 = np.linalg.norm(xyz[c] - xyz[p])
            if min(d1, d2) >= MIN_SIDE:
                tri.append((u, p, c))
                key.append((d1, d2, d3))
    return np.array(tri, int).reshape(-1, 3), np.array(key, float).reshape(-1, 3)


def fingerprint_matches(S, C, max_per_node=3):
    """Matching triangles: rows (cng node, parent, child, source node, parent, child)."""
    tri_s, key_s = _fingerprints(S[0], S[1], S[2], S[4])
    tri_c, key_c = _fingerprints(C[0], C[1], C[2], C[4])
    if not len(tri_s) or not len(tri_c):
        return np.zeros((0, 6), int)
    hits = cKDTree(key_s).query_ball_point(key_c, FINGERPRINT_TOL, p=np.inf)
    out = []
    for k, h in enumerate(hits):
        if h and len(h) <= max_per_node:               # skip length patterns too common to be useful
            out.extend(np.concatenate([tri_c[k], tri_s[j]]) for j in h)
    return np.array(out, int).reshape(-1, 6)


def _branches(T):
    """Elder-rule branches of a tree: start node, tip node, path length, straight distance."""
    xyz, _, kids, root, _ = T
    height, tip = np.zeros(len(xyz)), np.arange(len(xyz))
    start, end, length = [], [], []
    for u in reversed(_preorder(kids, root)):
        if not kids[u]:
            continue
        h = [height[c] + float(np.linalg.norm(xyz[c] - xyz[u])) for c in kids[u]]
        k = int(np.argmax(h))
        for j, c in enumerate(kids[u]):
            if j != k:                                 # a shorter branch starts at u
                start.append(u), end.append(tip[c]), length.append(h[j])
        height[u], tip[u] = h[k], tip[kids[u][k]]
    start.append(root), end.append(tip[root]), length.append(height[root])
    a, b = np.array(start, int), np.array(end, int)
    return a, b, np.array(length), np.linalg.norm(xyz[a] - xyz[b], axis=1)


def branch_matches(S, C, max_per_branch=3):
    """Matching branches: rows (cng start, cng tip, source start, source tip)."""
    sa, sb, sl, sc = _branches(S)
    ca, cb, cl, cc = _branches(C)
    ks, kc = sc >= MIN_CHORD, cc >= MIN_CHORD
    if not ks.any() or not kc.any():
        return np.zeros((0, 4), int)
    sa, sb, sl, sc = sa[ks], sb[ks], sl[ks], sc[ks]
    ca, cb, cl, cc = ca[kc], cb[kc], cl[kc], cc[kc]
    hits = cKDTree(sc[:, None]).query_ball_point(cc[:, None], FINGERPRINT_TOL)
    out = []
    for i, h in enumerate(hits):
        h = [j for j in h if abs(sl[j] - cl[i]) <= PATH_TOL * max(sl[j], cl[i]) + 0.5]
        if h and len(h) <= max_per_branch:
            out.extend((ca[i], cb[i], sa[j], sb[j]) for j in h)
    return np.array(out, int).reshape(-1, 4)


def _kabsch_free(X, Y, allow_mirror):
    """Rigid fit X @ R + t -> Y; with allow_mirror, a reflection when that fits better."""
    xc, yc = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((X - xc).T @ (Y - yc))
    det = np.sign(np.linalg.det(U @ Vt))
    R = U @ Vt if (det < 0 and allow_mirror) else U @ np.diag([1.0, 1.0, det]) @ Vt
    return R, yc - xc @ R


def consensus(X, Y, tol, group=1, trials=CONSENSUS_TRIALS, seed=0, allow_mirror=True):
    """Rigid placement (rows: x @ R + t) that brings the most pairs X[i] -> Y[i] within tol.
    The pairs come in groups of `group` rows (1: single nodes, 2: branches, 3: triangles);
    each trial fits 4 nodes, 2 branches or 2 triangles. The search stops early once enough
    trials have been made for the share of agreeing pairs found so far."""
    n = len(X)
    units = n // group
    draw = 4 if group == 1 else 2
    if units < draw:
        return None
    rng = np.random.default_rng(seed)
    best, need, k = (0, None), trials, 0
    while k < min(trials, need):
        k += 1
        u = rng.choice(units, draw, replace=False)
        i = (u[:, None] * group + np.arange(group)[None]).ravel()
        dx = np.linalg.norm(X[i][:, None] - X[i][None], axis=2)
        dy = np.linalg.norm(Y[i][:, None] - Y[i][None], axis=2)
        if np.abs(dx - dy).max() > 2 * tol or dx.max() < 5.0:
            continue                                   # not one rigid body, or too small a lever arm
        R, t = _kabsch_free(X[i], Y[i], allow_mirror)
        count = int((np.linalg.norm(X @ R + t - Y, axis=1) <= tol).sum())
        if count > best[0]:
            best = (count, (R, t))
            if count >= 0.98 * n:
                break
            w = min(count / n, 0.999)                  # share of agreeing pairs so far
            need = max(300, int(5 * np.log(1e-6) / np.log(1 - w ** draw)))
    if best[1] is None:
        return None
    R, t = best[1]
    for _ in range(6):                                  # refine on the agreeing pairs only
        inl = np.linalg.norm(X @ R + t - Y, axis=1) <= tol
        if inl.sum() < 4:
            break
        R, t = _kabsch_free(X[inl], Y[inl], allow_mirror)
    return R, t


def _polish(x, index, R, t, tol, rounds=10):
    """Refit on the nodes that already lie within tol of the Source (closest points on its
    segments), so that nodes without a partner in the pairing also contribute. Keeps the
    handedness (mirrored or not) found by the consensus."""
    flip = _FLIP if np.linalg.det(R) < 0 else np.eye(3)
    for _ in range(rounds):
        d, c = index.query(x @ R + t, closest=True)
        inl = d <= tol
        if inl.sum() < 4:
            break
        new_r, new_t = _kabsch_free(x[inl] @ flip, c[inl], allow_mirror=False)
        new_r = flip @ new_r
        step = float(np.abs(new_r - R).max() + np.abs(new_t - t).max())
        R, t = new_r, new_t
        if step < 1e-9:
            break
    return R, t


CONSENSUS_NAMES = {"structure": "consensus fit (nodes paired by tree structure)",
                   "fingerprints": "consensus fit (nodes paired by local fingerprints)",
                   "branches": "consensus fit (branches paired by length)"}


def consensus_candidates(src_c, cng_c, index, tolerance=0.5, seed=0, allow_mirror=True):
    """Placements of the CNG on the Source from the three kinds of correspondence, in turn.
    Yields dict(r, t, pairing, pairs, agree) with points placed as x @ r + t; r is a
    reflection when the CNG is a mirror image. Two candidates per pairing: polished on the
    nodes within the tolerance, and on the nodes that coincide (within COINCIDE_UM)."""
    S, C = _tree(src_c, False), _tree(cng_c, True)
    scored = C[4].copy()
    scored[C[3]] = False
    x = C[0][scored]
    for how in ("structure", "fingerprints", "branches"):
        if how == "structure":
            pairs = structural_pairs(S, C)
            if pairs is None:
                continue
            X, Y, group = C[0][pairs[:, 0]], S[0][pairs[:, 1]], 1
        elif how == "fingerprints":
            m = fingerprint_matches(S, C)
            X, Y, group = C[0][m[:, :3].ravel()], S[0][m[:, 3:].ravel()], 3
        else:
            m = branch_matches(S, C)
            X, Y, group = C[0][m[:, :2].ravel()], S[0][m[:, 2:].ravel()], 2
        fit = consensus(X, Y, tolerance, group=group, seed=seed, allow_mirror=allow_mirror) if len(X) else None
        if fit is None:
            continue
        R, t = fit
        info = dict(pairing=how, pairs=int(len(X) // group),
                    agree=float(np.mean(np.linalg.norm(X @ R + t - Y, axis=1) <= tolerance)))
        R, t = _polish(x, index, R, t, tolerance)
        yield dict(r=R, t=t, **info)
        R2, t2 = _polish(x, index, R, t, COINCIDE_UM)
        if max(float(np.abs(R2 - R).max()), float(np.abs(t2 - t).max())) > 1e-9:
            yield dict(r=R2, t=t2, **info)


MIN_FREE_NODES = 10   # nodes (besides the root) needed before the root may be left free


def fit_placement(src_c, cng_c, R_anchor, tolerance=0.5, log=print, pin_root=False,
                  use_consensus=True, fallback=True, mirror=True):
    """Whole-tree fit of the CNG onto the Source, from the simplest step to the most general.

    src_c, cng_c: root-centred N x 7 arrays (Source already in um).
    R_anchor: column-convention rotation from the 3-anchor fit (p_source = R @ p_cng).
      1. the anchor rotation itself, and a root-pinned ICP from it (the better of the two);
      2. only if the 95th percentile of the node distances is still above `tolerance`:
         the consensus fit (rotation, translation and mirror image from the unchanged nodes);
      3. if still above the tolerance: a local fit with the root free from the current
         placement, as it is and refitted on the nodes that already lie on the Source;
      4. only if the placement is then neither within tolerance nor confirmed (at least
         half of the nodes coinciding with the Source) and fewer than 80% of the nodes are
         within the tolerance: 24 principal-axis starts with the root pinned, the same with
         the root free, and the whole fit on the mirrored CNG.
    A later step replaces an earlier one only when it is decisively better by the 95th
    percentile, or puts clearly more nodes exactly on the Source (placement_better).
    pin_root=True keeps the CNG root on the Source root (steps 1 and the pinned search only).
    Returns (R, t, stats): the CNG root goes to the Source root plus t. When
    stats["mirrored"] is True the CNG must be mirrored (x -> -x) before R is applied
    (see placed_points).
    """
    a, b = _segments(src_c)
    keep = ~artificial_soma_mask(cng_c)
    x = cng_c[keep, 2:5]
    if len(a) == 0 or len(x) < 3:
        return R_anchor, np.zeros(3), None
    scored = np.flatnonzero(keep) != root_index(cng_c)   # every node but the soma point
    index = SegmentIndex(a, b)
    fit_nodes = _even(x, 8000)
    zero = np.zeros(3)

    def score(r, label, t=zero, step="whole_tree"):
        d = index.query(x @ r + t)
        ds = d[scored]
        return dict(r=r, t=t, d=d, obj=_objective(d), p95=_p95(ds), method=label, step=step,
                    share=float(np.mean(ds <= tolerance)), exact=float(np.mean(ds <= COINCIDE_UM)),
                    exact_n=int(np.sum(ds <= COINCIDE_UM)), scored_n=int(len(ds)),
                    mirrored=bool(np.linalg.det(r) < 0), by=None)

    r_anchor = R_anchor.T
    tried = [score(r_anchor, "3 anchors", step="anchors"),
             score(_pinned_icp(fit_nodes, index, r_anchor), "3 anchors + whole-tree fit")]
    pinned = min(tried, key=lambda c: c["obj"])
    best, starts, cons = pinned, 0, None
    can_free = not pin_root and scored.sum() >= MIN_FREE_NODES

    def take(new, old):
        """new replaces old? Records why. The same rule at every step (placement_better);
        a placement within the tolerance that keeps the soma point within the tolerance of
        the Source root is also taken (the rule is stricter only because a free
        translation lets a tree slide)."""
        near = (new["p95"] <= tolerance and not new["mirrored"]
                and float(np.linalg.norm(new["t"])) <= tolerance)
        why = ("p95" if near or p95_better(new, old, tolerance) else
               "coinciding nodes" if coincide_better(new, old) else None)
        if why:
            new["by"] = why
        return why is not None

    # Step 2: consensus fit from the unchanged nodes
    if use_consensus and can_free and best["p95"] > tolerance:
        for c in consensus_candidates(src_c, cng_c, index, tolerance, allow_mirror=mirror):
            cand = score(c["r"], CONSENSUS_NAMES[c["pairing"]], c["t"], step="consensus")
            cand.update(pairing=c["pairing"], pairs=c["pairs"], agree=c["agree"])
            rank = lambda k: (k["p95"] <= tolerance, k["exact"], k["share"])  # noqa: E731
            if cons is None or rank(cand) > rank(cons):
                cons = cand
            if cons["share"] >= 0.95:
                break                                   # this pairing already explains the tree
        if cons is not None and take(cons, best):
            best = cons

    xs = _even(x[scored], 8000)

    def offer(r, t, label):
        """A nearest-point placement, as it is and refitted on the nodes that already lie on
        the Source (those within the tolerance, then those that coincide)."""
        nonlocal best
        flip = bool(np.linalg.det(r) < 0)
        placements = [(r, t)]
        for limit in (tolerance, COINCIDE_UM):
            r, t = _polish(xs, index, r, t, limit)
            placements.append((r, t))
        for k, (r1, t1) in enumerate(placements):
            cand = score(r1, label if k == 0 else label + "; refitted on the nodes on the Source", t1, step="fallback")
            if cand["mirrored"] == flip and take(cand, best):
                best = cand

    # Step 3: local fit with the root free, whenever the placement is still above the
    # tolerance. NMO sometimes moves the soma point itself; then no rotation about the pinned
    # root can fit, but the rest of the tree fits once the root is free.
    if fallback and can_free and best["p95"] > tolerance:
        for start in ([best] if best is pinned else [best, pinned]):
            if start["mirrored"]:
                offer(start["r"], start["t"], start["method"])
            else:
                r, t = _free_icp(xs, index, start["r"], start["t"])
                offer(r, t, start["method"] + "; local fit with the root free")

    # Step 4: 24-start searches, only when the placement is neither within the tolerance nor
    # confirmed by coinciding nodes, and the orientation is in doubt (fewer than 80% of the
    # nodes within the tolerance)
    oriented = best["share"] >= ORIENTED_SHARE
    if fallback and best["p95"] > tolerance and not placement_confirmed(best) and not oriented:
        y = _even(src_c[~artificial_soma_mask(src_c), 2:5], 2000)
        for free_root in ((False, True) if can_free else (False,)):
            if best["p95"] <= tolerance:
                break
            sub = _even(x[scored] if free_root else x, 2000)
            cx, cy = (sub.mean(axis=0), y.mean(axis=0)) if free_root else (zero, zero)
            _, vx = np.linalg.eigh((sub - cx).T @ (sub - cx))
            _, vy = np.linalg.eigh((y - cy).T @ (y - cy))
            found = None
            for perm in itertools.permutations(range(3)):
                for signs in itertools.product((-1.0, 1.0), repeat=3):
                    r = vx @ np.eye(3)[:, perm] @ np.diag(signs) @ vy.T
                    if np.linalg.det(r) < 0:
                        continue
                    starts += 1
                    if free_root:
                        r, t = _free_icp(sub, index, r, cy - cx @ r, iters=30)
                    else:
                        r, t = _pinned_icp(sub, index, r, iters=30), zero
                    obj = _objective(index.query(sub @ r + t))
                    if found is None or obj < found[0]:
                        found = (obj, r, t)
            if free_root:
                r, t = _free_icp(xs, index, found[1], found[2])
                offer(r, t, "24-start whole-tree search with the root free")
            else:
                offer(_pinned_icp(fit_nodes, index, found[1]), zero, "24-start whole-tree search")

    anchor = tried[0]
    shift = float(np.linalg.norm(best["t"]))
    r_out = _FLIP @ best["r"] if best["mirrored"] else best["r"]
    stats = {"method": best["method"], "step": "anchors" if best is anchor else best["step"], "starts_tried": starts,
             "median_before_um": float(np.median(anchor["d"][scored])),
             "median_after_um": float(np.median(best["d"][scored])),
             "p95_before_um": anchor["p95"], "p95_after_um": best["p95"],
             "p95_root_pinned_um": pinned["p95"],
             "root_pinned": shift <= COINCIDE_UM,
             "share_after": best["share"], "share_root_pinned": pinned["share"],
             "coinciding_after": best["exact"], "coinciding_n": best["exact_n"], "nodes_scored": int(scored.sum()),
             "coinciding_root_pinned": pinned["exact"],
             "placement_confirmed": bool(best["p95"] <= tolerance or placement_confirmed(best)),
             "accepted_by": best["by"],
             "consensus": (None if cons is None else
                           dict(pairing=cons["pairing"], pairs=cons["pairs"], agree=cons["agree"], p95_um=cons["p95"],
                                coinciding=cons["exact"], mirrored=cons["mirrored"], used=best is cons)),
             "mirrored": best["mirrored"], "p95_unmirrored_um": pinned["p95"] if best["mirrored"] else None,
             "soma_shift_um": shift,
             "angle_deg": _angle(r_out @ r_anchor.T),
             "accepted": best is not anchor}
    t_out = best["t"]

    # Mirror fallback: when nothing fits and the consensus could not tell, repeat the
    # fallback searches on the CNG mirrored through its root
    if (mirror and fallback and not oriented and best["p95"] > tolerance and not placement_confirmed(best)
            and not best["mirrored"]):
        flipped = cng_c.copy()
        flipped[:, 2] *= -1.0
        r_m = np.linalg.inv(compute_svd_rotation(np.vstack(find_key_points(src_c)), np.vstack(find_key_points(flipped))))
        r2, t2, s2 = fit_placement(src_c, flipped, r_m, tolerance=tolerance, log=lambda _: None, pin_root=pin_root,
                                   use_consensus=False, fallback=True, mirror=False)
        new = (dict(p95=s2["p95_after_um"], exact=s2["coinciding_after"], exact_n=s2["coinciding_n"],
                    scored_n=s2["nodes_scored"], t=t2, mirrored=True, by=None) if s2 else None)
        if new and take(new, best):
            s2.update(mirrored=True, p95_unmirrored_um=best["p95"], accepted_by=new["by"], step="fallback",
                      consensus=stats["consensus"], p95_before_um=stats["p95_before_um"],
                      median_before_um=stats["median_before_um"])
            stats, r_out, t_out = s2, r2.T, t2

    log(f"  rotation: {stats['method']}; node-to-Source p95 {stats['p95_before_um']:.3f} -> "
        f"{stats['p95_after_um']:.3f} um; {stats['coinciding_n']} of {stats['nodes_scored']} nodes coincide "
        f"with the Source ({stats['angle_deg']:.2f} deg from the anchor estimate)")
    if stats["mirrored"]:
        log(f"  [Note] mirror: the CNG is a mirror image of the Source; mirrored, node-to-Source p95 "
            f"{stats['p95_after_um']:.3f} um (best rotation without the mirror {stats['p95_unmirrored_um']:.3f} um)")
    if not stats["root_pinned"]:
        log(f"  [Note] soma point: the CNG root is {stats['soma_shift_um']:.3f} um from the Source root "
            f"(accepted by {stats['accepted_by']}; with the root on the Source root: p95 "
            f"{stats['p95_root_pinned_um']:.3f} um, {100 * stats['coinciding_root_pinned']:.0f}% of the nodes coincide)")
    if stats["p95_after_um"] > tolerance:
        if stats["placement_confirmed"]:
            log(f"  [Note] p95 {stats['p95_after_um']:.3f} um is above {tolerance} um, but the placement is confirmed: "
                f"{100 * stats['coinciding_after']:.0f}% of the nodes coincide with the Source; the others were edited.")
        else:
            log(f"  [Warning] best fit p95 {stats['p95_after_um']:.3f} um is above {tolerance} um and only "
                f"{100 * stats['coinciding_after']:.0f}% of the nodes coincide with the Source: "
                "heavy NMO edits or a wrong pairing; check this neuron.")
    return r_out.T, t_out, stats


def placed_points(cng_c, R, offset, mirrored=False):
    """The root-centred CNG placed with the result of fit_placement (mirrored first if needed)."""
    pts = cng_c
    if mirrored:
        pts = cng_c.copy()
        pts[:, 2] *= -1.0
    return apply_transformation(pts, R, offset)


# --------------------------------------------------------------------------
# One pair
# --------------------------------------------------------------------------
def _write_swc(path, points, lines):
    with open(path, "w", newline="\n") as f:
        for l in lines:
            f.write(l + "\n")
        f.write("# For questions and further development, contact NeuroMorpho.Org and "
                "Sumit Nanda at snanda@mednet.ucla.edu\n")
        np.savetxt(f, points, fmt="%d %d %.6f %.6f %.6f %.6f %d")


def convert_pair(source_path, cng_path, output_path, scale_override=None, log=print,
                 original_res_path=None, refine=True, tolerance=0.5, pin_root=False, mirror=True):
    src, src_header = read_swc(source_path)
    cng, _ = read_swc(cng_path)

    # Step 0: bring Source into CNG units (microns)
    if scale_override:
        factor, info = float(scale_override), {"kind": "user override", "raw_ratio": float("nan"), "warnings": []}
        try:                                          # measured only for the CNG unit check (9.2)
            ms, mc = _size_metrics(src), _size_metrics(cng)
            valid = (ms > 0) & (mc > 0)
            if valid.any():
                info["raw_ratio"] = float(np.median(ms[valid] / mc[valid]))
        except ValueError:
            pass
        source_per_um = factor
    else:
        factor, info = detect_scale(src, cng, src_header)
        source_per_um = DECLARED_FACTOR.get(info["declared_units"])

    # CNG unit check (9.2): a CNG in millimeters (or nanometers) is brought to micrometers
    cng_um, cng_unit, cng_reach = check_cng_unit(cng, source_per_um, info["raw_ratio"])
    if cng_unit:
        cng[:, 2:6] *= cng_um                         # coordinates and radii
        factor = float(source_per_um)
        info["warnings"] = [w for w in info["warnings"] if not w.startswith("Header says")]
        info["kind"] = {1000.0: "nanometers -> microns", 1.0: "same units"}.get(factor, info["kind"])
        declared = ("the Source unit given with --scale" if scale_override else
                    f"the Source header declares {'nanometers' if factor == 1000 else 'micrometers'}")
        cng_text = (f"the CNG file is in {cng_unit}, not micrometers: {declared}, and read in "
                    f"micrometers the CNG would reach only {cng_reach:.4g} um from its root"
                    if cng_um > 1 else
                    f"the CNG file is in {cng_unit}, not micrometers: {declared}, and read in "
                    f"micrometers the CNG would reach {cng_reach:.4g} um from its root")
        info["warnings"].append(f"{cng_text[0].upper()}{cng_text[1:]}. CNG coordinates and radii were "
                                f"multiplied by {cng_um:g} before the fit; please correct the CNG file.")
    src[:, 2:5] /= factor
    src[:, 5] /= factor
    log(f"  scale: /{factor:g}  ({info['kind']}; measured ratio {info['raw_ratio']:.5g})")
    for w in info["warnings"]:
        log(f"  [Warning] {w}")

    # Center both trees on their roots
    root_offset = src[root_index(src), 2:5].copy()
    soma_radius = float(src[root_index(src), 5])        # Source soma radius, um
    src[:, 2:5] -= root_offset
    cng_root = cng[root_index(cng), 2:5].copy()
    cng_c = cng.copy()
    cng_c[:, 2:5] -= cng_root

    key_s = np.vstack(find_key_points(src))
    key_c = np.vstack(find_key_points(cng_c))
    Rm = compute_svd_rotation(key_s, key_c)
    R_back = np.linalg.inv(Rm)

    # Quality: anchor residual after back-rotation (microns)
    resid = np.linalg.norm(key_c @ R_back.T - key_s, axis=1)
    log(f"  anchor residuals (um): " + ", ".join(f"{r:.2f}" for r in resid))

    # Steps 3-5: whole-tree fit, consensus fit, fallbacks (refine=False keeps the anchors only;
    # pin_root=True keeps the CNG root on the Source root)
    refine_stats, shift, mirrored = None, np.zeros(3), False
    if refine:
        R_back, shift, refine_stats = fit_placement(src, cng_c, R_back, tolerance=tolerance, log=log,
                                                    pin_root=pin_root, mirror=mirror)
        mirrored = bool(refine_stats and refine_stats["mirrored"])

    out = placed_points(cng_c, R_back, root_offset + shift, mirrored)

    provenance = [f"# Converter: CNG2CCF version {VERSION}",
                  f"# Source: {os.path.basename(source_path)} | CNG: {os.path.basename(cng_path)}",
                  f"# Source scale factor detected: {factor:g} source units per micron ({info['kind']})"]
    if cng_unit:
        provenance.append(f"# CNG unit: {cng_unit}, not micrometers; CNG coordinates and radii multiplied by "
                          f"{cng_um:g} before the fit ({cng_text.split(': ', 1)[1]})")
    if refine_stats:
        st = refine_stats
        provenance.append(f"# Rotation fit: {st['method']}; node-to-Source p95 "
                          f"{st['p95_after_um']:.3f} um; {st['angle_deg']:.2f} deg "
                          "from the 3-anchor estimate")
        provenance.append(f"# Coinciding nodes: {st['coinciding_n']} of {st['nodes_scored']} "
                          f"({100 * st['coinciding_after']:.1f}%) lie within {COINCIDE_UM:g} um of the Source"
                          + ("" if st["p95_after_um"] <= tolerance else
                             "; placement confirmed, the other nodes were edited" if st["placement_confirmed"] else
                             "; placement not confirmed"))
        if not st["root_pinned"]:
            provenance.append(f"# Soma shift: {st['soma_shift_um']:.3f} um (Source soma radius {soma_radius:.3f} um)")
            if st.get("accepted_by") == "coinciding nodes":
                provenance.append(f"# Soma point: the CNG root is {st['soma_shift_um']:.3f} um from the "
                                  f"Source root; {100 * st['coinciding_after']:.0f}% of the nodes coincide with the "
                                  f"Source only with the root free ({100 * st['coinciding_root_pinned']:.0f}% with the "
                                  "root on the Source root); the other nodes differ from the Source")
            else:
                provenance.append(f"# Soma point: the CNG root is {st['soma_shift_um']:.3f} um from the "
                                  "Source root; the other nodes fit the Source only with the root free "
                                  f"(root-pinned p95 {st['p95_root_pinned_um']:.3f} um)")
        if mirrored:
            provenance.append("# Mirror: the CNG is a mirror image of the Source; it was mirrored through its root "
                              "before the rotation (best rotation without the mirror: p95 "
                              f"{st['p95_unmirrored_um']:.3f} um)")
    _write_swc(output_path,
               out,
               ["# CNG SWC file rotated back to the CCF space (units: micrometers)."] + provenance)

    # Optional second copy in the Source's original resolution (only if scaling was needed)
    original_output = None
    if original_res_path and factor != 1.0:
        scaled = out.copy()
        scaled[:, 2:6] *= factor          # X, Y, Z and radius
        _write_swc(original_res_path,
                   scaled,
                   ["# CNG SWC file rotated back to the CCF space, rescaled to the "
                    "original Source resolution.",
                    f"# Coordinates AND radii multiplied by {factor:g} (1 micron = {factor:g} source units)."]
                   + provenance)
        original_output = original_res_path

    return {"factor": factor, "kind": info["kind"], "warnings": info["warnings"],
            "cng_um_per_unit": cng_um, "cng_unit": cng_unit or "micrometers",
            "anchor_residuals_um": resid.tolist(), "output": output_path,
            "original_output": original_output, "refine": refine_stats,
            "soma_shift_um": float(np.linalg.norm(shift)), "source_soma_radius_um": soma_radius}


# --------------------------------------------------------------------------
# Pairing & batch
# --------------------------------------------------------------------------
_CNG_SUFFIX = re.compile(r"([._-]?cng)$", re.IGNORECASE)

def pair_key(filename):
    stem = os.path.splitext(os.path.basename(filename))[0]
    return _CNG_SUFFIX.sub("", stem).lower()


def output_stem(cng_filename):
    stem = os.path.splitext(os.path.basename(cng_filename))[0]
    return _CNG_SUFFIX.sub("", stem)


def pair_files(source_files, cng_files):
    """Match by name (X.swc <-> X_CNG.swc / X.CNG.swc); fall back to sorted order."""
    s_map = {pair_key(f): f for f in source_files}
    c_map = {pair_key(f): f for f in cng_files}
    common = sorted(set(s_map) & set(c_map))
    if len(common) == len(source_files) == len(cng_files):
        return [(s_map[k], c_map[k]) for k in common], []
    if len(source_files) == len(cng_files) and not common:
        return list(zip(sorted(source_files), sorted(cng_files))), ["Names did not match; paired by sorted order."]
    unmatched = sorted(set(s_map) ^ set(c_map))
    return [(s_map[k], c_map[k]) for k in common], [f"Unmatched: {', '.join(unmatched)}"] if unmatched else []


def _convert_job(job):
    """One pair, run in a worker process. Returns (result or None, log lines)."""
    s, c, out, orig, scale_override, refine, tolerance, pin_root, mirror = job
    lines = [f"{os.path.basename(s)}  +  {os.path.basename(c)}"]
    try:
        r = convert_pair(s, c, out, scale_override, lines.append, original_res_path=orig,
                         refine=refine, tolerance=tolerance, pin_root=pin_root, mirror=mirror)
        lines.append(f"  saved: {out}")
        if r["original_output"]:
            lines.append(f"  saved: {r['original_output']}  (original resolution)")
        return r, lines
    except Exception as e:
        lines.append(f"  [Error] skipped: {e}")
        return None, lines


def default_workers():
    n = max(1, (os.cpu_count() or 2) - 2)
    return min(n, 61) if os.name == "nt" else n   # Windows process pools allow at most 61


def process_swc_files(input_source_folder, input_cng_folder, output_ccf_folder,
                      scale_override=None, log=print, original_res_folder=None, refine=True,
                      workers=1, resume=False, tolerance=0.5, pin_root=False, mirror=True):
    """original_res_folder: where to also write copies rescaled to the Source's original
    resolution. The folder is created only when at least one pair actually needs scaling.
    Defaults to '<output_ccf_folder>_OriginalResolution'; pass False to disable.
    workers > 1 converts in parallel. resume=True skips pairs whose output already exists.
    pin_root=True always keeps the CNG root on the Source root (no consensus fit, no soma check).
    mirror=False never mirrors the CNG.
    The full per-neuron log goes to <output_ccf_folder>/conversion_log.txt; for batches of
    more than 50 pairs the console shows progress, warnings and errors only."""
    from concurrent.futures import ProcessPoolExecutor
    import time

    os.makedirs(output_ccf_folder, exist_ok=True)
    if original_res_folder is None:
        original_res_folder = output_ccf_folder.rstrip("/\\") + "_OriginalResolution"
    src = [os.path.join(input_source_folder, f) for f in os.listdir(input_source_folder) if f.lower().endswith(".swc")]
    cng = [os.path.join(input_cng_folder, f) for f in os.listdir(input_cng_folder) if f.lower().endswith(".swc")]
    pairs, notes = pair_files(src, cng)
    for n in notes:
        log(f"[Note] {n[:500]}")
    jobs, skipped = [], 0
    for s, c in pairs:
        stem = output_stem(c)
        out = os.path.join(output_ccf_folder, f"{stem}.CNG.CCF.swc")
        if resume and os.path.exists(out):
            skipped += 1
            continue
        orig = None
        if original_res_folder:
            os.makedirs(original_res_folder, exist_ok=True)  # removed below if unused
            orig = os.path.join(original_res_folder, f"{stem}.CNG.CCF.OriginalResolution.swc")
        jobs.append((s, c, out, orig, scale_override, refine, tolerance, pin_root, mirror))
    if skipped:
        log(f"[Note] {skipped} pairs already converted (resume); {len(jobs)} to go.")

    verbose = len(jobs) <= 50
    results, problems, soma, flipped, started, last = [], 0, 0, 0, time.time(), time.time()
    rescaled = []                                     # CNG files not in micrometers (9.2)
    with open(os.path.join(output_ccf_folder, "conversion_log.txt"), "a", encoding="utf-8") as logf:
        def handle(item, done):
            nonlocal problems, soma, flipped, last
            r, lines = item
            logf.write("\n".join(lines) + "\n")
            if r is not None:
                results.append(r)
                soma += bool(r["refine"] and not r["refine"]["root_pinned"])
                flipped += bool(r["refine"] and r["refine"].get("mirrored"))
                if r["cng_um_per_unit"] != 1.0:
                    rescaled.append(f"{lines[0].split('  +  ')[-1]} ({r['cng_unit']})")
            flagged = [l for l in lines if "[Warning]" in l or "[Error]" in l]
            problems += bool(flagged)
            if verbose:
                for l in lines:
                    log(l)
            else:
                for l in flagged:
                    log(f"{lines[0]}: {l.strip()}")
                if time.time() - last > 30 or done == len(jobs):
                    log(f"  {done}/{len(jobs)} converted, {problems} with warnings or errors, "
                        f"{done / max(time.time() - started, 1e-9):.1f}/s")
                    last = time.time()

        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
                for done, item in enumerate(pool.map(_convert_job, jobs, chunksize=8), 1):
                    handle(item, done)
        else:
            for done, job in enumerate(jobs, 1):
                handle(_convert_job(job), done)

    if original_res_folder and os.path.isdir(original_res_folder) and not os.listdir(original_res_folder):
        os.rmdir(original_res_folder)  # no pair needed scaling
        log("[Note] No scaling was needed; no OriginalResolution output written.")
    files = f"{len(rescaled)} CNG file" + ("s" if len(rescaled) != 1 else "")
    if rescaled:
        log(f"[Warning] {files} not in micrometers, rescaled to micrometers before the fit "
            "(please correct them): " + ", ".join(sorted(rescaled)))
    log(f"Done: {len(results)} converted, {problems} with warnings or errors, "
        f"{soma} with a moved soma point (root not pinned), {flipped} mirrored"
        + (f", {files} rescaled to micrometers" if rescaled else "") + ". "
        f"Log: {os.path.join(output_ccf_folder, 'conversion_log.txt')}")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Rotate CNG SWC files back to CCF/source space (output in microns).")
    ap.add_argument("--source", default="InputSource")
    ap.add_argument("--cng", default="InputCNG")
    ap.add_argument("--out", default="OutputCCF")
    ap.add_argument("--scale", type=float, default=None,
                    help="Force Source/CNG unit ratio (e.g. 1000 for nm->um). Default: auto-detect.")
    ap.add_argument("--no-original-resolution", action="store_true",
                    help="Skip the extra <out>_OriginalResolution copies.")
    ap.add_argument("--no-refine", action="store_true",
                    help="Use the 3-anchor rotation only, without the whole-tree fit.")
    ap.add_argument("--tolerance", type=float, default=0.5,
                    help="um; above this node p95 the consensus fit and the fallback searches run (default 0.5)")
    ap.add_argument("--pin-root", action="store_true",
                    help="always put the CNG root on the Source root (no consensus fit, no soma check; v5 behavior)")
    ap.add_argument("--no-mirror", action="store_true",
                    help="never mirror the CNG (v6 behavior)")
    ap.add_argument("--workers", type=int, default=default_workers(),
                    help="parallel processes (default: logical CPUs minus 2, at most 61 on Windows)")
    ap.add_argument("--resume", action="store_true", help="skip pairs whose output already exists")
    a = ap.parse_args()
    process_swc_files(a.source, a.cng, a.out, a.scale,
                      original_res_folder=False if a.no_original_resolution else None,
                      refine=not a.no_refine, workers=max(1, a.workers), resume=a.resume,
                      tolerance=a.tolerance, pin_root=a.pin_root, mirror=not a.no_mirror)
