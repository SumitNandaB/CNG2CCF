"""CNG-to-CCF SWC validator, version 3.3.

Validates every converted neuron in a work folder that holds three subfolders:
    Source-Version   original registered reconstructions (the ground truth)
    CNG Version      NeuroMorpho.Org standardized files
    OutputCCF        CNG2CCF converter output (CNG rotated back into Source space)
(other names with --source-folder, --cng-folder and --ccf-folder, e.g. InputSource,
InputCNG and OutputCCF as used by Run_CNG2CCF.bat)

Per neuron:
  1. Integrity: the CCF file must be an exact rigid copy of its CNG file (same node IDs,
     parents, types and radii; a proper rotation plus a translation, nothing else). A
     mirrored rigid copy is accepted and noted (cng_mirrored): converter v7 mirrors a CNG
     that is a mirror image of its Source.
  2. Direct accuracy, with no alignment of any kind, in micrometers. No file is changed.
     Node score (headline): every CCF node except the soma point (the root) and NMO's two
     artificial soma points is measured to the nearest Source segment. PASS needs the
     95th percentile within the tolerance. Coinciding nodes (second measure, 3.0): the
     share of the same nodes that lie within 0.1 um of the Source. NMO leaves most nodes
     untouched, and an untouched node returns to its Source position to within rounding.
     When the 95th percentile is above the tolerance but at least half of the nodes (and
     at least 8) coincide, the placement is confirmed and the other nodes were edited:
     REVIEW with the note placement_confirmed; otherwise placement_not_confirmed.
     Cable score: the same distance read
     every 0.5 um along each CCF segment (except those starting at the soma point) and
     weighted by cable length; if only this one exceeds the tolerance, REVIEW.
     The soma point is reported on its own (root offset). If it is more than the
     tolerance from the Source soma while the placement is correct, the CNG soma point
     itself differs from the Source (an NMO edit): note cng_soma_moved, not a failure.
  3. Diagnosis, only when the node check fails: the CCF nodes are re-placed rigidly to see
     whether any placement fits clearly better: a local refinement and a global
     orientation search with the root pinned on the Source root, and the same two with
     the translation free; each result is also refitted on the nodes that already lie on
     the Source. A clearly better placement (decisively lower 95th percentile, or at least
     10 percentage points more coinciding nodes) means the output is misplaced
     (rotation_error, wrong_orientation, translation_error); none means mismatch that no
     rigid placement can remove (NMO edits, wrong pairing): REVIEW editing_mismatch.
     Before that verdict the search is repeated on the mirrored output: a mirror image
     cannot be fitted by any rotation. Decisively better mirrored, or clearly more
     coinciding nodes: FAIL mirror_image (the converter should have mirrored it). At most half the best unmirrored value, but not
     decisive: note mirror_fits_better.

Units: everything is measured in micrometers. The Source unit comes from --source-unit, its
header, or its size ratio to the CNG. CNG files are in micrometers (NMO convention); with
--cng-unit auto (the default, 3.3) a CNG file that is 1000 times off from a Source unit known
from the header or --source-unit, and that read in micrometers would not be neuron-sized
(farthest node less than 1 um or more than 10 cm from its root), is taken to be in
millimeters (or nanometers), as converter 9.2 does: note cng_unit_rescaled.

Runs in parallel and resumes: neurons already in <out>/details are skipped unless --fresh.
Requires Python 3.10+, numpy and scipy.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one BLAS thread per worker process

import argparse
import csv
import hashlib
import itertools
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

VERSION = "3.3"     # 3.3: --cng-unit auto (now the default) also recognizes a CNG file in millimeters or nanometers
#                     (the CNG unit check of converter 9.2): note cng_unit_rescaled. Every other neuron is
#                     validated exactly as in 3.2.
#                     3.2: reads SWC files whose node IDs start at 0 (parent 0 is then node 0), as in FlyWire skeletons;
#                     --source-unit auto takes a measured unit within a factor of 1.5 of a power of ten (3.1: 3%).
#                     A file with node IDs from 1 and a known unit is validated exactly as in 3.1
DEFAULT_INPUT = Path(".")
STAGES = ("source", "cng", "ccf")
STAGE_FOLDERS = {"source-version": "source", "cng version": "cng", "outputccf": "ccf"}
UNITS = {"um": 1.0, "nm": 0.001, "mm": 1000.0}
SUFFIX = re.compile(r"([._-](?:cng|ccf|originalresolution))+$", re.I)
INTEGER = re.compile(r"[+-]?\d+(?:\.0*)?$")
HEADER_UNIT = re.compile(
    r"\bunits?\s*[\"']?\s*[:=]\s*[\"']?\s*(?:(\d+(?:\.\d+)?)\s*)?"
    r"(um|\u00b5m|\u03bcm|nm|mm|micrometers?|microns?|nanometers?|millimeters?)\b",
    re.I,
)
PROVENANCE = re.compile(r"Source scale factor detected:\s*([\d.eE+-]+)\s*source units per micron")
CNG_PROVENANCE = re.compile(r"CNG coordinates and radii multiplied by\s*([\d.eE+-]+)")   # converter 9.2
NEURON_REACH_UM = (1.0, 1.0e5)   # root to farthest node of any neuron: 1 um to 10 cm (CNG unit check, 3.3)
RADIUS_TOL_UM = 1e-3   # 1 nm: covers the original converter's 3-decimal radii
RIGID_TOL_UM = 1e-3    # 1 nm: the converter writes coordinates with 6 decimals
MIRROR = np.array([-1.0, 1.0, 1.0])     # one mirrored axis; with any rotation, any mirror plane


# --------------------------------------------------------------------------- reading
def read_swc(path):
    rows, header = [], []
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            header.append(line)
            continue
        f = line.split("#", 1)[0].split()
        if len(f) < 7 or not all(INTEGER.match(f[k]) for k in (0, 1, 6)):
            raise ValueError(f"line {number}: expected ID type x y z radius parent")
        try:
            row = (int(float(f[0])), int(float(f[1])), float(f[2]), float(f[3]),
                   float(f[4]), float(f[5]), int(float(f[6])))
        except ValueError:
            raise ValueError(f"line {number}: non-numeric value") from None
        if (row[0] < 0 or row[1] < 0 or row[6] < -1 or row[5] < 0          # IDs may start at 0 (3.2)
                or not np.isfinite(row[2:6]).all()):
            raise ValueError(f"line {number}: invalid value")
        rows.append(row)
    if not rows:
        raise ValueError("empty file")

    data = np.array(rows, dtype=float)
    ids, parent = data[:, 0].astype(np.int64), data[:, 6].astype(np.int64)
    lookup = {int(v): i for i, v in enumerate(ids)}
    roots = np.flatnonzero(parent == -1)
    if len(lookup) != len(ids):
        raise ValueError("duplicate node IDs")
    if len(roots) != 1:
        raise ValueError(f"{len(roots)} roots; expected exactly 1")
    try:
        parent_index = np.array([lookup[int(p)] if p != -1 else -1 for p in parent], dtype=np.int64)
    except KeyError as e:
        raise ValueError(f"missing parent {e.args[0]}") from None
    children = [[] for _ in ids]
    for i, p in enumerate(parent_index):
        if p >= 0:
            children[p].append(i)
    root, seen, stack = int(roots[0]), 0, [int(roots[0])]
    while stack:
        i = stack.pop()
        seen += 1
        stack.extend(children[i])
    if seen != len(ids):
        raise ValueError("disconnected tree or cycle")
    return dict(path=str(path), ids=ids, kinds=data[:, 1].astype(np.int64), xyz=data[:, 2:5].copy(),
                radius=data[:, 5].copy(), parent=parent, parent_index=parent_index, lookup=lookup,
                children=children, root=root, header="\n".join(header))


def soma_pair(t):
    """NMO's two artificial soma points: type-1 leaf children of the root with the root's
    radius, one radius away from it and antipodal (5% tolerance). Empty list if absent."""
    root, r = t["root"], t["radius"][t["root"]]
    if t["kinds"][root] != 1 or r <= 0:
        return []
    c = [i for i in t["children"][root]
         if t["kinds"][i] == 1 and not t["children"][i] and abs(t["radius"][i] - r) <= 0.05 * r
         and abs(np.linalg.norm(t["xyz"][i] - t["xyz"][root]) - r) <= 0.05 * r]
    if len(c) != 2 or np.linalg.norm(t["xyz"][c].sum(axis=0) - 2 * t["xyz"][root]) > 0.05 * r:
        return []
    return c


def cable(t, neurites_only=False, skip_root=False):
    """Segments (parent point, child point), without the artificial soma pair; with
    skip_root, also without the segments that start at the soma point (unless that would
    leave nothing)."""
    keep = t["parent"] != -1
    keep[soma_pair(t)] = False
    if neurites_only:
        keep &= t["kinds"] != 1
    if skip_root and (keep & (t["parent_index"] != t["root"])).any():
        keep &= t["parent_index"] != t["root"]
    child = np.flatnonzero(keep)
    return child, t["xyz"][t["parent_index"][child]], t["xyz"][child]


def _digest(parts):
    h = hashlib.blake2b(digest_size=12)
    h.update(b"(")
    for p in parts:
        h.update(p)
    h.update(b")")
    return h.digest()


def topology(t):
    """Counts plus canonical hashes of the tree shape (all nodes) and of its branching
    structure (unbranched runs collapsed), without the artificial soma pair."""
    omitted = set(soma_pair(t))
    order, stack = [], [t["root"]]
    while stack:
        i = stack.pop()
        order.append(i)
        stack.extend(c for c in t["children"][i] if c not in omitted)
    shape, branching = {}, {}
    tips = branches = degree2 = 0
    for i in reversed(order):
        kids = [c for c in t["children"][i] if c not in omitted]
        shape[i] = _digest(sorted(shape.pop(c) for c in kids))
        if len(kids) == 1 and i != t["root"]:
            branching[i] = branching.pop(kids[0])
            degree2 += 1
        else:
            branching[i] = _digest(sorted(branching.pop(c) for c in kids))
        tips += len(kids) == 0 and i != t["root"]
        branches += len(kids) > 1
    return dict(nodes=len(order), soma_ids=[int(t["ids"][i]) for i in sorted(omitted)],
                tips=tips, branches=branches, degree2=degree2,
                shape_hash=shape[t["root"]].hex(), branching_hash=branching[t["root"]].hex())


# --------------------------------------------------------------------------- units
def parse_unit(value):
    v = str(value).strip().lower()
    if v == "auto" or v in UNITS:
        return v
    try:
        f = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError("use auto, um, nm, mm or micrometers per file unit") from None
    if not (np.isfinite(f) and f > 0):
        raise argparse.ArgumentTypeError("unit must be positive")
    return f


def header_unit(header):
    found = HEADER_UNIT.findall(header)
    if not found:
        return None
    factors = []
    for number, word in found:
        w = word.lower()
        base = (1.0 if w in ("um", "\u00b5m", "\u03bcm") or w.startswith("micro")
                else 0.001 if w == "nm" or w.startswith("nano") else 1000.0)
        factors.append(float(number or 1) * base)
    if not np.allclose(factors, factors[0]) or factors[0] <= 0:
        raise ValueError("conflicting unit declarations in header")
    return factors[0]


def size_metrics(t):
    _, a, b = cable(t)
    keep = np.ones(len(t["ids"]), bool)
    keep[soma_pair(t)] = False
    xyz = t["xyz"][keep]
    return np.array([np.linalg.norm(xyz - t["xyz"][t["root"]], axis=1).max(),
                     np.sqrt(((xyz - xyz.mean(axis=0)) ** 2).sum(axis=1).mean()),
                     np.linalg.norm(b - a, axis=1).sum()])


def size_ratio(src, cng):
    ms, mc = size_metrics(src), size_metrics(cng)
    ok = mc > 0
    return float(np.median(ms[ok] / mc[ok])) if ok.any() else float("nan")


def resolve_units(trees, s, result):
    """Scale every tree to micrometers. CNG and CCF are micrometers by convention; the
    Source unit comes from --source-unit, its header, or (auto) its size ratio to CNG,
    accepted when within a factor of 1.5 of a power of ten (3.2; 3.1 asked for 3%, which
    NMO's edits exceed in many small trees). The next unit is 10 times away, so the factor
    cannot pick the wrong one; how far the size really differs is checked below.
    With --cng-unit auto (3.3) a CNG file in millimeters or nanometers is recognized by
    cng_unit_check when the Source unit is known from its header or --source-unit."""
    units = {}
    for stage in ("cng", "ccf"):
        if stage not in trees:
            continue
        setting = s[stage + "_unit"]
        if setting == "auto":
            factor = header_unit(trees[stage]["header"])
            units[stage] = (factor or 1.0, "header" if factor else "um_convention")
        else:
            units[stage] = (UNITS.get(setting, setting), "explicit")
    if "source" in trees:
        setting = s["source_unit"]
        if setting != "auto":
            units["source"] = (UNITS.get(setting, setting), "explicit")
        else:
            factor = header_unit(trees["source"]["header"])
            if factor:
                units["source"] = (factor, "header")
            elif "cng" in trees:
                raw = size_ratio(trees["source"], trees["cng"]) / units["cng"][0]
                k = round(np.log10(raw)) if raw > 0 else 0
                if not (raw > 0 and abs(np.log10(raw) - k) <= np.log10(1.5)):
                    raise ValueError(f"Source unit unknown (size ratio to CNG {raw:.4g}); "
                                     "pass --source-unit")
                units["source"] = (10.0 ** -k, "measured")
            else:
                raise ValueError("Source unit unknown; pass --source-unit")
    if (s["cng_unit"] == "auto" and "cng" in trees and units.get("cng", (0, ""))[1] == "um_convention"
            and units.get("source", (0, ""))[1] in ("header", "explicit")):
        rescaled = cng_unit_check(trees["source"], trees["cng"], units["source"][0])
        if rescaled:
            units["cng"] = (rescaled, "rescaled")
            result["notes"].append("cng_unit_rescaled")
    for stage, (factor, _) in units.items():
        trees[stage]["xyz"] *= factor
        trees[stage]["radius"] *= factor
    result["units"] = {k: dict(um_per_unit=v[0], origin=v[1]) for k, v in units.items()}

    if "source" in trees and "cng" in trees:
        ratio = size_ratio(trees["source"], trees["cng"])
        result["size_ratio"] = ratio
        if not 0.5 <= ratio <= 2.0:
            result["failures"].append("source_unit_mismatch")
    if "source" in units and "ccf" in trees:
        m = PROVENANCE.search(trees["ccf"]["header"])
        if m and float(m.group(1)) > 0:
            implied = 1.0 / float(m.group(1))
            result["converter_um_per_source_unit"] = implied
            if abs(implied / units["source"][0] - 1) > 0.03:
                result["review"].append("converter_scale_disagrees")
    if (s["cng_unit"] == "auto" and "cng" in units and "ccf" in trees
            and "converter_scale_disagrees" not in result["review"]):
        m = CNG_PROVENANCE.search(trees["ccf"]["header"])
        converter_cng = float(m.group(1)) if m else 1.0
        if converter_cng > 0 and abs(converter_cng / units["cng"][0] - 1) > 0.03:
            result["review"].append("converter_scale_disagrees")


def cng_unit_check(src, cng, source_um_per_unit):
    """CNG unit check (3.3), the same rule as converter 9.2. NMO's CNG files are in micrometers,
    but a few are not (two FlyWire CNG files were in millimeters). With the Source unit known
    (its header or --source-unit), the size ratio gives the CNG unit. Returns the micrometers
    per CNG unit (1000 for millimeters, 0.001 for nanometers) when the CNG is 1000 times off
    AND, read in micrometers, its farthest node would be less than 1 um or more than 10 cm
    from its root while rescaled it would not; otherwise None (micrometers)."""
    raw = size_ratio(src, cng) * source_um_per_unit      # micrometers per CNG unit implied by the Source
    if not (raw > 0 and np.isfinite(raw)):
        return None
    k = round(np.log10(raw))
    if k not in (3, -3) or abs(np.log10(raw) - k) > np.log10(2.0):
        return None
    reach = size_metrics(cng)[0]
    lo, hi = NEURON_REACH_UM
    if lo <= reach <= hi or not lo <= reach * 10.0 ** k <= hi:
        return None
    return 10.0 ** k


# --------------------------------------------------------------------------- geometry
class SegmentIndex:
    """Exact nearest-segment distance for many points. Segments are cut into pieces of at
    most max_piece so the candidate search stays local. Points farther than near_cap get
    the distance to the nearest piece midpoint, which overestimates by at most max_piece/2."""

    def __init__(self, a, b, max_piece=1.0, near_cap=10.0):
        v = b - a
        length = np.linalg.norm(v, axis=1)
        n = np.maximum(1, np.ceil(length / max_piece).astype(int))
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


def sample_cable(a, b, spacing, limit):
    """Arc-length samples at the given spacing (coarsened to stay under limit), each
    weighted by the cable length it stands for."""
    length = np.linalg.norm(b - a, axis=1)
    keep = np.flatnonzero(length > 0)
    if not len(keep):
        raise ValueError("no positive-length cable")
    total = float(length[keep].sum())
    spacing = max(spacing, total / limit)
    count = np.maximum(1, np.ceil(length[keep] / spacing).astype(int))
    seg = np.repeat(keep, count)
    within = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    fraction = (within + 0.5) / np.repeat(count, count)
    points = a[seg] + fraction[:, None] * (b - a)[seg]
    return points, np.repeat(length[keep] / count, count), spacing


def subsample(points, weights, n):
    if len(points) <= n:
        return points
    cum = np.cumsum(weights)
    return points[np.searchsorted(cum, (np.arange(n) + 0.5) * cum[-1] / n)]


def stats(d, w, tolerance):
    """Score = weighted mean of 100 x min(1, T/d): full credit within T, then T/d.
    Also the distance distribution and the share within T, 1 um and 10 um (atlas voxel)."""
    order = np.argsort(d)
    cum = np.cumsum(w[order])

    def q(frac):
        return float(d[order][min(np.searchsorted(cum, frac * cum[-1]), len(d) - 1)])

    within = {f"{t:g}": float(100 * np.average(d <= t, weights=w)) for t in sorted({tolerance, 1.0, 10.0})}
    return dict(score=float(100 * np.average(np.minimum(1, tolerance / np.maximum(d, 1e-300)), weights=w)),
                median_um=q(0.5), p95_um=q(0.95), p99_um=q(0.99), max_um=float(d.max()),
                within_tolerance_pct=within[f"{tolerance:g}"], within_um_pct=within, count=len(d),
                coinciding_pct=float(100 * np.average(d <= COINCIDE_UM, weights=w)),
                coinciding_n=int(np.sum(d <= COINCIDE_UM)))


def scored_nodes(t, neurites_only=False, skip_root=True):
    """Every node except NMO's two artificial soma points and the soma point (the root),
    which is checked on its own (unless it is the only node left); soma-typed nodes too if
    asked."""
    keep = np.ones(len(t["ids"]), bool)
    keep[soma_pair(t)] = False
    if neurites_only:
        keep &= t["kinds"] != 1
    if skip_root and keep.sum() > 1:
        keep[t["root"]] = False
    idx = np.flatnonzero(keep)
    if not len(idx):
        raise ValueError("no nodes left to score")
    return idx


def kabsch_rows(x, y):
    """Proper rotation r minimizing |x @ r - y| (row vectors, no translation)."""
    u, _, vt = np.linalg.svd(x.T @ y)
    return u @ np.diag([1.0, 1.0, 1.0 if np.linalg.det(u @ vt) > 0 else -1.0]) @ vt


def rotation_angle(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def pinned_icp(x, index, origin, r, iters=40, trim=0.8):
    """Root-pinned trimmed ICP of root-centred points x onto the Source polyline."""
    for _ in range(iters):
        d, c = index.query(x @ r + origin, closest=True)
        keep = d <= np.quantile(d, trim)
        new = kabsch_rows(x[keep], c[keep] - origin)
        step = float(np.abs(new - r).max())
        r = new
        if step < 1e-10:
            break
    return r


def free_icp(x, index, r, origin, iters=60, trim=0.8):
    """Trimmed ICP with a free translation: x @ r + origin onto the Source polyline,
    where x is relative to the output root. Returns (r, new root position)."""
    for _ in range(iters):
        d, c = index.query(x @ r + origin, closest=True)
        keep = d <= np.quantile(d, trim)
        xm, cm = x[keep].mean(axis=0), c[keep].mean(axis=0)
        new_r = kabsch_rows(x[keep] - xm, c[keep] - cm)
        new_origin = cm - xm @ new_r
        step = max(float(np.abs(new_r - r).max()), float(np.abs(new_origin - origin).max()))
        r, origin = new_r, new_origin
        if step < 1e-10:
            break
    return r, origin


def decisively_better(new_p95, old_p95, tolerance):
    """Rule for a placement with a free translation (the converter, version 6, uses the same
    rule to decide when to leave the root free): it must make the tree coincide (95th
    percentile within the tolerance, at most half the old value) or remove 90% of it."""
    return (new_p95 <= tolerance and new_p95 <= 0.5 * old_p95) or new_p95 <= 0.1 * old_p95


COINCIDE_UM = 0.1        # um; a node this close to the Source is unchanged (coordinates are rounded to 0.01 um)
COINCIDE_GAIN = 10.0     # percentage points more coinciding nodes that make a placement clearly better ...
COINCIDE_MIN = 8         # ... with at least this many coinciding nodes
CONFIRMED_PCT = 50.0     # placement confirmed: at least half of the nodes coincide


def coincide_better(new, old):
    """Second rule (3.0; the converter, version 9, uses the same one): the new placement
    puts clearly more nodes exactly on the Source. Untouched nodes return to their Source
    position to within rounding, so this identifies the right placement even when edited
    nodes keep the 95th percentile above the tolerance. new, old: results of stats()."""
    return (new["coinciding_n"] >= COINCIDE_MIN
            and 100.0 * (new["coinciding_n"] - old["coinciding_n"]) / max(new["count"], 1) >= COINCIDE_GAIN - 1e-7)


def p95_better(new, old, tolerance):
    """Decisively better by the 95th percentile. Outside the tolerance this does not count
    when the placement being judged has clearly more coinciding nodes: a placement that
    puts most of the tree exactly on the Source is not at fault because another one brings
    the edited nodes closer."""
    return (decisively_better(new["p95_um"], old["p95_um"], tolerance)
            and not (new["p95_um"] > tolerance and coincide_better(old, new)))


def placement_confirmed(found, tolerance):
    return found["p95_um"] <= tolerance or (found["coinciding_n"] >= COINCIDE_MIN
                                            and found["coinciding_pct"] >= CONFIRMED_PCT)


def refit_on_coinciding(x, index, r, origin, tolerance, rounds=10):
    """Refit a placement on the nodes that already lie on the Source: first those within
    the tolerance, then those within 0.1 um. Nearest points only, proper rotations only.
    Returns the two placements [(r, origin), (r, origin)]."""
    out = []
    for limit in (tolerance, COINCIDE_UM):
        for _ in range(rounds):
            d, c = index.query(x @ r + origin, closest=True)
            near = d <= limit
            if near.sum() < 4:
                break
            xm, cm = x[near].mean(axis=0), c[near].mean(axis=0)
            new_r = kabsch_rows(x[near] - xm, c[near] - cm)
            new_origin = cm - xm @ new_r
            step = float(np.abs(new_r - r).max() + np.abs(new_origin - origin).max())
            r, origin = new_r, new_origin
            if step < 1e-9:
                break
        out.append((r, origin))
    return out


def proper_fit(x, y):
    a, b = x.mean(axis=0), y.mean(axis=0)
    r = kabsch_rows(x - a, y - b)
    shift = b - a @ r
    return r, shift, np.linalg.norm(x @ r + shift - y, axis=1)


# --------------------------------------------------------------------------- checks
def integrity(cng, ccf):
    a, b = cng["lookup"], ccf["lookup"]
    failures = [] if set(a) == set(b) else ["node_ID_set_changed"]
    ids = sorted(set(a) & set(b))
    if not ids:
        return dict(status="FAIL", failures=failures + ["no_common_IDs"])
    ai, bi = [a[n] for n in ids], [b[n] for n in ids]
    for field in ("parent", "kinds"):
        if not np.array_equal(cng[field][ai], ccf[field][bi]):
            failures.append(field + "_changed")
    radius_max = float(np.max(np.abs(cng["radius"][ai] - ccf["radius"][bi])))
    if radius_max > RADIUS_TOL_UM:
        failures.append("radius_changed")
    rotation, shift, d = proper_fit(cng["xyz"][ai], ccf["xyz"][bi])
    mirrored = False
    if d.max() > RIGID_TOL_UM:                      # a mirrored rigid copy (converter v7)?
        r2, s2, d2 = proper_fit(cng["xyz"][ai] * MIRROR, ccf["xyz"][bi])
        if d2.max() <= RIGID_TOL_UM:
            rotation, shift, d, mirrored = r2, s2, d2, True
        else:
            failures.append("not_proper_rigid")
    return dict(status="FAIL" if failures else "PASS", failures=failures, rigid_max_um=float(d.max()),
                rigid_rms_um=float(np.sqrt(np.mean(d * d))), radius_max_um=radius_max, mirrored=mirrored,
                rotation=rotation.tolist(), translation_um=shift.tolist())


def mirror_fit(node_xyz, index, out_root, src_root, src_nodes, tolerance):
    """Best rigid placement of the MIRRORED output nodes (one mirrored axis and every
    rotation cover every mirror plane): 24 starts with the root pinned, then free, each
    also refitted on the nodes that lie on the Source. Returns the placement with the
    lowest p95, with the largest share of coinciding nodes found under `most`."""
    w = np.ones(len(node_xyz))
    x = (node_xyz - out_root) * MIRROR
    sub = subsample(x, w, 8000)
    r = global_orientation(x, w, index, src_root, src_nodes)
    best = stats(index.query(x @ r + src_root), w, tolerance)
    most = best
    starts = [(r, src_root)]
    if best["p95_um"] > tolerance:
        starts.append(global_free(x, w, index, src_nodes))
    for r0, o0 in starts:
        rf, of = free_icp(sub, index, r0, o0)
        for r1, o1 in [(rf, of)] + refit_on_coinciding(sub, index, rf, of, tolerance):
            found = stats(index.query(x @ r1 + o1), w, tolerance)
            if found["p95_um"] < best["p95_um"]:
                best = found
            if found["coinciding_pct"] > most["coinciding_pct"]:
                most = found
    return dict(best, most=dict(coinciding_pct=most["coinciding_pct"], coinciding_n=most["coinciding_n"],
                                p95_um=most["p95_um"]))


def global_orientation(x, w, index, origin, src_nodes):
    """Best root-pinned orientation from 24 PCA starts, each refined by ICP."""
    sub = subsample(x, w, 2000)
    y = src_nodes - origin
    _, vx = np.linalg.eigh(sub.T @ sub)
    _, vy = np.linalg.eigh(y.T @ y)
    best = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            r = vx @ np.eye(3)[:, perm] @ np.diag(signs) @ vy.T
            if np.linalg.det(r) < 0:
                continue
            r = pinned_icp(sub, index, origin, r, iters=30)
            objective = float(np.mean(index.query(sub @ r + origin)))
            if best is None or objective < best[0]:
                best = (objective, r)
    return pinned_icp(subsample(x, w, 8000), index, origin, best[1], iters=30)


def global_free(x, w, index, src_nodes):
    """Best placement with the translation free from 24 PCA starts (centroids aligned),
    each refined by ICP. x is relative to the output root; returns (r, root position)."""
    sub = subsample(x, w, 2000)
    cx, cy = sub.mean(axis=0), src_nodes.mean(axis=0)
    _, vx = np.linalg.eigh((sub - cx).T @ (sub - cx))
    _, vy = np.linalg.eigh((src_nodes - cy).T @ (src_nodes - cy))
    best = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            r = vx @ np.eye(3)[:, perm] @ np.diag(signs) @ vy.T
            if np.linalg.det(r) < 0:
                continue
            r, origin = free_icp(sub, index, r, cy - cx @ r, iters=30)
            objective = float(np.mean(index.query(sub @ r + origin)))
            if best is None or objective < best[0]:
                best = (objective, r, origin)
    return free_icp(subsample(x, w, 8000), index, best[1], best[2], iters=30)


def diagnose(node_xyz, index, out_root, src_root, src_nodes, tolerance, result):
    """Only for neurons whose node p95 exceeds the tolerance. Finds the rigid placement of
    the CCF nodes that would fit the Source best. With the root pinned on the Source root:
    locally, then, if that is not enough, from 24 global starts. With the translation free
    (the soma point may differ): locally, from the output and from the best pinned fit,
    then, if still not within the tolerance, from 24 global starts. A
    clearly better placement means the output is misplaced; none means the mismatch is
    not a placement error (NMO edits, wrong pairing). Nodes only: no points are added."""
    x = node_xyz - out_root
    w = np.ones(len(x))
    direct_p95 = result["direct_nodes"]["p95_um"]
    sub = subsample(x, w, 8000)
    r_local = pinned_icp(sub, index, src_root, np.eye(3), iters=50)
    local = stats(index.query(x @ r_local + src_root), w, tolerance)
    result["diagnosis"] = dict(local=local, local_rotation_deg=rotation_angle(r_local))
    best, r_best = local, r_local
    if local["p95_um"] > tolerance:
        r_global = global_orientation(x, w, index, src_root, src_nodes)
        found = stats(index.query(x @ r_global + src_root), w, tolerance)
        result["diagnosis"].update(globally=found, global_rotation_deg=rotation_angle(r_global))
        if found["p95_um"] < local["p95_um"]:
            best, r_best = found, r_global
    free, major = None, None

    def consider(r, origin):
        nonlocal free, major
        for r1, o1 in [(r, origin)] + refit_on_coinciding(sub, index, r, origin, tolerance):
            found = stats(index.query(x @ r1 + o1), w, tolerance)
            if free is None or found["p95_um"] < free[0]["p95_um"]:
                free = (found, r1, o1)
            if major is None or found["coinciding_pct"] > major[0]["coinciding_pct"]:
                major = (found, r1, o1)

    for r0, origin0 in ((np.eye(3), out_root), (r_best, src_root)):
        consider(*free_icp(sub, index, r0, origin0))
    if min(free[0]["p95_um"], best["p95_um"]) > tolerance and not placement_confirmed(major[0], tolerance):
        consider(*global_free(x, w, index, src_nodes))   # 24 starts, translation free
    free, r_free, root_free = free
    free_shift = float(np.linalg.norm(root_free - out_root))
    result["diagnosis"].update(free=free, free_rotation_deg=rotation_angle(r_free),
                               free_root_shift_um=free_shift,
                               best_p95_um=min(best["p95_um"], free["p95_um"]))
    # A placement error is declared only when a rigid placement would make the neuron
    # coincide (p95 within T) or remove most of its mismatch. Otherwise the trees differ
    # in shape, and two placements that each fit them a little better or worse are not an
    # error of the conversion. A free translation lets small or edited trees slide along
    # the Source, so it must pass the stricter rule (decisively_better). With the root
    # pinned, "most of its mismatch" (half of the p95, and more than T) also needs most of
    # the tree to coincide after the re-placement (median within T, added in 2.4.1): a
    # tree that matches nowhere is mismatched, whichever of two poor placements it gets.
    result["diagnosis"].update(most_coinciding=major[0])
    direct = result["direct_nodes"]
    if p95_better(free, direct, tolerance) and free["p95_um"] < best["p95_um"]:
        result["residual_rotation_deg"] = rotation_angle(r_free)
        result["residual_root_shift_um"] = free_shift
        result["failures"].append("wrong_orientation" if result["residual_rotation_deg"] >= 20 else
                                  "translation_error" if free_shift > tolerance else "rotation_error")
    elif coincide_better(major[0], direct):
        # clearly more nodes lie exactly on the Source in another placement: misplaced (3.0)
        result["residual_rotation_deg"] = rotation_angle(major[1])
        result["residual_root_shift_um"] = float(np.linalg.norm(major[2] - out_root))
        result["failures"].append("wrong_orientation" if result["residual_rotation_deg"] >= 20 else
                                  "translation_error" if result["residual_root_shift_um"] > tolerance
                                  else "rotation_error")
    elif best["p95_um"] <= tolerance or (best["p95_um"] <= 0.5 * direct_p95
                                         and best["p95_um"] < direct_p95 - tolerance
                                         and best["median_um"] <= tolerance
                                         and not coincide_better(direct, best)):
        result["residual_rotation_deg"] = rotation_angle(r_best)
        result["residual_root_shift_um"] = float(np.linalg.norm(src_root - out_root))
        result["failures"].append("wrong_orientation" if result["residual_rotation_deg"] >= 20 else
                                  "translation_error" if result["residual_root_shift_um"] > tolerance
                                  else "rotation_error")
    else:
        result["review"].append("editing_mismatch")


# --------------------------------------------------------------------------- one neuron
def evaluate(name, files, s):
    result = dict(neuron_id=name, status="INCOMPLETE", missing=[], errors=[], failures=[],
                  review=[], notes=[], files=files, version=VERSION)
    if files.get("ambiguous"):
        result["errors"].append("duplicate files: " + files["ambiguous"])
    trees = {}
    for stage in STAGES:
        if not files.get(stage):
            result["missing"].append(stage)
            continue
        try:
            trees[stage] = read_swc(files[stage])
        except Exception as e:
            result["errors"].append(f"{stage}: {e}")
    try:
        _evaluate(trees, result, s)
    except Exception as e:
        result["errors"].append(f"{type(e).__name__}: {e}")
    result["status"] = ("ERROR" if result["errors"] else "FAIL" if result["failures"]
                        else "INCOMPLETE" if result["missing"] else "REVIEW" if result["review"] else "PASS")
    return result


def _evaluate(trees, result, s):
    tolerance = s["tolerance"]
    result["soma_points"] = {k: len(soma_pair(v)) for k, v in trees.items()}
    result["topology"] = {k: topology(v) for k, v in trees.items()}
    if "source" in trees and "cng" in trees:
        a, b = result["topology"]["source"], result["topology"]["cng"]
        result["editing"] = dict(normalized_tree_equal=a["shape_hash"] == b["shape_hash"],
                                 branching_equal=a["branching_hash"] == b["branching_hash"],
                                 node_delta=b["nodes"] - a["nodes"], tip_delta=b["tips"] - a["tips"],
                                 branch_delta=b["branches"] - a["branches"])
    try:
        resolve_units(trees, s, result)
    except ValueError as e:
        result["errors"].append(f"units: {e}")
        return
    if "cng" in trees and "ccf" in trees:
        result["integrity"] = integrity(trees["cng"], trees["ccf"])
        result["failures"].extend(result["integrity"]["failures"])
        if result["integrity"].get("mirrored"):
            result["notes"].append("cng_mirrored")
    if "source" not in trees or "ccf" not in trees:
        return

    src, out = trees["source"], trees["ccf"]
    _, sa, sb = cable(src)
    index = SegmentIndex(sa, sb, near_cap=max(10.0, 20 * tolerance))

    # Headline score: each CCF node to the nearest Source segment (the files are never changed).
    node_xyz = out["xyz"][scored_nodes(out, s["neurites_only"])]
    result["direct_nodes"] = stats(index.query(node_xyz), np.ones(len(node_xyz)), tolerance)

    # Second score: the same distance read at points along each CCF segment, weighted by
    # cable length, so densely traced stretches do not dominate. Segments that start at the
    # soma point are left out, like the soma point itself.
    _, oa, ob = cable(out, s["neurites_only"], skip_root=True)
    pts, w, spacing = sample_cable(oa, ob, s["cable_spacing"], s["max_samples"])
    result["direct_cable"] = stats(index.query(pts), w, tolerance)
    result["direct_cable"]["spacing_um"] = spacing

    # The soma point on its own: NMO sometimes moves it, so a large offset is a failure only
    # if the diagnosis shows that the tree itself is misplaced.
    src_root, out_root = src["xyz"][src["root"]], out["xyz"][out["root"]]
    result["root_offset_um"] = float(np.linalg.norm(src_root - out_root))
    if result["failures"]:
        return
    if result["direct_nodes"]["p95_um"] > tolerance:
        src_nodes = src["xyz"][scored_nodes(src)]
        src_nodes = src_nodes[np.linspace(0, len(src_nodes) - 1, min(2000, len(src_nodes))).astype(int)]
        diagnose(node_xyz, index, out_root, src_root, src_nodes, tolerance, result)
        if "editing_mismatch" in result["review"]:      # no rotation fits: is it a mirror image?
            m = mirror_fit(node_xyz, index, out_root, src_root, src_nodes, tolerance)
            best = min(result["diagnosis"].get("best_p95_um", np.inf), result["direct_nodes"]["p95_um"])
            result["diagnosis"]["mirror"] = m
            most = max([result["direct_nodes"]] + [result["diagnosis"][k] for k in
                                                   ("local", "globally", "free", "most_coinciding")
                                                   if k in result["diagnosis"]], key=lambda f: f["coinciding_pct"])
            if decisively_better(m["p95_um"], best, tolerance) or coincide_better(dict(m["most"], count=m["count"]), most):
                result["review"].remove("editing_mismatch")
                result["failures"].append("mirror_image")
            elif m["p95_um"] <= 0.5 * best:
                result["notes"].append("mirror_fits_better")
    elif result["direct_cable"]["p95_um"] > tolerance:
        result["review"].append("cable_score_disagrees")
    if result["root_offset_um"] > tolerance and not result["failures"]:
        result["notes"].append("cng_soma_moved")
    if not result["failures"]:
        result["placement"] = ("confirmed" if placement_confirmed(result["direct_nodes"], tolerance)
                               else "not confirmed")
        if result["direct_nodes"]["p95_um"] > tolerance:
            result["notes"].append("placement_" + result["placement"].replace(" ", "_"))


def worker(job):
    name, files, settings = job
    start = time.perf_counter()
    try:
        result = evaluate(name, files, settings)
    except Exception as e:  # last resort: one neuron must never stop the batch
        result = dict(neuron_id=name, status="ERROR", errors=[f"internal {type(e).__name__}: {e}"],
                      failures=[], review=[], notes=[], missing=[], files=files, version=VERSION)
    result["seconds"] = round(time.perf_counter() - start, 3)
    return result


# --------------------------------------------------------------------------- batch
def _norm(path):
    return os.path.normcase(os.path.abspath(path))


def discover(root, exclude=None, stage_folders=None):
    """Group files by neuron. With the three standard subfolders, the folder gives the stage;
    otherwise the .CNG / .CCF name tags do. Names match case-insensitively."""
    root = Path(root)
    stage_folders = stage_folders or STAGE_FOLDERS
    folders = {p.name.lower() for p in root.iterdir() if p.is_dir()}
    by_folder = set(stage_folders) <= folders
    skip = _norm(exclude) + os.sep if exclude is not None else None
    groups, display = defaultdict(lambda: defaultdict(list)), {}
    for path in root.rglob("*"):
        if path.suffix.lower() != ".swc" or not path.is_file():
            continue
        if skip and _norm(path).startswith(skip):
            continue
        m = SUFFIX.search(path.stem)
        tags = {x.lower() for x in re.findall(r"[._-](cng|ccf|originalresolution)",
                                              m.group(0) if m else "", re.I)}
        if "originalresolution" in tags:
            continue
        if by_folder:
            stage = stage_folders.get(path.relative_to(root).parts[0].lower())
            if stage is None:
                continue
        else:
            stage = "ccf" if "ccf" in tags else "cng" if "cng" in tags else "source"
        name = path.stem[: m.start()] if m else path.stem
        display.setdefault(name.lower(), name)
        groups[name.lower()][stage].append(str(path))
    for key in sorted(groups):
        item, ambiguous = {}, []
        for stage in STAGES:
            choices = sorted(groups[key][stage])
            item[stage] = choices[0] if len(choices) == 1 else None
            if len(choices) > 1:
                ambiguous.append(f"{stage}: {choices}")
        if ambiguous:
            item["ambiguous"] = "; ".join(ambiguous)
        yield display[key], item


def safe_name(name):
    return re.sub(r"[^\w.-]+", "_", name)


def as_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def csv_row(r):
    n, c = r.get("direct_nodes") or {}, r.get("direct_cable") or {}
    i, g = r.get("integrity") or {}, r.get("diagnosis") or {}
    topo, units, files = r.get("topology") or {}, (r.get("units") or {}).get("source") or {}, r.get("files") or {}
    edit, nw = r.get("editing") or {}, n.get("within_um_pct") or {}
    return dict(
        neuron_id=r["neuron_id"], status=r["status"], failures="; ".join(r.get("failures", [])),
        review="; ".join(r.get("review", [])), notes="; ".join(r.get("notes", [])),
        errors="; ".join(r.get("errors", [])),
        missing="; ".join(r.get("missing", [])),
        node_score=n.get("score"), node_median_um=n.get("median_um"), node_p95_um=n.get("p95_um"),
        node_p99_um=n.get("p99_um"), node_max_um=n.get("max_um"),
        node_within_tolerance_pct=n.get("within_tolerance_pct"), node_within_1um_pct=nw.get("1"),
        node_within_10um_pct=nw.get("10"), nodes_scored=n.get("count"),
        node_coinciding_pct=n.get("coinciding_pct"), node_coinciding_n=n.get("coinciding_n"),
        placement=r.get("placement"),
        cable_score=c.get("score"), cable_median_um=c.get("median_um"), cable_p95_um=c.get("p95_um"),
        cable_within_tolerance_pct=c.get("within_tolerance_pct"), cable_spacing_um=c.get("spacing_um"),
        root_offset_um=r.get("root_offset_um"),
        source_um_per_unit=units.get("um_per_unit"), source_unit_origin=units.get("origin"),
        size_ratio=r.get("size_ratio"), integrity=i.get("status"), rigid_max_um=i.get("rigid_max_um"),
        residual_rotation_deg=r.get("residual_rotation_deg"),
        residual_root_shift_um=r.get("residual_root_shift_um"), best_fit_p95_um=g.get("best_p95_um"),
        soma_pair_points=(r.get("soma_points") or {}).get("ccf"),
        source_nodes=(topo.get("source") or {}).get("nodes"), cng_nodes=(topo.get("cng") or {}).get("nodes"),
        tip_delta=edit.get("tip_delta"), branch_delta=edit.get("branch_delta"),
        branching_equal=edit.get("branching_equal"), seconds=r.get("seconds"),
        source_file=files.get("source"), cng_file=files.get("cng"), ccf_file=files.get("ccf"))


def write_reports(out, settings, started):
    rows = []
    for path in sorted((out / "details").glob("*.json")):
        try:
            rows.append(csv_row(json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, ValueError, KeyError) as e:
            print(f"  skipped unreadable report {path.name}: {e}")
    fields = list(csv_row(dict(neuron_id="", status="")))
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    def percentiles(key):
        v = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
        return {str(p): float(np.percentile(v, p)) for p in (1, 5, 25, 50, 75, 95, 99)} if len(v) else {}

    reasons = lambda key: dict(Counter(x for r in rows for x in r[key].split("; ") if x))  # noqa: E731
    summary = dict(
        version=VERSION, neurons=len(rows), status_counts=dict(Counter(r["status"] for r in rows)),
        failure_reasons=reasons("failures"), review_reasons=reasons("review"), notes=reasons("notes"),
        placement=dict(Counter(f"{r['status']}: placement {r['placement']}" for r in rows if r["placement"])),
        error_count=sum(bool(r["errors"]) for r in rows),
        across_neurons=dict(node_score=percentiles("node_score"), node_p95_um=percentiles("node_p95_um"),
                            node_max_um=percentiles("node_max_um"), cable_score=percentiles("cable_score"),
                            cable_p95_um=percentiles("cable_p95_um")),
        settings=settings, wall_time_s=round(time.time() - started, 1))
    rescaled = [r["neuron_id"] for r in rows if "cng_unit_rescaled" in r["notes"].split("; ")]
    if rescaled:                                      # 3.3: CNG files that are not in micrometers
        summary["cng_unit_rescaled"] = rescaled
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def default_workers():
    n = max(1, (os.cpu_count() or 2) - 2)
    return min(n, 61) if os.name == "nt" else n  # Windows process pools allow at most 61


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="work folder (default: the current folder)")
    p.add_argument("--out", type=Path, help="report folder (default: <input>_validation next to the input)")
    p.add_argument("--ccf-folder", default="OutputCCF",
                   help="subfolder with the CCF files to validate (default OutputCCF), e.g. OutputCCF_v4")
    p.add_argument("--source-folder", default="Source-Version",
                   help="subfolder with the Source files (default Source-Version), e.g. InputSource")
    p.add_argument("--cng-folder", default="CNG Version",
                   help="subfolder with the CNG files (default 'CNG Version'), e.g. InputCNG")
    p.add_argument("--source-unit", type=parse_unit, default="auto",
                   help="auto (header, else size ratio to CNG), um, nm, mm, or micrometers per file unit")
    p.add_argument("--cng-unit", type=parse_unit, default="auto",
                   help="auto (default; 3.3): the CNG header's unit, else micrometers (NMO convention), "
                        "except a CNG 1000 times off from a known Source unit that is not neuron-sized in "
                        "micrometers (rescaled, note cng_unit_rescaled); um, nm, mm or micrometers per unit "
                        "use that unit for every CNG file")
    p.add_argument("--ccf-unit", type=parse_unit, default="um", help="default um (converter output)")
    p.add_argument("--tolerance", type=float, default=0.5, help="micrometers (default 0.5)")
    p.add_argument("--cable-spacing", type=float, default=0.5,
                   help="um between measuring points for the cable score only (default 0.5)")
    p.add_argument("--max-samples", type=int, default=400000,
                   help="measuring points per neuron for the cable score (default 400000)")
    p.add_argument("--neurites-only", action="store_true",
                   help="score without any soma-typed nodes (FlyWire soma tangles); by default only the "
                        "soma point (root) and the two artificial soma points are left out")
    p.add_argument("--workers", type=int, default=default_workers(),
                   help="parallel processes (default: logical CPUs minus 2, at most 61 on Windows)")
    p.add_argument("--limit", type=int, help="validate only the first N neurons (trial run)")
    p.add_argument("--fresh", action="store_true", help="re-validate neurons that already have a report")
    args = p.parse_args()
    if args.tolerance <= 0 or args.cable_spacing <= 0 or args.max_samples < 1000 or args.workers < 1:
        p.error("tolerance and cable-spacing must be positive, max-samples at least 1000, workers at least 1")
    if os.name == "nt":
        args.workers = min(args.workers, 61)
    if not args.input.is_dir():
        p.error(f"input folder not found: {args.input}")

    out = args.out or args.input.parent / f"{args.input.name}_validation"
    details = out / "details"
    details.mkdir(parents=True, exist_ok=True)
    settings = dict(ccf_folder=args.ccf_folder, source_folder=args.source_folder, cng_folder=args.cng_folder,
                    tolerance_um=args.tolerance, source_unit=args.source_unit, cng_unit=args.cng_unit,
                    ccf_unit=args.ccf_unit, neurites_only=args.neurites_only,
                    cable_spacing_um=args.cable_spacing, max_samples=args.max_samples)
    job_settings = dict(tolerance=args.tolerance, source_unit=args.source_unit, cng_unit=args.cng_unit,
                        ccf_unit=args.ccf_unit, neurites_only=args.neurites_only,
                        cable_spacing=args.cable_spacing, max_samples=args.max_samples)
    started = time.time()

    print(f"CNG2CCF validator {VERSION}\n  input  {os.path.abspath(args.input)}\n"
          f"  output {os.path.abspath(out)}\n  scanning ...", flush=True)
    stage_folders = {args.source_folder.lower(): "source", args.cng_folder.lower(): "cng",
                     args.ccf_folder.lower(): "ccf"}
    if not (args.input / args.ccf_folder).is_dir():
        p.error(f"CCF folder not found: {args.input / args.ccf_folder}")
    for folder, default in ((args.source_folder, "Source-Version"), (args.cng_folder, "CNG Version")):
        if folder != default and not (args.input / folder).is_dir():     # named on the command line
            p.error(f"folder not found: {args.input / folder}")
    items = list(discover(args.input, exclude=out, stage_folders=stage_folders))
    if args.limit:
        items = items[: args.limit]
    todo = [it for it in items if args.fresh or not (details / f"{safe_name(it[0])}.json").exists()]
    print(f"  {len(items)} neurons found, {len(items) - len(todo)} already validated, {len(todo)} to run, "
          f"{args.workers} workers", flush=True)

    counts, done, last = Counter(), 0, time.time()
    batch = max(200, 50 * args.workers)  # bounded memory for very large datasets
    try:
        with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo)))) as pool:
            for start in range(0, len(todo), batch):
                futures = [pool.submit(worker, (name, files, job_settings))
                           for name, files in todo[start:start + batch]]
                for future in as_completed(futures):
                    r = future.result()
                    target = details / f"{safe_name(r['neuron_id'])}.json"
                    partial = target.with_suffix(".json.part")
                    partial.write_text(json.dumps(r, indent=1, default=as_json), encoding="utf-8")
                    os.replace(partial, target)  # atomic: an interrupted write never looks finished
                    counts[r["status"]] += 1
                    done += 1
                    if r["status"] in ("FAIL", "ERROR"):
                        reason = r["errors"] or r["failures"]
                        print(f"  {r['status']:<5} {r['neuron_id']}: {'; '.join(map(str, reason))[:150]}",
                              flush=True)
                    if time.time() - last > 30 or done == len(todo):
                        rate = done / max(time.time() - started, 1e-9)
                        eta = (len(todo) - done) / rate / 3600 if rate else 0
                        print(f"  {done}/{len(todo)} done  {dict(counts)}  {rate:.2f}/s  ETA {eta:.1f} h",
                              flush=True)
                        last = time.time()
    except (KeyboardInterrupt, BrokenProcessPool):
        print("\nStopped. Finished neurons are saved; run again to continue where it stopped.", flush=True)

    summary = write_reports(out, settings, started)
    print(f"\nStatus: {summary['status_counts']}\nFailures: {summary['failure_reasons']}\n"
          f"Review: {summary['review_reasons']}\nNotes: {summary['notes']}\n"
          f"Reports: {os.path.abspath(out)}", flush=True)
    if summary.get("cng_unit_rescaled"):
        print(f"CNG files not in micrometers (rescaled to micrometers; please correct them): "
              f"{', '.join(summary['cng_unit_rescaled'])}", flush=True)


if __name__ == "__main__":
    main()
