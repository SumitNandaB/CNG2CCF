# CNG2CCF: CNG → CCF SWC converter

Places NeuroMorpho.Org standardized (CNG) neuron reconstructions back into the coordinate
space of their original (Source) files, for example the common coordinate framework (CCF)
of a brain atlas. The result is a new SWC file type, `<name>.CNG.CCF.swc`: the standardized
structure of the CNG file at the brain position of the Source file.

Converter version 9.2, validator version 3.3 (see [CHANGELOG.md](CHANGELOG.md)).

## Why

NeuroMorpho.Org standardization (the CNG version) moves each neuron so that its soma is at
the origin, rotates it along its principal axes, and sometimes edits it (for example the soma
or the first nodes of a stem). This makes morphometry comparable across the database, but it
removes the brain position. CNG2CCF finds the one rigid transformation that brings the CNG
file back onto its Source file and applies it to every node:

* only the coordinates change, all by the same rotation and translation (plus a mirror when
  the CNG file is a mirror image of its Source);
* node IDs, parents, structure types and radii are exactly those of the CNG file, so every
  length, angle and morphometric measure is unchanged;
* an independent validator (`ccf_validate.py`) measures every output against its Source.

## Install

1. Python 3.10 or newer (python.org; on Windows tick "Add python.exe to PATH").
2. `pip install numpy scipy` for the converter and the validator, or
   `pip install -r requirements.txt`, which also installs Streamlit for the web app.

## Quick start (Windows)

1. Next to these files, put the Source SWC files in a folder `InputSource` and the CNG files
   in a folder `InputCNG`. Files pair by name: `X.swc` with `X.CNG.swc` (or `X_CNG.swc`).
2. Double-click `Run_CNG2CCF.bat`. It writes `OutputCCF\X.CNG.CCF.swc` (micrometers) and, when
   the Source is not in micrometers, `OutputCCF_OriginalResolution\X.CNG.CCF.OriginalResolution.swc`.
   The log of every neuron is in `OutputCCF\conversion_log.txt`.
3. Double-click `Run_ccf_validate.bat` to check every output. The reports are in `Validation\`
   (`results.csv`, `summary.json`, and `details\` with one file per neuron).

## Command line

    python CNG2CCF_SWC_conversion_Updated.py              # InputSource + InputCNG -> OutputCCF
    python cng2ccf_core.py --source <folder> --cng <folder> --out <folder>
    python ccf_validate.py --input . --source-folder InputSource --cng-folder InputCNG \
                           --ccf-folder OutputCCF --out Validation

Converter options (both entry points):

| Option | Meaning |
|---|---|
| `--scale F` | Source units per micrometer, e.g. 1000 for nanometers (default: detected for each file) |
| `--no-original-resolution` | do not write the OriginalResolution copies |
| `--tolerance T` | micrometers, default 0.5 |
| `--no-mirror` | never mirror the CNG file |
| `--pin-root` | always keep the CNG root on the Source root |
| `--no-refine` | the 3 anchors only (the original method) |
| `--workers N` | parallel processes (default: all CPUs but two) |
| `--resume` | skip the pairs that are already converted |

Validator options: `--source-unit` (`auto`, `um`, `nm`, `mm` or micrometers per unit; default
`auto`: the Source header, else the size ratio to the CNG), `--cng-unit` (default `auto`),
`--tolerance`, `--workers`, `--limit N` (a trial on the first N neurons), `--fresh` (redo
neurons already validated), `--neurites-only`. Without the three folder options the validator
expects the folders `Source-Version`, `CNG Version` and `OutputCCF`.

From Python:

```python
from cng2ccf_core import convert_pair
r = convert_pair("X.swc", "X.CNG.swc", "X.CNG.CCF.swc")
print(r["refine"]["p95_after_um"], r["refine"]["coinciding_after"])
```

## Web app

    pip install -r requirements.txt
    streamlit run app.py

Upload Source and CNG files, convert, and download a zip with `CCF/`, `CCF_OriginalResolution/`
(when scaling was needed) and the log. On Streamlit Community Cloud, use `app.py` as the main
file; every push to the repository redeploys the app.

## Units

* **Source unit.** For each pair, the Source/CNG size ratio (farthest reach, radius of
  gyration, cable length; NMO's two artificial soma points left out) is snapped to the nearest
  power of ten when it is within a factor of 2 of it: 0.5 to 2 means the same units, 500 to 2000
  means nanometers. A ratio more than 2 times from every power of ten (for example 3.3 for
  0.3 µm voxels) is applied as a measured voxel scale, with a warning. Voxel sizes between 0.5
  and 2 µm cannot be told apart from NMO edits: pass `--scale` for those. A unit declared in the
  Source header (for example navis/FlyWire `"units": "1 nanometer"`) is checked against the
  measurement.
* **CNG unit check (9.2).** CNG files are in micrometers, but a few are not (two FlyWire CNG
  files were in millimeters). When the Source unit is known (declared in its header, or given
  with `--scale`) and the CNG file is 1000 times smaller or larger than that unit implies, and,
  read in micrometers, it would not be neuron-sized (farthest node less than 1 µm or more than
  10 cm from its root), the CNG file is taken to be in millimeters (or nanometers). Its
  coordinates and radii are rescaled before the fit, and the header, the log and the validator
  (note `cng_unit_rescaled`) flag it, so the CNG file can be corrected.
* **Output.** `.CNG.CCF.swc` is always in micrometers. The OriginalResolution copy has the
  coordinates and radii multiplied back by the Source factor, so it overlays the Source file in
  its own units.

## How the placement is found

Each step runs only when the step before leaves the neuron outside the tolerance (node p95,
the 95th percentile of the node-to-Source distance, above 0.5 µm):

1. **Units and root.** The Source is brought to micrometers; the CNG root goes on the Source root.
2. **Three anchors.** Root, farthest tip and farthest branch point; one rotation (Kabsch).
3. **Whole-tree fit.** Every CNG node is fitted to the nearest Source segment (root pinned,
   trimmed ICP), starting from the anchor estimate.
4. **Consensus fit.** Nodes or branches of the two trees are paired without any placement (by
   tree structure, by local shape fingerprints, or by branches), and the rigid placement on
   which most pairs agree is taken. Edited nodes take no part, so this one step covers a wrong
   rotation, a moved soma point and a mirror image.
5. **Local fit with the root free,** as it is and refitted on the nodes that already lie on the
   Source.
6. **24-start searches,** only when the placement is still neither within the tolerance nor
   confirmed: 24 starting orientations with the root pinned, the same with the root free, and
   the mirrored CNG.
7. **Apply** the transformation to every node.

Two measures are written in the header of every output: the node p95, and the number of
**coinciding nodes** (within 0.1 µm of the Source). NMO leaves most nodes untouched, and an
untouched node returns to its Source position to within rounding. A placement is
**confirmed** when the node p95 is within the tolerance, or when at least half of the nodes
(and at least 8) coincide: the other nodes were edited. One rule decides at every step: a
later placement replaces the current one only when it is decisively better by the p95 (within
the tolerance and at most half the current value, or a 90% cut), or when it puts clearly more
nodes on the Source (at least 10 percentage points more coinciding nodes, and at least 8).

## Output header

    # CNG SWC file rotated back to the CCF space (units: micrometers).
    # Converter: CNG2CCF version 9.2
    # Source: X.swc | CNG: X.CNG.swc
    # Source scale factor detected: 1000 source units per micron (nanometers -> microns)
    # Rotation fit: consensus fit (nodes paired by tree structure); node-to-Source p95 0.006 um; ...
    # Coinciding nodes: 604 of 604 (100.0%) lie within 0.1 um of the Source
    # Soma point: the CNG root is 3.000 um from the Source root; ...      (when NMO moved it)
    # Mirror: the CNG is a mirror image of the Source; it was mirrored ... (when it is one)
    # CNG unit: millimeters, not micrometers; ...                         (when the CNG unit was wrong)

## Validation

`ccf_validate.py` never uses the converter's fit. It measures every output node to the nearest
Source segment, with no alignment, and searches rigid re-placements only to diagnose a neuron
that does not fit.

| Status | Meaning |
|---|---|
| PASS | the CCF file is an exact rigid copy of its CNG file, and its node p95 is within the tolerance |
| REVIEW | `editing_mismatch`: no rigid placement fits better, the CNG file differs from its Source (NMO edits, resampling, another skeleton); `cable_score_disagrees`: the nodes fit, but points along some edges do not (straight edges cutting bends); `converter_scale_disagrees` |
| FAIL | a clearly better placement exists (`rotation_error`, `translation_error`, `wrong_orientation`, `mirror_image`), the sizes disagree (`source_unit_mismatch`), or the CCF file is not a rigid copy of its CNG file |
| ERROR, INCOMPLETE | a file could not be read, or one of the three files is missing |

Notes: `cng_soma_moved` (NMO moved the soma point), `cng_mirrored`, `cng_unit_rescaled`,
`placement_confirmed` / `placement_not_confirmed`.

Results so far:

| Dataset | Neurons | PASS | REVIEW | FAIL | Placed on the Source |
|---|---:|---:|---:|---:|---:|
| Peng et al., mouse, registered to a CCF | 194,853 | 191,251 (98.2%) | 3,602 | 0 | 194,605 (99.87%) |
| FlyWire sample, *Drosophila*, four groups | 4,259 | 3,933 (92.3%) | 324 | 2 | 4,242 (99.6%) |

"Placed on the Source" counts the neurons whose node p95 is within 0.5 µm or whose placement is
confirmed. In the Peng data the REVIEW neurons are NMO edits, mostly near the soma (3,210),
and edges that cut bends (392). In the FlyWire sample they are resampled stretches (309) and
15 CNG files whose node density differs strongly from their Source (13 much denser, 2 much
coarser); the two FAIL are trees of 5 and 10 nodes.

## Tests

    python tests/test_roundtrip.py

makes five synthetic neurons (micrometers; nanometers with a header; a mirror image; a moved
soma point; a CNG file in millimeters), converts and validates them, and checks that every one
passes with the expected note. It also runs with `pytest`. No data files are needed.

## Files

| File | |
|---|---|
| `cng2ccf_core.py` | the converter (library and command line) |
| `CNG2CCF_SWC_conversion_Updated.py`, `Run_CNG2CCF.bat` | desktop use: InputSource + InputCNG → OutputCCF |
| `ccf_validate.py`, `Run_ccf_validate.bat` | the validator |
| `app.py` | the web app (Streamlit) |
| `tests/` | the synthetic end-to-end test |
| `docs/FAQ.md` | questions and answers about the CNG.CCF.SWC file |
| `CHANGELOG.md` | what changed in each version |

## License

GNU General Public License v3.0, see [LICENSE](LICENSE). The September 2026 version in this
repository's history was released under the MIT License.

## Contact

NeuroMorpho.Org
