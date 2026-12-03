# Changelog

## Converter

**9.2** (December 2026)
* CNG unit check: a CNG file in millimeters (or nanometers) instead of micrometers is
  recognized when the Source unit is known (header or `--scale`), the CNG file is 1000 times
  off, and read in micrometers it would not be neuron-sized. It is rescaled before the fit and
  flagged in the header, the log and the batch summary. Found in two FlyWire CNG files.
* Every other pair is converted exactly as by 9.1 (all 123 output files of the test sets are
  identical apart from the version line).
* `CNG2CCF_SWC_conversion_Updated.py` passes all options on (`--no-mirror`, `--tolerance`,
  `--workers`, `--resume`, folders) and creates the input folders when they are missing.

**9.1** (November 2026)
* The local fit with the root free (step 5) also runs when the placement already counts as
  confirmed, and every search result is refitted on the nodes that lie on the Source.
* The same replacement rule at every step, also in the 24-start searches, and the same rule as
  the validator: outside the tolerance, a lower p95 never replaces a placement with clearly
  more coinciding nodes.

**9.0** (November 2026)
* Consensus fit: nodes or branches of the two trees are paired without any placement (tree
  structure, local shape fingerprints, or branches), and the rigid placement on which most
  pairs agree is taken. Covers a wrong rotation, a moved soma point and a mirror image in one
  step.
* Two measures of success in every header: node p95 and coinciding nodes (within 0.1 µm of the
  Source); a placement is confirmed when at least half of the nodes coincide.
* Validated on all 194,853 neurons of the Peng dataset.

**Earlier versions**
* 7: mirror images. A CNG file that is a mirror image of its Source is mirrored back, and the
  header says so (`--no-mirror` turns this off).
* 6: soma check. When NMO moved the soma point, the fit is repeated with the root free and the
  shift is reported (`--pin-root` keeps the root on the Source root).
* 5: whole-tree fit with the root pinned, and 24 principal-axis starts when needed.

**First version** (September 2026): three anchors (root, farthest tip, farthest branch point),
automatic unit detection, a trimmed ICP refinement, and the OriginalResolution copies.

## Validator (ccf_validate.py)

**3.3** (December 2026): `--cng-unit auto` (now the default) applies the CNG unit check of
converter 9.2 (note `cng_unit_rescaled`); `--source-folder` and `--cng-folder` name the input
folders; the default work folder is the current folder. Every other neuron is validated
exactly as by 3.2.

**3.2** (November 2026): reads SWC files whose node IDs start at 0 (FlyWire skeletons);
`--source-unit auto` takes a measured unit within a factor of 1.5 of a power of ten.

**3.1** (November 2026): the same replacement rule as converter 9.1.

**3.0** (November 2026): coinciding nodes as a second measure; REVIEW neurons carry the note
`placement_confirmed` or `placement_not_confirmed`; a placement with clearly more coinciding
nodes counts as clearly better.

**2.x**: integrity check, node and cable scores, soma point reported on its own
(`cng_soma_moved`), diagnosis by rigid re-placement.
