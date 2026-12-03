# Desktop entry point (used by Run_CNG2CCF.bat). All logic is in cng2ccf_core.py.
# Put the Source files in InputSource/ and the CNG files in InputCNG/, then run this file.
# Outputs:
#   OutputCCF/                        CNG placed back in the Source space, in micrometers
#                                     (+ conversion_log.txt)
#   OutputCCF_OriginalResolution/     the same trees rescaled to the Source resolution
#                                     (only written when the Source is not in micrometers)
# Usage: python CNG2CCF_SWC_conversion_Updated.py [--scale 1000] [--no-original-resolution]
#            [--no-refine] [--pin-root] [--no-mirror] [--tolerance 0.5] [--workers N] [--resume]
#            [--source InputSource] [--cng InputCNG] [--out OutputCCF]
import argparse
import os
import sys

from cng2ccf_core import VERSION, default_workers, process_swc_files

if __name__ == "__main__":  # required on Windows, where parallel workers re-import this file
    ap = argparse.ArgumentParser(description=f"CNG2CCF converter {VERSION}")
    ap.add_argument("--source", default="InputSource", help="folder with the Source SWC files")
    ap.add_argument("--cng", default="InputCNG", help="folder with the CNG SWC files")
    ap.add_argument("--out", default="OutputCCF", help="output folder (micrometers)")
    ap.add_argument("--scale", type=float, default=None,
                    help="Source units per micron, e.g. 1000 for nanometers; default: detected")
    ap.add_argument("--no-original-resolution", action="store_true", help="skip the OriginalResolution copies")
    ap.add_argument("--no-refine", action="store_true", help="3-anchor placement only (no whole-tree fit)")
    ap.add_argument("--pin-root", action="store_true",
                    help="always keep the CNG root on the Source root (no soma check)")
    ap.add_argument("--no-mirror", action="store_true", help="never mirror the CNG")
    ap.add_argument("--tolerance", type=float, default=0.5, help="um (default 0.5)")
    ap.add_argument("--workers", type=int, default=default_workers(), help="parallel processes")
    ap.add_argument("--resume", action="store_true", help="skip pairs whose output already exists")
    a = ap.parse_args()

    missing = [d for d in (a.source, a.cng)
               if not os.path.isdir(d) or not any(f.lower().endswith(".swc") for f in os.listdir(d))]
    if missing:
        for d in missing:
            os.makedirs(d, exist_ok=True)
        sys.exit("Put the Source SWC files in " + a.source + " and the CNG SWC files in " + a.cng +
                 ", then run again. (No .swc files in: " + ", ".join(missing) + ")")

    print(f"CNG2CCF converter {VERSION}")
    process_swc_files(a.source, a.cng, a.out, scale_override=a.scale,
                      original_res_folder=False if a.no_original_resolution else None,
                      refine=not a.no_refine, workers=max(1, a.workers), resume=a.resume,
                      tolerance=a.tolerance, pin_root=a.pin_root, mirror=not a.no_mirror)
