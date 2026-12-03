"""CNG -> CCF SWC converter: web front end (Streamlit). All conversion logic is in cng2ccf_core.py."""
import io
import os
import tempfile
import zipfile

import streamlit as st

from cng2ccf_core import VERSION, convert_pair, output_stem, pair_files

st.set_page_config(page_title="CNG → CCF SWC Converter", page_icon="🧠")
st.title("CNG → CCF SWC Converter")
st.write(
    "Places NeuroMorpho.Org **CNG** (standardized) SWC files back into the original space of their "
    "**Source** SWC, for example a common coordinate framework (CCF). One rigid transformation "
    "(a rotation and a translation, with a mirror only when the CNG is a mirror image of the Source) "
    "is applied to every node; node IDs, parents, types and radii are not changed. Unit differences "
    "(nm vs µm, voxel vs µm) are detected automatically. The download contains **CCF/** in "
    "micrometers, plus **CCF_OriginalResolution/** (coordinates and radii scaled back to the Source "
    "resolution) whenever scaling was needed. Files are paired by name "
    "(`X.swc` ↔ `X_CNG.swc` / `X.CNG.swc`)."
)
st.caption(f"Converter version {VERSION}")

c1, c2 = st.columns(2)
src_up = c1.file_uploader("Source SWC files", type=["swc"], accept_multiple_files=True)
cng_up = c2.file_uploader("CNG SWC files", type=["swc"], accept_multiple_files=True)

with st.expander("Advanced"):
    refine = st.checkbox("Fit the placement on the whole tree (recommended)", value=True,
                         help="After the 3-anchor estimate: the whole-tree fit, the consensus fit "
                              "(nodes of the two files paired without any placement) and, if needed, "
                              "the root-free and 24-start searches. Untick for the 3 anchors only.")
    pin_root = st.checkbox("Always keep the CNG root on the Source root", value=False,
                           help="By default the root is left free when NMO moved the soma point: the "
                                "rest of the tree then fits the Source, and the shift is reported.")
    mirror = st.checkbox("Allow a mirror image", value=True,
                         help="Some CNG files are mirror images of their Source; these are mirrored "
                              "back, and the header says so. Untick to never mirror.")
    tolerance = st.number_input("Tolerance (µm)", min_value=0.01, value=0.5, step=0.1, format="%.2f",
                                help="Node p95 at or below this counts as on the Source (default 0.5 µm).")
    manual = st.checkbox("Override automatic scale detection")
    scale = st.number_input("Source units per micron (e.g. 1000 for nm, 1/voxel size for voxels)",
                            min_value=1e-6, value=1000.0, format="%.6g", disabled=not manual)

if st.button("Convert", type="primary", disabled=not (src_up and cng_up)):
    logs, rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        sdir, cdir, odir, rdir = (os.path.join(tmp, d) for d in ("src", "cng", "out", "out_orig"))
        for d in (sdir, cdir, odir, rdir):
            os.makedirs(d)
        for folder, files in ((sdir, src_up), (cdir, cng_up)):
            for f in files:
                with open(os.path.join(folder, os.path.basename(f.name)), "wb") as fh:
                    fh.write(f.getbuffer())

        pairs, notes = pair_files([os.path.join(sdir, os.path.basename(f.name)) for f in src_up],
                                  [os.path.join(cdir, os.path.basename(f.name)) for f in cng_up])
        for n in notes:
            st.warning(n)

        prog = st.progress(0.0)
        for i, (s, c) in enumerate(pairs, 1):
            out = os.path.join(odir, f"{output_stem(c)}.CNG.CCF.swc")
            orig = os.path.join(rdir, f"{output_stem(c)}.CNG.CCF.OriginalResolution.swc")
            logs.append(f"{os.path.basename(s)} + {os.path.basename(c)}")
            try:
                r = convert_pair(s, c, out, scale if manual else None, log=logs.append,
                                 original_res_path=orig, refine=refine, tolerance=tolerance,
                                 pin_root=pin_root, mirror=mirror)
                fit = r["refine"]
                rows.append({
                    "neuron": output_stem(c),
                    "scale": f"1/{r['factor']:g}",
                    "units": r["kind"],
                    "CNG unit": r["cng_unit"],
                    "placement step": fit["method"] if fit else "3 anchors",
                    "node p95 to Source (µm)": round(fit["p95_after_um"], 3) if fit else None,
                    "coinciding nodes (%)": round(100 * fit["coinciding_after"], 1) if fit else None,
                    "placement": ("within tolerance" if fit and fit["p95_after_um"] <= tolerance else
                                  "confirmed" if fit and fit["placement_confirmed"] else
                                  "not confirmed" if fit else "-"),
                    "soma point moved (µm)": (round(r["soma_shift_um"], 3)
                                              if fit and not fit["root_pinned"] else None),
                    "mirrored": bool(fit and fit.get("mirrored")),
                    "warnings": "; ".join(r["warnings"]),
                })
            except Exception as e:
                logs.append(f"  [Error] {e}")
                rows.append({"neuron": output_stem(c), "scale": "-", "units": "FAILED", "warnings": str(e)})
            prog.progress(i / len(pairs))

        outputs, originals = sorted(os.listdir(odir)), sorted(os.listdir(rdir))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for fn in outputs:
                z.write(os.path.join(odir, fn), f"CCF/{fn}")
            for fn in originals:
                z.write(os.path.join(rdir, fn), f"CCF_OriginalResolution/{fn}")
            z.writestr("conversion_log.txt", "\n".join(logs))

    if rows:
        st.dataframe(rows)
    if outputs:
        msg = f"Converted {len(outputs)} of {len(pairs)} pair(s)."
        msg += (f" {len(originals)} also written at the original Source resolution."
                if originals else " No scaling was needed, so no OriginalResolution copies.")
        st.success(msg)
        st.download_button("Download results (.zip)", buf.getvalue(),
                           file_name="CCF_output.zip", mime="application/zip")
    with st.expander("Log"):
        st.code("\n".join(logs))

st.caption("Questions: NeuroMorpho.Org · Sumit Nanda (snanda@mednet.ucla.edu)")
