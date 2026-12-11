#!/usr/bin/env python3
"""
Hippocampus and amygdala (and context structures) in the data's own space, MNI152NLin2009cAsym.

The Harvard-Oxford subcortical atlas that ships with FSL lives in FSL's MNI152 template space (MNI152NLin6Asym),
which differs from the fMRIPrep output space by a few mm: enough to matter for an amygdala. So
  1. ANTs SyN registration of the FSL MNI152 1 mm T1 to the 2009c 1 mm T1 (done once, see REG below)
  2. the atlas probability maps / labels are warped with that transform (linear / nearest neighbour)
  3. binary structures = warped probability >= PROB_THR (1 mm), used for meshes
  4. ROI voxels on the 3 mm data grid = voxels at least half filled by a structure (label volume roi_3mm)

Writes into <data>/subcortical/:  prob_<name>.nii.gz, context_labels.nii.gz, roi_3mm.nii.gz, atlas_check.png
roi_3mm values: 1 left hippocampus, 2 right hippocampus, 3 left amygdala, 4 right amygdala.

Example:  .venv-oss/bin/python oss_subcortical.py          (after the registration has finished)
"""
import argparse
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import uniform_filter

from oss_config import ANTS_BIN, FSLDIR, T1_2009C
from oss_isps import DEFAULT_DIR, SPACE

OUT = DEFAULT_DIR / "subcortical"
FSL_ATLAS = FSLDIR / "data/atlases/HarvardOxford"
ANTS = str(ANTS_BIN / "antsApplyTransforms")
REG = OUT / "fsl6_to_2009c_"
PROB_THR = 50                                   # % (Harvard-Oxford probability maps are 0-100)
# volume index in HarvardOxford-sub-prob (= xml index); maxprob label value = index + 1
STRUCTS = {"lh_hippocampus": 8, "rh_hippocampus": 18, "lh_amygdala": 9, "rh_amygdala": 19}
ROI_VALUE = {"lh_hippocampus": 1, "rh_hippocampus": 2, "lh_amygdala": 3, "rh_amygdala": 4}
CONTEXT = {"thalamus": (4, 15), "caudate": (5, 16), "putamen": (6, 17), "pallidum": (7, 18), "accumbens": (11, 21)}  # (lh, rh) label values


def warp(src, dst, interp):
    subprocess.run([ANTS, "-d", "3", "-i", str(src), "-r", str(T1_2009C), "-o", str(dst), "-n", interp,
                    "-t", f"{REG}1Warp.nii.gz", "-t", f"{REG}0GenericAffine.mat"], check=True, capture_output=True)


def build():
    OUT.mkdir(exist_ok=True)
    prob = nib.load(str(FSL_ATLAS / "HarvardOxford-sub-prob-1mm.nii.gz"))
    for name, vol in STRUCTS.items():
        tmp = OUT / f"_{name}.nii.gz"
        nib.save(nib.Nifti1Image(prob.dataobj[..., vol].astype(np.float32), prob.affine), str(tmp))
        warp(tmp, OUT / f"prob_{name}.nii.gz", "Linear")
        tmp.unlink()
        print("warped", name, flush=True)
    warp(FSL_ATLAS / "HarvardOxford-sub-maxprob-thr25-1mm.nii.gz", OUT / "context_labels.nii.gz", "NearestNeighbor")

    ref = nib.load(str(DEFAULT_DIR / f"group_task-onesmallstep_space-{SPACE}_desc-nsubjectsISPS_mask.nii.gz"))
    inv = np.linalg.inv(ref.affine)
    roi = np.zeros(ref.shape, np.uint8)
    for name, val in ROI_VALUE.items():
        p = nib.load(str(OUT / f"prob_{name}.nii.gz"))
        filled = uniform_filter((p.get_fdata() >= PROB_THR).astype(np.float32), 3)       # fraction of each 3x3x3 block
        # data voxel centres -> 1 mm voxel coordinates
        ijk = np.indices(ref.shape).reshape(3, -1).T
        xyz = nib.affines.apply_affine(ref.affine, ijk)
        q = np.rint(nib.affines.apply_affine(np.linalg.inv(p.affine), xyz)).astype(int)
        ok = np.all((q >= 0) & (q < p.shape), axis=1)
        f = np.zeros(len(ijk), np.float32)
        f[ok] = filled[tuple(q[ok].T)]
        roi[(f >= 0.5).reshape(ref.shape)] = val
        print(f"{name}: {(roi == val).sum()} voxels at 3 mm "
              f"({(p.get_fdata() >= PROB_THR).sum()} mm^3 at 1 mm)")
    nib.save(nib.Nifti1Image(roi, ref.affine, ref.header), str(OUT / "roi_3mm.nii.gz"))
    check_figure()


def check_figure():
    """outlines of the warped structures over the 2009c template and the data coverage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t1 = nib.load(str(T1_2009C))
    img = t1.get_fdata()
    inv = np.linalg.inv(t1.affine)
    cols = {"lh_hippocampus": "#ff8030", "rh_hippocampus": "#ff8030", "lh_amygdala": "#d28cff", "rh_amygdala": "#d28cff"}
    masks = {n: nib.load(str(OUT / f"prob_{n}.nii.gz")).get_fdata() >= PROB_THR for n in STRUCTS}
    cuts = [("coronal", -4, "y"), ("coronal", -22, "y"), ("axial", -14, "z")]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, (kind, mm, axis) in zip(ax, cuts):
        i = int(round((nib.affines.apply_affine(inv, [0, mm, 0] if axis == "y" else [0, 0, mm]))[1 if axis == "y" else 2]))
        sl = (lambda v: v[:, i, :]) if axis == "y" else (lambda v: v[:, :, i])
        a.imshow(sl(img).T, origin="lower", cmap="gray")
        for n, m in masks.items():
            a.contour(sl(m).T, [0.5], colors=cols[n], linewidths=1.5)
        a.set_title(f"{kind}, {axis} = {mm} mm (2009c template)")
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "atlas_check.png", dpi=110)
    print("wrote", OUT / "atlas_check.png")


def load_roi_voxels(nmap, min_subjects):
    """{'hippocampus': mask, 'amygdala': mask, plus per-hemisphere keys} on the data grid, covered by enough subjects."""
    roi = nib.load(str(OUT / "roi_3mm.nii.gz")).get_fdata()
    cov = nmap >= min_subjects
    return {"hippocampus": np.isin(roi, (1, 2)) & cov, "amygdala": np.isin(roi, (3, 4)) & cov,
            "lh_hippocampus": (roi == 1) & cov, "rh_hippocampus": (roi == 2) & cov,
            "lh_amygdala": (roi == 3) & cov, "rh_amygdala": (roi == 4) & cov}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    build()
