#!/usr/bin/env python3
"""
Regional mean ISPS at every timepoint, with a permutation null, for the movie's time-course panels.

Cortex = the voxels that the surface renderer samples (between the fsaverage6 white and pial surfaces,
medial wall excluded)
covered by at least --min-subjects subjects.
Regions (see region_vertices, fsaverage6 parcellations, both hemispheres together): whole cortex, visual
(occipital), auditory (Heschl + planum temporale), dorsal precuneus (Glasser HCP-MMP1.0 area PCV), ventral
precuneus (Glasser area v23ab), medial prefrontal, and precuneus + posterior cingulate. The Glasser
annotation files (lh/rh.HCP-MMP1.annot on fsaverage; Mills, figshare 3498446) are read from GLASSER. Phases are computed exactly as in oss_isps.py.

Null: every subject's phase timeseries is circularly shifted by its own random amount (same shift for all
of that subject's voxels, so spatial and temporal autocorrelation are preserved), and each regional mean ISPS
is recomputed. Two thresholds come out of it, per region (not corrected across regions):
  null_p95   pointwise 95th percentile at each timepoint (uncorrected)
  fwe95      95th percentile of the MAXIMUM over all timepoints (corrected for looking at the whole film)

Writes isps_timecourse.tsv: time_s, then <region>__mean, __nullmean, __p95, __fwe95 for each region.

Example:  .venv-oss/bin/python oss_isps_timecourse.py --n-perm 1000
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.freesurfer.io import read_annot, read_geometry, read_label
from scipy.signal import butter

from oss_config import FS_SUBJECTS
from oss_isps import DEFAULT_DIR, SPACE, smooth_subject, unit_phasor
from oss_subcortical import load_roi_voxels

SURF = FS_SUBJECTS / "fsaverage6" / "surf"


REGIONS = {"cortex": "whole cortex", "visual": "visual cortex", "auditory": "auditory cortex",
           "dprecuneus": "dorsal precuneus (PCV)", "vprecuneus": "ventral precuneus (v23ab)", "mpfc": "medial prefrontal", "pmc": "precuneus / posterior cingulate",
           "hippocampus": "hippocampus", "amygdala": "amygdala"}
GLASSER = DEFAULT_DIR / "atlas"          # {lh,rh}.HCP-MMP1.annot, defined on full-resolution fsaverage


def glasser_parcel(hemi, area, white_n):
    """bool vertex mask on fsaverage6 for one HCP-MMP1.0 area. fsaverage6 vertices are the first white_n
    vertices of fsaverage (nested icosahedra); checked against the registered spheres."""
    labels, _, names = read_annot(str(GLASSER / f"{hemi}.HCP-MMP1.annot"))
    full, _ = read_geometry(str(SURF.parent.parent / "fsaverage" / "surf" / f"{hemi}.sphere.reg"))
    six, _ = read_geometry(str(SURF / f"{hemi}.sphere.reg"))
    if len(labels) != len(full) or np.abs(full[:white_n] - six).max() > 0.5:
        raise SystemExit("fsaverage / fsaverage6 vertex correspondence check failed")
    want = f"{hemi[0].upper()}_{area}_ROI"
    return labels[:white_n] == [n.decode() for n in names].index(want)


def region_vertices(hemi):
    """{region: vertex indices} on one fsaverage6 hemisphere."""
    white, _ = read_geometry(str(SURF / f"{hemi}.white"))

    def parcels(annot):
        labels, _, names = read_annot(str(SURF.parent / "label" / f"{hemi}.{annot}.annot"))
        names = [n.decode() for n in names]
        return lambda *which: np.isin(labels, [names.index(w) for w in which])

    dk = parcels("aparc")                      # Desikan-Killiany
    dx = parcels("aparc.a2009s")               # Destrieux
    ctx = np.zeros(len(white), bool)
    ctx[read_label(str(SURF.parent / "label" / f"{hemi}.cortex.label"))] = True     # excludes callosum/thalamus patch
    # superiorfrontal wraps onto the lateral surface and back to premotor cortex: keep its anterior, medial part
    dmpfc = dk("superiorfrontal") & (np.abs(white[:, 0]) < 15) & (white[:, 1] > 20)
    sets = {"cortex": ctx,
            "visual": ctx & dk("pericalcarine", "cuneus", "lingual", "lateraloccipital"),
            "auditory": ctx & dx("G_temp_sup-G_T_transv", "S_temporal_transverse", "G_temp_sup-Plan_tempo"),
            "dprecuneus": ctx & glasser_parcel(hemi, "PCV", len(white)),
            "vprecuneus": ctx & glasser_parcel(hemi, "v23ab", len(white)),
            "mpfc": ctx & (dk("medialorbitofrontal", "rostralanteriorcingulate") | dmpfc),
            "pmc": ctx & dk("precuneus", "posteriorcingulate", "isthmuscingulate")}
    return {k: np.flatnonzero(v) for k, v in sets.items()}


def region_voxels(nmap, affine, min_subjects):
    """{region: 3-D bool mask} of the voxels sampled between white and pial, with enough subjects."""
    inv = np.linalg.inv(affine)
    masks = {k: np.zeros(nmap.shape, bool) for k in REGIONS}
    for hemi in ("lh", "rh"):
        white, _ = read_geometry(str(SURF / f"{hemi}.white"))
        pial, _ = read_geometry(str(SURF / f"{hemi}.pial"))
        for name, idx in region_vertices(hemi).items():
            for f in np.linspace(0.15, 0.85, 5):
                pts = white[idx] + f * (pial[idx] - white[idx])
                vox = np.rint(pts @ inv[:3, :3].T + inv[:3, 3]).astype(int)
                ok = np.all((vox >= 0) & (vox < nmap.shape), axis=1)
                masks[name][tuple(vox[ok].T)] = True
    masks = {k: m & (nmap >= min_subjects) for k, m in masks.items()}
    sub = load_roi_voxels(nmap, min_subjects)             # hippocampus / amygdala: Harvard-Oxford, warped to 2009c
    masks["hippocampus"], masks["amygdala"] = sub["hippocampus"], sub["amygdala"]
    return masks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--min-subjects", type=int, default=13)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="ISPS", help="which oss_isps.py output to use (desc-<tag>); smoothing is read from its json")
    args = ap.parse_args()

    stem = f"group_task-onesmallstep_space-{SPACE}"
    meta = json.loads((args.in_dir / f"group_task-onesmallstep_desc-{args.tag}_bold.json").read_text())
    nimg = nib.load(str(args.in_dir / f"{stem}_desc-nsubjects{args.tag}_mask.nii.gz"))
    masks = region_voxels(nimg.get_fdata(), nimg.affine, args.min_subjects)
    mask = masks["cortex"] | masks["hippocampus"] | masks["amygdala"]      # voxels that get a phase series
    members = {k: m[mask] for k, m in masks.items()}          # region membership of each cortex voxel
    for k, m in members.items():
        print(f"[region] {REGIONS[k]}: {m.sum()} voxels")
    T = meta["NumVolumes"]                         # length of the saved ISPS volume (end already dropped)
    lo, hi = meta["BandHz"]
    sos = butter(meta["ButterworthOrder"], [lo / 0.5, hi / 0.5], btype="band", output="sos")   # TR = 1 s

    phasors, covs, offsets = [], [], []
    for sub in meta["Subjects"]:
        f, = args.in_dir.glob(f"{sub}_*_task-onesmallstep_*_desc-clean_bold.nii.gz")
        img = nib.load(str(f))
        d = smooth_subject(img.get_fdata(dtype=np.float32), meta.get("SmoothFWHM_mm", 0.0), img.header.get_zooms()[0])[mask]
        cov = np.any(d != 0, axis=-1)
        ph = unit_phasor(d, sos)
        ph[~cov] = 0
        o = meta.get("ShiftedRuns_Volumes", {}).get(sub, 0)           # same placement as oss_isps.py
        offsets.append(o)
        phasors.append(ph)
        covs.append(cov)
        print(f"[load] {sub}", flush=True)

    Tmax = max(p.shape[1] for p in phasors)
    phasors = [p[:, :min(p.shape[1], Tmax - o)] for p, o in zip(phasors, offsets)]
    count = np.zeros((int(mask.sum()), Tmax), np.float32)
    for p, c, o in zip(phasors, covs, offsets):
        count[:, o:o + p.shape[1]] += c[:, None]
    count = np.maximum(count, 1)

    def region_means(shifts):
        S = np.zeros(count.shape, np.complex64)
        for p, o, s in zip(phasors, offsets, shifts):
            n = p.shape[1]
            seg = S[:, o:o + n]                                 # view: this subject's slot on the group clock
            if s:
                seg[:, s:] += p[:, :n - s]
                seg[:, :s] += p[:, n - s:]
            else:
                seg += p
        R = (np.abs(S) / count)[:, :T]
        return np.stack([R[m].mean(axis=0) for m in members.values()])        # regions x T

    obs = region_means([0] * len(phasors))
    saved = nib.load(str(args.in_dir / f"{stem}_desc-{args.tag}_bold.nii.gz")).get_fdata(dtype=np.float32)[masks["cortex"]].mean(axis=0)
    print(f"max |recomputed - saved ISPS volume| (cortex) = {np.abs(obs[0] - saved).max():.5f}")

    rng = np.random.default_rng(args.seed)
    null = np.empty((args.n_perm,) + obs.shape, np.float32)          # perm x regions x T
    for k in range(args.n_perm):
        null[k] = region_means([int(rng.integers(20, p.shape[1] - 20)) for p in phasors])
        if (k + 1) % 100 == 0:
            print(f"[perm] {k + 1}/{args.n_perm}", flush=True)

    cols, header = [np.arange(T)], ["time_s"]
    for i, (key, label) in enumerate(REGIONS.items()):
        p95 = np.percentile(null[:, i], 95, axis=0)
        fwe = float(np.percentile(null[:, i].max(axis=1), 95))
        cols += [obs[i], null[:, i].mean(axis=0), p95, np.full(T, fwe)]
        header += [f"{key}__{c}" for c in ("mean", "nullmean", "p95", "fwe95")]
        print(f"\n{label}: observed {obs[i].min():.3f}-{obs[i].max():.3f} (mean {obs[i].mean():.3f}); "
              f"null mean {null[:, i].mean():.3f}, pointwise p95 ~{p95.mean():.3f}, FWE95 {fwe:.3f}")
        above = obs[i] > fwe
        print(f"  seconds above pointwise p95: {(obs[i] > p95).sum()}/{T}; above FWE95: {above.sum()}/{T}")
        start = None
        for t, a in enumerate(np.append(above, False)):
            if a and start is None:
                start = t
            elif not a and start is not None:
                peak = start + int(obs[i][start:t].argmax())
                print(f"  above FWE: {start}-{t - 1} s, peak {peak} s ({obs[i][peak]:.3f})")
                start = None
    out = args.in_dir / ("isps_timecourse.tsv" if args.tag == "ISPS" else f"isps_timecourse_{args.tag}.tsv")
    np.savetxt(out, np.column_stack(cols), delimiter="\t", comments="", header="\t".join(header),
               fmt=["%d"] + ["%.5f"] * (len(cols) - 1))
    print("wrote", out)


if __name__ == "__main__":
    main()
