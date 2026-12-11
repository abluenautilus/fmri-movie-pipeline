#!/usr/bin/env python3
"""
Sliding-window seed-based connectivity (SBC) of the cleaned One Small Step data, seed = Glasser area PCV.

Per subject:
  1. regress the mean signal of all voxels in the brain mask (global signal) out of every voxel (--no-gsr to skip)
  2. seed signal = mean of the PCV voxels (both hemispheres, the same voxels as the 'dprecuneus' time course)
  3. correlation between seed and every voxel in a Hann-tapered window of 2*--half+1 volumes (1 volume = 1 s)
     centred on every volume (only windows that fit entirely inside the run), Fisher-z transformed
Group: mean Fisher-z over subjects (subjects offset in time are placed on the group clock exactly as in
oss_isps.py, using the ShiftedRuns_Volumes in its json), converted back to r.

Null: the seed signal of every subject is circularly shifted by its own random amount (voxel data untouched), and the
same group map is computed; --n-null independent realisations are written one after another along the time axis.

Outputs (in --in-dir), same grid and length as the ISPS volume:
  group_task-onesmallstep_space-MNI152NLin2009cAsym_desc-PCVsbc_bold.nii.gz       group mean r(t), 0 where no window
  group_task-onesmallstep_space-MNI152NLin2009cAsym_desc-PCVsbcNull_bold.nii.gz   n_null x that, concatenated in time
  group_task-onesmallstep_desc-PCVsbc_bold.json

Example:  .venv-oss/bin/python oss_sbc.py            (render with oss_render_brain_frames.py --mean ...PCVsbc...)
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import correlate1d

from oss_isps import DEFAULT_DIR, SPACE
from oss_isps_timecourse import region_voxels


def taper(half):
    w = np.hanning(2 * half + 3)[1:-1]
    return w / w.sum()


def windowed(a, w):
    """weighted moving average along the last axis, valid centres only (length n - 2*half)."""
    h = len(w) // 2
    return correlate1d(a, w, axis=-1, mode="constant")[..., h:a.shape[-1] - h]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--seed", default="dprecuneus", help="region key from oss_isps_timecourse.REGIONS (PCV = dprecuneus)")
    ap.add_argument("--tag", default="PCV", help="name used in the output files (desc-<tag>sbc)")
    ap.add_argument("--half", type=int, default=20, help="window half-width in volumes (default 20 -> 41-volume Hann window)")
    ap.add_argument("--no-gsr", action="store_true")
    ap.add_argument("--n-null", type=int, default=3)
    ap.add_argument("--min-subjects", type=int, default=13)
    ap.add_argument("--rng-seed", type=int, default=3)
    ap.add_argument("--length", type=int, default=451, help="volumes written (the ISPS volume has 451)")
    args = ap.parse_args()

    stem = f"group_task-onesmallstep_space-{SPACE}"
    meta = json.loads((args.in_dir / "group_task-onesmallstep_desc-ISPS_bold.json").read_text())
    shifts = meta.get("ShiftedRuns_Volumes", {})
    nimg = nib.load(str(args.in_dir / f"{stem}_desc-nsubjectsISPS_mask.nii.gz"))
    nmap = nimg.get_fdata()
    union = nmap > 0
    seed_mask = region_voxels(nmap, nimg.affine, args.min_subjects)[args.seed]
    seed_in_union = seed_mask[union]
    print(f"seed '{args.seed}': {int(seed_mask.sum())} voxels; {int(union.sum())} voxels in the volume; "
          f"window {2 * args.half + 1} volumes, GSR {'off' if args.no_gsr else 'on'}")

    w = taper(args.half)
    h = args.half
    T = args.length
    V = int(union.sum())
    nrep = 1 + args.n_null
    zsum = np.zeros((nrep, V, T), np.float32)
    count = np.zeros((V, T), np.float32)
    rng = np.random.default_rng(args.rng_seed)

    for sub in meta["Subjects"]:
        f, = args.in_dir.glob(f"{sub}_*_task-onesmallstep_*_desc-clean_bold.nii.gz")
        y = nib.load(str(f)).get_fdata(dtype=np.float32)[union]                 # V x n
        n = y.shape[1]
        cov = np.any(y != 0, axis=1)
        y = y - y.mean(axis=1, keepdims=True)
        y[~cov] = 0
        if not args.no_gsr:
            g = y[cov].mean(axis=0)
            g = g - g.mean()
            y = y - np.outer(y @ g / (g @ g), g).astype(np.float32)
        n_seed = int((seed_in_union & cov).sum())
        if n_seed < 0.5 * seed_in_union.sum():                                   # seed mostly outside this subject's coverage
            print(f"[skip] {sub}: only {n_seed} of {int(seed_in_union.sum())} seed voxels covered", flush=True)
            continue
        x = y[seed_in_union & cov].mean(axis=0)
        x = x - x.mean()
        Ey, Eyy = windowed(y, w), windowed(y * y, w)
        vary = np.maximum(Eyy - Ey ** 2, 1e-12)
        o = shifts.get(sub, 0)
        a, b = o + h, min(o + n - h, T)                                          # group-clock columns of valid centres
        ncol = b - a
        for rep in range(nrep):
            xr = x if rep == 0 else np.roll(x, int(rng.integers(20, n - 20)))
            Ex, Exx = windowed(xr, w), windowed(xr * xr, w)
            Exy = windowed(y * xr[None, :], w)
            r = (Exy - Ex * Ey) / np.sqrt(np.maximum(Exx - Ex ** 2, 1e-12) * vary)
            z = np.arctanh(np.clip(r, -0.999, 0.999)).astype(np.float32)[:, :ncol]
            z[~cov] = 0
            zsum[rep][:, a:b] += z
        count[:, a:b] += cov[:, None]
        print(f"[add] {sub}  (offset {o})", flush=True)

    cnt = np.maximum(count, 1)
    covered = (count >= 2)
    out = []
    for rep in range(nrep):
        r = np.tanh(zsum[rep] / cnt) * covered
        out.append(r.astype(np.float32))

    def save(arrs, name):
        vol = np.zeros(nimg.shape + (T * len(arrs),), np.float32)
        for k, r in enumerate(arrs):
            vol[union, k * T:(k + 1) * T] = r
        hdr = nimg.header.copy()
        hdr.set_data_dtype(np.float32)
        hdr.set_data_shape(vol.shape)
        nib.save(nib.Nifti1Image(vol, nimg.affine, hdr), str(args.in_dir / name))
        return vol

    vol = save(out[:1], f"{stem}_desc-{args.tag}sbc_bold.nii.gz")
    save(out[1:], f"{stem}_desc-{args.tag}sbcNull_bold.nii.gz")
    (args.in_dir / f"group_task-onesmallstep_desc-{args.tag}sbc_bold.json").write_text(json.dumps(dict(
        Seed=args.seed, SeedVoxels=int(seed_mask.sum()), WindowVolumes=2 * args.half + 1, Taper="Hann", FisherZ=True,
        GlobalSignalRegressed=not args.no_gsr, Subjects=meta["Subjects"], ShiftedRuns_Volumes=shifts, NumVolumes=T,
        NullRealisations=args.n_null, Method="sliding-window Pearson r (seed mean PCV signal vs every voxel), group mean of "
        "Fisher z; null = circularly shifted seed per subject"), indent=2))

    # ---- QC: mean r over the film in some regions, and the size of the null
    regions = region_voxels(nmap, nimg.affine, args.min_subjects)
    mean_r = out[0][:, h + 2:T - h - 2].mean(axis=1)
    full = np.zeros(nimg.shape, np.float32)
    full[union] = mean_r
    print("\nmean r with the seed over the film (valid windows):")
    for k in ("dprecuneus", "vprecuneus", "pmc", "mpfc", "visual", "auditory", "cortex"):
        print(f"  {k:12s} {full[regions[k]].mean():+.3f}")
    cortex = regions["cortex"][union]
    for name, arrs in (("observed", out[:1]), ("null", out[1:])):
        v = np.concatenate([a[cortex][:, h + 2:T - h - 2].ravel()[::7] for a in arrs])
        print(f"{name}: |r| percentiles 50/95/99/99.9 (unsmoothed, cortex voxels): "
              + " / ".join(f"{np.percentile(np.abs(v), q):.3f}" for q in (50, 95, 99, 99.9)))
    print("\nwrote", args.in_dir / f"{stem}_desc-{args.tag}sbc_bold.nii.gz")


if __name__ == "__main__":
    main()
