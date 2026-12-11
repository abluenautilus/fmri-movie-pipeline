#!/usr/bin/env python3
"""
Clean fMRIPrep'd "One Small Step" movie data by regressing out confounds.

For every subject that has a task-onesmallstep run in the fMRIPrep output, this:

  1. reads the *_desc-confounds_timeseries.tsv for that run,
  2. builds a confound matrix:
       - 24 motion parameters (6 rigid-body + temporal derivatives + squares of both)
       - the first N aCompCor components (combined WM+CSF mask; default N=5)
       - motion-outlier "spike" regressors (fMRIPrep motion_outlier*, FD>0.5 / DVARS)
       - cosine basis functions fMRIPrep already computed (high-pass, ~128 s)
       - a constant
  3. regresses them out of the preprocessed MNI-space BOLD (voxelwise, within the
     fMRIPrep brain mask),
  4. optionally z-scores each voxel's timecourse,
  5. writes a cleaned 4D NIfTI + sidecar + the regressors actually used, plus a
     group-level QC manifest (clean_manifest.tsv).

Only task-onesmallstep runs are processed; other tasks (toystory, gaze, exclusion, ...)
are ignored. Requires numpy, pandas, nibabel (no nilearn).

Example
-------
  python3 oss_clean_confounds.py                      # all subjects
  python3 oss_clean_confounds.py --subjects VR1 VR2   # a subset
  python3 oss_clean_confounds.py --n-compcor 10 --no-zscore --overwrite
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from oss_config import DATA_DIR, FMRIPREP_DIR

DEFAULT_IN = FMRIPREP_DIR
DEFAULT_OUT = DATA_DIR
TASK = "onesmallstep"
SPACE = "MNI152NLin2009cAsym"

MOTION_BASE = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]


def motion24_cols(df):
    """6 params + derivatives + squares + squares of derivatives (Friston 24)."""
    cols = []
    for p in MOTION_BASE:
        for suf in ("", "_derivative1", "_power2", "_derivative1_power2"):
            c = p + suf
            if c not in df.columns:
                raise KeyError(f"confound column missing: {c}")
            cols.append(c)
    return cols


def acompcor_cols(sidecar_path, n):
    """First n retained aCompCor components from the combined WM+CSF mask."""
    meta = json.loads(Path(sidecar_path).read_text())
    comps = [
        (k, v) for k, v in meta.items()
        if k.startswith("a_comp_cor_") and v.get("Mask") == "combined" and v.get("Retained")
    ]
    comps.sort(key=lambda kv: kv[0])  # a_comp_cor_00, _01, ... is already variance-ordered
    return [k for k, _ in comps[:n]]


def build_confounds(tsv, sidecar, n_compcor, use_spikes, use_cosine):
    df = pd.read_csv(tsv, sep="\t")
    cols = motion24_cols(df)
    cc = acompcor_cols(sidecar, n_compcor) if n_compcor > 0 else []
    cols += cc
    spikes = [c for c in df.columns if c.startswith("motion_outlier")] if use_spikes else []
    cols += spikes
    cosine = [c for c in df.columns if c.startswith("cosine")] if use_cosine else []
    cols += cosine
    X = df[cols].copy()
    # first-row NaNs in derivative columns -> 0
    X = X.fillna(0.0)
    # demean everything except spike regressors (keeps them as pure indicators; the
    # constant below absorbs the mean anyway, so this only helps conditioning)
    nonspike = [c for c in X.columns if c not in spikes]
    X[nonspike] = X[nonspike] - X[nonspike].mean()
    fd = df["framewise_displacement"].to_numpy()
    info = dict(
        n_motion=24, n_compcor=len(cc), n_spikes=len(spikes), n_cosine=len(cosine),
        mean_fd=float(np.nanmean(fd)), max_fd=float(np.nanmax(fd)),
        pct_fd_gt_0p5=float(100 * np.nanmean(fd > 0.5)),
    )
    return X, info


def clean_run(bold_path, mask_path, X, scale, trim_start=0, trim_end=0):
    img = nib.load(str(bold_path))
    data = img.get_fdata(dtype=np.float32)
    mask = nib.load(str(mask_path)).get_fdata() > 0
    T = data.shape[-1]
    if X.shape[0] != T:
        raise ValueError(f"confounds have {X.shape[0]} rows but BOLD has {T} volumes")

    Y = data[mask].T.astype(np.float64)  # T x V
    del data
    ref_mean = Y.mean(axis=0)            # each voxel's own mean intensity (for percent signal change)
    D = np.column_stack([X.to_numpy(dtype=np.float64), np.ones(T)])
    if D.shape[1] >= T:
        raise ValueError(f"more regressors ({D.shape[1]}) than timepoints ({T})")
    beta, *_ = np.linalg.lstsq(D, Y, rcond=None)
    R = Y - D @ beta                       # residuals, from regression on the FULL series
    # trim pre-stimulus blank / post-stimulus HRF lag AFTER regression, then (re)standardize
    R = R[trim_start:T - trim_end]
    if R.shape[0] < 10:
        raise ValueError(f"only {R.shape[0]} volumes left after trimming")
    R = R - R.mean(axis=0)
    if scale == "zscore":                  # each voxel against its OWN temporal SD (equalizes regions)
        sd = R.std(axis=0, ddof=1)
        sd[sd == 0] = 1.0
        R = R / sd
    elif scale == "psc":                   # percent of each voxel's own mean intensity (keeps amplitude)
        good = ref_mean > 0.25 * np.median(ref_mean)     # drop signal-dropout voxels (tiny denominators)
        R = np.where(good, R / np.where(good, ref_mean, 1.0) * 100.0, 0.0)
    # scale == "none": leave in original (mean-centered) intensity units
    out = np.zeros(mask.shape + (R.shape[0],), dtype=np.float32)
    out[mask] = R.T.astype(np.float32)

    hdr = img.header.copy()
    hdr.set_data_dtype(np.float32)
    return nib.Nifti1Image(out, img.affine, hdr), int(mask.sum()), D.shape[1]


def find_runs(in_dir, subjects):
    """Yield (subject, bold, mask, confounds_tsv, confounds_json) for task-onesmallstep runs."""
    for sdir in sorted(p for p in in_dir.glob("sub-*") if p.is_dir()):
        sub = sdir.name
        if subjects and sub[4:] not in subjects and sub not in subjects:
            continue
        pat = f"ses-*/func/{sub}_ses-*_task-{TASK}_run-*_desc-confounds_timeseries.tsv"
        tsvs = sorted(sdir.glob(pat))
        if not tsvs:
            print(f"[skip] {sub}: no task-{TASK} run found")
            continue
        for tsv in tsvs:
            stem = tsv.name.replace("_desc-confounds_timeseries.tsv", "")
            func = tsv.parent
            bold = func / f"{stem}_space-{SPACE}_desc-preproc_bold.nii.gz"
            mask = func / f"{stem}_space-{SPACE}_desc-brain_mask.nii.gz"
            sidecar = func / f"{stem}_desc-confounds_timeseries.json"
            if not (bold.exists() and mask.exists() and sidecar.exists()):
                print(f"[skip] {stem}: missing bold/mask/json")
                continue
            yield sub, stem, bold, mask, tsv, sidecar


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fmriprep-dir", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--subjects", nargs="*", help="e.g. VR1 VR2 (default: all)")
    ap.add_argument("--n-compcor", type=int, default=5, help="aCompCor components to regress (default 5)")
    ap.add_argument("--no-spikes", action="store_true", help="don't include motion_outlier regressors")
    ap.add_argument("--no-cosine", action="store_true", help="don't include cosine (high-pass) regressors")
    ap.add_argument("--scale", choices=["zscore", "psc", "none"], default="zscore",
                    help="zscore: each voxel / own SD (default); psc: percent signal change vs own mean "
                         "(preserves regional amplitude differences); none: raw mean-centered units")
    ap.add_argument("--no-zscore", action="store_true", help="same as --scale none")
    ap.add_argument("--trim-start", type=int, default=12, help="volumes to drop from the start (default 12)")
    ap.add_argument("--trim-end", type=int, default=6, help="volumes to drop from the end (default 6)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if not args.fmriprep_dir.is_dir():
        sys.exit(f"fMRIPrep directory not found (set OSS_FMRIPREP_DIR or --fmriprep-dir): {args.fmriprep_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scale = "none" if args.no_zscore else args.scale
    desc = {"zscore": "clean", "psc": "cleanPSC", "none": "cleanRaw"}[scale]   # keeps modes side by side
    rows = []
    for sub, stem, bold, mask, tsv, sidecar in find_runs(args.fmriprep_dir, args.subjects):
        odir = args.out_dir  # one flat folder; filenames carry the subject ID
        out_nii = odir / f"{stem}_space-{SPACE}_desc-{desc}_bold.nii.gz"
        if out_nii.exists() and not args.overwrite:
            print(f"[done] {sub}: exists (use --overwrite)")
            continue
        try:
            X, info = build_confounds(tsv, sidecar, args.n_compcor, not args.no_spikes, not args.no_cosine)
            img, nvox, nreg = clean_run(bold, mask, X, scale=scale,
                                        trim_start=args.trim_start, trim_end=args.trim_end)
            n_orig = len(X)
        except Exception as e:  # keep going across subjects
            print(f"[FAIL] {sub}: {e}")
            rows.append(dict(subject=sub, status=f"FAIL: {e}"))
            continue
        odir.mkdir(parents=True, exist_ok=True)
        nib.save(img, str(out_nii))
        # regressors file is trimmed the same way so rows line up with the cleaned volumes
        X.iloc[args.trim_start:n_orig - args.trim_end].to_csv(
            odir / f"{stem}_desc-regressors_timeseries.tsv", sep="\t", index=False)
        T = img.shape[-1]
        (odir / f"{stem}_space-{SPACE}_desc-{desc}_bold.json").write_text(json.dumps(dict(
            Source=str(bold), TaskName=TASK, RepetitionTime=float(img.header.get_zooms()[3]) if len(img.header.get_zooms()) > 3 else None,
            Regressors=list(X.columns), Scale=scale, Units={"zscore": "z (per-voxel SD)", "psc": "percent signal change", "none": "a.u."}[scale], NumVolumes=T,
            OriginalNumVolumes=n_orig, TrimmedStart=args.trim_start, TrimmedEnd=args.trim_end,
            Description="Residuals after regressing 24 motion params, aCompCor, spikes and cosines; "
                        "voxels outside the fMRIPrep brain mask are zero.",
        ), indent=2))
        row = dict(subject=sub, status="ok", n_vols_orig=n_orig, n_vols=T, n_voxels=nvox,
                   n_regressors=nreg, dof_left=n_orig - nreg, **info)
        rows.append(row)
        print(f"[ok]   {sub}: {T} vols, {nvox} voxels, {nreg} regressors, "
              f"meanFD={info['mean_fd']:.3f}, spikes={info['n_spikes']}")

    if rows:
        man = args.out_dir / ("clean_manifest.tsv" if scale == "zscore" else f"clean_manifest_{scale}.tsv")
        new = pd.DataFrame(rows)
        if man.exists():  # merge with earlier runs
            old = pd.read_csv(man, sep="\t")
            new = pd.concat([old[~old.subject.isin(new.subject)], new])
        new.sort_values("subject").to_csv(man, sep="\t", index=False)
        print(f"\nManifest: {man}")


if __name__ == "__main__":
    main()
