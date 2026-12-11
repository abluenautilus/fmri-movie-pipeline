#!/usr/bin/env python3
"""
Average the cleaned One Small Step timeseries across subjects (MNI space, voxelwise).

Reads every sub-*_task-onesmallstep_*_desc-clean_bold.nii.gz in --in-dir (output of
oss_clean_confounds.py) and writes, into the same folder:
  group_task-onesmallstep_space-MNI152NLin2009cAsym_desc-mean_bold.nii.gz        mean timeseries
  group_task-onesmallstep_space-MNI152NLin2009cAsym_desc-nsubjects_mask.nii.gz   per-voxel subject count
  group_task-onesmallstep_desc-mean_bold.json                                    which subjects went in

* Each voxel is averaged only over subjects whose brain mask covers it (cleaned data are zero
  outside a subject's mask), so edge voxels aren't diluted by zeros.
* Subjects with fewer volumes than the longest are assumed to be missing volumes at the END
  and contribute to the first N timepoints only; the manifest in the JSON lists them.

Example
-------
  python3 oss_average.py
  python3 oss_average.py --exclude sub-01 sub-02
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from oss_config import DATA_DIR

DEFAULT_DIR = DATA_DIR
SPACE = "MNI152NLin2009cAsym"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--exclude", nargs="*", default=[], help="subject IDs to leave out, e.g. sub-01 sub-02")
    ap.add_argument("--desc", default="clean", choices=["clean", "cleanPSC", "cleanRaw"],
                    help="which cleaned dataset to average: clean (per-voxel z), cleanPSC (percent signal change)")
    ap.add_argument("--min-subjects", type=int, default=1,
                    help="voxels covered by fewer subjects than this are set to 0 (default 1)")
    args = ap.parse_args()

    files = sorted(args.in_dir.glob(f"sub-*_task-onesmallstep_*_desc-{args.desc}_bold.nii.gz"))
    mean_desc = "mean" if args.desc == "clean" else "mean" + args.desc[len("clean"):]   # mean / meanPSC / meanRaw
    excl = {e if e.startswith("sub-") else f"sub-{e}" for e in args.exclude}
    files = [f for f in files if f.name.split("_")[0] not in excl]
    if not files:
        raise SystemExit(f"no cleaned files found in {args.in_dir}")

    lengths = {f: nib.load(str(f)).shape[-1] for f in files}
    T = max(lengths.values())
    ref = nib.load(str(files[0]))
    spatial = ref.shape[:3]

    total = np.zeros(spatial + (T,), dtype=np.float64)
    count = np.zeros(spatial + (T,), dtype=np.int16)   # subjects contributing per voxel & timepoint
    used, short = [], {}
    for f in files:
        sub = f.name.split("_")[0]
        img = nib.load(str(f))
        if img.shape[:3] != spatial or not np.allclose(img.affine, ref.affine):
            print(f"[skip] {sub}: grid differs from reference")
            continue
        d = img.get_fdata(dtype=np.float32)
        n = d.shape[-1]
        covered = np.any(d != 0, axis=-1)
        total[..., :n] += d
        count[..., :n] += covered[..., None]
        used.append(sub)
        if n < T:
            short[sub] = n
        print(f"[add]  {sub}: {n} vols, {covered.sum()} voxels")
        del d

    mean = np.zeros(total.shape, dtype=np.float32)
    ok = count >= args.min_subjects
    mean[ok] = (total[ok] / count[ok]).astype(np.float32)

    hdr = ref.header.copy()
    hdr.set_data_dtype(np.float32)
    hdr.set_data_shape(mean.shape)
    stem = f"group_task-onesmallstep_space-{SPACE}"
    out_mean = args.in_dir / f"{stem}_desc-{mean_desc}_bold.nii.gz"
    n_desc = "nsubjects" if args.desc == "clean" else "nsubjects" + args.desc[len("clean"):]
    out_n = args.in_dir / f"{stem}_desc-{n_desc}_mask.nii.gz"
    nib.save(nib.Nifti1Image(mean, ref.affine, hdr), str(out_mean))
    nmap = count[..., 0]                                # coverage with all subjects present
    nhdr = ref.header.copy()
    nhdr.set_data_shape(nmap.shape)
    nhdr.set_data_dtype(np.int16)
    nib.save(nib.Nifti1Image(nmap, ref.affine, nhdr), str(out_n))
    (args.in_dir / f"group_task-onesmallstep_desc-{mean_desc}_bold.json").write_text(json.dumps(dict(
        Subjects=used, ShorterRuns_NumVolumes=short, Excluded=sorted(excl), NumVolumes=int(T),
        MinSubjects=args.min_subjects, Space=SPACE,
        Description="Voxelwise mean across subjects of cleaned, trimmed, z-scored timeseries. "
                    "Shorter runs contribute to their first N volumes only.",
    ), indent=2))
    print(f"\n{len(used)} subjects averaged ({len(short)} shorter) -> {out_mean}")
    print(f"voxels covered by all subjects: {(nmap == len(used)).sum()}, by any: {(nmap > 0).sum()}")


if __name__ == "__main__":
    main()
