#!/usr/bin/env python3
"""
Momentary inter-subject phase synchronization (ISPS; Glerean, Salmi, Lahnakoski, Jaaskelainen &
Sams 2012, Brain Connectivity) for the cleaned One Small Step data.

For every subject and voxel:
  1. band-pass the cleaned timeseries (default 0.04-0.07 Hz, zero-phase Butterworth),
  2. take the analytic signal (Hilbert transform) -> instantaneous phase phi_s(t).
For every voxel and timepoint, across subjects:
  3. ISPS(t) = | mean_s exp(i * phi_s(t)) |       (0 = phases random, 1 = all subjects in phase)

Outputs (in --in-dir):
  group_task-onesmallstep_space-MNI152NLin2009cAsym_desc-ISPS_bold.nii.gz       ISPS(t), 0..1
  group_task-onesmallstep_space-MNI152NLin2009cAsym_desc-nsubjectsISPS_mask.nii.gz
  group_task-onesmallstep_desc-ISPS_bold.json                                   parameters + null summary
  isps_null_check.png                                                           mean ISPS vs. time and null

Chance level: with N subjects the expected ISPS of random phases is ~ sqrt(pi)/(2 sqrt(N)) (~0.17 for
N=26); P(ISPS > r) ~ exp(-N r^2) (Rayleigh test). To check this empirically, the same computation is
repeated with every subject's phase timeseries circularly shifted by a random amount (--n-null).

Shorter runs (452 vols) contribute only to their first N timepoints. Phase estimates are unreliable
within a few seconds of each end of the series (filter + Hilbert edge effects); the cleaned data were
already trimmed (12 start / 6 end), so no extra data are available to pad with.

Example
-------
  .venv-oss/bin/python oss_isps.py
  .venv-oss/bin/python oss_isps.py --band 0.03 0.06 --exclude sub-01 sub-02
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, hilbert, sosfiltfilt

from oss_config import DATA_DIR

DEFAULT_DIR = DATA_DIR
SPACE = "MNI152NLin2009cAsym"


def smooth_subject(vol4, fwhm_mm, voxel_mm):
    """Gaussian smoothing of one subject's X x Y x Z x T data, inside that subject's own coverage (voxels that are
    all-zero are outside it): normalised by the smoothed coverage, so edges are not diluted and nothing leaks out."""
    if fwhm_mm <= 0:
        return vol4
    sig = fwhm_mm / 2.3548 / float(voxel_mm)
    covm = np.any(vol4 != 0, axis=-1).astype(np.float32)
    den = np.maximum(gaussian_filter(covm, sig), 1e-6)
    for a in range(0, vol4.shape[-1], 60):
        num = gaussian_filter(vol4[..., a:a + 60], (sig, sig, sig, 0))
        vol4[..., a:a + 60] = num / den[..., None] * covm[..., None]
    return vol4


def unit_phasor(x, sos, chunk=20000):
    """x: V x T float -> exp(i*phase) of the band-passed analytic signal, complex64 V x T."""
    out = np.empty(x.shape, dtype=np.complex64)
    for a in range(0, x.shape[0], chunk):
        y = sosfiltfilt(sos, x[a:a + chunk].astype(np.float64), axis=-1)
        z = hilbert(y, axis=-1)
        mag = np.abs(z)
        mag[mag == 0] = 1.0
        out[a:a + chunk] = (z / mag).astype(np.complex64)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--desc", default="clean", choices=["clean", "cleanPSC", "cleanRaw"])
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--band", nargs=2, type=float, default=[0.04, 0.07], metavar=("LOW", "HIGH"), help="Hz")
    ap.add_argument("--tr", type=float, default=1.0)
    ap.add_argument("--order", type=int, default=3, help="Butterworth order (applied forward+backward)")
    ap.add_argument("--n-null", type=int, default=2, help="circular-shift null repetitions (QC only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-end", type=int, default=3, help="drop this many volumes at the end (Hilbert edge artefact)")
    ap.add_argument("--smooth-fwhm", type=float, default=0.0,
                    help="mm FWHM of Gaussian smoothing applied to every subject's cleaned data (within that subject's own "
                         "coverage, normalised by smoothed coverage) before band-pass/Hilbert; 0 = off")
    ap.add_argument("--tag", default="ISPS", help="output name: desc-<tag>_bold etc. (use another tag to keep the unsmoothed files)")
    ap.add_argument("--shift", nargs="*", default=[], metavar="SUB=N",
                    help="subjects whose scan was offset from the others: their cleaned volume k is placed at k+N "
                         "(see oss_sync_check.py), e.g. sub-03=6 sub-07=10")
    args = ap.parse_args()
    if any(int(s.split('=')[1]) < 0 for s in args.shift):
        raise SystemExit('--shift values must be >= 0')
    shifts = {k: int(v) for k, v in (s.split("=") for s in args.shift)}

    files = sorted(args.in_dir.glob(f"sub-*_task-onesmallstep_*_desc-{args.desc}_bold.nii.gz"))
    excl = {e if e.startswith("sub-") else f"sub-{e}" for e in args.exclude}
    files = [f for f in files if f.name.split("_")[0] not in excl]
    if not files:
        raise SystemExit("no cleaned files found")
    nyq = 0.5 / args.tr
    sos = butter(args.order, [args.band[0] / nyq, args.band[1] / nyq], btype="band", output="sos")

    ref = nib.load(str(files[0]))
    spatial = ref.shape[:3]
    T = max(nib.load(str(f)).shape[-1] for f in files)

    # voxels to compute = union of everything any subject covers
    nsub_file = args.in_dir / f"group_task-onesmallstep_space-{SPACE}_desc-nsubjects_mask.nii.gz"
    union = nib.load(str(nsub_file)).get_fdata() > 0
    V = int(union.sum())
    print(f"{len(files)} subjects, {T} vols, {V} voxels, band {args.band} Hz")

    rng = np.random.default_rng(args.seed)
    S = np.zeros((V, T), dtype=np.complex64)                       # sum of unit phasors
    Sn = [np.zeros((V, T), dtype=np.complex64) for _ in range(args.n_null)]
    count = np.zeros((V, T), dtype=np.int16)
    used, short = [], {}
    for f in files:
        sub = f.name.split("_")[0]
        img = nib.load(str(f))
        if img.shape[:3] != spatial or not np.allclose(img.affine, ref.affine):
            print(f"[skip] {sub}: grid differs")
            continue
        d = smooth_subject(img.get_fdata(dtype=np.float32), args.smooth_fwhm, img.header.get_zooms()[0])[union]   # V x n
        n = d.shape[-1]
        cov = np.any(d != 0, axis=-1)
        ph = unit_phasor(d, sos)
        ph[~cov] = 0
        o = shifts.get(sub, 0)                                      # offset on the group clock (>= 0)
        L = min(n, T - o)
        ph = ph[:, :L]
        S[:, o:o + L] += ph
        count[:, o:o + L] += cov[:, None]
        for k in range(args.n_null):                                 # random circular shift, same for all voxels
            Sn[k][:, o:o + L] += np.roll(ph, int(rng.integers(20, L - 20)), axis=-1)
        used.append(sub)
        if n < T:
            short[sub] = n
        print(f"[add]  {sub}: {n} vols, {cov.sum()} voxels", flush=True)
        del d, ph

    cnt = np.maximum(count, 1)
    R = (np.abs(S) / cnt).astype(np.float32)
    R[count < 2] = 0
    Rn = [(np.abs(s) / cnt).astype(np.float32) for s in Sn]

    T = T - args.drop_end
    R = R[:, :T]
    Rn = [r[:, :T] for r in Rn]
    vol = np.zeros(spatial + (T,), dtype=np.float32)
    vol[union] = R
    hdr = ref.header.copy()
    hdr.set_data_dtype(np.float32)
    hdr.set_data_shape(vol.shape)
    stem = f"group_task-onesmallstep_space-{SPACE}"
    out_isps = args.in_dir / f"{stem}_desc-{args.tag}_bold.nii.gz"
    nib.save(nib.Nifti1Image(vol, ref.affine, hdr), str(out_isps))
    if Rn:                                   # one null realisation, same format (to set display thresholds)
        vn = np.zeros(spatial + (T,), dtype=np.float32)
        vn[union] = Rn[0]
        nib.save(nib.Nifti1Image(vn, ref.affine, hdr), str(args.in_dir / f"{stem}_desc-{args.tag}null_bold.nii.gz"))
        del vn
    nmap = np.zeros(spatial, dtype=np.int16)
    nmap[union] = count.max(axis=1)
    nh = ref.header.copy()
    nh.set_data_shape(nmap.shape)
    nh.set_data_dtype(np.int16)
    nib.save(nib.Nifti1Image(nmap, ref.affine, nh), str(args.in_dir / f"{stem}_desc-nsubjects{args.tag}_mask.nii.gz"))

    # ---- QC: mean ISPS over well-covered voxels vs. time, and the circular-shift null
    well = count.max(axis=1) >= int(0.5 * len(used))
    Nuse = len(used)
    mean_t = R[well].mean(axis=0)
    null_t = np.mean([r[well].mean(axis=0) for r in Rn], axis=0)
    null_all = np.concatenate([r[well][:, 5:-5].ravel()[::13] for r in Rn])
    p95, p99, p999 = np.percentile(null_all, [95, 99, 99.9])
    ray = lambda p: float(np.sqrt(-np.log(p) / Nuse))
    print(f"\nnull (circular shift) ISPS: mean {null_all.mean():.3f}, 95% {p95:.3f}, 99% {p99:.3f}, 99.9% {p999:.3f}")
    print(f"Rayleigh thresholds for N={Nuse}: p<.05 {ray(.05):.3f}, p<.01 {ray(.01):.3f}, p<.001 {ray(.001):.3f}")
    print(f"observed mean ISPS in covered voxels: overall {mean_t.mean():.3f}  (first 10 vols {mean_t[:10].mean():.3f}, "
          f"last 10 {mean_t[-10:].mean():.3f}, middle {mean_t[30:-30].mean():.3f})")
    allv = R[well][:, 10:-10].ravel()[::11]
    print(f"observed ISPS percentiles 50/90/99/99.9: " + " / ".join(f"{np.percentile(allv, q):.3f}" for q in (50, 90, 99, 99.9)))

    (args.in_dir / f"group_task-onesmallstep_desc-{args.tag}_bold.json").write_text(json.dumps(dict(
        Subjects=used, ShorterRuns_NumVolumes=short, ShiftedRuns_Volumes=shifts, NumVolumes=int(T), BandHz=args.band, SmoothFWHM_mm=args.smooth_fwhm, ButterworthOrder=args.order,
        Method="zero-phase Butterworth band-pass -> Hilbert analytic signal -> |mean unit phasor| across subjects "
               "(Glerean et al. 2012 ISPS)",
        NullCircularShift=dict(mean=float(null_all.mean()), p95=float(p95), p99=float(p99), p999=float(p999)),
        RayleighThresholds={"p05": ray(.05), "p01": ray(.01), "p001": ray(.001)},
    ), indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 3))
        t = np.arange(T)
        ax.plot(t, mean_t, label="observed (mean over well-covered voxels)")
        ax.plot(t, null_t, label="circular-shift null")
        ax.set_xlabel("film time (s)")
        ax.set_ylabel("mean ISPS")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(args.in_dir / f"isps_null_check_{args.tag}.png", dpi=130)
    except Exception as e:  # plotting is optional
        print("[plot skipped]", e)
    print(f"\nwrote {out_isps}")


if __name__ == "__main__":
    main()
