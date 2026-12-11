#!/usr/bin/env python3
"""
Check the film <-> BOLD alignment from the data: how many volumes after a moment in the film does cortex
respond to it?

Clock: raw volume index n (1 volume = 1 s). The pipeline trims 12 volumes, so cleaned volume k = n - 12, and
the movie shows cleaned volume k beside film second k. It therefore assumes a TOTAL shift of 12 volumes
(6 s of blank screen + 6 s haemodynamic delay). This script estimates that total shift:

  1. model   soundtrack envelope convolved with the canonical HRF, slid in time; best fit to auditory cortex
             (total shift = fitted film start + the HRF's 5 s peak)
  2. xcorr   envelope cross-correlated with auditory cortex, no HRF assumed (peak lag = total shift)
  3. FIR     ridge deconvolution: the shape of the response to the envelope
  4. visual  the same with frame-to-frame picture change and visual cortex (independent check)
  5. subjects each subject against the average of the others, to find anyone offset from the group

Writes <data>/sync/: roi_timeseries.npz (cache), sync_check.png, sync_subjects.tsv

Example:  .venv-oss/bin/python oss_sync_check.py
"""
import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.stats import gamma

from oss_compose_movie import FILM
from oss_isps import DEFAULT_DIR, SPACE
from oss_isps_timecourse import region_voxels

DT = 0.1                     # s, resolution of the film features
N_RAW, TRIM = 472, 12
CURRENT = 12                 # total shift the movie assumes
ROIS = ("auditory", "visual")


def roi_timeseries(data_dir, cache):
    """subjects x rois x volumes (cleaned volumes; NaN where a run is shorter)."""
    if cache.exists():
        z = np.load(cache)
        return z["ts"], list(z["subjects"])
    meta = json.loads((data_dir / "group_task-onesmallstep_desc-ISPS_bold.json").read_text())
    stem = f"group_task-onesmallstep_space-{SPACE}"
    nimg = nib.load(str(data_dir / f"{stem}_desc-nsubjectsISPS_mask.nii.gz"))
    masks = region_voxels(nimg.get_fdata(), nimg.affine, 13)
    subs = meta["Subjects"]
    ts = np.full((len(subs), len(ROIS), N_RAW - 18), np.nan)
    for i, sub in enumerate(subs):
        f, = data_dir.glob(f"{sub}_*_task-onesmallstep_*_desc-clean_bold.nii.gz")
        d = nib.load(str(f)).get_fdata(dtype=np.float32)
        for j, roi in enumerate(ROIS):
            v = d[masks[roi]]
            v = v[np.any(v != 0, axis=1)]
            m = v.mean(axis=0)
            ts[i, j, :len(m)] = (m - m.mean()) / m.std()
        print(f"[load] {sub}", flush=True)
    np.savez(cache, ts=ts, subjects=np.array(subs))
    return ts, subs


def audio_envelope():
    """loudness (RMS ** 0.6) of the soundtrack, one value per DT."""
    sr = 16000
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(FILM), "-vn", "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32)
    hop = int(sr * DT)
    a = a[:len(a) // hop * hop].reshape(-1, hop)
    return np.sqrt((a.astype(float) ** 2).mean(axis=1)) ** 0.6


def motion_energy():
    """mean absolute frame-to-frame luminance change, one value per DT."""
    w, h, fps = 96, 40, 20
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(FILM), "-an", "-vf",
                          f"fps={fps},scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
    d = np.r_[0, np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))]
    step = int(round(fps * DT))
    return d[:len(d) // step * step].reshape(-1, step).mean(axis=1) ** 0.5


def hrf():
    t = np.arange(0, 30, DT)
    h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6
    return h / h.sum()


def cosines(n):
    """the high-pass basis fMRIPrep used (6 terms for 472 volumes), at all raw volumes."""
    t = (np.arange(n) + 0.5) / n
    return np.column_stack([np.ones(n)] + [np.cos(np.pi * k * t) for k in range(1, 7)])


class Fit:
    """correlate a film-time signal, shifted by s volumes, with a BOLD series over a fixed window."""

    def __init__(self, signal, keep):
        self.signal, self.keep = signal, keep                  # keep: cleaned-volume indices used
        self.film_t = (np.arange(len(signal)) + 0.5) * DT      # centre of each bin
        X = cosines(N_RAW)[TRIM:][keep]
        self.Q = np.linalg.qr(X)[0]

    def clean(self, y):
        y = y - self.Q @ (self.Q.T @ y)
        return y / np.linalg.norm(y)

    def regressor(self, s):
        """signal at film time n - s for every kept raw volume n (silence outside the film)."""
        return self.clean(np.interp(self.keep + TRIM - s, self.film_t, self.signal, left=0, right=0))

    def curve(self, y, shifts):
        y = self.clean(y[self.keep])
        return np.array([self.regressor(s) @ y for s in shifts])


def best(shifts, r):
    return float(shifts[int(np.argmax(r))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    out = args.in_dir / "sync"
    out.mkdir(exist_ok=True)
    ts, subs = roi_timeseries(args.in_dir, out / "roi_timeseries.npz")
    keep = np.arange(8, 446)                                   # drops run edges
    group = np.nanmean(ts[:, :, :452], axis=0)                 # rois x volumes
    rng = np.random.default_rng(0)

    feats = {"auditory": audio_envelope(), "visual": motion_energy()}
    print(f"film {len(feats['auditory']) * DT:.1f} s; {len(subs)} subjects; clean volumes {keep[0]}-{keep[-1]}")
    shifts = np.round(np.arange(0, 24.01, DT), 1)
    results = {}
    for j, roi in enumerate(ROIS):
        sig = feats[roi]
        conv = np.convolve(sig, hrf())[:len(sig) + 200]
        peak = np.argmax(hrf()) * DT
        # model: shift argument is film start in raw volumes; report as total shift = start + HRF peak
        mfit, xfit = Fit(conv, keep), Fit(sig, keep)
        model_r = mfit.curve(group[j], shifts - peak)
        # xcorr: smooth the raw feature to the TR first
        k = np.ones(int(1 / DT)) * DT
        sfit = Fit(np.convolve(sig, k, "same"), keep)
        xc_r = sfit.curve(group[j], shifts)
        s_model, s_xc = best(shifts, model_r), best(shifts, xc_r)

        boot = np.empty((args.n_boot, 2))
        Rm = np.stack([mfit.regressor(s - peak) for s in shifts])
        Rx = np.stack([sfit.regressor(s) for s in shifts])
        for b in range(args.n_boot):
            g = np.nanmean(ts[rng.integers(0, len(subs), len(subs)), j, :452], axis=0)
            y = mfit.clean(g[keep])
            boot[b] = best(shifts, Rm @ y), best(shifts, Rx @ y)
        ci = np.percentile(boot, [2.5, 97.5], axis=0)

        # null: best correlation over all shifts after circularly rotating the BOLD series
        y = mfit.clean(group[j][keep])
        window = Rm[(shifts >= 6) & (shifts <= 18)]
        null = np.array([(window @ np.roll(y, r)).max() for r in range(30, len(y) - 30)])
        p = (1 + (null >= model_r.max()).sum()) / (1 + len(null))

        print(f"\n== {roi}  (feature: {'loudness' if roi == 'auditory' else 'picture change'})")
        print(f"model : total shift {s_model:.1f} vol (subject-bootstrap 95% {ci[0, 0]:.1f}-{ci[1, 0]:.1f}); "
              f"r = {model_r.max():.3f} (at {CURRENT}: {model_r[shifts == CURRENT][0]:.3f}); rotation p = {p:.4f}")
        print(f"xcorr : total shift {s_xc:.1f} vol (95% {ci[0, 1]:.1f}-{ci[1, 1]:.1f}); r = {xc_r.max():.3f}")
        for a, b in zip((8, 154, 300), (154, 300, 446)):
            seg = np.arange(a, b)
            mr = Fit(conv, seg).curve(group[j], shifts - peak)
            xr = Fit(sfit.signal, seg).curve(group[j], shifts)
            print(f"  film {a:3d}-{b:3d} s only: model {best(shifts, mr):4.1f} (r {mr.max():.2f}), "
                  f"xcorr {best(shifts, xr):4.1f} (r {xr.max():.2f})")

        # FIR: ridge deconvolution of the 1-s-averaged feature
        lags = np.arange(-4, 29)
        D = np.stack([np.interp(keep + TRIM - l, sfit.film_t, sfit.signal, left=0, right=0) for l in lags], axis=1)
        D = D - sfit.Q @ (sfit.Q.T @ D)
        D /= D.std()
        D2 = np.diff(np.eye(len(lags)), 2, axis=0)             # smoothness penalty
        h = np.linalg.solve(D.T @ D + 100 * D2.T @ D2 + 5 * np.eye(len(lags)), D.T @ sfit.clean(group[j][keep]))
        print(f"FIR   : response peaks at {lags[np.argmax(h)]} vol after the feature")
        results[roi] = dict(model_r=model_r, xc_r=xc_r, s_model=s_model, s_xc=s_xc, lags=lags, h=h,
                            pred=mfit.regressor(s_model - peak), y=mfit.clean(group[j][keep]))

    # each subject against the mean of the others, in two passes: the second leaves subjects who were more
    # than 3 volumes out (or matched nothing) out of the reference
    off = np.round(np.arange(-30, 30.01, DT), 1)
    k0, vols = np.arange(40, 412), np.arange(452)
    use = np.ones(len(subs), bool)
    for _ in range(2):
        sub_rows = []
        for i, sub in enumerate(subs):
            ref = use.copy()
            ref[i] = False
            c = np.zeros(len(off))
            for j in range(len(ROIS)):
                others = ts[ref, j, :452].mean(axis=0)
                c += np.array([np.corrcoef(ts[i, j, k0], np.interp(k0 + o, vols, others))[0, 1] for o in off])
            c /= len(ROIS)
            o = float(off[np.argmax(c)])
            sub_rows.append([sub, int(np.isfinite(ts[i, 0]).sum()), o, round(float(c.max()), 3),
                             round(float(c[off == 0][0]), 3)])
        use = np.array([abs(r[2]) <= 3 and r[3] > 0.15 for r in sub_rows])
    for r, u in zip(sub_rows, use):
        r.append("ok" if u else ("OFFSET" if r[3] > 0.25 else "too weak to place"))
    header = "subject volumes offset r_at_offset r_at_0 verdict".split()
    (out / "sync_subjects.tsv").write_text("\n".join("\t".join(map(str, r)) for r in [header] + sub_rows) + "\n")
    print("\nsubject offsets vs the other subjects (+ = this subject's volume k matches others' k+offset)")
    print("\n".join("  ".join(f"{str(c):>11}" for c in r) for r in [header] + sub_rows))

    fig, ax = plt.subplots(3, 2, figsize=(13, 10), gridspec_kw={"height_ratios": [1, 1, 0.9]})
    for j, roi in enumerate(ROIS):
        res, col = results[roi], {"auditory": "#2f7fd0", "visual": "#d4503f"}[roi]
        a = ax[0, j]
        a.plot(shifts, res["model_r"], color=col, lw=2, label=f"HRF model (best {res['s_model']:.1f})")
        a.plot(shifts, res["xc_r"], color=col, lw=1.5, ls="--", label=f"no HRF (best {res['s_xc']:.1f})")
        a.axvline(CURRENT, color="k", lw=1, label="current movie (12)")
        a.set(title=f"{roi} cortex vs {'loudness' if j == 0 else 'picture change'}",
              xlabel="total shift, film to BOLD (volumes = s)", ylabel="r")
        a.legend(fontsize=8)
        a = ax[1, j]
        a.plot(res["lags"], res["h"], color=col, lw=2)
        a.axvline(6, color="k", lw=1, ls=":")
        a.axhline(0, color="0.7", lw=0.8)
        a.set(title="estimated response (FIR); dotted = 6 volumes", xlabel="volumes after film event")
    a = ax[2, 0]
    gs = ax[2, 0].get_gridspec()
    ax[2, 0].remove()
    ax[2, 1].remove()
    a = fig.add_subplot(gs[2, :])
    res = results["auditory"]
    a.plot(keep, res["y"] / res["y"].std(), color="#2f7fd0", lw=1.2, label="auditory cortex (group)")
    a.plot(keep, res["pred"] / res["pred"].std(), color="k", lw=1, label="predicted from soundtrack, best shift")
    a.set(xlabel="film time as shown in the movie (s)", ylabel="z", xlim=(0, 450))
    a.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "sync_check.png", dpi=130)
    print("\nwrote", out / "sync_check.png")


if __name__ == "__main__":
    main()
