#!/usr/bin/env python3
"""
Steps (a) + (b): turn the group-average One Small Step timeseries into smooth, 4-pane
cortical-surface frames.

  1. PROJECT   sample the MNI-space mean timeseries at every vertex of the fsaverage
               white<->pial ribbon (volume -> surface; MNI305 ~ MNI152 so coordinates are used
               directly) and cache it. Vertices covered by fewer than --min-subjects subjects
               are left gray.
  2. INTERPOLATE  cubic-spline each vertex timeseries from 1 sample/s (TR) up to --fps.
  3. RENDER    draw lateral + medial views of both hemispheres on the inflated surface
               [ LH lateral | LH medial | RH medial | RH lateral ], one PNG per frame.

Run with the project venv:   .venv-oss/bin/python oss_render_brain_frames.py [options]
Test a few frames first:     ... --frames 0 1000 2000 --out-dir /tmp/test_frames
"""
import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np
from nibabel import freesurfer as fs
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter, map_coordinates

from oss_config import DATA_DIR, FS_SUBJECTS

matplotlib.use("Agg")
from matplotlib import colormaps  # noqa: E402

SPACE = "MNI152NLin2009cAsym"
BG = (16, 17, 20)
SEQ_CMAP_LO = 0.25      # sequential mode: skip the darkest part of the colormap so low values stay visible on gray


# ----------------------------------------------------------------------------------------------
# 1. projection
# ----------------------------------------------------------------------------------------------
def project_to_surface(mean_nii, n_nii, surf_dir, min_subjects, n_depths=5, smooth_fwhm=6.0, global_center=False):
    """Return {hemi: (ts[T,N] float32, valid[N] bool)}."""
    vol = nib.load(str(mean_nii))
    data = vol.get_fdata(dtype=np.float32)               # X,Y,Z,T
    nmap = nib.load(str(n_nii)).get_fdata()               # X,Y,Z
    if global_center:
        # subtract the whole-brain mean at each timepoint (mean over all covered voxels), so each frame
        # shows activity relative to the brain as a whole at that moment
        cov_all = nmap >= min_subjects
        gm = data[cov_all].mean(axis=0)                       # (T,)
        data[cov_all] -= gm[None, :]
        data[~cov_all] = 0
        print(f"[project] subtracted whole-brain mean timecourse (sd over time {gm.std():.3f})")
    if smooth_fwhm > 0:
        # in-mask Gaussian smoothing (normalised by smoothed coverage so edges aren't diluted)
        sig = smooth_fwhm / 2.3548 / vol.header.get_zooms()[0]
        cov = (nmap >= min_subjects).astype(np.float32)
        den = gaussian_filter(cov, sig)
        den[den < 1e-3] = 1
        for t in range(data.shape[-1]):
            data[..., t] = gaussian_filter(data[..., t] * cov, sig) / den * cov
        print(f"[project] smoothed {smooth_fwhm} mm FWHM")
    inv = np.linalg.inv(vol.affine)
    out = {}
    fracs = np.linspace(0.15, 0.85, n_depths)
    for hemi in ("lh", "rh"):
        white, _ = fs.read_geometry(str(surf_dir / "surf" / f"{hemi}.white"))
        pial, _ = fs.read_geometry(str(surf_dir / "surf" / f"{hemi}.pial"))
        N = white.shape[0]
        pts = np.concatenate([white + f * (pial - white) for f in fracs])      # (n_depths*N,3) mm
        vox = (inv[:3, :3] @ pts.T + inv[:3, 3:4])                              # 3,P
        cov = map_coordinates(nmap, vox, order=0, mode="constant", cval=0) >= min_subjects
        cov = cov.reshape(n_depths, N)
        valid = cov.any(axis=0)
        w = cov.astype(np.float32)
        w /= np.maximum(w.sum(axis=0, keepdims=True), 1)                        # (n_depths,N)
        T = data.shape[-1]
        ts = np.zeros((T, N), dtype=np.float32)
        for t in range(T):
            s = map_coordinates(data[..., t], vox, order=1, mode="constant", cval=0).reshape(n_depths, N)
            ts[t] = (s * w).sum(axis=0)
        ts[:, ~valid] = 0
        out[hemi] = (ts, valid)
        print(f"[project] {hemi}: {valid.sum()}/{N} vertices covered")
    return out


# ----------------------------------------------------------------------------------------------
# 3. rendering (worker side)
# ----------------------------------------------------------------------------------------------
_W = {}


def _build_plotter(cfg):
    import pyvista as pv
    pv.OFF_SCREEN = True
    W, H = cfg["size"]
    pl = pv.Plotter(shape=(1, 4), off_screen=True, window_size=(W, H), border=False)
    pl.set_background(tuple(c / 255 for c in BG))
    meshes = {}
    for hemi in ("lh", "rh"):
        verts, faces = fs.read_geometry(str(cfg["surf_dir"] / "surf" / f"{hemi}.{cfg['surface']}"))
        f = np.hstack([np.full((faces.shape[0], 1), 3), faces]).astype(np.int64).ravel()
        m = pv.PolyData(verts.astype(np.float32), f)
        m.point_data["rgb"] = np.zeros((verts.shape[0], 3), dtype=np.uint8)
        meshes[hemi] = m
    # pane order: LH lateral | LH medial | RH medial | RH lateral
    panes = [("lh", -1), ("lh", +1), ("rh", -1), ("rh", +1)]   # (hemi, side camera sits on: -x / +x)
    for i, (hemi, side) in enumerate(panes):
        pl.subplot(0, i)
        m = meshes[hemi]
        pl.add_mesh(m, scalars="rgb", rgb=True, smooth_shading=True, show_scalar_bar=False,
                    ambient=0.55, diffuse=0.55, specular=0.0)
        b = m.bounds
        c = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
        # LH lateral / RH medial are seen from -x; LH medial / RH lateral from +x
        pane_w, pane_h = W / 4, H
        half_y, half_z = (b[3] - b[2]) / 2, (b[5] - b[4]) / 2
        scale = max(half_z, half_y * pane_h / pane_w) * 1.04 * cfg["zoom_out"]
        c = c + np.array([0, 0, cfg["shift_down"] * scale])     # raise focal point -> brain sits lower in the pane
        pl.camera_position = [tuple(c + np.array([side * 600.0, 0, 0])), tuple(c), (0, 0, 1)]
        pl.camera.parallel_projection = True
        pl.camera.parallel_scale = scale
        pl.camera.clipping_range = (1, 2000)
    return pl, meshes


def _init_worker(cfg):
    _W["cfg"] = cfg
    _W["pl"], _W["meshes"] = _build_plotter(cfg)
    _W["ts"] = {h: np.load(cfg["cache"] / f"surfts_{h}.npy", mmap_mode="r") for h in ("lh", "rh")}
    _W["cs"] = {h: CubicSpline(np.arange(_W["ts"][h].shape[0], dtype=float), np.asarray(_W["ts"][h]), axis=0)
                for h in ("lh", "rh")}
    _W["valid"] = {h: np.load(cfg["cache"] / f"valid_{h}.npy") for h in ("lh", "rh")}
    _W["base"] = {}
    for h in ("lh", "rh"):
        sulc = fs.read_morph_data(str(cfg["surf_dir"] / "surf" / f"{h}.sulc"))
        g = np.where(sulc > 0, 95, 150).astype(np.float32)          # sulci dark, gyri light
        _W["base"][h] = np.repeat(g[:, None], 3, axis=1)
    cm = colormaps[cfg["cmap"]]
    lo = SEQ_CMAP_LO if cfg.get("sequential") else 0.0
    _W["lut"] = (cm(np.linspace(lo, 1, 512))[:, :3] * 255).astype(np.float32)


def _colorize(h, vals):
    cfg = _W["cfg"]
    lut = _W["lut"]
    if cfg.get("sequential"):                      # one-sided measure (e.g. ISPS): thr..vmax -> colormap, below thr stays gray
        thr = cfg["thr"]
        v = np.clip((vals - thr) / max(cfg["vmax"] - thr, 1e-6), 0, 1)
        col = lut[(v * (len(lut) - 1)).astype(int)]
        a = np.clip((vals - thr) / (0.12 * (cfg["vmax"] - thr) + 1e-6), 0, 1)[:, None] * _W["valid"][h][:, None]
        return (_W["base"][h] * (1 - a) + col * a).astype(np.uint8)
    v = np.clip(vals / cfg["vmax"], -1, 1)
    col = lut[((v + 1) / 2 * (len(lut) - 1)).astype(int)]
    thr = cfg["thr"]
    a = np.clip((np.abs(vals) - thr) / max(thr * 0.6, 1e-6), 0, 1)[:, None]
    a = a * _W["valid"][h][:, None]
    rgb = _W["base"][h] * (1 - a) + col * a
    return rgb.astype(np.uint8)


def render_frame(i):
    cfg = _W["cfg"]
    t = i / cfg["fps"] + cfg["lag"]
    blank = t < 0                                  # before the first volume (negative --lag): plain surface
    t = min(max(t, 0), _W["ts"]["lh"].shape[0] - 1)
    for h in ("lh", "rh"):
        vals = _W["cs"][h](t)
        if blank:
            vals = np.zeros_like(vals)
        m = _W["meshes"][h]
        m.point_data["rgb"][:] = _colorize(h, vals)
        m.point_data["rgb"].Modified()      # tell VTK the colors changed
        m.GetPointData().Modified()
        m.Modified()
    _W["pl"].render()          # required: screenshot() alone returns the previous cached image
    img = _W["pl"].screenshot(None, return_img=True)
    from PIL import Image
    Image.fromarray(img).save(cfg["out_dir"] / f"frame_{i:06d}.png", optimize=False, compress_level=3)
    return i


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mean", type=Path, default=DATA_DIR / f"group_task-onesmallstep_space-{SPACE}_desc-mean_bold.nii.gz")
    ap.add_argument("--nsubj", type=Path, default=DATA_DIR / f"group_task-onesmallstep_space-{SPACE}_desc-nsubjects_mask.nii.gz")
    ap.add_argument("--fsaverage", default="fsaverage6", help="fsaverage, fsaverage6, fsaverage5 ...")
    ap.add_argument("--min-subjects", type=int, default=13, help="vertices need >= this many subjects (default 13)")
    ap.add_argument("--surface", default="inflated", choices=["inflated", "pial", "white", "smoothwm", "pial_semi_inflated"],
                    help="geometry to draw the data on (data are identical; only the shape changes)")
    ap.add_argument("--zoom-out", type=float, default=1.0, help=">1 shrinks the brains within each pane (headroom for labels)")
    ap.add_argument("--shift-down", type=float, default=0.0, help="fraction of half-pane-height to move brains downward")
    ap.add_argument("--smooth-fwhm", type=float, default=6.0, help="mm of spatial smoothing before projection (0=off)")
    ap.add_argument("--global-center", action="store_true",
                    help="subtract the whole-brain mean timecourse (per timepoint) before projecting")
    ap.add_argument("--fps", type=float, default=10.0, help="interpolated frame rate (default 10)")
    ap.add_argument("--lag", type=float, default=0.0,
                    help="seconds: frame at film time t shows brain data at t+lag (e.g. 5 to compensate for HRF lag)")
    ap.add_argument("--size", nargs=2, type=int, default=[1920, 360], metavar=("W", "H"), help="px of the 4-pane strip")
    ap.add_argument("--units", default="z", help="label for the colour bar: 'z' or '%%' (written to render_params.txt)")
    ap.add_argument("--cmap", default="RdBu_r")
    ap.add_argument("--sequential", action="store_true",
                    help="one-sided data (e.g. ISPS 0..1): colour only values above thr-frac*vmax, thr..vmax -> cmap")
    ap.add_argument("--vmax", type=float, default=None, help="color limit in z units (default: 99.5th percentile)")
    ap.add_argument("--thr-frac", type=float, default=0.18, help="fraction of vmax below which the surface stays gray")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "brain_frames")
    ap.add_argument("--cache-dir", type=Path, default=DATA_DIR / "surface_cache")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--frames", nargs="*", type=int, help="render only these frame indices (testing)")
    ap.add_argument("--reproject", action="store_true", help="ignore cached surface timeseries")
    args = ap.parse_args()

    surf_dir = FS_SUBJECTS / args.fsaverage
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- project (cached)
    var = args.mean.name.split("_desc-")[1].split("_")[0]       # mean / meanPSC / ...
    tag = f"{args.fsaverage}_n{args.min_subjects}_s{args.smooth_fwhm:g}_{var}" + ("_gc" if args.global_center else "")
    cache = args.cache_dir / tag
    if args.reproject or not (cache / "surfts_rh.npy").exists():
        cache.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        proj = project_to_surface(args.mean, args.nsubj, surf_dir, args.min_subjects,
                                  smooth_fwhm=args.smooth_fwhm, global_center=args.global_center)
        for h, (ts, valid) in proj.items():
            np.save(cache / f"surfts_{h}.npy", ts)
            np.save(cache / f"valid_{h}.npy", valid)
        print(f"[project] done in {time.time() - t0:.0f}s -> {cache}")
    ts = {h: np.load(cache / f"surfts_{h}.npy", mmap_mode="r") for h in ("lh", "rh")}
    valid = {h: np.load(cache / f"valid_{h}.npy") for h in ("lh", "rh")}
    T = ts["lh"].shape[0]

    allv = np.concatenate([np.abs(ts[h][:, valid[h]]).ravel()[::7] for h in ("lh", "rh")])
    vmax = args.vmax or float(np.percentile(allv, 99.5))
    print(f"[render] T={T}, vmax={vmax:.3f} z, threshold={args.thr_frac * vmax:.3f} z")

    n_frames = int(np.floor((T - 1 - args.lag) * args.fps)) + 1
    idx = args.frames if args.frames else list(range(n_frames))
    cfg = dict(size=tuple(args.size), surface=args.surface, zoom_out=args.zoom_out, shift_down=args.shift_down, surf_dir=surf_dir, cache=cache, out_dir=args.out_dir, fps=args.fps,
               lag=args.lag, cmap=args.cmap, vmax=vmax, thr=args.thr_frac * vmax, sequential=args.sequential)
    (args.out_dir / "render_params.txt").write_text(
        f"fps={args.fps}\nlag={args.lag}\nvmax={vmax}\nthr={cfg['thr']}\ncmap={args.cmap}\n"
        f"n_frames={n_frames}\nsurface={args.fsaverage}\nmin_subjects={args.min_subjects}\nunits={args.units}\n"
        f"sequential={int(args.sequential)}\ncmap_lo={SEQ_CMAP_LO}\n")

    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        for k, _ in enumerate(pool.imap_unordered(render_frame, idx, chunksize=8), 1):
            if k % 200 == 0 or k == len(idx):
                el = time.time() - t0
                print(f"[render] {k}/{len(idx)} frames  ({el:.0f}s, eta {el / k * (len(idx) - k):.0f}s)", flush=True)
    print(f"[render] wrote {len(idx)} frames to {args.out_dir}")


if __name__ == "__main__":
    main()
