#!/usr/bin/env python3
"""
Render ISPS in the hippocampus and amygdala as a 4-pane strip that matches the cortical rows:
LEFT lateral | LEFT medial | RIGHT medial | RIGHT lateral (each pane shows its own hemisphere's structures).

Hippocampus and amygdala are 3-D meshes of the Harvard-Oxford structures (warped to the data's space by
oss_subcortical.py), coloured exactly like the cortical rows (grey below --thr-frac * --vmax, then the colormap).
Thalamus, caudate, putamen, pallidum and accumbens are drawn as faint translucent context.

Colour at a mesh vertex = Gaussian-weighted average (sigma --sigma mm) of the ISPS of the covered voxels of that
same structure only, so nothing leaks in from neighbouring tissue. Frames are cubic-spline interpolated in time
exactly as in oss_render_brain_frames.py (--lag has the same meaning, negative = brain later than film).

Also writes labels.json: where each structure appears in every pane (pixels in the strip), for the movie labels.

Example:  .venv-oss/bin/python oss_render_subcortical_frames.py --vmax 0.6 --thr-frac 0.5 --lag -2 --cmap inferno
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pyvista as pv
from matplotlib import colormaps
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter

from oss_isps import DEFAULT_DIR, SPACE
from oss_render_brain_frames import SEQ_CMAP_LO
from oss_subcortical import CONTEXT, OUT, PROB_THR, load_roi_voxels

BG = (16, 17, 20)
PANES = [("lh", -1), ("lh", +1), ("rh", -1), ("rh", +1)]        # (hemisphere, side the camera sits on)
FOCUS_SCALE = 30.0                                               # mm, half the height of a pane
_W = {}


def mesh_from_mask(mask, affine, sigma=1.0, iters=40):
    """smooth surface of a binary 1 mm mask, in world (mm) coordinates."""
    idx = np.argwhere(mask)
    lo, hi = idx.min(0) - 4, idx.max(0) + 5
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    vol = gaussian_filter(mask[sl].astype(np.float32), sigma)
    grid = pv.ImageData(dimensions=vol.shape, spacing=(1, 1, 1))
    grid.point_data["v"] = vol.ravel(order="F")
    m = grid.contour([0.5], scalars="v").smooth(n_iter=iters, relaxation_factor=0.1).compute_normals()
    p = np.asarray(m.points) + lo                                 # voxel coordinates of the full 1 mm volume
    m.points = nib.affines.apply_affine(affine, p).astype(np.float32)
    return m


def build_meshes():
    """{(hemi, name): mesh} for hippocampus/amygdala and context structures."""
    meshes = {}
    for hemi in ("lh", "rh"):
        for name in ("hippocampus", "amygdala"):
            p = nib.load(str(OUT / f"prob_{hemi}_{name}.nii.gz"))
            meshes[hemi, name] = mesh_from_mask(p.get_fdata() >= PROB_THR, p.affine)
            meshes[hemi, name].point_data["rgb"] = np.full((meshes[hemi, name].n_points, 3), 150, np.uint8)
    lab = nib.load(str(OUT / "context_labels.nii.gz"))
    L = np.rint(lab.get_fdata()).astype(int)
    for name, (vl, vr) in CONTEXT.items():
        for hemi, v in (("lh", vl), ("rh", vr)):
            meshes[hemi, name] = mesh_from_mask(L == v, lab.affine, sigma=1.2)
    return meshes


def vertex_weights(meshes, nmap, affine, min_subjects, sigma):
    """sparse-ish weights from each vertex to the covered ROI voxels of its own structure."""
    vox = load_roi_voxels(nmap, min_subjects)
    weights = {}
    for (hemi, name), m in meshes.items():
        if name not in ("hippocampus", "amygdala"):
            continue
        ijk = np.argwhere(vox[f"{hemi}_{name}"])
        xyz = nib.affines.apply_affine(affine, ijk)
        d2 = ((np.asarray(m.points)[:, None, :] - xyz[None]) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * sigma ** 2))
        w[d2 > (2.2 * sigma) ** 2] = 0
        s = w.sum(1)
        weights[hemi, name] = (ijk, w / np.maximum(s, 1e-9)[:, None], s > 1e-6)
    return weights


def build_plotter(cfg):
    W, H = cfg["size"]
    pl = pv.Plotter(shape=(1, 4), off_screen=True, window_size=(W, H), border=False)
    pl.set_background(tuple(c / 255 for c in BG))
    meshes = cfg["meshes"]
    centre = {}
    for hemi in ("lh", "rh"):
        pts = np.vstack([np.asarray(meshes[hemi, n].points) for n in ("hippocampus", "amygdala")])
        centre[hemi] = (pts.min(0) + pts.max(0)) / 2
    for i, (hemi, side) in enumerate(PANES):
        pl.subplot(0, i)
        pl.enable_depth_peeling(number_of_peels=6)
        for (h, name), m in meshes.items():
            if h != hemi:
                continue
            if name in ("hippocampus", "amygdala"):
                pl.add_mesh(m, scalars="rgb", rgb=True, smooth_shading=True, show_scalar_bar=False,
                            ambient=0.5, diffuse=0.6, specular=0.15)
            elif cfg["context_opacity"] > 0:
                pl.add_mesh(m, color=(0.42, 0.44, 0.50), opacity=cfg["context_opacity"], smooth_shading=True,
                            ambient=0.6, diffuse=0.4, specular=0.0)
        c = centre[hemi] + np.array([0, 0, 2.0])                  # a little below the structures' middle looks centred
        pl.camera_position = [tuple(c + np.array([side * 600.0, 0, 0])), tuple(c), (0, 0, 1)]
        pl.camera.parallel_projection = True
        pl.camera.parallel_scale = FOCUS_SCALE
        pl.camera.clipping_range = (1, 2000)
    return pl, centre


def project(point, hemi, side, centre, size):
    """pixel position inside the whole strip of a world point (parallel projection, side camera)."""
    W, H = size
    pane_w = W / 4
    right = np.array([0, side, 0.0])                             # camera at side*x looking at the origin, up = z
    c = centre[hemi] + np.array([0, 0, 2.0])
    px = pane_w / 2 + np.dot(point - c, right) * H / (2 * FOCUS_SCALE)
    py = H / 2 - (point[2] - c[2]) * H / (2 * FOCUS_SCALE)
    return px, py


def _init_worker(cfg):
    _W["cfg"] = cfg
    _W["pl"], _ = build_plotter(cfg)
    _W["cs"] = {k: CubicSpline(np.arange(v.shape[1], dtype=float), v, axis=1) for k, v in cfg["vts"].items()}
    cm = colormaps[cfg["cmap"]]
    _W["lut"] = (cm(np.linspace(SEQ_CMAP_LO, 1, 512))[:, :3] * 255).astype(np.float32)


def colorize(vals, valid):
    cfg, lut = _W["cfg"], _W["lut"]
    thr, vmax = cfg["thr"], cfg["vmax"]
    v = np.clip((vals - thr) / max(vmax - thr, 1e-6), 0, 1)
    col = lut[(v * (len(lut) - 1)).astype(int)]
    a = np.clip((vals - thr) / (0.12 * (vmax - thr) + 1e-6), 0, 1)[:, None] * valid[:, None]
    base = np.full((len(vals), 3), 150.0, np.float32)
    return (base * (1 - a) + col * a).astype(np.uint8)


def render_frame(i):
    cfg = _W["cfg"]
    t = i / cfg["fps"] + cfg["lag"]
    blank = t < 0
    t = min(max(t, 0), cfg["T"] - 1)
    for key, m in cfg["meshes"].items():
        if key not in cfg["vts"]:
            continue
        vals = _W["cs"][key](t)
        if blank:
            vals = np.zeros_like(vals)
        m.point_data["rgb"][:] = colorize(vals, cfg["valid"][key])
        m.point_data["rgb"].Modified()
        m.GetPointData().Modified()
        m.Modified()
    _W["pl"].render()
    img = _W["pl"].screenshot(None, return_img=True)
    from PIL import Image
    Image.fromarray(img).save(cfg["out_dir"] / f"frame_{i:06d}.png", optimize=False, compress_level=3)
    return i


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--isps", type=Path, default=DEFAULT_DIR / f"group_task-onesmallstep_space-{SPACE}_desc-ISPS_bold.nii.gz")
    ap.add_argument("--nsubj", type=Path, default=DEFAULT_DIR / f"group_task-onesmallstep_space-{SPACE}_desc-nsubjectsISPS_mask.nii.gz")
    ap.add_argument("--min-subjects", type=int, default=13)
    ap.add_argument("--sigma", type=float, default=2.5, help="mm, Gaussian weighting of voxels within a structure")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--lag", type=float, default=0.0, help="seconds: frame at film time t shows volume t+lag")
    ap.add_argument("--size", nargs=2, type=int, default=[1920, 360], metavar=("W", "H"))
    ap.add_argument("--cmap", default="inferno")
    ap.add_argument("--vmax", type=float, default=0.6)
    ap.add_argument("--thr-frac", type=float, default=0.5)
    ap.add_argument("--context-opacity", type=float, default=0.0,
                    help="0 = hippocampus and amygdala only; ~0.12 adds faint thalamus/basal ganglia")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_DIR / "brain_frames_isps_sync_subcortical")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--frames", nargs="*", type=int)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    isps = nib.load(str(args.isps))
    nmap = nib.load(str(args.nsubj)).get_fdata()
    data = isps.get_fdata(dtype=np.float32)
    T = data.shape[-1]
    meshes = build_meshes()
    weights = vertex_weights(meshes, nmap, isps.affine, args.min_subjects, args.sigma)
    vts, valid = {}, {}
    for key, (ijk, w, ok) in weights.items():
        ts = data[tuple(ijk.T)]                                    # voxels x T
        vts[key] = (w @ ts).astype(np.float64)                     # vertices x T
        valid[key] = ok.astype(np.float32)
        print(f"[mesh] {key}: {meshes[key].n_points} vertices, {len(ijk)} voxels, "
              f"ISPS {vts[key].min():.2f}-{vts[key].max():.2f}")

    n_frames = int(np.floor((T - 1 - args.lag) * args.fps)) + 1
    cfg = dict(size=tuple(args.size), meshes=meshes, vts=vts, valid=valid, fps=args.fps, lag=args.lag, T=T,
               cmap=args.cmap, vmax=args.vmax, thr=args.thr_frac * args.vmax, out_dir=args.out_dir,
               context_opacity=args.context_opacity)
    (args.out_dir / "render_params.txt").write_text(
        f"fps={args.fps}\nlag={args.lag}\nvmax={args.vmax}\nthr={cfg['thr']}\ncmap={args.cmap}\nn_frames={n_frames}\n"
        f"units=isps\nsequential=1\ncmap_lo={SEQ_CMAP_LO}\n")

    # label anchors (centres of the two structures in every pane), pixels in the whole strip
    _, centre = build_plotter(cfg)
    anchors = {}
    for name in ("hippocampus", "amygdala"):
        anchors[name] = []
        for i, (hemi, side) in enumerate(PANES):
            pts = np.asarray(meshes[hemi, name].points)
            x, y = project(pts.mean(0), hemi, side, centre, cfg["size"])
            anchors[name].append([float(x + i * cfg['size'][0] / 4), float(y)])
    (args.out_dir / "labels.json").write_text(json.dumps(anchors))

    idx = args.frames if args.frames else list(range(n_frames))
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        for k, _ in enumerate(pool.imap_unordered(render_frame, idx, chunksize=8)):
            if (k + 1) % 500 == 0:
                el = time.time() - t0
                print(f"[render] {k + 1}/{len(idx)} frames  ({el:.0f}s, eta {el / (k + 1) * (len(idx) - k - 1):.0f}s)", flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
