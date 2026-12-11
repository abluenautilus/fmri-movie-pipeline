#!/usr/bin/env python3
"""Draw the regions plotted in the movie (colours match its lines) on the inflated surface -> isps_regions.png."""
import numpy as np
from nibabel.freesurfer.io import read_morph_data
from PIL import Image, ImageDraw

from oss_isps import DEFAULT_DIR
from oss_isps_timecourse import SURF, region_vertices
from oss_compose_movie import TC_SERIES, font
from oss_render_brain_frames import _build_plotter

SHOW = [(k, *TC_SERIES[k]) for k in ("visual", "auditory", "dprecuneus", "vprecuneus")]
W, H = 1920, 300


def main():
    pl, meshes = _build_plotter(dict(size=(W, H), surface="inflated", zoom_out=1.12, shift_down=0.08,
                                     surf_dir=SURF.parent))
    for hemi in ("lh", "rh"):
        sulc = read_morph_data(str(SURF / f"{hemi}.sulc"))
        rgb = np.repeat(np.where(sulc > 0, 95, 150)[:, None], 3, axis=1).astype(np.uint8)
        sets = region_vertices(hemi)
        for key, _, col in SHOW:
            rgb[sets[key]] = col
        meshes[hemi].point_data["rgb"][:] = rgb
        meshes[hemi].point_data["rgb"].Modified()
        meshes[hemi].Modified()
    pl.render()
    img = Image.fromarray(pl.screenshot(None, return_img=True))
    d = ImageDraw.Draw(img)
    for i, lab in enumerate(["LEFT · lateral", "LEFT · medial", "RIGHT · medial", "RIGHT · lateral"]):
        d.text((W / 4 * (i + 0.5) - d.textlength(lab, font=font(15, True)) / 2, 8), lab,
               font=font(15, True), fill=(190, 193, 200))
    img.save(DEFAULT_DIR / "isps_regions.png")


if __name__ == "__main__":
    main()
