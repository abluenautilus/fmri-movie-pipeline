#!/usr/bin/env python3
"""
Steps (c) + (d) + (e): stitch the rendered brain frames into a movie, combine it with the
actual One Small Step film, and add the event-segmentation track.

  (c) brain_only.mp4        4-pane brain frames stitched at --fps
  (e) lower panel video     event timeline (parts + events) with a moving playhead, the current
                            part/event text, and a clock, rendered at 24 fps
  (d) final movie           1920x1080:   [ brain strip            ]
                                          [ text | FILM | clock   ]
                                          [ event timeline        ]
      film audio is kept.

Frame i is film time i/fps. The render step's --lag says which cleaned volume it shows (t + lag); this script
reads it from render_params.txt and moves the --timecourse curves by the same amount. The first 12 volumes
were trimmed in cleaning (12 s total film-to-BOLD delay at lag 0); oss_sync_check.py puts the delay near 10 s,
so render with --lag -2.

Run with the project venv:   .venv-oss/bin/python oss_compose_movie.py
"""
import argparse
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from oss_config import DATA_DIR, EVENTS, FILM

FFMPEG = "ffmpeg"

W = 1920
ROW_H = 360                          # one row of 4 brain panes
LOW_H = 720                          # film + side panels + timeline
# set in main() from the number of brain rows (1 or 2); module globals so helpers can read them
STRIP_H = ROW_H
H = STRIP_H + LOW_H
FILM_W, FILM_H = 1200, 511
FILM_X = (W - FILM_W) // 2          # 360
FILM_Y = STRIP_H + 12               # updated in main()
BG = (16, 17, 20)
FG = (232, 233, 236)
DIM = (140, 143, 150)
PART_COL = {"I": "#4E79A7", "II": "#76B7B2", "III": "#E39C37", "IV": "#6F7280", "V": "#59A14F", "VI": "#B07AA1"}
TL_X0, TL_X1 = 40, 1880
ROW_PARTS = (560, 598)               # y-range within the lower panel
ROW_EVENTS = (604, 642)
AXIS_Y = 650
FILM_DUR = 460.0
TC_Y0, TC_Y1 = 726, 956               # y-range of the (single) time-course graph within the lower panel
MAP_Y, MAP_H = 970, 262               # region map below the graph
EMO_Y0, EMO_Y1 = 726, 866             # emotion-rating panel (--emotion); the graph and map move down below it
EMO_SHIFT = EMO_Y1 - EMO_Y0 + 50
# stacked from the bottom up
EMO_SERIES = (("N", "negative", (72, 112, 196)), ("M", "mixed", (158, 104, 190)),
              ("P", "positive", (240, 132, 146)), ("X", "no label", (52, 54, 62)))
# one colour per series, shared with the region map (oss_isps_roi_map.py)
TC_SERIES = {"cortex": ("whole cortex", (225, 227, 232)), "visual": ("visual", (230, 85, 70)),
             "auditory": ("auditory", (70, 160, 240)), "dprecuneus": ("dorsal precuneus (PCV)", (250, 190, 50)),
             "vprecuneus": ("ventral precuneus (v23ab)", (90, 200, 120)),
             "mpfc": ("medial prefrontal", (200, 120, 230)), "pmc": ("precuneus / post. cingulate", (80, 210, 210)),
             "hippocampus": ("hippocampus", (255, 130, 50)), "amygdala": ("amygdala", (210, 140, 255))}


def font(size, bold=False):
    path = "/System/Library/Fonts/Helvetica.ttc"
    try:
        return ImageFont.truetype(path, size, index=1 if bold else 0)
    except Exception:
        return ImageFont.load_default(size)


def hex2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def mix(c, w, a):  # blend color c toward w by a
    return tuple(int(c[i] * (1 - a) + w[i] * a) for i in range(3))


# ----------------------------------------------------------------------------------------------
def parse_events(path):
    parts, events = [], []
    mode = None
    for line in Path(path).read_text().splitlines():
        cols = line.split("\t")
        # strip a leading line-number column if the file was pasted with one
        if cols and re.fullmatch(r"\s*\d+\s*", cols[0]) and len(cols) > 1 and mode is None and "PARTS" in line:
            pass
        if line.strip().startswith("PARTS"):
            mode = "parts"; continue
        if line.strip().startswith("EVENTS"):
            mode = "events"; continue
        if cols[0] == "part" and mode == "parts":
            continue
        if cols[0] == "event":
            continue
        if mode == "parts" and len(cols) >= 6 and cols[0] in PART_COL:
            parts.append(dict(id=cols[0], start=float(cols[3]), end=float(cols[4]), label=cols[5]))
        elif mode == "events" and len(cols) >= 8 and cols[0].isdigit():
            events.append(dict(n=int(cols[0]), part=cols[1], start=float(cols[4]), end=float(cols[5]),
                               label=cols[6], desc=cols[7]))
    if not parts or not events:
        sys.exit(f"could not parse events from {path}")
    return parts, events


def tx(t):
    return TL_X0 + (TL_X1 - TL_X0) * t / FILM_DUR


def fmt(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


# ----------------------------------------------------------------------------------------------
def load_timecourse(path, regions, region_map=None):
    """All requested regions go on one graph with one y-axis."""
    a = np.genfromtxt(path, delimiter="\t", names=True)
    missing = [k for k in regions if f"{k}__mean" not in a.dtype.names]
    if missing:
        sys.exit(f"time-course file lacks {missing}")
    series = [dict(key=k, name=TC_SERIES[k][0], col=TC_SERIES[k][1], mean=np.asarray(a[f"{k}__mean"], float),
                   fwe=np.asarray(a[f"{k}__fwe95"], float)) for k in regions]
    nullmean = np.mean([a[f"{k}__nullmean"] for k in regions], axis=0)     # ~identical across regions
    lo = min(min(s["mean"].min() for s in series), nullmean.min()) - 0.004
    hi = max(s["mean"].max() for s in series) + 0.004
    step = next(st for st in (0.02, 0.05, 0.1, 0.2) if (hi - lo) / st <= 6)
    tc = dict(series=series, time_s=np.asarray(a["time_s"], float), nullmean=nullmean, step=step,
              ylo=np.floor(lo / step) * step, yhi=np.ceil(hi / step) * step, y0=TC_Y0, y1=TC_Y1, map=None)
    if region_map:
        m = Image.open(region_map).convert("RGB")
        w = int(round(m.width * MAP_H / m.height))
        tc["map"] = m.resize((w, MAP_H), Image.LANCZOS)
    return tc


def ty(v, tc):
    return tc["y1"] - (tc["y1"] - tc["y0"]) * (v - tc["ylo"]) / (tc["yhi"] - tc["ylo"])


def load_emotion(path):
    a = np.genfromtxt(path, delimiter="\t", names=True)
    return dict(time_s=np.asarray(a["time_s"], float), n=int(a["n_raters"][0]),
                p={k: np.asarray(a[k], float) for k, _, _ in EMO_SERIES})


def draw_emotion_static(d, parts, events, emo):
    """Stacked proportion of raters giving each label; one column per labelled second."""
    f_tiny = font(13)
    h = EMO_Y1 - EMO_Y0
    for i, t in enumerate(emo["time_s"]):
        x0, x1 = round(tx(t)), round(tx(t + 1))
        base = 0.0
        for k, _, col in EMO_SERIES:
            top = base + emo["p"][k][i]
            ya, yb = round(EMO_Y1 - h * top), round(EMO_Y1 - h * base)
            if yb > ya and x1 > x0:
                d.rectangle([x0, ya, x1 - 1, yb - 1], fill=col)
            base = top
    for e in events:
        d.line([tx(e["start"]), EMO_Y0, tx(e["start"]), EMO_Y1 - 1], fill=(22, 23, 28))
    for p in parts:
        d.line([tx(p["start"]), EMO_Y0, tx(p["start"]), EMO_Y1 - 1], fill=(235, 236, 240))
    for v in (0, 50, 100):
        y = EMO_Y1 - h * v / 100
        d.line([TL_X0 - 4, y, TL_X0, y], fill=(110, 112, 120))
        d.text((8, y - 7), f"{v}%", font=f_tiny, fill=DIM)


def draw_emotion_dynamic(d, t, xp, emo, fonts):
    i = int(np.floor(t - emo["time_s"][0]))
    live = 0 <= i < len(emo["time_s"])
    title = f'EMOTION RATINGS ({emo["n"]} raters)'
    d.text((TL_X0, EMO_Y0 - 23), title, font=fonts["small_b"], fill=DIM)
    x = TL_X0 + d.textlength(title, font=fonts["small_b"]) + 24
    for k, name, col in reversed(EMO_SERIES):
        d.rectangle([x, EMO_Y0 - 20, x + 13, EMO_Y0 - 8], fill=col, outline=(120, 123, 132))
        d.text((x + 19, EMO_Y0 - 23), f'{name} {emo["p"][k][i]:.0%}' if live else name, font=fonts["small"], fill=FG)
        x += 19 + d.textlength(f"{name} 100%", font=fonts["small"]) + 24
    d.line([xp, EMO_Y0, xp, EMO_Y1 - 1], fill=(255, 255, 255), width=1)


def draw_timecourse_static(d, parts, events, tc):
    f_tiny = font(13)
    y0, y1 = tc["y0"], tc["y1"]
    for e in events:                                           # carry event / part boundaries through the graph
        d.line([tx(e["start"]), y0, tx(e["start"]), y1], fill=(40, 42, 48))
    for p in parts:
        d.line([tx(p["start"]), y0, tx(p["start"]), y1], fill=(80, 83, 92))
    for v in np.arange(tc["ylo"], tc["yhi"] + 1e-9, tc["step"]):
        d.line([TL_X0 - 4, ty(v, tc), TL_X0, ty(v, tc)], fill=(110, 112, 120))
        d.text((8, ty(v, tc) - 7), f"{v:.2f}", font=f_tiny, fill=DIM)
    d.line([TL_X0, y0, TL_X0, y1], fill=(70, 72, 80))
    d.line([TL_X0, y1, TL_X1, y1], fill=(70, 72, 80))
    t = tc["time_s"]
    null = [(tx(a), ty(v, tc)) for a, v in zip(t, tc["nullmean"])]
    d.line(null, fill=(135, 138, 148), width=1)
    # each curve: bold where it beats its own film-wide 95% chance level, thin and faded where it doesn't
    for sig_pass in (False, True):
        for s in tc["series"]:
            above = s["mean"] > s["fwe"]
            col = s["col"] if sig_pass else mix(s["col"], BG, 0.45)
            run = []                                            # contiguous stretch drawn as one polyline
            for i in range(len(t)):
                seg = i < len(t) - 1 and bool(above[i] and above[i + 1]) == sig_pass
                if seg:
                    if not run:
                        run = [(tx(t[i]), ty(s["mean"][i], tc))]
                    run.append((tx(t[i + 1]), ty(s["mean"][i + 1], tc)))
                elif run:
                    d.line(run, fill=col, width=3 if sig_pass else 1, joint="curve")
                    run = []


def draw_timecourse_dynamic(d, t, xp, tc, fonts):
    y0 = tc["y0"]
    live = tc["time_s"][0] <= t <= tc["time_s"][-1]
    x = TL_X0
    d.text((x, y0 - 23), "MEAN ISPS", font=fonts["small_b"], fill=DIM)
    x += d.textlength("MEAN ISPS", font=fonts["small_b"]) + 24
    d.line([xp, y0, xp, tc["y1"]], fill=(255, 255, 255), width=1)
    for s in tc["series"]:
        v = float(np.interp(t, tc["time_s"], s["mean"]))
        d.rectangle([x, y0 - 20, x + 13, y0 - 8], fill=s["col"])
        label = f'{s["name"]} {v:.3f}' if live else s["name"]
        d.text((x + 19, y0 - 23), label, font=fonts["small"], fill=FG)
        x += 19 + d.textlength(f'{s["name"]} 0.000', font=fonts["small"]) + 24     # fixed slots: no jitter
        if live:
            d.ellipse([xp - 4, ty(v, tc) - 4, xp + 4, ty(v, tc) + 4], fill=s["col"], outline=(255, 255, 255))
    key = "bold = above chance (95%, whole film)  ·  grey line = chance mean"
    d.text((TL_X1 - d.textlength(key, font=fonts["small"]), y0 - 23), key, font=fonts["small"], fill=DIM)


def build_timeline_layers(parts, events, brain_end, tc=None, emo=None):
    """Return (bright, dim) RGB arrays of the lower panel with the static timeline drawn."""
    img = Image.new("RGB", (W, LOW_H), BG)
    d = ImageDraw.Draw(img)
    f_small, f_tiny = font(15), font(13)
    d.text((TL_X0, ROW_PARTS[0] - 22), "EVENT SEGMENTATION", font=font(14, True), fill=DIM)
    for p in parts:
        c = hex2rgb(PART_COL[p["id"]])
        x0, x1 = tx(p["start"]), tx(p["end"])
        d.rectangle([x0, ROW_PARTS[0], x1 - 1.5, ROW_PARTS[1]], fill=c)
        label = f'{p["id"]}. {p["label"]}' if x1 - x0 > 150 else p["id"]
        w = d.textlength(label, font=font(15, True))
        if w < x1 - x0 - 6:
            d.text(((x0 + x1) / 2 - w / 2, (ROW_PARTS[0] + ROW_PARTS[1]) / 2 - 9), label,
                   font=font(15, True), fill=(255, 255, 255))
    for e in events:
        c = hex2rgb(PART_COL[e["part"]])
        # alternate tints so neighbouring events are distinguishable
        c = mix(c, (255, 255, 255), 0.55 if e["n"] % 2 else 0.30)
        x0, x1 = tx(e["start"]), tx(e["end"])
        d.rectangle([x0, ROW_EVENTS[0], x1 - 1.5, ROW_EVENTS[1]], fill=c)
        w = d.textlength(str(e["n"]), font=f_tiny)
        if w < x1 - x0 - 3:
            d.text(((x0 + x1) / 2 - w / 2, (ROW_EVENTS[0] + ROW_EVENTS[1]) / 2 - 8), str(e["n"]),
                   font=f_tiny, fill=(20, 20, 25))
    # axis
    d.line([TL_X0, AXIS_Y, TL_X1, AXIS_Y], fill=(70, 72, 80), width=1)
    for s in range(0, int(FILM_DUR) + 1, 30):
        x = tx(s)
        d.line([x, AXIS_Y, x, AXIS_Y + 6], fill=(70, 72, 80), width=1)
        lab = fmt(s)
        d.text((x - d.textlength(lab, font=f_tiny) / 2, AXIS_Y + 9), lab, font=f_tiny, fill=DIM)
    if emo is not None:
        draw_emotion_static(d, parts, events, emo)
    if tc is not None:
        draw_timecourse_static(d, parts, events, tc)
        if tc["map"] is not None:
            img.paste(tc["map"], ((W - tc["map"].width) // 2, MAP_Y))
    bright = np.asarray(img).copy()
    # grey out the part of the film with no brain data (trimmed end)
    x_end = int(tx(brain_end))
    bright[ROW_PARTS[0]:ROW_EVENTS[1] + 1, x_end:TL_X1] = (bright[ROW_PARTS[0]:ROW_EVENTS[1] + 1, x_end:TL_X1] * 0.45 + 8).astype(np.uint8)
    dim = bright.copy()
    sl = dim[ROW_PARTS[0]:ROW_EVENTS[1] + 1]
    dim[ROW_PARTS[0]:ROW_EVENTS[1] + 1] = (sl * 0.42 + np.array(BG) * 0.58).astype(np.uint8)
    faded = ([(tc["y0"], tc["y1"])] if tc is not None else []) + ([(EMO_Y0, EMO_Y1)] if emo is not None else [])
    for a, b in faded:                                         # future part of the curves is faded too
        sl = dim[a:b, TL_X0 + 1:TL_X1]
        dim[a:b, TL_X0 + 1:TL_X1] = (sl * 0.42 + np.array(BG) * 0.58).astype(np.uint8)
    return bright, dim


def draw_dynamic(t, bright, dim, parts, events, fonts, vmax_txt, n_subj, units="z", tc=None, emo=None):
    """One lower-panel frame at film time t."""
    xp = int(round(tx(t)))
    frame = dim.copy()
    frame[ROW_PARTS[0]:ROW_EVENTS[1] + 1, TL_X0:xp] = bright[ROW_PARTS[0]:ROW_EVENTS[1] + 1, TL_X0:xp]
    if tc is not None:
        frame[tc["y0"]:tc["y1"], TL_X0 + 1:xp] = bright[tc["y0"]:tc["y1"], TL_X0 + 1:xp]
    if emo is not None:
        frame[EMO_Y0:EMO_Y1, TL_X0 + 1:xp] = bright[EMO_Y0:EMO_Y1, TL_X0 + 1:xp]
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    if tc is not None:
        draw_timecourse_dynamic(d, t, xp, tc, fonts)
    if emo is not None:
        draw_emotion_dynamic(d, t, xp, emo, fonts)

    ev = next((e for e in events if e["start"] <= t < e["end"]), events[-1])
    pt = next(p for p in parts if p["id"] == ev["part"])
    pc = hex2rgb(PART_COL[pt["id"]])
    # highlight current part + event cells
    d.rectangle([tx(pt["start"]), ROW_PARTS[0] - 2, tx(pt["end"]) - 1.5, ROW_PARTS[1] + 2], outline=(255, 255, 255), width=2)
    d.rectangle([tx(ev["start"]), ROW_EVENTS[0] - 2, tx(ev["end"]) - 1.5, ROW_EVENTS[1] + 2], outline=(255, 255, 255), width=2)
    # playhead
    d.line([xp, ROW_PARTS[0] - 12, xp, ROW_EVENTS[1] + 10], fill=(255, 255, 255), width=2)
    d.polygon([(xp - 7, ROW_PARTS[0] - 22), (xp + 7, ROW_PARTS[0] - 22), (xp, ROW_PARTS[0] - 10)], fill=(255, 255, 255))

    # left panel: part / event text
    x = 28
    d.rectangle([x, 20 + 4, x + 6, 20 + 62], fill=pc)
    d.text((x + 18, 12 + 14), f"PART {pt['id']}", font=fonts["small_b"], fill=pc)
    d.text((x + 18, 12 + 34), pt["label"], font=fonts["med_b"], fill=FG)
    y = 12 + 100
    d.text((x, y), f"EVENT {ev['n']} of {len(events)}", font=fonts["small_b"], fill=DIM)
    y += 24
    for ln in textwrap.wrap(ev["label"], 20):
        d.text((x, y), ln, font=fonts["big_b"], fill=FG)
        y += 34
    y += 8
    for ln in textwrap.wrap(ev["desc"], 30):
        d.text((x, y), ln, font=fonts["body"], fill=(190, 193, 200))
        y += 22

    # right panel: clock
    cx = FILM_X + FILM_W + 28
    d.text((cx, 12 + 14), "FILM TIME", font=fonts["small_b"], fill=DIM)
    d.text((cx, 12 + 34), fmt(t), font=fonts["clock"], fill=FG)
    d.text((cx + 118, 12 + 62), f"/ {fmt(FILM_DUR)}", font=fonts["med"], fill=DIM)
    isps = units == "isps"
    d.text((cx, 12 + 112), f"{n_subj} viewers" if isps else f"Average of {n_subj} viewers", font=fonts["small"], fill=DIM)
    d.text((cx, 12 + 132),
           "momentary phase coherence across viewers" if isps else
           ("BOLD % signal change, cleaned" if units == "%" else "BOLD % change vs. whole-brain mean") if units.startswith("%") else "mean of per-voxel z, cleaned",
           font=fonts["small"], fill=DIM)
    return np.asarray(img)


def static_overlay(vmax, n_subj, path, units="z", row_labels=("",), seq=None, anchors=None, anchor_row=None, row_scales=None):
    """RGBA overlay: pane labels + colorbar (drawn above everything)."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f = font(16, True)
    for r, rl in enumerate(row_labels):
        y = r * ROW_H
        for i, lab in enumerate(["LEFT · lateral", "LEFT · medial", "RIGHT · medial", "RIGHT · lateral"]):
            cx = W / 4 * (i + 0.5)
            w = d.textlength(lab, font=f)
            d.text((cx - w / 2, y + 8), lab, font=f, fill=(190, 193, 200, 255))
        if rl:
            d.text((14, y + ROW_H - 26), rl, font=font(14, True), fill=(140, 143, 150, 255))
        sc = (row_scales or {}).get(r)
        if sc:                                                # this row has its own colour scale (top-left corner)
            from matplotlib import colormaps as _cms
            cm, bx, by, bw = _cms[sc["cmap"]], 16, y + 62, 210
            for x in range(bw):
                u = x / (bw - 1)
                c = tuple(int(255 * v) for v in cm(sc["lo"] + (1 - sc["lo"]) * u)[:3]) + (255,)
                d.line([bx + x, by, bx + x, by + 11], fill=c)
            d.text((bx, by - 34), sc["title"], font=font(13, True), fill=(140, 143, 150, 255))
            d.text((bx, by - 18), sc["note"], font=font(12), fill=(140, 143, 150, 255))
            ends = (f"-{sc['vmax']:.2f}", f"+{sc['vmax']:.2f}") if sc["diverging"] else (f"{sc['thr']:.2f}", f"{sc['vmax']:.2f}")
            d.text((bx, by + 15), ends[0], font=font(13), fill=(190, 193, 200, 255))
            if sc["diverging"]:
                d.text((bx + bw / 2 - 4, by + 15), "0", font=font(13), fill=(190, 193, 200, 255))
            tw = d.textlength(ends[1], font=font(13))
            d.text((bx + bw - tw, by + 15), ends[1], font=font(13), fill=(190, 193, 200, 255))
        if anchors and r == anchor_row:                       # structure names under the structures, in their curve colours
            fl = font(15, True)
            for name, pts in anchors.items():
                col = TC_SERIES[name][1] + (255,)
                for x, yy in pts:
                    w = d.textlength(name, font=fl)
                    d.text((x - w / 2, y + 304), name, font=fl, fill=col)
    # colorbar (right side panel)
    from matplotlib import colormaps
    x0, x1, y0, y1 = FILM_X + FILM_W + 28, W - 28, STRIP_H + 340, STRIP_H + 362
    if seq:                                                   # sequential bar: threshold..vmax, labelled
        cm = colormaps[seq["cmap"]]
        for x in range(int(x0), int(x1)):
            c = tuple(int(255 * v) for v in cm(seq["lo"] + (1 - seq["lo"]) * (x - x0) / (x1 - x0))[:3]) + (255,)
            d.line([x, y0, x, y1], fill=c)
        ff = font(14)
        d.text((x0, y1 + 6), f"{seq['thr']:.2f}", font=ff, fill=(190, 193, 200, 255))
        w = d.textlength(f"{vmax:.2f}", font=ff)
        d.text((x1 - w, y1 + 6), f"{vmax:.2f}", font=ff, fill=(190, 193, 200, 255))
        d.text((x0, y0 - 44), seq["title"], font=font(14, True), fill=(140, 143, 150, 255))
        d.text((x0, y0 - 24), seq["subtitle"], font=font(13), fill=(140, 143, 150, 255))
        img.save(path)
        return
    cm = colormaps["RdBu_r"]
    for x in range(int(x0), int(x1)):
        c = tuple(int(255 * v) for v in cm((x - x0) / (x1 - x0))[:3]) + (255,)
        d.line([x, y0, x, y1], fill=c)
    ff = font(14)
    u = "%" if units.startswith("%") else ""
    d.text((x0, y1 + 6), f"-{vmax:.2f}{u}", font=ff, fill=(190, 193, 200, 255))
    w = d.textlength("0", font=ff)
    d.text(((x0 + x1) / 2 - w / 2, y1 + 6), "0", font=ff, fill=(190, 193, 200, 255))
    w = d.textlength(f"+{vmax:.2f}{u}", font=ff)
    d.text((x1 - w, y1 + 6), f"+{vmax:.2f}{u}", font=ff, fill=(190, 193, 200, 255))
    title = ("ACTIVITY (% signal change)" if units == "%" else "ACTIVITY (% vs. whole-brain mean)") if units.startswith("%") else "ACTIVITY (mean z across viewers)"
    d.text((x0, y0 - 24), title, font=font(14, True), fill=(140, 143, 150, 255))
    img.save(path)


# ----------------------------------------------------------------------------------------------
def run(cmd):
    print("$", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames-dir", type=Path, default=DATA_DIR / "brain_frames")
    ap.add_argument("--frames-dir2", type=Path, default=None,
                    help="optional second brain row (e.g. pial-surface frames rendered with the same fps/data)")
    ap.add_argument("--row-labels", nargs="*", default=None, help="captions for the brain rows, e.g. 'inflated surface' 'pial surface'")
    ap.add_argument("--frames-dir3", type=Path, default=None,
                    help="optional third brain row (e.g. the hippocampus/amygdala frames from oss_render_subcortical_frames.py)")
    ap.add_argument("--row-notes", nargs="*", default=None,
                    help="one caption per brain row ('' = none); a row with a caption gets its own small colour scale "
                         "(from that row's render_params.txt) in its top-left corner")
    ap.add_argument("--params-dir", type=Path, default=None,
                    help="which row's render_params.txt sets the main colour bar / units (default: the first row)")
    ap.add_argument("--row-titles", nargs="*", default=None, help="title above each row's own colour scale")
    ap.add_argument("--film", type=Path, default=FILM)
    ap.add_argument("--events", type=Path, default=EVENTS)
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "movie")
    ap.add_argument("--n-subjects", type=int, default=26)
    ap.add_argument("--out-fps", type=int, default=24)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--pad", type=int, default=60, help="px of background-colour margin added around the whole frame (even number; 0=none)")
    ap.add_argument("--name-suffix", default="", help="e.g. _PSC -> OneSmallStep_brain_activity_PSC.mp4")
    ap.add_argument("--skip-final", action="store_true", help="only make brain_only.mp4")
    ap.add_argument("--timecourse", type=Path, default=None,
                    help="TSV from oss_isps_timecourse.py: adds a graph of regional mean ISPS under the event timeline")
    ap.add_argument("--tc-regions", nargs="+", default=["cortex", "visual", "auditory", "dprecuneus", "vprecuneus"],
                    help="which regions from --timecourse to plot (also available: mpfc pmc)")
    ap.add_argument("--region-map", type=Path, default=None,
                    help="PNG from oss_isps_roi_map.py, shown under the time-course graph")
    ap.add_argument("--cbar-title", default="INTER-SUBJECT PHASE SYNCHRONY (ISPS)", help="sequential colour bar title")
    ap.add_argument("--cbar-subtitle", default="0.04-0.07 Hz; chance ~0.18, grey = n.s.", help="sequential colour bar second line")
    ap.add_argument("--emotion", type=Path, default=None,
                    help="TSV from oss_emotion_labels.py: adds a stacked panel of viewers' emotion ratings")
    args = ap.parse_args()

    global STRIP_H, H, FILM_Y, LOW_H, TC_Y0, TC_Y1, MAP_Y
    emo = None
    if args.emotion:
        emo = load_emotion(args.emotion)
        TC_Y0, TC_Y1, MAP_Y = TC_Y0 + EMO_SHIFT, TC_Y1 + EMO_SHIFT, MAP_Y + EMO_SHIFT
        LOW_H = EMO_Y1 + 10
    tc = None
    if args.timecourse:
        tc = load_timecourse(args.timecourse, args.tc_regions, args.region_map)
        LOW_H = (MAP_Y + MAP_H if tc["map"] is not None else TC_Y1) + 8
        LOW_H += LOW_H % 2                                    # yuv420p needs even dimensions
    row_dirs = [args.frames_dir] + [d for d in (args.frames_dir2, args.frames_dir3) if d]
    nrows = len(row_dirs)
    STRIP_H = ROW_H * nrows
    H = STRIP_H + LOW_H
    FILM_Y = STRIP_H + 12
    row_labels = args.row_labels or [""] * nrows
    params = dict(l.split("=", 1) for l in ((args.params_dir or args.frames_dir) / "render_params.txt").read_text().split())
    fps = float(params["fps"])
    vmax = float(params["vmax"])
    units = params.get("units", "z")
    n_frames = len(list(args.frames_dir.glob("frame_*.png")))
    if any(len(list(d.glob("frame_*.png"))) != n_frames for d in row_dirs[1:]):
        sys.exit("the two brain rows have different numbers of frames (render them with the same --fps/--lag)")
    dur = n_frames / fps
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{n_frames} brain frames @ {fps} fps = {dur:.1f}s ; lag={params['lag']}")

    # (c) stitch brain frames
    brain_mp4 = args.out_dir / f"brain_only{args.name_suffix}.mp4"
    run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(args.frames_dir / "frame_%06d.png"),
         "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(brain_mp4)])
    for r, d in enumerate(row_dirs[1:], start=2):
        run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(d / "frame_%06d.png"),
             "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(args.out_dir / f"brain_only{args.name_suffix}_row{r}.mp4")])
    if args.skip_final:
        return

    # (e) lower panel video: event timeline + text, 24 fps
    parts, events = parse_events(args.events)
    brain_end = dur
    if tc:
        tc["time_s"] = tc["time_s"] - float(params["lag"])      # cleaned-volume clock -> film clock
    bright, dim = build_timeline_layers(parts, events, brain_end, tc, emo)
    fonts = dict(small=font(15), small_b=font(15, True), med=font(24), med_b=font(26, True), big_b=font(30, True),
                 body=font(18), clock=font(60, True))
    lower_mp4 = args.out_dir / f"lower_panel{args.name_suffix}.mp4"
    n_low = int(np.ceil(dur * args.out_fps))
    enc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{LOW_H}", "-r", str(args.out_fps), "-i", "-",
                            "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(lower_mp4)],
                           stdin=subprocess.PIPE)
    for k in range(n_low):
        enc.stdin.write(draw_dynamic(k / args.out_fps, bright, dim, parts, events, fonts, vmax, args.n_subjects, units, tc, emo).tobytes())
        if k % 1000 == 0:
            print(f"  timeline frame {k}/{n_low}", flush=True)
    enc.stdin.close()
    enc.wait()

    overlay_png = args.out_dir / f"static_overlay{args.name_suffix}.png"
    seq = None
    if params.get("sequential") == "1":
        seq = dict(cmap=params["cmap"], lo=float(params.get("cmap_lo", 0)), thr=float(params["thr"]),
                   title=args.cbar_title, subtitle=args.cbar_subtitle)
    anchors = None
    if args.frames_dir3 and (args.frames_dir3 / "labels.json").exists():
        anchors = json.loads((args.frames_dir3 / "labels.json").read_text())
    row_scales = {}
    for r, note in enumerate(args.row_notes or []):
        if note:
            p_r = dict(l.split("=", 1) for l in (row_dirs[r] / "render_params.txt").read_text().split())
            seqr = p_r.get("sequential") == "1"
            title = (args.row_titles[r] if args.row_titles and r < len(args.row_titles) else "colour scale (this row)")
            row_scales[r] = dict(cmap=p_r["cmap"], lo=float(p_r.get("cmap_lo", 0)) if seqr else 0.0, thr=float(p_r["thr"]),
                                 vmax=float(p_r["vmax"]), note=note, title=title, diverging=not seqr)
    static_overlay(vmax, args.n_subjects, overlay_png, units, row_labels, seq, anchors, 2, row_scales)

    # (d) final: brain strip over lower panel, film on top of the hole, static labels over all
    final = args.out_dir / f"OneSmallStep_brain_activity{args.name_suffix}.mp4"
    inputs = ["-framerate", str(fps), "-i", str(args.frames_dir / "frame_%06d.png")]
    for d in row_dirs[1:]:
        inputs += ["-framerate", str(fps), "-i", str(d / "frame_%06d.png")]
    k = nrows                                   # index of the lower-panel input
    inputs += ["-i", str(lower_mp4), "-i", str(args.film), "-loop", "1", "-i", str(overlay_png)]
    rows = "".join(f"[{i}:v]fps={args.out_fps}[b{i}];" for i in range(nrows))
    stack = "".join(f"[b{i}]" for i in range(nrows)) + f"[{k}:v]vstack=inputs={nrows + 1}[s];"
    fc = (rows + stack + f"[{k + 1}:v]scale={FILM_W}:{FILM_H}:flags=lanczos,setsar=1[f];"
          f"[s][f]overlay={FILM_X}:{FILM_Y}[sf];[sf][{k + 2}:v]overlay=0:0:format=auto[v0];"
          f"[v0]pad={W + 2 * args.pad}:{H + 2 * args.pad}:{args.pad}:{args.pad}:color=0x{BG[0]:02x}{BG[1]:02x}{BG[2]:02x}[v]")
    run([FFMPEG, "-y", "-loglevel", "error", "-stats", *inputs,
         "-filter_complex", fc, "-map", "[v]", "-map", f"{k + 1}:a:0",
         "-t", f"{dur:.3f}", "-c:v", "libx264", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "160k", "-r", str(args.out_fps), str(final)])
    print(f"\nDone: {final}")


if __name__ == "__main__":
    main()
