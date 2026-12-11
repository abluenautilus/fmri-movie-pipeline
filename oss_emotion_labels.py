#!/usr/bin/env python3
"""
Turn the viewers' second-by-second emotion labels into proportions over time.

Input: an .xlsx with one column per rater (title row, header row of rater IDs, then one label per second):
P = positive, N = negative, M = mixed, X = (taken to mean) no label.

Row 1 of the labels is taken to be film second 0 (--offset moves it, in seconds).

Writes emotion_proportions.tsv: time_s (film time), P, N, M, X (proportions of raters, sum to 1), n_raters.

Example:  .venv-oss/bin/python oss_emotion_labels.py ~/Desktop/Label_Aggregate.xlsx
"""
import argparse
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from oss_isps import DEFAULT_DIR

LABELS = ("P", "N", "M", "X")
M_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def first_sheet_cells(path):
    """{(row, col): text} of the first worksheet, using only the standard library."""
    z = zipfile.ZipFile(path)
    strings = []
    if "xl/sharedStrings.xml" in z.namelist():
        strings = ["".join(t.text or "" for t in si.iter(M_NS + "t"))
                   for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(M_NS + "si")]
    sheet = sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/[^/]+\.xml", n))[0]
    cells = {}
    for c in ET.fromstring(z.read(sheet)).iter(M_NS + "c"):
        v = c.find(M_NS + "v")
        if c.get("t") == "inlineStr":
            val = "".join(t.text or "" for t in c.iter(M_NS + "t"))
        elif v is None:
            continue
        else:
            val = strings[int(v.text)] if c.get("t") == "s" else v.text
        letters, row = re.fullmatch(r"([A-Z]+)(\d+)", c.get("r")).groups()
        col = 0
        for ch in letters:
            col = col * 26 + ord(ch) - 64
        cells[int(row) - 1, col - 1] = val.strip()
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xlsx", type=Path)
    ap.add_argument("--offset", type=float, default=0.0, help="film time (s) of the first label row")
    ap.add_argument("--out", type=Path, default=DEFAULT_DIR / "emotion_proportions.tsv")
    args = ap.parse_args()

    cells = first_sheet_cells(args.xlsx)
    n_rows = max(r for r, _ in cells) + 1
    n_cols = max(c for _, c in cells) + 1
    header = next(r for r in range(n_rows) if sum((r, c) in cells for c in range(n_cols)) == n_cols)
    raters = [cells[header, c] for c in range(n_cols)]
    L = np.array([[cells.get((r, c), "").upper() for c in range(n_cols)] for r in range(header + 1, n_rows)])
    odd = sorted(set(L.ravel()) - set(LABELS))
    if odd:
        raise SystemExit(f"unexpected labels (or empty cells): {odd}")
    props = np.column_stack([(L == k).mean(axis=1) for k in LABELS])
    t = args.offset + np.arange(len(L))
    np.savetxt(args.out, np.column_stack([t, props, np.full(len(L), len(raters))]), delimiter="\t", comments="",
               header="\t".join(("time_s",) + LABELS + ("n_raters",)), fmt=["%g"] + ["%.4f"] * 4 + ["%d"])
    print(f"{len(raters)} raters x {len(L)} s: {', '.join(raters)}")
    print("overall: " + ", ".join(f"{k} {v:.2f}" for k, v in zip(LABELS, props.mean(axis=0))))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
