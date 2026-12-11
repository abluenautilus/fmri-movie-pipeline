#!/usr/bin/env python3
"""
Check that this machine is set up to run the pipeline: Python packages, external programs, and the folders and files named
in oss_config.py. Prints OK / MISSING per item and exits non-zero if something needed is missing.

  python3 oss_check_setup.py            # everything
  python3 oss_check_setup.py --data     # also look inside the data folder for the outputs each step expects
"""
import argparse
import importlib
import shutil
import sys

import oss_config as c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", action="store_true", help="also report which pipeline outputs exist in OSS_DATA_DIR")
    args = ap.parse_args()
    bad = 0

    def report(ok, what, note=""):
        nonlocal bad
        print(f"  {'OK     ' if ok else 'MISSING'}  {what}" + (f"   ({note})" if note and not ok else ""))
        bad += (not ok)

    print("Python packages")
    for mod in ("numpy", "scipy", "nibabel", "matplotlib", "PIL", "pyvista", "pandas"):
        try:
            importlib.import_module(mod)
            report(True, mod)
        except ImportError:
            report(False, mod, "pandas is only needed by oss_clean_confounds.py" if mod == "pandas" else "pip install -r requirements.txt")
    print("Programs")
    report(shutil.which("ffmpeg") is not None, "ffmpeg", "needed to build videos")
    report((c.ANTS_BIN / "antsApplyTransforms").exists(), f"ANTs  {c.ANTS_BIN}", "only for oss_subcortical.py; set ANTS_BIN")
    report((c.FSLDIR / "data/atlases/HarvardOxford").exists(), f"FSL Harvard-Oxford atlas  {c.FSLDIR}", "only for oss_subcortical.py; set FSLDIR")
    print("Folders and files (oss_config.py)")
    report((c.FS_SUBJECTS / "fsaverage6/surf/lh.pial").exists(), f"fsaverage6  {c.FS_SUBJECTS}", "set FREESURFER_SUBJECTS")
    report(c.DATA_DIR.is_dir(), f"data folder  {c.DATA_DIR}", "set OSS_DATA_DIR")
    report((c.DATA_DIR / "atlas/lh.HCP-MMP1.annot").exists(), "HCP-MMP1 annotations in <data>/atlas/", "needed for region time courses")
    report(c.FILM.exists(), f"film  {c.FILM}", "set OSS_FILM; needed to compose the movie")
    report(c.EVENTS.exists(), f"event table  {c.EVENTS}", "set OSS_EVENTS; format: examples/events_format_example.txt")
    report(c.T1_2009C.exists(), f"MNI152NLin2009cAsym T1w template  {c.T1_2009C}", "only for oss_subcortical.py")
    if args.data and c.DATA_DIR.is_dir():
        print("Pipeline outputs in the data folder")
        d, sp = c.DATA_DIR, "MNI152NLin2009cAsym"
        n_clean = len(list(d.glob("sub-*_desc-clean_bold.nii.gz")))
        print(f"  {n_clean} cleaned subjects (oss_clean_confounds.py)")
        for name, pat in (("group mean (oss_average.py)", f"group_*_space-{sp}_desc-mean_bold.nii.gz"),
                          ("ISPS volumes (oss_isps.py)", f"group_*_space-{sp}_desc-ISPS*_bold.nii.gz"),
                          ("connectivity volumes (oss_sbc.py)", f"group_*_space-{sp}_desc-*sbc_bold.nii.gz"),
                          ("region time courses (oss_isps_timecourse.py)", "isps_timecourse*.tsv"),
                          ("emotion proportions (oss_emotion_labels.py)", "emotion_proportions.tsv"),
                          ("rendered frame folders", "*/frame_000000.png"),
                          ("movies", "movie/*.mp4")):
            print(f"  {len(list(d.glob(pat))):3d}  {name}")
    print("\nAll good." if not bad else f"\n{bad} item(s) missing (see notes above; some are only needed for one step).")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
