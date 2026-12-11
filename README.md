# Group fMRI movies from naturalistic viewing

Scripts that turn fMRIPrep'd data from a group of people watching the same film into a movie that plays the film
next to the group's brain response: cortical surfaces (inflated and pial), hippocampus and amygdala, an event
timeline, viewer emotion ratings and region time courses.

It was built for one film ("One Small Step", 26 viewers) and the scripts keep that name (`oss_*`, `task-onesmallstep`).
Steps 1-6 work on any fMRIPrep output in MNI152NLin2009cAsym space once the task name is changed (see
[Using other data](#using-other-data)); the movie composer (step 7) also needs a film file and an event table.

## What it computes

| Measure | Script | Idea |
|---|---|---|
| Group mean response | `oss_average.py` | voxelwise mean of cleaned time series across viewers |
| **ISPS** (inter-subject phase synchrony) | `oss_isps.py` | band-pass 0.04-0.07 Hz, Hilbert phase, `abs(mean unit phasor)` across viewers at every time point (Glerean et al. 2012). Optional per-subject smoothing, per-subject time offsets, circular-shift null |
| Region time courses + significance | `oss_isps_timecourse.py` | mean ISPS in Glasser (HCP-MMP1) areas, visual / auditory cortex, hippocampus, amygdala, with a 1000-permutation circular-shift null (pointwise 95 % and max-statistic FWE 95 %) |
| **Seed-based connectivity over time** | `oss_sbc.py` | Hann-tapered 41 s sliding-window correlation of a seed region with every voxel, Fisher-z averaged across viewers, shuffled-seed null |
| Film-to-BOLD alignment | `oss_sync_check.py` | estimates the total delay between film and BOLD from the soundtrack envelope and picture change (auditory / visual cortex) and finds viewers whose scan is offset |
| Hippocampus / amygdala masks | `oss_subcortical.py` | Harvard-Oxford atlas warped to MNI152NLin2009cAsym |
| Emotion ratings | `oss_emotion_labels.py` | per-second P/N/M labels from a spreadsheet to proportions over time |

## Requirements

Python 3.10+ (`pip install -r requirements.txt`), `ffmpeg`, FreeSurfer's `fsaverage6` (+ `HCP-MMP1` annotation files in
`<data>/atlas/`), FSL (atlas only) and ANTs (one-off atlas warp, `oss_subcortical.py`).

Paths live in `oss_config.py`; set environment variables (`OSS_DATA_DIR`, `OSS_FMRIPREP_DIR`, `OSS_FILM`, `OSS_EVENTS`,
`FREESURFER_SUBJECTS`, `FSLDIR`, `ANTS_BIN`, `OSS_T1_TEMPLATE`) or create a git-ignored `oss_config_local.py` that assigns
them.

## Pipeline (run in this order; `D` is your data folder)

```bash
# 1. regress out motion / CompCor / spikes from fMRIPrep output -> <D>/sub-*_desc-clean_bold.nii.gz
python3 oss_clean_confounds.py

# 2. group mean + coverage map (leave out anyone you must)
python3 oss_average.py --exclude sub-01 sub-02

# 3. check the film<->BOLD delay (default assumes 12 s: 12 volumes trimmed in step 1 + HRF); writes <D>/sync/
python3 oss_sync_check.py

# 4. ISPS. --shift places a viewer whose scan started later on the group clock; --smooth-fwhm smooths each viewer first
python3 oss_isps.py --smooth-fwhm 6 --tag ISPS6mm --shift sub-03=6
python3 oss_isps_timecourse.py --tag ISPS6mm          # region curves + null -> isps_timecourse_ISPS6mm.tsv

# 5. (optional) seed connectivity; seed = a region key from oss_isps_timecourse.REGIONS
python3 oss_sbc.py --seed dprecuneus --tag PCV

# 6. render frames. --lag -2: film second t shows brain volume t-2 (use the delay from step 3).
S=group_task-onesmallstep_space-MNI152NLin2009cAsym
python3 oss_render_brain_frames.py --mean "$D/${S}_desc-ISPS6mm_bold.nii.gz" --nsubj "$D/${S}_desc-nsubjectsISPS6mm_mask.nii.gz" \
    --cmap inferno --sequential --vmax 0.6 --thr-frac 0.5 --units isps --lag -2 \
    --smooth-fwhm 0 --out-dir "$D/frames_inflated"      # --smooth-fwhm 0: the data were already smoothed in step 4
python3 oss_render_brain_frames.py --mean "$D/${S}_desc-ISPS6mm_bold.nii.gz" --nsubj "$D/${S}_desc-nsubjectsISPS6mm_mask.nii.gz" \
    --surface pial --zoom-out 1.1 --shift-down 0.06 --cmap inferno --sequential --vmax 0.6 --thr-frac 0.5 --units isps \
    --lag -2 --smooth-fwhm 0 --out-dir "$D/frames_pial"
python3 oss_render_subcortical_frames.py --isps "$D/${S}_desc-ISPS6mm_bold.nii.gz" --nsubj "$D/${S}_desc-nsubjectsISPS6mm_mask.nii.gz" \
    --lag -2 --vmax 0.5 --thr-frac 0.56 --out-dir "$D/frames_subcortical"     # grey below 0.28 (= 0.56 x 0.5)

# 7. emotion ratings and the movie (three brain rows: inflated, pial, hippocampus+amygdala)
python3 oss_emotion_labels.py ratings.xlsx
python3 oss_compose_movie.py --frames-dir "$D/frames_inflated" --frames-dir2 "$D/frames_pial" --frames-dir3 "$D/frames_subcortical" \
    --params-dir "$D/frames_inflated" --row-labels "inflated surface" "pial surface" "hippocampus + amygdala" \
    --row-notes "" "" "grey < 0.28 (95th pct of shuffled data)" --row-titles "" "" "ISPS colour scale (this row)" \
    --timecourse "$D/isps_timecourse_ISPS6mm.tsv" --tc-regions cortex visual auditory dprecuneus vprecuneus hippocampus amygdala \
    --emotion "$D/emotion_proportions.tsv" --cbar-subtitle "6 mm smoothed · chance ≈ 0.18 · grey < 0.30" \
    --name-suffix _ISPS6mm

# Variant: connectivity on top (render with a diverging map, one colour scale per row)
python3 oss_render_brain_frames.py --mean "$D/${S}_desc-PCVsbc_bold.nii.gz" --nsubj "$D/${S}_desc-nsubjectsISPS6mm_mask.nii.gz" \
    --surface pial --zoom-out 1.1 --shift-down 0.06 --cmap RdBu_r --vmax 0.40 --thr-frac 0.15 --units r --lag -2 \
    --out-dir "$D/frames_pcv_pial"                      # grey below |r| 0.06
python3 oss_compose_movie.py --frames-dir "$D/frames_pcv_pial" --frames-dir2 "$D/frames_pial" --frames-dir3 "$D/frames_subcortical" \
    --params-dir "$D/frames_pial" --row-labels "PCV connectivity" "ISPS · pial surface" "hippocampus + amygdala" \
    --row-notes "grey: |r| < 0.06 (shuffled 99th pct)" "" "grey < 0.28 (95th pct of shuffled data)" \
    --row-titles "PCV seed r · 41 s sliding window" "" "ISPS colour scale (this row)" \
    --timecourse "$D/isps_timecourse_ISPS6mm.tsv" --tc-regions cortex visual auditory dprecuneus vprecuneus hippocampus amygdala \
    --emotion "$D/emotion_proportions.tsv" --name-suffix _PCV_ISPS
```

Check your setup first with `python3 oss_check_setup.py --data`. Every script has `--help` and a docstring that explains its method.
Agents: read `CLAUDE.md` too (conventions, clocks, thresholds, gotchas). Run the render scripts with `--frames 0 1000`
first to look at a few frames before rendering all of them.

## Choices worth knowing about

* **Thresholds are set from nulls, not by eye.** Grey means "not distinguishable from shuffled data" (ISPS: shuffled
  95th percentile; connectivity: |r| below the shuffled-seed 99th percentile). Smoothing changes the null for
  small structures, so re-check the hippocampus/amygdala cutoff after changing the smoothing.
* **Chance ISPS is about 0.18 for 26 viewers** (`sqrt(pi) / (2 sqrt(N))`); it depends on N.
* The movie shows the BOLD response `lag` seconds earlier than the film frame, to compensate for the scan delay + HRF.
* Hippocampus and amygdala come from a template atlas (not per-subject segmentations), so they are approximate.

## Using other data

Hard-coded for the original study and the places to change for a new film:

* The task name `onesmallstep` is in file-name patterns in most scripts (`grep -n onesmallstep *.py`). Replacing it
  with a `--task` option is the first thing to do.
* `oss_clean_confounds.py` trims 12 volumes at the start and 6 at the end (`--trim-start / --trim-end`) and assumes TR = 1 s; `oss_isps.py`
  has `--tr`. `oss_sbc.py` and the time-course script assume 1 volume = 1 s.
* The event table read by `oss_compose_movie.py` follows `examples/events_format_example.txt`.
* Layout constants (panel heights, colours) are at the top of `oss_compose_movie.py`.
