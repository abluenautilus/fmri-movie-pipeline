# CLAUDE.md — guide for an agent working in this repo

Pipeline that turns fMRIPrep output from a group watching one film into a movie: film + group brain response
(ISPS or seed connectivity) on cortical surfaces, hippocampus/amygdala meshes, event timeline, emotion ratings and
region time courses. Built for the short film "One Small Step" (hence `oss_*`, `task-onesmallstep`).
Read `README.md` first for the run order; this file holds what the README does not: conventions, why settings are what
they are, and traps. Start with `python3 oss_check_setup.py --data` to see what exists on this machine.

## Map of the code

```
oss_config.py            all machine paths (env vars or git-ignored oss_config_local.py). Never hard-code paths elsewhere.
oss_clean_confounds.py   fMRIPrep MNI bold -> <D>/sub-*_task-*_desc-clean_bold.nii.gz (+ clean_manifest.tsv)
oss_average.py           -> group ..._desc-mean_bold / desc-nsubjects_mask
oss_sync_check.py        film<->BOLD delay estimate; writes <D>/sync/ (figure, per-subject offsets)
oss_isps.py              ISPS volume ..._desc-<tag>_bold, ..._desc-<tag>null_bold, ..._desc-nsubjects<tag>_mask, json
oss_isps_timecourse.py   region means + permutation null -> isps_timecourse[_<tag>].tsv; defines REGIONS, region_voxels()
oss_sbc.py               sliding-window seed connectivity ..._desc-<tag>sbc_bold (+ ...sbcNull_bold, json)
oss_subcortical.py       hippocampus/amygdala masks in 2009c space (atlas warp done once with ANTs) -> <D>/subcortical/
oss_emotion_labels.py    ratings .xlsx -> emotion_proportions.tsv (film time)
oss_render_brain_frames.py        volume -> fsaverage6 surface (cached in <D>/surface_cache) -> PNG frames, 4 panes
oss_render_subcortical_frames.py  3-D hippocampus/amygdala meshes -> PNG frames, 4 panes
oss_compose_movie.py     frames + film + timeline + emotion + time-course graph -> mp4 (ffmpeg)
oss_isps_roi_map.py      draws the regions on the surface (optional figure)
```

Imports go one way: compose/render scripts import constants from `oss_isps*`, `oss_subcortical`. `oss_isps.py` exports
`smooth_subject`, `unit_phasor`, `DEFAULT_DIR`, `SPACE`; keep it import-light.

## Conventions you must keep

* **Everything is in one flat data folder `<D>` (`OSS_DATA_DIR`)**; `--in-dir`/`--out-dir` default to it.
* **1 volume = 1 s (TR 1 s)** in the analysis scripts; 24 fps video, brain frames at 10 fps (cubic-spline interpolation).
* **Clocks.** Cleaning trims 12 volumes at the start and 6 at the end, so cleaned volume `k` is raw volume `k+12`.
  The movie originally assumed that cleaned volume `k` answers film second `k` (6 s blank before the film + ~6 s
  haemodynamic delay). `oss_sync_check.py` measured the true total shift at ~10 s, so renders use `--lag -2`:
  the frame at film time `t` shows cleaned volume `t-2` (first 2 s blank). The time-course `.tsv` stays on the
  *cleaned-volume clock*; `oss_compose_movie.py` reads `lag` from the frames' `render_params.txt` and shifts the curves to
  film time itself. Do not add another HRF lag on top. Never mix a `--lag 0` frame folder with a `--lag -2` one in the same
  movie.
* **`--tag`** names ISPS / connectivity outputs (`desc-<tag>...`). Use a new tag for every variant so nothing is overwritten
  (e.g. `ISPS` unsmoothed, `ISPS6mm` smoothed). Downstream scripts take the tag (`oss_isps_timecourse.py --tag`) or the
  file path (render `--mean/--nsubj`, subcortical `--isps/--nsubj`). The surface cache key includes the file's
  `desc-` name, so a new tag re-projects automatically.
* **Late-starting scans** are handled with `oss_isps.py --shift SUB=N` (cleaned volume k of that subject is placed at
  k+N on the group clock). The shifts are stored in the ISPS json and reused by `oss_isps_timecourse.py` and `oss_sbc.py`;
  always run the three with matching inputs. A subject whose seed or region has <50 % coverage is skipped in `oss_sbc.py`.
  `oss_sbc.py` currently reads the *untagged* `desc-ISPS` json and `nsubjectsISPS` mask (for shifts and coverage), so run
  `oss_isps.py` with the default tag once before it; it does not use smoothed data.
* **Short runs** are assumed to be missing volumes at the END.
* **Grey means "not distinguishable from shuffled data"**; colour thresholds come from circular-shift nulls
  (ISPS 0.30 on cortex ≈ below the shuffled 95th percentile ~0.35 per voxel in this study but kept consistent across
  movies; hippocampus/amygdala 0.25 unsmoothed / 0.28 for 6 mm-smoothed data; connectivity |r| < 0.06 ≈ shuffled 99th pct).
  If you change smoothing, window or N, recompute the null before choosing a threshold. Chance ISPS ≈ sqrt(pi)/(2 sqrt(N)).
* Smoothing: per-subject smoothing (`oss_isps.py --smooth-fwhm`) is done inside each subject's coverage, normalised by the
  smoothed coverage. `oss_render_brain_frames.py` ALSO smooths 6 mm by default when projecting to the surface; pass
  `--smooth-fwhm 0` when the input was already smoothed, or the data are smoothed twice.
* Connectivity (`oss_sbc.py`): global signal regressed (use `--no-gsr` to disable), 41-volume Hann window (`--half 20`), Fisher z
  group mean, null = seed circularly shifted per subject. The first and last 20 s have no map. Render with a diverging map
  (`--cmap RdBu_r`, no `--sequential`).

## Decisions behind the numbers (so you do not "fix" them)

* ISPS band 0.04-0.07 Hz (Glerean et al. 2012), Butterworth order 3, last 3 volumes dropped (Hilbert edge).
* Hippocampus/amygdala use the Harvard-Oxford template atlas (prob ≥ 50 %) warped to MNI152NLin2009cAsym, not per-subject
  segmentations; values are Gaussian-weighted (σ 2.5 mm) onto mesh vertices. These structures sit near chance in this study.
* Dorsal precuneus = Glasser area PCV, ventral precuneus = v23ab (HCP-MMP1 annotations on fsaverage, projected to the
  volume with the cortical ribbon).
* Voxel coverage rule: a voxel is shown only if ≥13 subjects cover it (`--min-subjects`).

## Gotchas seen before

* `oss_compose_movie.py` fails if the frame folders have different frame counts (e.g. a render still running).
* Layout is pixel-based: panel positions are constants at the top of `oss_compose_movie.py` (`EMO_Y0/Y1`, `ROW_EVENTS`, ...).
  Text that is too long runs off the panel (the colour-bar subtitle once did) — check one frame:
  `ffmpeg -ss 200 -i movie.mp4 -frames:v 1 check.png` and look at it before sending a movie.
* `--row-notes`, `--row-titles` and `--row-labels` take one string per brain row (use `""` to skip a row). A row whose
  render_params has `sequential != 1` gets a diverging colour bar.
* `--region-map` is optional; leave it off unless you want the ROI picture in the movie.
* New thresholds change `render_params.txt` in the frame folder; the compose script reads colour limits from there.
* The `.venv` must have pyvista with off-screen rendering working; render scripts use multiprocessing (`--workers`).

## Verifying a change

1. `python3 -m py_compile oss_*.py`
2. `python3 oss_check_setup.py --data`
3. Render 3 frames (`--frames 0 1000 2000 --out-dir /tmp/test_frames`), open the PNGs.
4. For analysis changes, compare to the previous output: `oss_isps_timecourse.py` prints
   `max |recomputed - saved ISPS volume| (cortex)`, which must be ~0.
5. Look at one composed frame before sending a movie.

Do not commit data, frames or movies (`.gitignore` whitelists only code and docs). Never put participant IDs or
machine paths in committed files; put local paths in `oss_config_local.py`.
