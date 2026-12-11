"""
Machine-specific locations, in one place. Set an environment variable to override any default, e.g.

    export OSS_DATA_DIR=~/fMRI/mystudy
    export OSS_FILM=~/stimuli/my_movie.mp4

OSS_DATA_DIR       working folder: cleaned subject data, group volumes, frames, movies, caches (default ~/fMRI/onesmallstep)
OSS_FMRIPREP_DIR   fMRIPrep derivatives folder read by oss_clean_confounds.py
OSS_FILM           the stimulus movie that is shown in (and sound-tracks) the composed movie
OSS_EVENTS         text file with the event segmentation shown under the film (see oss_compose_movie.py)
FREESURFER_SUBJECTS  folder containing fsaverage6 (default $SUBJECTS_DIR, else /Applications/freesurfer/7.3.2/subjects)
FSLDIR             FSL installation (Harvard-Oxford subcortical atlas)
ANTS_BIN           folder with the ANTs programs (antsRegistration, antsApplyTransforms)
OSS_T1_TEMPLATE    MNI152NLin2009cAsym 1 mm T1w template (oss_subcortical.py)
"""
import os
from pathlib import Path


def _p(name, default):
    return Path(os.environ.get(name, default)).expanduser()


DATA_DIR = _p("OSS_DATA_DIR", "~/fMRI/onesmallstep")
FMRIPREP_DIR = _p("OSS_FMRIPREP_DIR", "~/fMRI/fMRIPrep_Output")
FILM = _p("OSS_FILM", "~/fMRI/stimuli/OneSmallStep.mp4")
EVENTS = _p("OSS_EVENTS", "~/fMRI/one_small_step_events.txt")
FS_SUBJECTS = _p("FREESURFER_SUBJECTS", os.environ.get("SUBJECTS_DIR", "/Applications/freesurfer/7.3.2/subjects"))
FSLDIR = _p("FSLDIR", "~/fsl")
ANTS_BIN = _p("ANTS_BIN", "/usr/local/ANTs/bin")
T1_2009C = _p("OSS_T1_TEMPLATE", "~/fMRI/atlases/tpl-MNI152NLin2009cAsym_space-MNI_res-01_T1w.nii.gz")

# Optional per-machine overrides without environment variables: create oss_config_local.py (git-ignored) next to this
# file and assign any of the names above, e.g.  FILM = Path("/data/stim/movie.mp4")
try:
    from oss_config_local import *  # noqa: F401,F403
except ImportError:
    pass
