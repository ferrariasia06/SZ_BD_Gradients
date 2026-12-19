"""
rconfig.py
==========
Replication-cohort configuration. The ONLY file you edit.

Everything here is chosen to reproduce the UCLA pipeline as closely as the
HALFpipe derivatives allow. Where an exact match is impossible, the deviation
is named in a comment and must appear in the Supplementary Methods.

Run order
---------
    python 19_discover.py SYMONE      # build the file manifest, check the layout
    python 20_qc.py       SYMONE      # motion QC, UCLA rule
    python 21_connectivity.py SYMONE  # parcel timeseries -> 400x400 matrices
    python 22_gradients.py SYMONE     # gradients aligned to the UCLA HC reference
    # then 23_build_tables.py / 24_si_external.py / 25_refit.py
"""

from pathlib import Path

# ─────────────────────────────────────────────────────────────────────
# Cohorts  (EDIT THESE PATHS)
# ─────────────────────────────────────────────────────────────────────

def _machine_path(name, env_var, what):
    """
    Machine-specific path, read from an untracked local config.

    Resolution order:
      1. ``{module}.{name}`` in local_config.py / rlocal_config.py
      2. the ``{env}`` environment variable
      3. abort with instructions

    Copy the matching ``*.example`` file, drop the ``.example`` suffix and edit
    the paths. Neither file is tracked by git, so the repository stays free of
    machine-specific paths.
    """
    import os
    for mod in ("local_config", "rlocal_config"):
        try:
            m = __import__(mod)
        except ImportError:
            continue
        if hasattr(m, name):
            return Path(getattr(m, name)).expanduser()
    env = os.environ.get(env_var)
    if env:
        return Path(env).expanduser()
    raise SystemExit(
        f"\n{name} is not configured ({what}).\n"
        f"  Either: cp local_config.py.example local_config.py   and edit {name}\n"
        f"  Or:     set the environment variable {env_var}\n"
    )


NAS = _machine_path("NAS", "GRADIENTS_NAS_ROOT",
                    "the preprocessed-derivatives root for the replication cohorts")

COHORTS = {
    "SYMONE": {
        "derivatives": NAS / "symone_halfpipe" / "derivatives",
        "subject_list": NAS / "symone_halfpipe" / "subject-list.txt",
        # TR is read from each BOLD's JSON sidecar; this is only the fallback.
        "tr_fallback": None,
    },
    "TRANS": {
        "derivatives": NAS / "trans_halfpipe" / "derivatives",
        "subject_list": None,
        "tr_fallback": None,
    },
}

# ─────────────────────────────────────────────────────────────────────
# Sessions
# ─────────────────────────────────────────────────────────────────────
# SYMONE and the transdiagnostic sample are longitudinal (ses-T1 / ses-T2);
# UCLA is cross-sectional. Exactly one scan per subject enters the analysis.
#   "T1"    baseline for everyone  (default: matches UCLA's cross-sectional
#           design, and baseline is normally when the clinical battery is
#           most complete)
#   "T2"    follow-up for everyone
#   "first" whichever session exists, alphabetically
# A subject lacking the requested session falls back to the one they have
# when SESSION_FALLBACK is True; 19_discover.py lists every such subject, and
# the Methods must say how many were substituted.
SESSION_POLICY = "T1"
SESSION_FALLBACK = True

# Code stays here (it is the open-science repo). Outputs go to the NAS: a few
# hundred .mat files should not enter OneDrive sync, and the OneDrive path is
# long enough that nested cache paths blow past Windows' 260-character limit.
ROOT = Path(__file__).resolve().parent
OUT = _machine_path("OUT", "GRADIENTS_OUT_ROOT",
                    "where replication outputs are written")

# Where nilearn caches the downloaded Schaefer atlas. None = nilearn's own
# default (~/nilearn_data), which is short and already exists on this machine.
# Never put it under OUT or under the OneDrive tree: the atlas unpacks into a
# deeply nested hashed folder and Windows refuses paths over ~260 characters.
ATLAS_CACHE = None

# ─────────────────────────────────────────────────────────────────────
# UCLA reference material
# ─────────────────────────────────────────────────────────────────────
# First_round_reviews/, one level up from replication/
UCLA_PIPELINE = ROOT.parent

# 400 x 10 HC group reference written by 00_gradients.py. Individual gradients
# in the new cohorts are Procrustes-aligned to THIS, not to a reference
# re-estimated in the new cohort (decision, 14 Oct).
UCLA_HC_REFERENCE = UCLA_PIPELINE / "results" / "gradients_group_HC.csv"

# Project_gradients_UCLA, three levels above First_round_reviews.
UCLA_ROOT = UCLA_PIPELINE.parent.parent.parent
PLSC_CORE_PATH = (UCLA_ROOT / "Manuscript_analysis" / "ucla_pls" / "scripts"
                  / "plsc_core.py")
UCLA_DATA_DIR = UCLA_ROOT / "Manuscript_analysis" / "ucla_pls" / "data"

# Parcel order used by utils.load_networks(). The volumetric Schaefer atlas is
# checked against this file so a mismatched parcel order cannot slip through.
ATLAS_INFO = (UCLA_PIPELINE.parent.parent.parent / "Manuscript_analysis"
              / "Schaefer2018_400Parcels_7Networks_order_info.txt")

# Volumetric Schaefer 400 / 7 networks in the same MNI space as the HALFpipe
# output. None -> fetched with nilearn and cached under OUT/atlas.
# [DEVIATION] UCLA parcellated unsmoothed fsLR-32k surface timeseries with the
# CIFTI dlabel. These cohorts have no surface reconstruction (run_reconall was
# false), so parcellation happens in volumetric MNI. Report this.
ATLAS_NII = None
ATLAS_RESOLUTION_MM = 2

# ─────────────────────────────────────────────────────────────────────
# Motion QC — UCLA rule (config.py FD_THRESH / DVARS_THRESH / pads)
# ─────────────────────────────────────────────────────────────────────
FD_THRESH = 0.20              # mm. Physical units: transfers across pipelines.
CENSOR_PAD_BEFORE = 1
CENSOR_PAD_AFTER = 2
MAX_FLAGGED_FRACTION = 0.50   # Kebets exclusion rule
EXCLUDE_MEAN_FD = 0.30        # mm, the extra screen applied in this study

# FD at TR = 1.0 s is contaminated by respiration: breathing near 0.3 Hz is
# properly sampled and appears as apparent volume-to-volume head motion. UCLA
# at TR = 2.0 s has a Nyquist of 0.25 Hz, so the same oscillation never enters
# their FD. Comparing raw FD across the two is comparing different quantities.
#
#   "notch"    band-stop 0.31-0.43 Hz on the six realignment parameters before
#              recomputing FD (Fair et al. 2020, adult respiratory band).
#              Used only when the TR allows it (Nyquist > 0.43 Hz).
#   "lowpass"  low-pass the parameters at 0.20 Hz instead.
#   "none"     use the framewise_displacement column as fMRIPrep wrote it.
#
# Both raw and filtered FD are always reported. Which one the exclusion rule
# uses is FD_SOURCE.
FD_FILTER = "notch"
FD_NOTCH_BAND = (0.31, 0.43)
FD_LOWPASS_HZ = 0.20
FD_SOURCE = "filtered"        # "filtered" | "raw"

# Head radius (mm) converting rotations to surface displacement, Power et al.
FD_HEAD_RADIUS = 50.0

# A subject needs this much usable data after censoring for their connectivity
# estimate to be stable. Reported in the screen; not an automatic exclusion.
MIN_RETAINED_MINUTES = 5.0

# [DEVIATION, and it matters] UCLA used DVARS > 50. That is raw-intensity DVARS
# from the Kebets pipeline, where mean DVARS was 27.3 (range 17.1-42.3) — a
# scale that depends on how the BOLD data were intensity-normalised, so the
# number 50 is meaningless applied to fMRIPrep output. We use fMRIPrep's
# standardised DVARS instead, at the threshold HALFpipe's own spec already
# uses (regressors_dvars_th = 1.5).
#
# DVARS_CALIBRATE = True instead picks the std_dvars cut-off that flags the
# same fraction of volumes in this cohort's controls as UCLA's rule implies.
# Run both; the SI result should not depend on the choice.
DVARS_COLUMN = "std_dvars"
DVARS_THRESH = 1.5
DVARS_CALIBRATE = False

# ─────────────────────────────────────────────────────────────────────
# Timeseries processing
# ─────────────────────────────────────────────────────────────────────
# UCLA discarded the first four volumes. HALFpipe ran with dummy_scans = 0, so
# we drop them here. AROMA and the high-pass were fitted on the full run, so
# this is not identical to dropping them at source.
DROP_FIRST_VOLUMES = 4

# Nuisance regression applied to the PARCEL timeseries, on top of the
# ICA-AROMA denoising HALFpipe already performed.
#   UCLA:     6 motion + WM + ventricular + global signal + derivatives,
#             censoring with interpolation, band-pass 0.009-0.08 Hz
#   here:     WM + CSF + their derivatives, same censoring, same band-pass
# The 6 motion parameters are deliberately NOT re-added: ICA-AROMA has already
# removed motion-related components and regressing them again costs degrees of
# freedom without removing more motion. NUISANCE_MODEL = "ucla16" adds them
# back for the sensitivity analysis.
NUISANCE_MODEL = "aroma_2phys"        # "aroma_2phys" | "ucla16" | "none"
ADD_LINEAR_TREND = True

BANDPASS_LOW = 0.009                  # Hz, as UCLA
BANDPASS_HIGH = 0.08                  # Hz. HALFpipe applied a 125 s high-pass
                                      # (~0.008 Hz) but no low-pass.
BANDPASS_ORDER = 2

# UCLA interpolated flagged volumes (least-squares spectral estimation) before
# filtering. We interpolate linearly, filter, then drop the flagged volumes
# before correlating — the standard Power procedure.
# [DEVIATION] linear rather than Lomb-Scargle interpolation.
CENSOR_BEFORE_CORRELATION = True

# ─────────────────────────────────────────────────────────────────────
# Gradients — identical to config.py, do not change
# ─────────────────────────────────────────────────────────────────────
N_PARCELS = 400
GRADIENT_APPROACH = "dm"
INDIVIDUAL_APPROACH = "dm"
GRADIENT_KERNEL = "normalized_angle"
GRADIENT_SPARSITY = 0.9
N_COMPONENTS = 10
N_GRADIENTS_USED = 2
ALIGNMENT = "procrustes"
RANDOM_STATE = 0

# ─────────────────────────────────────────────────────────────────────
# Sanity targets taken from UCLA's own matrices
# ─────────────────────────────────────────────────────────────────────
# 187 subjects, 419x419 Pearson r, mean off-diagonal +0.263. The positive mean
# is the signature of no global signal regression. 21_connectivity.py reports
# the same statistic for every new subject; a mean near zero means something
# removed the global signal and the matrices are not comparable.
UCLA_MEAN_OFFDIAG = 0.263

# Minimum |r| between a cohort-mean gradient and the UCLA HC reference before
# 22_gradients.py will call the alignment usable.
MIN_ALIGNMENT_R = 0.50


def cohort(name):
    if name not in COHORTS:
        raise SystemExit(f"Unknown cohort {name!r}. Known: {list(COHORTS)}")
    c = dict(COHORTS[name])
    c["name"] = name
    c["out"] = OUT / name
    c["out"].mkdir(parents=True, exist_ok=True)
    return c


try:
    from rlocal_config import *   # noqa: F401,F403  per-machine overrides
except ImportError:
    pass
