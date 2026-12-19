"""
config.py
=========
Central configuration for the SZ-BD cortical gradient pipeline.

Every script imports from here. Change paths in ONE place.

Notes on choices that differ from the original notebooks are marked [CHANGED]
and explained in README.md.
"""

from pathlib import Path

# ─────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent


def _abs(path):
    """
    Resolve a path against this file's directory, not the shell's working
    directory. Absolute paths pass through unchanged. This makes the scripts
    behave the same whether launched from VS Code, a terminal, or elsewhere.
    """
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p).resolve()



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


# --- inputs ---
UCLA = _machine_path("UCLA", "UCLA_GRADIENTS_ROOT",
                     "the project root holding Manuscript_analysis/ and BD-SCZ/")

PROJECT = UCLA / "Manuscript_analysis"      # phenotype CSVs, atlas, motion
FC_DIR  = UCLA / "BD-SCZ" / "RSFC_HC_SCZ_BD_noGSR"   # sub-*.mat

FC_GLOB = "sub*.mat"
FC_MAT_KEY = "subj_final_corr_mat"

PHENOTYPE_CSV = PROJECT / "g1_aligned_cog.csv"
GRAD_COG_CSV = {"G1": PROJECT / "g1_aligned_cog.csv",
                "G2": PROJECT / "g2_aligned_cog.csv"}
USE_PHENOTYPE_CSV = True

DEMO_CSV = PROJECT / "participants_HC_SCZ_BD.csv"
DEMO_HEADER_ROW = 1
CLIN_BD_XLSX = PROJECT / "Demographics BD.xlsx"
CLIN_SZ_XLSX = PROJECT / "Demographics SCZ.xlsx"

ATLAS_DLABEL = PROJECT / "Schaefer2018_400Parcels_7Networks_order.dlabel.nii"
ATLAS_INFO = PROJECT / "Schaefer2018_400Parcels_7Networks_order_info.txt"

# Motion. MOTION_MODE = "summary" reads one per-subject CSV;
# "pervolume" reads FD/DVARS time series and can compute censoring burden.
MOTION_MODE = "summary"

MOTION_SUMMARY_CSV = PROJECT / "motion_summary_UCLA_CNP.csv"
MOTION_ID_COL = "Subject"
MOTION_FD_COL = "Mean_FD"
MOTION_DVARS_COL = "Mean_DVARS"

MOTION_DIR = PROJECT / "motion"
FD_PATTERN = "sub-{pid}_FD.txt"
DVARS_PATTERN = "sub-{pid}_DVARS.txt"

# --- outputs ---
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────
# Sample / coding
# ─────────────────────────────────────────────────────────────────────
DIAG_CODE = {"CONTROL": 1, "SCHZ": 2, "BIPOLAR": 3}
DIAG_LABEL = {1: "HC", 2: "SZ", 3: "BD"}
GENDER_CODE = {"M": 1, "F": 2}

N_PARCELS = 400
N_NETWORKS = 7
NET_NAMES = ["VIS", "SMN", "DAN", "SN", "LIM", "FPN", "DMN"]

# Subcortical regions in the 419 x 419 FC matrix.
# The original analysis used fc_matrix[-14:, :400] — the LAST 14 rows, i.e.
# indices 405..418. The five rows at 400..404 are something else and are not
# used. Order confirmed from the original notebook.
SUBCORTICAL_SLICE = slice(-14, None)
SUBCORTICAL_ORDER = [
    "L_Thalamus", "R_Thalamus",
    "L_Caudate", "R_Caudate",
    "L_Putamen", "R_Putamen",
    "L_Pallidum", "R_Pallidum",
    "L_Hippocampus", "R_Hippocampus",
    "L_Amygdala", "R_Amygdala",
    "L_Accumbens", "R_Accumbens",
]
SUBCORTICAL_BILATERAL = [
    "Thalamus", "Caudate", "Putamen", "Pallidum",
    "Hippocampus", "Amygdala", "Accumbens",
]

# ─────────────────────────────────────────────────────────────────────
# Gradient estimation
# ─────────────────────────────────────────────────────────────────────
GRADIENT_APPROACH = "dm"          # group reference
INDIVIDUAL_APPROACH = "dm"        # [CHANGED] notebook used 'pca' for individuals
GRADIENT_KERNEL = "normalized_angle"
GRADIENT_SPARSITY = 0.9
N_COMPONENTS = 10                 # keep 10 so the scree plot is informative
N_GRADIENTS_USED = 2              # G1, G2 for all downstream models
ALIGNMENT = "procrustes"
RANDOM_STATE = 0

# ─────────────────────────────────────────────────────────────────────
# Motion QC
# ─────────────────────────────────────────────────────────────────────
FD_THRESH = 0.2                   # mm, Kebets et al. 2019
DVARS_THRESH = 50
CENSOR_PAD_BEFORE = 1             # volumes flagged before an outlier
CENSOR_PAD_AFTER = 2              # volumes flagged after an outlier
TR = 2.0                          # seconds — EDIT if different
MAX_FLAGGED_FRACTION = 0.50       # Kebets exclusion rule

# Additional exclusion applied in THIS study (reviewer request).
# Set to None to disable; the QC script always reports what each rule would remove.
EXCLUDE_MEAN_FD = 0.30            # mm
EXCLUDE_FLAGGED_FRACTION = None   # not computable from summary data

# ─────────────────────────────────────────────────────────────────────
# Behavioural matrix for PLS
# ─────────────────────────────────────────────────────────────────────
COGNITIVE_COMPOSITES = {
    "AttentionWM": ["Digit_span_forward", "Digit_span_backward",
                    "Digit_span_sequencing", "Letter_number_sequencing"],
    "VerbalLearning": ["Long_free_recall", "Short_free_recall",
                       "Free_recall_correct"],
    "Reasoning": ["Matrix_Reasoning"],
    "Vocabulary": ["Vocabulary"],
}

SYMPTOM_VARS = ["SAPSPositiveSymptoms", "SAPSDisorganization",
                "Amotivation", "DimEx", "hamilton_21", "YMRS"]

# diagnosis is listed separately so 05_pls.py can drop it (Reviewer 1.2)
DIAGNOSIS_VAR = "diagnosis"

COVARIATES = ["age", "gender"]

# Reported in Table 1, not entered into the PLS
MEDICATION_VAR = "RisperidoneEquivalentDose"

BEHAV_LABELS = {
    "diagnosis": "Diagnosis",
    "SAPSPositiveSymptoms": "Positive Symptoms",
    "SAPSDisorganization": "Disorganization",
    "Amotivation": "Amotivation",
    "DimEx": "Diminished Expression",
    "hamilton_21": "Depression",
    "YMRS": "Mania",
    "AttentionWM": "Attention/WM",
    "VerbalLearning": "Verbal Learning",
    "Reasoning": "Reasoning",
    "Vocabulary": "Vocabulary",
}

# ─────────────────────────────────────────────────────────────────────
# PLS cross-validation  [CHANGED — replaces the seed/split search]
# ─────────────────────────────────────────────────────────────────────
CV_OUTER_FOLDS = 10
CV_REPEATS = 10
CV_SEED = 42                      # fixed, not searched
N_PERMUTATIONS = 1000
N_BOOTSTRAPS = 500
BOOTSTRAP_RATIO_THRESH = 2.58     # |BSR| > 2.58 ~ p < 0.01
N_SPIN = 1000

# ─────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────
COLOR_HC = "#EFB840"
COLOR_SZ = "#D06726"
COLOR_BD = "#5C1A8A"
GROUP_COLORS = {"HC": COLOR_HC, "SZ": COLOR_SZ, "BD": COLOR_BD}

DPI = 300
FONT = "Arial"


# ─────────────────────────────────────────────────────────────────────
# Local overrides
# ─────────────────────────────────────────────────────────────────────
# Anything defined in local_config.py wins over the defaults above.
# Put YOUR machine's paths there. That file is never shipped or overwritten,
# so updates to this file cannot clobber your setup.
try:
    from local_config import *  # noqa: F401,F403
except ImportError:
    pass