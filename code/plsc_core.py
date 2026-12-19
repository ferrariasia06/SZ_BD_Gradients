"""
plsc_core.py
============
Shared engine for the revised PLS analyses (UCLA gradients manuscript,
Schizophrenia Bulletin resubmission).

WHY THIS REPLACES THE ORIGINAL PLS
----------------------------------
The submitted analysis used sklearn's ``PLSRegression`` (NIPALS), which is an
asymmetric *regression* method: it extracts components of X that predict Y.
Everything the reviewers and the response plan refer to -- the first singular
value s1, brain and behaviour "saliences", bootstrap ratios, permutation of the
omnibus model fit -- belongs to *behavioural PLS* (PLS-C / PLS-SVD, McIntosh &
Lobaugh 2004), which is a symmetric decomposition of the brain-behaviour
cross-covariance matrix. PLSRegression has no singular value, so the planned
tests are not even defined against it.

This module therefore implements PLS-C explicitly:

    R  = X' Y / (n - 1)          p x q cross-covariance
    R  = U S V'                  singular value decomposition
    s_k                          singular value of latent variable k
    u_k, v_k                     brain and behaviour saliences
    Lx = X u_k,  Ly = Y v_k      latent scores

Numbers will differ from the submitted manuscript. That is expected and must
be stated in the response letter.

INFERENCE HIERARCHY
-------------------
1. Omnibus permutation test on s_k  -> is there any reliable brain-behaviour
   covariance at all?  (primary inference)
2. Bootstrap ratios on the saliences -> which variables and parcels carry it?
   (interpreted only if 1 is significant)
3. Repeated stratified cross-validation vs a permutation null -> does it
   generalise out of sample?  (a separate question from 1)

CONVENTIONS THAT MATTER
-----------------------
* X is residualised for covariates and z-scored; Y is z-scored only. This
  matches the original pipeline. Residualisation uses a projection matrix so
  that the identical code path runs for observed and permuted data.
* Permutation shuffles the ROWS OF Y against X, and recomputes residualisation,
  scaling and the SVD inside every permutation.
* The sign of (u_k, v_k) is arbitrary but PAIRED: the SVD returns them such
  that u' R v = s > 0, so corr(Lx, Ly) is sign-invariant. Bootstrap resamples
  are realigned to the observed solution by Procrustes rotation before any
  standard error is taken.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Study configuration -- single source of truth for every script
# ---------------------------------------------------------------------------

N_PARCELS = 400
PARCEL_COLS = [f"node_{i + 1}" for i in range(N_PARCELS)]

GRAD_FILES = {"G1": "g1_aligned_cog.csv", "G2": "g2_aligned_cog.csv"}

# Cognitive composites, built exactly as the notebook did: z-score the items
# within the analysis sample, average, then NEGATE so that higher = worse
# performance (aligning direction with the symptom scales).
COGNITIVE_COMPOSITES = {
    "AttentionWM": ["Digit_span_forward", "Digit_span_backward",
                    "Digit_span_sequencing", "Letter_number_sequencing"],
    "VerbalLearning": ["Long_free_recall", "Short_free_recall",
                       "Free_recall_correct"],
    "Reasoning": ["Matrix_Reasoning"],
    "Vocabulary": ["Vocabulary"],
}

SYMPTOM_VARS = ["SAPSDisorganization", "Amotivation", "DimEx",
                "SAPSPositiveSymptoms", "hamilton_21", "YMRS"]

# Primary covariate set. Matches the submitted analysis (age, sex).
# Mean FD is deliberately NOT here -- see 10_plsc_omnibus.py for the reasoning.
COVARIATES_PRIMARY = ["age", "gender"]

DIAG_LABEL = {1: "HC", 2: "SZ", 3: "BD"}

BEHAV_LABELS = {
    "diagnosis": "Diagnosis (SZ vs BD)",
    "SAPSPositiveSymptoms": "Positive symptoms (SAPS)",
    "SAPSDisorganization": "Disorganisation (SAPS)",
    "Amotivation": "Amotivation",
    "DimEx": "Diminished expression",
    "hamilton_21": "Depression (HAM-D 21)",
    "YMRS": "Mania (YMRS)",
    "AttentionWM": "Attention / working memory",
    "VerbalLearning": "Verbal learning",
    "Reasoning": "Reasoning",
    "Vocabulary": "Vocabulary",
}


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------

def build_design(gradient, data_dir, include_diagnosis=True,
                 covariates=None, restrict_diagnosis=(2, 3),
                 extra_covariate_cols=None):
    """
    Assemble X (brain), Y (behaviour) and C (covariates) for one gradient.

    Returns a dict with raw, unscaled arrays plus bookkeeping. No residualising
    or scaling happens here -- that is done inside :func:`preprocess`, so it can
    be repeated identically inside permutations and cross-validation folds.

    Listwise deletion is applied across X, Y and C together, exactly as the
    original notebook did.
    """
    covariates = list(covariates or COVARIATES_PRIMARY)
    if extra_covariate_cols:
        covariates = covariates + [c for c in extra_covariate_cols
                                   if c not in covariates]

    df = pd.read_csv(f"{data_dir}/{GRAD_FILES[gradient]}")
    df = df[df["diagnosis"].isin(restrict_diagnosis)].copy()

    for col in PARCEL_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Composites are built within the analysis sample, as in the notebook.
    comps = {}
    for name, items in COGNITIVE_COMPOSITES.items():
        avail = [c for c in items if c in df.columns]
        if not avail:
            continue
        z = df[avail].apply(pd.to_numeric, errors="coerce")
        z = (z - z.mean()) / z.std()
        comps[name] = -z.mean(axis=1)
    # assign(), not concat(): two composites reuse the name of the raw item
    # they are built from ("Vocabulary", and "Reasoning" is close), and concat
    # would leave TWO columns of that name in the frame. df[y_cols] then
    # silently returns both, so Y gains a raw, un-negated duplicate column and
    # every salience after it is mislabelled. The notebook overwrote in place;
    # assign() does the same.
    if comps:
        df = df.assign(**comps)

    y_cols = ([c for c in SYMPTOM_VARS if c in df.columns]
              + [c for c in COGNITIVE_COMPOSITES if c in df.columns])
    if include_diagnosis:
        y_cols = ["diagnosis"] + y_cols

    missing_cov = [c for c in covariates if c not in df.columns]
    if missing_cov:
        raise KeyError(f"covariates not in {GRAD_FILES[gradient]}: {missing_cov}")

    X_all = df[PARCEL_COLS].to_numpy(float)
    Y_all = df[y_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    C_all = df[covariates].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    ok = ~(np.isnan(X_all).any(1) | np.isnan(Y_all).any(1) | np.isnan(C_all).any(1))

    return {
        "gradient": gradient,
        "X": X_all[ok],
        "Y": Y_all[ok],
        "C": C_all[ok],
        "y_cols": y_cols,
        "covariates": covariates,
        "diagnosis": df.loc[ok, "diagnosis"].to_numpy(int),
        "ids": df.loc[ok, "participant_id_num"].to_numpy(),
        "n_total": int(len(df)),
        "n_used": int(ok.sum()),
        "n_dropped": int((~ok).sum()),
        "include_diagnosis": include_diagnosis,
    }


# ---------------------------------------------------------------------------
# Preprocessing -- one function, used by observed data, permutations and folds
# ---------------------------------------------------------------------------

def _residual_projector(C):
    """Hat-complement M = I - C(C'C)^-1 C' for an intercept-augmented C."""
    C1 = np.column_stack([np.ones(len(C)), C])
    return np.eye(len(C)) - C1 @ np.linalg.pinv(C1)


def preprocess(X, Y, C):
    """
    Residualise X for covariates, then z-score X and Y.

    This is the single preprocessing code path. Observed data, permuted data
    and cross-validation folds all pass through it, which is what makes the
    permutation null comparable to the observed statistic.
    """
    Xr = _residual_projector(C) @ X
    Xz = _zscore(Xr)
    Yz = _zscore(Y)
    return Xz, Yz


def _zscore(A):
    sd = A.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    return (A - A.mean(axis=0)) / sd


def fit_transform_folds(X_tr, Y_tr, C_tr, X_te, C_te):
    """
    Fold-safe preprocessing: covariate betas, means and SDs are estimated on
    the TRAINING rows only and then applied to the test rows.

    This is what Reviewer 1 comment 1 asks for and what the original pipeline
    did not do.
    """
    C1_tr = np.column_stack([np.ones(len(C_tr)), C_tr])
    C1_te = np.column_stack([np.ones(len(C_te)), C_te])
    beta = np.linalg.pinv(C1_tr) @ X_tr           # fitted on train only
    Xr_tr = X_tr - C1_tr @ beta
    Xr_te = X_te - C1_te @ beta                   # applied to test

    mu_x, sd_x = Xr_tr.mean(0), Xr_tr.std(0, ddof=1)
    sd_x[sd_x == 0] = 1.0
    mu_y, sd_y = Y_tr.mean(0), Y_tr.std(0, ddof=1)
    sd_y[sd_y == 0] = 1.0

    return ((Xr_tr - mu_x) / sd_x, (Y_tr - mu_y) / sd_y,
            (Xr_te - mu_x) / sd_x, (mu_y, sd_y))


# ---------------------------------------------------------------------------
# The PLS-C decomposition itself
# ---------------------------------------------------------------------------

def plsc(Xz, Yz):
    """
    Behavioural PLS on preprocessed (residualised, z-scored) matrices.

    Returns U (p x k), s (k,), V (q x k) with singular values in descending
    order, k = min(p, q). Signs are as returned by the SVD, i.e. u_k' R v_k > 0.
    """
    n = Xz.shape[0]
    R = Xz.T @ Yz / (n - 1)
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    return U, s, Vt.T


def covariance_explained(s):
    """Proportion of cross-block covariance carried by each latent variable."""
    tot = np.sum(s ** 2)
    return (s ** 2) / tot if tot > 0 else np.full_like(s, np.nan)


def latent_scores(Xz, Yz, U, V, k=0):
    """Brain and behaviour latent scores for latent variable k."""
    return Xz @ U[:, k], Yz @ V[:, k]


def latent_correlation(Xz, Yz, U, V, k=0):
    Lx, Ly = latent_scores(Xz, Yz, U, V, k)
    if Lx.std() == 0 or Ly.std() == 0:
        return np.nan
    return float(np.corrcoef(Lx, Ly)[0, 1])


# ---------------------------------------------------------------------------
# Sign / axis alignment for resampling
# ---------------------------------------------------------------------------

def procrustes_align(U_ref, U_new, V_new, s_new=None):
    """
    Rotate a resampled solution onto the observed one (McIntosh & Lobaugh).

    Latent variables from a bootstrap resample can come back sign-flipped or
    with adjacent axes swapped. Taking a standard deviation across resamples
    without correcting for that inflates the SE and destroys the bootstrap
    ratios. The rotation is derived from the brain saliences and applied to
    BOTH blocks, so u and v stay paired.
    """
    A, _, Bt = np.linalg.svd(U_ref.T @ U_new, full_matrices=False)
    Q = A @ Bt                                    # orthogonal rotation
    out = [U_new @ Q.T, V_new @ Q.T]
    if s_new is not None:
        out.append(s_new)
    return tuple(out)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def perm_pvalue(observed, null):
    """One-sided permutation p, with the observed value counted in the null."""
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if null.size == 0:
        return np.nan
    return float((1 + np.sum(null >= observed)) / (1 + null.size))


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else \
        "†" if p < .10 else "ns"


def banner(text):
    print("\n" + "=" * 74)
    print(text)
    print("=" * 74)
