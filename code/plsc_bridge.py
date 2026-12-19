"""
plsc_bridge.py
==============
The PLS engine used by 07_si_pls.py (and by replication/22_si_external.py).

WHY THIS FILE EXISTS
--------------------
07_si_pls.py was written against a module called `05_pls.py` that no longer
exists under that name. The two candidates in this folder are both wrong for
it:

  05_pls_original.py   the submitted seed/split-search analysis. Defines
                       prepare / evaluate_splits / select_split / fit_split —
                       none of the six functions 07 asks for. (The byte size
                       and mtime recorded in __pycache__/05_pls.cpython-310.pyc
                       identify this as the file once named 05_pls.py.)

  05_pls_inner.py      the honest 100-split inner loop. Defines five of the
                       six, but has no fit_fold, and its METHOD default is
                       "plsregression" — sklearn NIPALS, deliberately, because
                       that script's job is to reproduce what was originally
                       done.

Neither is the analysis the revision reports. Every number in the response
letter comes from the SVD-based PLS-C in ucla_pls/scripts/plsc_core.py, so the
held-out SI-PLS must come from there too. This module is a thin adapter: it
exposes plsc_core under the names 07 expects, and nothing else. There is one
PLS engine in the repository and this points at it.

Provides: build_matrices, fit_fold, plsc, zscore_fit, zscore_apply, align_sign.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg
import utils as u

# ─────────────────────────────────────────────────────────────────────
# Locate plsc_core.py
# ─────────────────────────────────────────────────────────────────────
_DEFAULT_CORE = (Path(__file__).resolve().parents[3]
                 / "Manuscript_analysis" / "ucla_pls" / "scripts"
                 / "plsc_core.py")
PLSC_CORE_PATH = Path(getattr(cfg, "PLSC_CORE_PATH", _DEFAULT_CORE))

if not PLSC_CORE_PATH.exists():
    raise FileNotFoundError(
        f"\n  plsc_core.py not found at:\n    {PLSC_CORE_PATH}"
        f"\n  Set PLSC_CORE_PATH in local_config.py to its location.")

_spec = importlib.util.spec_from_file_location("plsc_core", PLSC_CORE_PATH)
core = importlib.util.module_from_spec(_spec)
sys.modules["plsc_core"] = core
_spec.loader.exec_module(core)


# ─────────────────────────────────────────────────────────────────────
# Where X comes from
# ─────────────────────────────────────────────────────────────────────
# "pipeline"  results/g{1,2}_aligned.csv, written by 00_gradients.py, with
#             motion-QC exclusions applied. This is what 07 has always used.
# "published" the node_* columns of g{1,2}_aligned_cog.csv, which is what
#             plsc_core.build_design reads and therefore what produced the
#             omnibus / CV / bootstrap numbers in the response letter.
#
# The two are not identical: 00_gradients.py recomputes the embeddings with
# INDIVIDUAL_APPROACH='dm', while the published CSVs carry the original ones
# (item 40 is the open question of which produced the submitted results).
# Keep this on "pipeline" so 07's sample definition does not change, and run it
# once on "published" as a check that the SI-PLS does not depend on the choice.
X_SOURCE = "pipeline"


# ─────────────────────────────────────────────────────────────────────
# Re-exports from plsc_core — the decomposition itself
# ─────────────────────────────────────────────────────────────────────
def plsc(Xz, Yz):
    """PLS-C: SVD of the cross-covariance matrix. Returns U, s, V."""
    return core.plsc(Xz, Yz)


def zscore_fit(A):
    """Column means and SDs (ddof=1), matching plsc_core._zscore."""
    A = np.asarray(A, float)
    sd = A.std(axis=0, ddof=1)
    sd = np.where(sd == 0, 1.0, sd)
    return {"mu": A.mean(axis=0), "sd": sd}


def zscore_apply(A, p):
    return (np.asarray(A, float) - p["mu"]) / p["sd"]


def align_sign(u_new, v_new, u_ref):
    """
    Flip a latent variable onto the reference solution.

    u and v are paired by the SVD (u'Rv = s > 0), so they flip together.
    For LV1 only; use core.procrustes_align when several LVs are carried.
    """
    if np.dot(u_new, u_ref) < 0:
        return -np.asarray(u_new), -np.asarray(v_new)
    return np.asarray(u_new), np.asarray(v_new)


# ─────────────────────────────────────────────────────────────────────
# Design assembly
# ─────────────────────────────────────────────────────────────────────
def build_matrices(gradient, include_diagnosis=True, covariates=None,
                   verbose=True):
    """
    X (400 parcels), Y (behaviour), C (covariates), strata, y_cols, rows.

    Patients only (diagnosis 2, 3). Column lists and the composite recipe come
    from plsc_core, so this and the 10-17 scripts cannot drift apart. Listwise
    deletion across X, Y and C together, as in plsc_core.build_design.
    """
    covariates = list(covariates or core.COVARIATES_PRIMARY)

    if X_SOURCE == "published":
        df = pd.read_csv(cfg.GRAD_COG_CSV[gradient],
                         dtype={"participant_id_num": str})
    elif X_SOURCE == "pipeline":
        df = u.load_gradient_table(gradient)
        demo = u.load_demographics(verbose=verbose)
        keep = [c for c in demo.columns
                if c not in df.columns or c == "participant_id_num"]
        df = df.merge(demo[keep], on="participant_id_num", how="left")
        qc = u.load_qc(required=False)
        if qc is not None:
            df = u.apply_exclusions(df, qc, verbose=verbose)
    else:
        raise ValueError(f"X_SOURCE must be 'pipeline' or 'published', "
                         f"got {X_SOURCE!r}")

    df = df[pd.to_numeric(df["diagnosis"], errors="coerce").isin([2, 3])].copy()

    pcols = u.parcel_cols()
    for c in pcols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Composites: z-score within the analysis sample, average, NEGATE so that
    # higher = worse. assign(), not concat() — two composites reuse the name of
    # the raw item they are built from, and concat would leave two columns of
    # that name in the frame (the 15 Sep duplicate-Vocabulary bug).
    comps = {}
    for name, items in core.COGNITIVE_COMPOSITES.items():
        avail = [c for c in items if c in df.columns]
        if not avail:
            continue
        z = df[avail].apply(pd.to_numeric, errors="coerce")
        z = (z - z.mean()) / z.std(ddof=1)
        comps[name] = -z.mean(axis=1)
    if comps:
        df = df.assign(**comps)

    y_cols = ([c for c in core.SYMPTOM_VARS if c in df.columns]
              + [c for c in core.COGNITIVE_COMPOSITES if c in df.columns])
    if include_diagnosis:
        y_cols = ["diagnosis"] + y_cols

    missing = [c for c in covariates if c not in df.columns]
    if missing:
        raise KeyError(f"covariates not available: {missing}")

    X_all = df[pcols].to_numpy(float)
    Y_all = df[y_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    C_all = df[covariates].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    ok = ~(np.isnan(X_all).any(1) | np.isnan(Y_all).any(1)
           | np.isnan(C_all).any(1))
    if verbose and (~ok).sum():
        miss = {c: int(df[c].isna().sum()) for c in y_cols if df[c].isna().any()}
        print(f"  listwise deletion: {len(df)} -> {int(ok.sum())} patients; "
              f"missing per variable: {miss}")

    sub = df.loc[ok].reset_index(drop=True)
    return (X_all[ok], Y_all[ok], C_all[ok],
            sub["diagnosis"].to_numpy(int), y_cols, sub)


# ─────────────────────────────────────────────────────────────────────
# One cross-validation fold
# ─────────────────────────────────────────────────────────────────────
def fit_fold(X_tr, Y_tr, C_tr, X_te=None, Y_te=None, C_te=None):
    """
    Fit PLS-C on the training rows, returning everything needed to project
    held-out rows into the same space.

    Covariate betas and the parcel-wise mean/SD are estimated on the training
    rows ONLY (Reviewer 1 comment 1). X is residualised then z-scored; Y is
    z-scored only — the convention stated in plsc_core, matching the original
    pipeline. The test arrays are accepted for call compatibility and are not
    used to fit anything.

    Returns
    -------
    dict with
        u, v        LV1 brain and behaviour saliences
        s           singular values
        resid_x     covariate model for utils.apply_residualizer
        scaler_x    {'mu','sd'} for zscore_apply
        scaler_y    the same for Y
        r_train     in-fold latent correlation
    """
    resid_x = u.fit_residualizer(X_tr, C_tr)
    Xr_tr = u.apply_residualizer(X_tr, C_tr, resid_x)

    scaler_x = zscore_fit(Xr_tr)
    scaler_y = zscore_fit(Y_tr)
    Xz = zscore_apply(Xr_tr, scaler_x)
    Yz = zscore_apply(Y_tr, scaler_y)

    U, s, V = core.plsc(Xz, Yz)
    r_train = core.latent_correlation(Xz, Yz, U, V, k=0)

    return {"u": U[:, 0], "v": V[:, 0], "s": s,
            "resid_x": resid_x, "scaler_x": scaler_x, "scaler_y": scaler_y,
            "r_train": r_train}
