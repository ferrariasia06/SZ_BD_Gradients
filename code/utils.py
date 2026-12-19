"""
utils.py
========
Shared helpers. No analysis logic lives here — only things used by 2+ scripts.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, t as tdist
from statsmodels.stats.multitest import multipletests

import config as cfg


# ─────────────────────────────────────────────────────────────────────
# IO
# ─────────────────────────────────────────────────────────────────────
def _load_phenotype_csv(restrict_to_fc=True, verbose=True):
    """
    Load the pre-merged phenotype table (config.PHENOTYPE_CSV).

    Parcel columns (node_*) are dropped — gradient scores are read separately
    by load_gradient_table so that G1 and G2 stay explicit.
    """
    df = pd.read_csv(cfg.PHENOTYPE_CSV)
    df = df[[c for c in df.columns if not c.startswith("node_")]].copy()

    if "participant_id_num" not in df.columns:
        raise KeyError(f"{cfg.PHENOTYPE_CSV} has no participant_id_num column")
    df["participant_id_num"] = (df["participant_id_num"].astype(str)
                                .str.extract(r"(\d+)")[0])

    df["diagnosis"] = pd.to_numeric(df["diagnosis"], errors="coerce")
    df = df[df["diagnosis"].notna()].copy()
    df["diagnosis"] = df["diagnosis"].astype(int)
    df["diagnosis_label"] = df["diagnosis"].map(cfg.DIAG_LABEL)
    df["is_patient"] = (df["diagnosis"] != 1).astype(int)

    n_raw = len(df)
    n_no_fc = 0
    if restrict_to_fc:
        fc_ids = fc_subject_ids()
        if fc_ids:
            before = len(df)
            df = df[df["participant_id_num"].isin(fc_ids)].copy()
            n_no_fc = before - len(df)
        elif verbose:
            print("  ! FC_DIR matched no files — using the phenotype table "
                  "as-is without checking FC availability")

    df = df.reset_index(drop=True)
    if verbose:
        counts = df["diagnosis_label"].value_counts()
        parts = ", ".join(f"{g} {int(counts.get(g, 0))}"
                          for g in ["HC", "SZ", "BD"])
        print(f"  sample: {len(df)} of {n_raw} in {cfg.PHENOTYPE_CSV.name} "
              f"({parts})")
        if n_no_fc:
            print(f"    {n_no_fc} dropped: no FC matrix on disk")
    return df


def fc_subject_ids():
    """
    IDs that have an FC matrix on disk. Filenames only — nothing is loaded.

    This is the definition of the analysis sample: the participants file lists
    everyone recruited, but only subjects with usable preprocessed rs-fMRI
    enter the study (N = 187 in the manuscript).
    """
    import glob as _glob
    import re as _re
    ids = set()
    for f in _glob.glob(str(cfg.FC_DIR / cfg.FC_GLOB)):
        m = _re.search(r"sub-(\d+)", f)
        if m:
            ids.add(m.group(1))
    return ids


def load_demographics(restrict_to_fc=True, verbose=True):
    """
    Demographics + clinical, coded, indexed by participant_id_num (str).

    restrict_to_fc=True keeps only subjects with an FC matrix AND a diagnosis
    in DIAG_CODE, which is the analysis sample. Pass False only if you
    deliberately want the full recruited cohort.
    """
    if getattr(cfg, "USE_PHENOTYPE_CSV", False) and cfg.PHENOTYPE_CSV.exists():
        return _load_phenotype_csv(restrict_to_fc=restrict_to_fc,
                                   verbose=verbose)

    demo = pd.read_csv(cfg.DEMO_CSV, header=cfg.DEMO_HEADER_ROW)
    demo["participant_id"] = demo["participant_id"].astype(str).str.strip().str.upper()
    demo["participant_id_num"] = demo["participant_id"].str.extract(r"(\d+)$")[0]

    frames = []
    for path in (cfg.CLIN_BD_XLSX, cfg.CLIN_SZ_XLSX):
        if path.exists():
            c = pd.read_excel(path)
            frames.append(c[["participant_id"] + list(c.columns[5:])])
    if frames:
        clin = pd.concat(frames, axis=0, ignore_index=True)
        clin["participant_id"] = clin["participant_id"].astype(str).str.strip().str.upper()
        clin["participant_id_num"] = clin["participant_id"].str.extract(r"(\d+)$")[0]
        clin = clin.drop(columns=["participant_id"])
        demo = demo.merge(clin, on="participant_id_num", how="left")

    # .replace on object columns triggers a pandas downcasting FutureWarning;
    # map to a plain numeric column instead, keeping any already-numeric values.
    def _code(series, mapping):
        mapped = series.map(mapping)
        return pd.to_numeric(mapped.fillna(series), errors="coerce").astype("Int64")

    demo["diagnosis"] = _code(demo["diagnosis"], cfg.DIAG_CODE)
    demo["gender"] = _code(demo["gender"], cfg.GENDER_CODE)
    demo["diagnosis_label"] = demo["diagnosis"].map(cfg.DIAG_LABEL)

    n_raw = len(demo)
    unmapped = int(demo["diagnosis"].isna().sum())
    demo = demo[demo["diagnosis"].notna()].copy()

    n_no_fc = 0
    if restrict_to_fc:
        fc_ids = fc_subject_ids()
        if not fc_ids:
            raise FileNotFoundError(
                f"No FC files matched {cfg.FC_DIR / cfg.FC_GLOB}. "
                "Fix FC_DIR/FC_GLOB in config.py, or call "
                "load_demographics(restrict_to_fc=False) if you really want "
                "the full recruited cohort.")
        before = len(demo)
        demo = demo[demo["participant_id_num"].isin(fc_ids)].copy()
        n_no_fc = before - len(demo)

    demo["diagnosis"] = demo["diagnosis"].astype(int)
    demo["is_patient"] = (demo["diagnosis"] != 1).astype(int)
    demo = demo.reset_index(drop=True)

    if verbose:
        counts = demo["diagnosis_label"].value_counts()
        parts = ", ".join(f"{g} {int(counts.get(g, 0))}"
                          for g in ["HC", "SZ", "BD"])
        print(f"  sample: {len(demo)} of {n_raw} in the participants file "
              f"({parts})")
        if unmapped:
            print(f"    {unmapped} dropped: diagnosis not in DIAG_CODE")
        if n_no_fc:
            print(f"    {n_no_fc} dropped: no FC matrix on disk")

    return demo


def require_file(path, produced_by):
    """Fail with an actionable message instead of a bare FileNotFoundError."""
    if path.exists():
        return path
    existing = sorted(p.name for p in cfg.RESULTS.glob("*")) \
        if cfg.RESULTS.exists() else []
    raise FileNotFoundError(
        f"\n  Missing: {path}"
        f"\n  This file is produced by {produced_by}."
        f"\n  results/ currently contains: "
        f"{existing if existing else 'nothing'}"
        f"\n  Re-run {produced_by}, and if it reported saving the file but it "
        f"is not here, check that OneDrive is not holding it as a cloud-only "
        f"placeholder.")


# alias
require = require_file


def load_qc(required=True):
    """Per-subject motion QC written by 01_motion_qc.py."""
    path = cfg.RESULTS / "motion_qc.csv"
    if not path.exists():
        if required:
            raise FileNotFoundError(
                f"{path} not found. Run 01_motion_qc.py first."
            )
        return None
    qc = pd.read_csv(path, dtype={"participant_id_num": str})
    return qc


def apply_exclusions(df, qc=None, verbose=True):
    """Drop subjects flagged by motion QC. Returns filtered copy."""
    if qc is None:
        qc = load_qc(required=False)
    if qc is None:
        if verbose:
            print("  ! No motion_qc.csv — proceeding with the full sample.")
        return df.copy()
    keep = set(qc.loc[~qc["exclude"], "participant_id_num"])
    out = df[df["participant_id_num"].isin(keep)].copy()
    if verbose:
        print(f"  Motion QC: {len(df)} -> {len(out)} subjects "
              f"({len(df) - len(out)} excluded)")
    return out


def load_gradient_table(gradient):
    """Parcel-wise aligned gradient scores for one gradient ('G1' / 'G2')."""
    path = require_file(cfg.RESULTS / f"{gradient.lower()}_aligned.csv",
                        "00_gradients.py")
    df = pd.read_csv(path, dtype={"participant_id_num": str})
    return df


def parcel_cols():
    return [f"node_{i + 1}" for i in range(cfg.N_PARCELS)]


def load_networks():
    """Numeric network assignment (1-7) for the 400 Schaefer parcels."""
    lut = pd.read_csv(cfg.ATLAS_INFO, header=None)
    names = np.array(lut.iloc[::2])[:, 0]
    short = np.array([item[13:16] for item in names])
    mapping = {"Vis": 1, "Som": 2, "Dor": 3, "Sal": 4,
               "Lim": 5, "Con": 6, "Def": 7}
    net = np.array([mapping[s] for s in short], dtype=int)
    assert len(net) == cfg.N_PARCELS, f"expected 400 parcels, got {len(net)}"
    return net


# ─────────────────────────────────────────────────────────────────────
# Residualization
# ─────────────────────────────────────────────────────────────────────
def fit_residualizer(X, C):
    """
    OLS of each column of X on covariates C (with intercept).

    Returns a dict of fitted coefficients. Fit on TRAIN only, then pass to
    apply_residualizer for the test fold. This is the leakage fix for
    Reviewer 1 comment 1.
    """
    C1 = np.column_stack([np.ones(len(C)), C])
    beta, *_ = np.linalg.lstsq(C1, X, rcond=None)
    return {"beta": beta}


def apply_residualizer(X, C, model):
    C1 = np.column_stack([np.ones(len(C)), C])
    return X - C1 @ model["beta"]


def residualize(X, C):
    """Fit-and-apply on the same data. Only for descriptive/whole-sample use."""
    return apply_residualizer(X, C, fit_residualizer(X, C))


# ─────────────────────────────────────────────────────────────────────
# Stats helpers
# ─────────────────────────────────────────────────────────────────────
def fdr(pvals):
    pvals = np.asarray(pvals, dtype=float)
    ok = ~np.isnan(pvals)
    out = np.full_like(pvals, np.nan)
    if ok.sum():
        out[ok] = multipletests(pvals[ok], method="fdr_bh")[1]
    return out


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def corr_ci(r, n, alpha=0.05):
    """Fisher z confidence interval for a Pearson r."""
    if not np.isfinite(r) or n < 4:
        return (np.nan, np.nan)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = 1 / np.sqrt(n - 3)
    from scipy.stats import norm
    crit = norm.ppf(1 - alpha / 2)
    return tuple(np.tanh([z - crit * se, z + crit * se]))


def boot_ci(values, alpha=0.05):
    """Percentile CI over a vector of resampled statistics."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (np.nan, np.nan)
    return tuple(np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def stars(p):
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def safe_pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan, np.nan
    return pearsonr(x[ok], y[ok])


# ─────────────────────────────────────────────────────────────────────
# Plot defaults
# ─────────────────────────────────────────────────────────────────────
def set_style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.family"] = cfg.FONT
    plt.rcParams["savefig.dpi"] = cfg.DPI
    plt.rcParams["figure.dpi"] = 110


def savefig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(cfg.FIGURES / f"{name}.{ext}", dpi=cfg.DPI,
                    bbox_inches="tight")
    print(f"  saved figures/{name}.png / .pdf")


def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)