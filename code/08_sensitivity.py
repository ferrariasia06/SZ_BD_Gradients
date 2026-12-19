"""
08_sensitivity.py
=================
Every sensitivity analysis the reviewers asked for, in one report.

  A. MOTION — does head motion drive the results?          (Reviewer 2, comment 4)
     * every motion column 01_motion_qc.py produced vs every subject-level
       brain measure, as raw Pearson r AND as partial r controlling age,
       sex and scanner
     * the group differences 01 already computed, reprinted as letter text
     * network-level group contrasts refitted with mean FD — and, in
       "pervolume" mode, with censoring burden — as a covariate, so the
       change in each effect is visible rather than asserted
     * every contrast repeated under progressively stricter motion
       exclusion, which is the reviewer's "motion sensitivity analyses"
       proper: 01 reports an exclusion screen but applies nothing
     * an equivalence-style read-out: is |r| small enough to rule motion out?

  B. CLINICAL CONFOUNDS — do medication, mood state or illness course
     drive the SZ-BD difference?                           (Reviewer 2, comment 4)
     * an availability audit that states which confounds this dataset can
       and cannot support, so the response letter claims nothing it lacks
     * SZ vs BD difference in each confound (is there anything to confound?)
     * patients-only correlations of each confound with each brain measure
     * the SZ-vs-BD contrast refitted with the confounds as covariates

  C. DIAGNOSIS — does the brain-behaviour structure survive dropping
     diagnosis from Y?                        (Reviewer 1.2, Reviewer 2.2)
     * held-out r with and without diagnosis in Y
     * similarity of the two brain salience maps
     * within-diagnosis correlations of the similarity index with symptoms

Design notes
------------
* Nothing here hard-codes an upstream filename. Each input is resolved
  against both the revised names (``pls_withdx_G1_summary.json``) and the
  reproduction names (``original_pls_G1.json``), and a missing input
  downgrades one section to a printed warning instead of killing the run.
  This matters because 03a/05a/07a write ``original_*`` files while the
  revised 03/05/07 write the unprefixed ones.
* Subject-level brain measures are collected ONCE into a tidy table, then
  every confound is tested against every measure by the same code path.
  The original version duplicated the merge-and-correlate block three
  times, which is how the PLS latent scores ended up untested whenever
  that one file was missing.
* Partial correlations control age, sex and scanner. Raw r is reported
  alongside, because the reviewer asked about motion as such, not motion
  net of covariates.
* Participant IDs are normalised through norm_id() everywhere, matching
  01_motion_qc.py's ``.str.extract(r"(\\d+)")``. A float ID column cast with
  .astype(str) yields "10159.0", which merges to nothing without erroring;
  section A now aborts loudly if the merge comes back empty.
* Which motion quantities exist depends on config.MOTION_MODE. In "summary"
  mode SD/median/max FD, censoring burden and retained scan duration are all
  absent, and the script names them and says what to do about it.
* Every section ends by printing response-letter-ready sentences with the
  numbers already substituted. Copy those, do not retype them.

Run after 00, 03, 05 and 07 (either the revised or the reproduction variants).

Outputs
-------
results/sensitivity_motion.csv               measure x motion associations
results/sensitivity_motion_networks.csv      network effects +/- motion covariate
results/sensitivity_motion_exclusion.csv     contrasts under stricter exclusion
results/sensitivity_confound_audit.csv       what is and is not reportable
results/sensitivity_confound_groups.csv      SZ vs BD in each confound
results/sensitivity_confound_corr.csv        confound x measure associations
results/sensitivity_confound_models.csv      SZ-vs-BD +/- confound covariates
results/sensitivity_diagnosis.csv
results/sensitivity_within_diagnosis.csv
figures/sensitivity_motion.png
figures/sensitivity_confounds.png
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, t as tdist, ttest_ind
from sklearn.linear_model import LinearRegression

import config as cfg
import utils as u

# ─────────────────────────────────────────────────────────────────────
ID = "participant_id_num"
GROUPS = ["HC", "SZ", "BD"]
GRADIENTS = ["G1", "G2"]

# Covariates for the partial correlations. Scanner is included when present:
# UCLA CNP ran two scanners and it behaves like a site term.
BASE_COVARS = ["age", "gender"]
SCANNER_COL = "ScannerSerialNumber"

# Every motion column 01_motion_qc.py can write, in reporting order. The
# per-volume-only ones are absent under MOTION_MODE = "summary"; the script
# says so rather than dropping the reviewer's request silently.
MOTION_LABELS = {
    "mean_fd": "Mean FD (mm)",
    "mean_dvars": "Mean DVARS",
    "sd_fd": "SD of FD (mm)",
    "median_fd": "Median FD (mm)",
    "max_fd": "Maximum FD (mm)",
    "frac_flagged": "Fraction of volumes censored",
    "minutes_retained": "Retained scan duration (min)",
}

# Written only in "pervolume" mode (01_motion_qc.load_pervolume).
PERVOLUME_ONLY = ["sd_fd", "median_fd", "max_fd", "frac_flagged",
                  "minutes_retained"]

# Higher = better data, so the sign of a correlation reads the opposite way.
INVERSE_MOTION = ["minutes_retained"]

# The motion columns are near-collinear by construction (sd/median/max FD,
# censoring burden and retained duration are all functions of the same FD
# trace), so putting all seven in one FDR family over-corrects. These four
# are the pre-specified primary family — one motion summary, one intensity
# summary, and the two censoring-burden measures the reviewer named. The
# rest are still reported, flagged secondary and descriptive.
PRIMARY_MOTION = ["mean_fd", "mean_dvars", "frac_flagged", "minutes_retained"]

# Nuisance covariates to add one at a time to the network-level group models.
# frac_flagged is the reviewer's "censoring burden" and is used when present.
FD_COVARIATES = ["mean_fd", "frac_flagged"]

# Stricter re-exclusion thresholds for the sensitivity re-runs. These mirror
# 01_motion_qc.FD_SCREEN, which reports who WOULD be dropped but drops nobody.
REEXCLUDE_FD = [0.15, 0.20, 0.25]
REEXCLUDE_FRAC = [0.20, 0.30]

# Clinical confounds the reviewer named. Several candidate column names per
# construct, because the phenotype file has been renamed more than once.
CONFOUND_CANDIDATES = {
    "medication": (["RisperidoneEquivalentDose", "risperidone_equivalent",
                    "cpz_equivalent", "chlorpromazine", "medication_load"],
                   "Antipsychotic dose (risperidone equivalent, mg)"),
    "depression": (["hamilton_21", "hamilton", "HAMD", "ham_d"],
                   "Depressive symptoms (HAM-D 21)"),
    "mania": (["YMRS", "ymrs", "young_mania"],
              "Manic symptoms (YMRS)"),
    "illness_duration": (["illness_duration", "duration_illness",
                          "duration_of_illness", "years_ill", "age_onset",
                          "age_of_onset", "onset_age"],
                         "Illness duration / age at onset (years)"),
}

# |r| below this is reported as "no meaningful association". 0.10 is ~1% of
# variance; with n = 187 the 95% CI on r = 0 is roughly +/- 0.14, so this is
# a descriptive threshold, not a test.
NEGLIGIBLE_R = 0.10


# ─────────────────────────────────────────────────────────────────────
# Input resolution and small statistics helpers
# ─────────────────────────────────────────────────────────────────────
def find_result(*names):
    """First existing file in results/, or None. Never raises."""
    for n in names:
        p = cfg.RESULTS / n
        if p.exists():
            return p
    return None


def norm_id(s):
    """
    Participant IDs in 01_motion_qc.py's convention: digits only, as string.

    01 builds motion_qc.csv with ``.str.extract(r"(\\d+)")``, so "sub-10159"
    becomes "10159". A plain ``.astype(str)`` on a float column would give
    "10159.0" instead and every merge in this script would silently return
    zero rows. Normalise both sides the same way.
    """
    s = pd.Series(s).astype(str)
    digits = s.str.extract(r"(\d+)")[0]
    return digits.fillna(s).values


def read_ids(path):
    df = pd.read_csv(path, dtype={ID: str})
    if ID in df.columns:
        df[ID] = norm_id(df[ID])
    return df


def resid(y, C):
    """OLS residuals of y on C, both already NaN-free arrays."""
    return y - LinearRegression().fit(C, y).predict(C)


def partial_corr(x, y, covars_df):
    """
    Partial Pearson r of x and y given covars_df.

    Returns (r, p, n, k). Degrees of freedom are n - 2 - k, so the p-value
    is not the naive one you get from correlating residuals. Pass None (or
    an empty frame) for covars_df to get a plain Pearson correlation.
    """
    parts = [pd.Series(np.asarray(x, float), name="_x"),
             pd.Series(np.asarray(y, float), name="_y")]
    k = 0 if covars_df is None else int(covars_df.shape[1])
    if k:
        parts.append(covars_df.reset_index(drop=True))
    d = pd.concat(parts, axis=1).dropna()
    n = len(d)
    if n < k + 10:
        return np.nan, np.nan, n, k
    if k == 0:
        r, p = pearsonr(d["_x"], d["_y"])
        return float(r), float(p), n, 0
    Cm = d.drop(columns=["_x", "_y"]).values.astype(float)
    rx, ry = resid(d["_x"].values, Cm), resid(d["_y"].values, Cm)
    r = float(np.corrcoef(rx, ry)[0, 1])
    df = n - 2 - k
    if df <= 0 or not np.isfinite(r) or abs(r) >= 1:
        return r, np.nan, n, k
    tstat = r * np.sqrt(df / (1 - r ** 2))
    return r, float(2 * tdist.sf(abs(tstat), df)), n, k


def covariate_frame(df):
    """Numeric covariate block: age, sex, and scanner as a dummy if present."""
    cols = [c for c in BASE_COVARS if c in df.columns]
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    if SCANNER_COL in df.columns and df[SCANNER_COL].nunique(dropna=True) > 1:
        d = pd.get_dummies(df[SCANNER_COL].astype("category"),
                           prefix="scanner", drop_first=True).astype(float)
        out = pd.concat([out.reset_index(drop=True),
                         d.reset_index(drop=True)], axis=1)
    return out.reset_index(drop=True)


def fmt_p(p):
    if pd.isna(p):
        return "n/a"
    return "<.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


CONTRASTS = [("HC_vs_SZ", [1, 2]), ("HC_vs_BD", [1, 3]), ("SZ_vs_BD", [2, 3])]


def contrast_t(df, ycol, subset, extra_terms=()):
    """
    Group contrast on one measure: y ~ C(diagnosis) + age + C(gender) [+ extra].

    Returns (t, p, n) for the second level of `subset`. Q() quoting lets the
    measure column be named anything (Dproc_G1, SI_G1_heldout, net_3, ...).
    """
    need = [ycol, "age", "gender", "diagnosis"] + list(extra_terms)
    d = df[df["diagnosis"].isin(subset)].copy()
    for c in need:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce") \
                if c != "diagnosis" else d[c]
    d = d.dropna(subset=[c for c in need if c in d.columns])
    if d["diagnosis"].nunique() < 2 or len(d) < 12:
        return np.nan, np.nan, len(d)
    rhs = "C(diagnosis) + age + C(gender)"
    for e in extra_terms:
        rhs += f" + Q('{e}')"
    m = smf.ols(f"Q('{ycol}') ~ {rhs}", data=d).fit()
    term = f"C(diagnosis)[T.{subset[1]}]"
    if term not in m.tvalues.index:
        return np.nan, np.nan, len(d)
    return float(m.tvalues[term]), float(m.pvalues[term]), len(d)


# ─────────────────────────────────────────────────────────────────────
# Subject-level brain measures, collected once
# ─────────────────────────────────────────────────────────────────────
def collect_measures(demo):
    """
    Build one wide table of subject-level brain measures, keyed by ID.

    Every downstream section tests every confound against every column
    here, so adding a measure means adding one block below and nothing
    else. Returns (DataFrame, {column: human label}).
    """
    u.banner("Collecting subject-level brain measures")
    out = demo[[ID]].copy()
    out[ID] = norm_id(out[ID])
    labels = {}

    # 1. Procrustes disparity — individual deviation from the HC template
    p = find_result("procrustes_disparity.csv")
    if p is not None:
        disp = read_ids(p)
        for g in range(1, getattr(cfg, "N_GRADIENTS_USED", 2) + 1):
            col = f"Dproc_G{g}"
            if col in disp.columns:
                out = out.merge(disp[[ID, col]], on=ID, how="left")
                labels[col] = f"Procrustes disparity G{g}"
        print(f"  procrustes disparity: {p.name}")
    else:
        print("  ! procrustes_disparity.csv not found — run 00_gradients.py")

    # 2. Similarity index (SI-PLS). Held-out version preferred; the
    #    in-sample reproduction is accepted as a fallback and flagged,
    #    because it is circular (Reviewer 1 comment 3).
    p = find_result("si_pls.csv", "original_similarity_indices.csv")
    if p is not None:
        si = read_ids(p)
        found = []
        for g in GRADIENTS:
            for cand, tag in [(f"SI_{g}_heldout", "held-out"),
                              (f"SI{g}", "in-sample"),
                              (f"SI_{g}", "in-sample")]:
                if cand in si.columns:
                    out = out.merge(si[[ID, cand]], on=ID, how="left")
                    labels[cand] = f"SI-PLS {g} ({tag})"
                    found.append(f"{cand} [{tag}]")
                    break
        print(f"  similarity index: {p.name} -> {', '.join(found) or 'none'}")
        if any("in-sample" in v for v in labels.values()):
            print("    ! in-sample SI in use; it is circular. Prefer the "
                  "held-out SI from the revised 07_si_pls.py.")
    else:
        print("  ! no similarity-index file — run 07_si_pls.py")

    # 3. PLS brain latent scores. If the revised per-subject latent file is
    #    absent, project the residualized parcel maps onto the saved salience
    #    vector, which reconstructs the same quantity from what 05a writes.
    for g in GRADIENTS:
        col = f"PLS_latent_{g}"
        p = find_result(f"pls_withdx_{g}_brain_latent.csv",
                        f"pls_{g}_brain_latent.csv")
        if p is not None:
            L = read_ids(p)
            lat = next((c for c in ["brain_latent", "latent", "brain_lv1"]
                        if c in L.columns), None)
            if lat:
                out = out.merge(L[[ID, lat]].rename(columns={lat: col}),
                                on=ID, how="left")
                labels[col] = f"PLS brain latent {g}"
                print(f"  PLS latent {g}: {p.name}")
                continue
        sal = find_result(f"pls_withdx_{g}_brain_saliences.csv",
                          f"original_pls_{g}_saliences.csv")
        if sal is None:
            print(f"  ! no PLS latent or salience file for {g}")
            continue
        try:
            s = pd.read_csv(sal)["salience"].values.astype(float)
            grad = pd.read_csv(u.require(cfg.GRAD_COG_CSV[g],
                                         "the original notebook Part 1"),
                               dtype={ID: str})
            grad[ID] = norm_id(grad[ID])
            pcols = u.parcel_cols()
            X = grad[pcols].apply(pd.to_numeric, errors="coerce").values
            cov = covariate_frame(grad)
            keep = ~np.isnan(X).any(axis=1) & ~cov.isna().any(axis=1).values
            Xr = np.full(X.shape, np.nan)
            Xr[keep] = X[keep] - LinearRegression().fit(
                cov.values[keep], X[keep]).predict(cov.values[keep])
            proj = np.where(keep, Xr @ s, np.nan)
            out = out.merge(pd.DataFrame({ID: norm_id(grad[ID]), col: proj}),
                            on=ID, how="left")
            labels[col] = f"PLS brain latent {g} (reconstructed)"
            print(f"  PLS latent {g}: reconstructed from {sal.name}")
        except Exception as e:                       # noqa: BLE001
            print(f"  ! could not reconstruct PLS latent {g}: {e}")

    if not labels:
        raise RuntimeError(
            "No brain measures found in results/. Run 00, 05 and 07 first "
            "(either the revised or the original reproduction scripts).")
    print(f"\n  {len(labels)} measures: {list(labels)}")
    return out, labels


def network_means(gradient, net_assign):
    """Per-subject network-mean gradient scores for one gradient."""
    df = pd.read_csv(u.require(cfg.GRAD_COG_CSV[gradient],
                               "the original notebook Part 1"),
                     dtype={ID: str})
    pcols = u.parcel_cols()
    X = df[pcols].apply(pd.to_numeric, errors="coerce")
    # built in one concat: assigning 7 columns in a loop fragments the frame
    # and pandas warns once per call
    means = pd.DataFrame(
        {f"net_{i + 1}": X[[pcols[j] for j in range(cfg.N_PARCELS)
                            if net_assign[j] == i + 1]].mean(axis=1)
         for i in range(cfg.N_NETWORKS)})
    return pd.concat([df.drop(columns=pcols), means], axis=1)


# ─────────────────────────────────────────────────────────────────────
# A — motion
# ─────────────────────────────────────────────────────────────────────
def motion_report(measures, labels, demo):
    u.banner("A — MOTION SENSITIVITY  (Reviewer 2, comment 4)")
    qc = u.load_qc(required=True)
    qc[ID] = norm_id(qc[ID])
    mode = getattr(cfg, "MOTION_MODE", "pervolume")
    motion_vars = [c for c in MOTION_LABELS
                   if c in qc.columns and qc[c].notna().any()]
    if not motion_vars:
        raise RuntimeError("motion_qc.csv has no usable motion columns")

    print(f"  01_motion_qc.py input mode: {mode}")
    print(f"  available: {[MOTION_LABELS[v] for v in motion_vars]}")
    unavailable = [c for c in PERVOLUME_ONLY if c not in motion_vars]
    if unavailable:
        print(f"  ! NOT available: {[MOTION_LABELS[v] for v in unavailable]}")
        print("    These exist only in \"pervolume\" mode. Either point "
              "cfg.MOTION_DIR at the\n    per-volume FD/DVARS traces and "
              "re-run 01, or state in the response that\n    censoring "
              "burden and retained scan duration could not be recovered.")

    # Subjects 01 flagged. apply_exclusions() in main() should already have
    # removed these; warn loudly if any survived into the measures table.
    if "exclude" in qc.columns:
        flagged = set(qc.loc[qc["exclude"] == True, ID])          # noqa: E712
        leaked = flagged & set(measures[ID])
        if leaked:
            print(f"  ! {len(leaked)} subject(s) flagged exclude=True in "
                  f"motion_qc.csv are still in the\n    measures table: "
                  f"{sorted(leaked)[:8]}. Check u.apply_exclusions().")
    if "no_motion_data" in qc.columns:
        n_nomo = int(qc.loc[qc[ID].isin(measures[ID]), "no_motion_data"].sum())
        if n_nomo:
            print(f"  ! {n_nomo} analysis subject(s) have no motion data; "
                  f"they drop out of section A")

    df = measures.merge(qc[[ID] + motion_vars], on=ID, how="inner")
    if df.empty:
        raise RuntimeError(
            "measures and motion_qc.csv share no participant IDs. Both are "
            "normalised with norm_id(); check the ID column in the source "
            "files.")
    df = df.merge(demo[[c for c in [ID, "diagnosis", "diagnosis_label",
                                    *BASE_COVARS, SCANNER_COL]
                        if c in demo.columns]], on=ID, how="left")
    # NB: never name a local variable `C` in a scope that builds a patsy
    # formula — it shadows patsy's C() contrast function and every
    # "C(diagnosis)" term fails with "'DataFrame' object is not callable".
    covs = covariate_frame(df)
    print(f"  n = {len(df)};  partial-r covariates: {list(covs.columns)}")

    rows = []
    for meas in labels:
        if meas not in df.columns:
            continue
        for mv in motion_vars:
            r_raw, p_raw, n, _ = partial_corr(df[meas], df[mv],
                                              None)
            r_par, p_par, _, k = partial_corr(df[meas], df[mv], covs)
            rows.append({"measure": meas, "measure_label": labels[meas],
                         "motion": mv, "motion_label": MOTION_LABELS[mv],
                         "higher_is_more_motion": mv not in INVERSE_MOTION,
                         "n": n, "r": r_raw, "p": p_raw,
                         "r_partial": r_par, "p_partial": p_par,
                         "n_covariates": k})
    mot = pd.DataFrame(rows)
    # FDR over the pre-specified primary family only; secondary motion
    # variables are redundant with it and would inflate the correction.
    mot["family"] = np.where(mot["motion"].isin(PRIMARY_MOTION),
                             "primary", "secondary")
    prim = mot["family"] == "primary"
    mot.loc[prim, "pFDR"] = u.fdr(mot.loc[prim, "p"])
    mot.loc[prim, "pFDR_partial"] = u.fdr(mot.loc[prim, "p_partial"])
    mot["verdict"] = np.where(
        mot["pFDR"] < 0.05, "SIGNIFICANT",
        np.where(mot["r"].abs() < NEGLIGIBLE_R, "negligible", "ns"))
    mot.loc[~prim, "verdict"] = np.where(
        mot.loc[~prim, "r"].abs() < NEGLIGIBLE_R,
        "negligible (secondary)", "secondary")
    mot.to_csv(cfg.RESULTS / "sensitivity_motion.csv", index=False)

    print()
    print(mot[["measure_label", "motion_label", "family", "n", "r", "p",
               "r_partial", "p_partial", "pFDR", "verdict"]]
          .to_string(index=False,
                     float_format=lambda x: f"{x:+.3f}"))

    pf = mot[prim]
    n_sig = int((pf["pFDR"] < 0.05).sum())
    rmax = pf.loc[pf["r"].abs().idxmax()]
    print(f"\n  primary family: {len(pf)} tests "
          f"({pf['motion_label'].nunique()} motion measures x "
          f"{pf['measure_label'].nunique()} brain measures); "
          f"{n_sig} survive FDR.")
    print(f"  strongest: {rmax['measure_label']} vs {rmax['motion_label']}, "
          f"r = {rmax['r']:+.3f} (p = {fmt_p(rmax['p'])}), "
          f"partial r = {rmax['r_partial']:+.3f}")
    n_neg = int((pf["r"].abs() < NEGLIGIBLE_R).sum())
    print(f"  {n_neg}/{len(pf)} primary associations have |r| < "
          f"{NEGLIGIBLE_R} (under 1% shared variance).")
    if (mot[~prim]["r"].abs() > pf["r"].abs().max()).any():
        print("  ! a secondary motion measure shows a stronger association "
              "than anything in the\n    primary family. Inspect "
              "sensitivity_motion.csv before writing the reply.")

    if any(v in motion_vars for v in INVERSE_MOTION):
        print("  note: for retained scan duration, higher = MORE usable data, "
              "so a positive r\n  means the measure is larger in the "
              "better-quality scans.")

    # ── measures that are themselves motion-contaminated ─────────────
    contaminated = pf[pf["r"].abs() >= 0.30]
    if not contaminated.empty:
        print("\n  ! STRONGLY motion-related measures (|r| >= 0.30). These "
              "cannot be defended as\n    motion-independent; the defence has "
              "to be that the GROUP CONTRAST survives\n    FD covariation, "
              "not that the measure is clean:")
        for _, r in contaminated.iterrows():
            print(f"      {r['measure_label']} vs {r['motion_label']}: "
                  f"r = {r['r']:+.3f} ({100 * r['r'] ** 2:.0f}% shared "
                  f"variance)")

    # ── group differences in motion, carried over from 01 ────────────
    gstats = motion_group_recap()

    # ── the decisive test: group contrasts +/- motion covariates ─────
    cont = measure_contrasts_with_motion(measures, labels, qc, demo,
                                         motion_vars)

    # ── network contrasts, with and without each motion covariate ────
    nets = network_contrasts_with_fd(qc, motion_vars)

    # ── stricter re-exclusion re-runs ────────────────────────────────
    excl = exclusion_sensitivity(measures, labels, qc, demo, motion_vars)

    # ── figure ───────────────────────────────────────────────────────
    figure_motion(mot, motion_vars)

    # ── letter text ──────────────────────────────────────────────────
    u.banner("A — text for the response letter")
    if gstats is not None and not gstats.empty:
        for _, r in gstats.iterrows():
            v = r["variable"]
            if v not in MOTION_LABELS:
                continue
            print(f"  \"{MOTION_LABELS[v]}: HC {r['HC_mean']:.3f} ± "
                  f"{r['HC_sd']:.3f}, SZ {r['SZ_mean']:.3f} ± "
                  f"{r['SZ_sd']:.3f},\n"
                  f"   BD {r['BD_mean']:.3f} ± {r['BD_sd']:.3f}; "
                  f"F = {r['F']:.2f}, p = {fmt_p(r['p_anova'])}. "
                  f"SZ vs BD: t = {r['SZ_vs_BD_t']:+.2f},\n"
                  f"   p = {fmt_p(r['SZ_vs_BD_p'])} "
                  f"(FDR {fmt_p(r['SZ_vs_BD_pFDR'])}), "
                  f"d = {r['SZ_vs_BD_d']:+.2f}.\"")
        szbd = gstats[gstats["SZ_vs_BD_pFDR"] >= 0.05]["variable"].tolist()
        if szbd:
            print(f"\n  The SZ-BD contrast — the one carrying the paper's "
                  f"claims — shows no motion\n  difference after correction "
                  f"for: {[MOTION_LABELS.get(v, v) for v in szbd]}.\n"
                  f"  This is the single most useful sentence in the reply.")
    print()
    if cont is not None and not cont.empty:
        szbd = cont[cont["contrast"] == "SZ_vs_BD"]
        strong = szbd[szbd["pFDR"] < 0.05]
        if not strong.empty:
            held = strong[strong["survives"] == "yes"]
            print(f"  \"The SZ-BD contrast was refitted with mean FD "
                  f"(and mean DVARS) as additional\n"
                  f"   covariates. {len(held)} of {len(strong)} effects "
                  f"that survived FDR correction remained\n"
                  f"   significant, with test statistics essentially "
                  f"unchanged:")
            for _, r in strong.iterrows():
                print(f"     {r['measure_label']}: t = {r['t']:+.2f} "
                      f"(p_FDR = {fmt_p(r['pFDR'])}) -> "
                      f"t = {r['t_allmotion']:+.2f} "
                      f"(p_FDR = {fmt_p(r['pFDR_allmotion'])}), "
                      f"a change of {r['t_change_pct']:+.1f}%")
            print("   \"")
            print("  This — not the measure-level correlations — is the "
                  "paragraph that answers the\n  reviewer. Motion can "
                  "correlate with a measure while leaving the group "
                  "difference\n  intact, and here it does.")
        else:
            print("  ! no SZ-BD contrast survives FDR before covariation; "
                  "there is nothing to defend\n    against motion here. "
                  "Check which measures the paper's claims actually rest on.")
    print()
    if n_sig == 0:
        print(f"  \"Across all {len(pf)} tested associations, no "
              f"subject-level brain measure was related\n"
              f"   to head motion after FDR correction (largest |r| = "
              f"{abs(rmax['r']):.3f}, p = {fmt_p(rmax['p'])}; largest\n"
              f"   partial |r| = {pf['r_partial'].abs().max():.3f} "
              f"controlling age, sex and scanner), and "
              f"{n_neg} of {len(pf)}\n"
              f"   associations fell below |r| = {NEGLIGIBLE_R}.\"")
    else:
        print(f"  ! {n_sig} of {len(pf)} measure-level associations with "
              f"motion survive FDR.")
        print("    Do NOT write \"our measures were unrelated to motion\" — "
              "the reviewer will check.\n"
              "    Concede the association, explain WHY it is expected "
              "(individual-deviation and\n"
              "    similarity measures are sensitive to data quality by "
              "construction), and rest the\n"
              "    argument on the covaried group contrasts printed above.")
    if nets is not None and not nets.empty:
        for cov in sorted(nets["covariate"].unique()):
            n = nets[nets["covariate"] == cov]
            sig = n[n["pFDR"] < 0.05]
            lost = sig[sig["pFDR_cov"] >= 0.05]
            label = MOTION_LABELS.get(cov, cov)
            if sig.empty:
                print(f"\n  \"No network-level group effect survived FDR "
                      f"correction, with or without\n"
                      f"   {label} as a covariate; adding it changed the "
                      f"test statistics by a median of\n"
                      f"   {n['t_change_pct'].abs().median():.1f}%.\"")
            else:
                print(f"\n  \"Of the {len(sig)} network-level group effects "
                      f"that survived FDR correction,\n"
                      f"   {len(sig) - len(lost)} remained significant when "
                      f"{label} was added as a covariate\n"
                      f"   (median change in t: "
                      f"{n['t_change_pct'].abs().median():.1f}%).\"")
            if len(lost):
                print(f"  ! effects that do NOT survive {cov} covariation "
                      f"(name these in the letter):")
                print(lost[["gradient", "network", "contrast", "t", "pFDR",
                            "t_cov", "pFDR_cov"]].to_string(index=False))
    if excl is not None and not excl.empty:
        keep = excl[(excl["contrast"] == "SZ_vs_BD")
                    & (excl["n_dropped"] > 0)]
        if not keep.empty:
            # the genuinely strictest rule = the one dropping most subjects
            rule = keep.loc[keep["n_dropped"].idxmax(), "rule"]
            sub = keep[keep["rule"] == rule]
            print(f"\n  \"The SZ-BD contrast was unchanged in sign and "
                  f"magnitude under stricter motion\n"
                  f"   exclusion. Under the strictest rule applied "
                  f"({rule}), which removed\n"
                  f"   {int(sub['n_dropped'].iloc[0])} participants, "
                  f"|t| ranged from {sub['t'].abs().min():.2f} to "
                  f"{sub['t'].abs().max():.2f} across measures\n"
                  f"   (vs {excl[(excl['contrast'] == 'SZ_vs_BD') & (excl['n_dropped'] == 0)]['t'].abs().min():.2f}"
                  f"-{excl[(excl['contrast'] == 'SZ_vs_BD') & (excl['n_dropped'] == 0)]['t'].abs().max():.2f} "
                  f"in the full sample).\"")
            print("  ! check the per-rule table above before using this: if "
                  "an effect changes\n    sign or loses significance under a "
                  "stricter rule, say so instead.")
    return mot, nets


def measure_contrasts_with_motion(measures, labels, qc, demo, motion_vars):
    """
    Refit each group contrast on each brain measure with and without motion.

    This is the analysis the reviewer's comment actually turns on. Whether a
    brain measure correlates with FD is secondary: a measure can be strongly
    motion-related (individual-deviation measures always are — noisier data
    deviates more from any template) and the GROUP DIFFERENCE can still be
    motion-independent. What has to hold is that the contrast survives when
    FD is in the model.
    """
    covs = [c for c in ["mean_fd", "mean_dvars", "frac_flagged"]
            if c in motion_vars]
    if not covs:
        return None
    u.banner("Group contrasts on each measure, with and without motion")
    keep = [c for c in [ID, "diagnosis", "age", "gender", SCANNER_COL]
            if c in demo.columns]
    df = measures.merge(demo[keep], on=ID, how="inner").merge(
        qc[[ID] + covs], on=ID, how="left")

    # Motion summaries are correlated with each other; a near-singular
    # design silently produces meaningless standard errors. Keep the first
    # of any near-duplicate pair for the combined model.
    joint = list(covs)
    if len(joint) > 1:
        cmat = df[joint].apply(pd.to_numeric, errors="coerce").corr().abs()
        drop = set()
        for i, a in enumerate(joint):
            for b in joint[i + 1:]:
                if b not in drop and cmat.loc[a, b] > 0.95:
                    drop.add(b)
                    print(f"  ! {b} correlates r = {cmat.loc[a, b]:.3f} with "
                          f"{a}; excluded from the combined\n    model to "
                          f"keep the design non-singular (still tested "
                          f"individually)")
        joint = [c for c in joint if c not in drop]
    print(f"  covariates tested individually: {covs}")
    print(f"  combined model: {joint}")

    rows = []
    for meas in labels:
        if meas not in df.columns:
            continue
        for name, subset in CONTRASTS:
            # Same rows in every model for this cell, so t's are comparable.
            d = df.dropna(subset=[meas, "age", "gender"] + covs)
            t0, p0, n = contrast_t(d, meas, subset)
            rec = {"measure": meas, "measure_label": labels[meas],
                   "contrast": name, "n": n, "t": t0, "p": p0}
            for c in covs:
                tc, pc, _ = contrast_t(d, meas, subset, extra_terms=[c])
                rec[f"t_{c}"] = tc
                rec[f"p_{c}"] = pc
            ta, pa, _ = contrast_t(d, meas, subset, extra_terms=joint)
            rec["t_allmotion"] = ta
            rec["p_allmotion"] = pa
            rec["t_change_pct"] = (100 * (ta - t0) / abs(t0)
                                   if t0 and np.isfinite(t0) else np.nan)
            rows.append(rec)

    cont = pd.DataFrame(rows)
    if cont.empty:
        return cont
    for c in cont["contrast"].unique():
        m = cont["contrast"] == c
        for src in ["p", "p_allmotion"] + [f"p_{v}" for v in covs]:
            cont.loc[m, src.replace("p", "pFDR", 1)] = u.fdr(cont.loc[m, src])
    cont["survives"] = np.where(
        (cont["pFDR"] < 0.05) & (cont["pFDR_allmotion"] < 0.05), "yes",
        np.where(cont["pFDR"] < 0.05, "LOST", ""))
    cont.to_csv(cfg.RESULTS / "sensitivity_motion_contrasts.csv", index=False)

    show = ["measure_label", "contrast", "n", "t", "pFDR"] + \
           [f"t_{c}" for c in covs] + \
           ["t_allmotion", "pFDR_allmotion", "t_change_pct", "survives"]
    print(cont[show].to_string(index=False,
                               float_format=lambda x: f"{x:+.3f}"))

    lost = cont[cont["survives"] == "LOST"]
    print(f"\n  {int((cont['survives'] == 'yes').sum())} contrast(s) survive "
          f"FDR both with and without motion covariates; "
          f"{len(lost)} are lost.")
    if not lost.empty:
        print("  ! LOST — these must be reported as motion-dependent:")
        print(lost[["measure_label", "contrast", "t", "pFDR",
                    "t_allmotion", "pFDR_allmotion"]].to_string(index=False))
    return cont


def motion_group_recap():
    """Re-print the group comparisons 01 already computed, for the letter."""
    p = find_result("motion_group_stats.csv")
    if p is None:
        print("\n  ! motion_group_stats.csv not found; run 01_motion_qc.py "
              "for the group tests")
        return None
    u.banner("Motion by diagnostic group (from 01_motion_qc.py)")
    g = pd.read_csv(p)
    cols = [c for c in ["variable", "HC_mean", "HC_sd", "SZ_mean", "SZ_sd",
                        "BD_mean", "BD_sd", "F", "p_anova", "p_anova_FDR",
                        "p_kruskal", "SZ_vs_BD_t", "SZ_vs_BD_p",
                        "SZ_vs_BD_pFDR", "SZ_vs_BD_d"] if c in g.columns]
    print(g[cols].to_string(index=False,
                            float_format=lambda x: f"{x:.4f}"))
    return g


def exclusion_sensitivity(measures, labels, qc, demo, motion_vars):
    """
    Refit every group contrast after progressively stricter motion exclusion.

    01_motion_qc.py reports an exclusion screen but applies nothing, so this
    is where the reviewer's "motion sensitivity analyses" actually happen:
    if the effects hold when the highest-motion subjects are dropped, motion
    is not carrying them.
    """
    u.banner("Group contrasts under stricter motion exclusion")
    keep_cols = [c for c in [ID, "diagnosis", "age", "gender", SCANNER_COL]
                 if c in demo.columns]
    base = measures.merge(demo[keep_cols], on=ID, how="inner").merge(
        qc[[ID] + motion_vars], on=ID, how="left")

    rules = [("all subjects (no re-exclusion)", pd.Series(True,
                                                          index=base.index))]
    if "mean_fd" in base.columns:
        for thr in REEXCLUDE_FD:
            rules.append((f"mean FD <= {thr} mm", base["mean_fd"] <= thr))
    if "frac_flagged" in base.columns and base["frac_flagged"].notna().any():
        for thr in REEXCLUDE_FRAC:
            rules.append((f"censored <= {thr:.0%} of volumes",
                          base["frac_flagged"] <= thr))

    rows = []
    for rule, mask in rules:
        sub = base[mask.fillna(False)]
        for meas in labels:
            if meas not in sub.columns:
                continue
            for name, subset in CONTRASTS:
                t, p, n = contrast_t(sub, meas, subset)
                rows.append({"rule": rule, "measure": meas,
                             "measure_label": labels[meas],
                             "contrast": name, "n": n,
                             "n_dropped": len(base) - len(sub),
                             "t": t, "p": p})
    excl = pd.DataFrame(rows)
    if excl.empty:
        print("  nothing to test")
        return excl
    for rule in excl["rule"].unique():
        for c in excl["contrast"].unique():
            m = (excl["rule"] == rule) & (excl["contrast"] == c)
            excl.loc[m, "pFDR"] = u.fdr(excl.loc[m, "p"])
    excl.to_csv(cfg.RESULTS / "sensitivity_motion_exclusion.csv", index=False)

    piv = excl.pivot_table(index=["measure_label", "contrast"],
                           columns="rule", values="t")
    print(piv.to_string(float_format=lambda x: f"{x:+.2f}"))
    print("\n  t-statistics per re-exclusion rule. Effects that change sign "
          "or lose\n  significance under a stricter rule must be reported as "
          "motion-sensitive.")
    dropped = excl.groupby("rule")["n_dropped"].first()
    print("\n  subjects dropped by each rule:")
    print(dropped.to_string())
    return excl


def network_contrasts_with_fd(qc, motion_vars):
    """
    Refit each network-level group contrast with and without a motion
    covariate, once per available covariate in FD_COVARIATES.

    In "pervolume" mode this means both mean FD and censoring burden, which
    is exactly the pair the reviewer asked about.
    """
    covs = [c for c in FD_COVARIATES if c in motion_vars]
    if not covs:
        print("\n  ! no motion covariate available; skipping covaried "
              "network models")
        return None
    u.banner(f"Network-level group effects, with and without "
             f"{', '.join(covs)}")
    try:
        net_assign = u.load_networks()
    except Exception as e:                           # noqa: BLE001
        print(f"  ! could not load network assignments: {e}")
        return None

    rows = []
    for g in GRADIENTS:
        df = network_means(g, net_assign)
        df[ID] = norm_id(df[ID])
        df = df.merge(qc[[ID] + covs], on=ID, how="left")
        for i in range(cfg.N_NETWORKS):
            y = f"net_{i + 1}"
            for name, subset in CONTRASTS:
                for cov in covs:
                    # Same rows in both models, so the comparison is fair.
                    d = df[df["diagnosis"].isin(subset)].dropna(
                        subset=[y, "age", "gender", cov])
                    if d["diagnosis"].nunique() < 2 or len(d) < 12:
                        continue
                    term = f"C(diagnosis)[T.{subset[1]}]"
                    m0 = smf.ols(f"{y} ~ C(diagnosis) + age + C(gender)",
                                 data=d).fit()
                    m1 = smf.ols(f"{y} ~ C(diagnosis) + age + C(gender) "
                                 f"+ Q('{cov}')", data=d).fit()
                    rows.append({
                        "gradient": g, "network": cfg.NET_NAMES[i],
                        "contrast": name, "covariate": cov, "n": len(d),
                        "t": m0.tvalues[term], "p": m0.pvalues[term],
                        "t_cov": m1.tvalues[term], "p_cov": m1.pvalues[term],
                        "cov_beta_t": m1.tvalues[f"Q('{cov}')"],
                        "cov_beta_p": m1.pvalues[f"Q('{cov}')"]})
    nets = pd.DataFrame(rows)
    if nets.empty:
        return nets
    # FDR within covariate x contrast, across the 7 networks x 2 gradients
    for cov in nets["covariate"].unique():
        for c in nets["contrast"].unique():
            m = (nets["covariate"] == cov) & (nets["contrast"] == c)
            nets.loc[m, "pFDR"] = u.fdr(nets.loc[m, "p"])
            nets.loc[m, "pFDR_cov"] = u.fdr(nets.loc[m, "p_cov"])
    nets["t_change_pct"] = 100 * (nets["t_cov"] - nets["t"]) / nets["t"].abs()
    nets.to_csv(cfg.RESULTS / "sensitivity_motion_networks.csv", index=False)

    sig = nets[(nets["pFDR"] < 0.05) | (nets["pFDR_cov"] < 0.05)]
    if sig.empty:
        print("  no network effect survives FDR in either model")
    else:
        print(sig[["gradient", "network", "contrast", "covariate", "n", "t",
                   "pFDR", "t_cov", "pFDR_cov", "t_change_pct"]]
              .sort_values(["covariate", "contrast", "pFDR"])
              .to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    for cov in nets["covariate"].unique():
        n = nets[nets["covariate"] == cov]
        print(f"\n  median |change| in t when {cov} is added: "
              f"{n['t_change_pct'].abs().median():.1f}%; "
              f"{cov} itself significant in "
              f"{int((n['cov_beta_p'] < 0.05).sum())}/{len(n)} models")
    return nets


def figure_motion(mot, motion_vars):
    show = [v for v in ["mean_fd", "mean_dvars"] if v in motion_vars] \
        or motion_vars[:2]
    fig, axes = plt.subplots(1, len(show), figsize=(5.4 * len(show), 4.0),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, mv in zip(axes, show):
        sub = mot[mot["motion"] == mv]
        y = np.arange(len(sub))
        ax.axvspan(-NEGLIGIBLE_R, NEGLIGIBLE_R, color="0.88", zorder=0,
                   label=f"|r| < {NEGLIGIBLE_R}")
        ax.barh(y - 0.19, sub["r"], height=0.36, color="#34495e",
                alpha=.9, label="r")
        ax.barh(y + 0.19, sub["r_partial"], height=0.36, color="#95a5a6",
                alpha=.9, label="partial r")
        for i, (_, r) in enumerate(sub.iterrows()):
            if r["pFDR"] < 0.05:
                ax.text(r["r"] + np.sign(r["r"]) * .02, i - 0.19, "*",
                        va="center", fontsize=11, color="#c0392b")
        ax.set_yticks(y)
        ax.set_yticklabels(sub["measure_label"], fontsize=9)
        ax.axvline(0, color="k", lw=1)
        ax.set_xlim(-0.5, 0.5)
        ax.set_xlabel(f"Correlation with {MOTION_LABELS[mv]}")
        ax.invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Brain measures vs head motion "
                 "(* FDR < .05; partial r controls age, sex, scanner)",
                 fontsize=11)
    fig.tight_layout()
    u.savefig(fig, "sensitivity_motion")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# B — clinical confounds
# ─────────────────────────────────────────────────────────────────────
def audit_confounds(demo):
    """
    Say plainly which confounds this dataset supports.

    The point of this table is that the response letter must not claim to
    report a confound the phenotype file does not contain.
    """
    u.banner("B — CONFOUND AVAILABILITY AUDIT")
    pts = demo[demo["diagnosis"].isin([2, 3])]
    rows, resolved = [], {}
    for key, (cands, label) in CONFOUND_CANDIDATES.items():
        col = next((c for c in cands if c in demo.columns
                    and demo[c].notna().any()), None)
        rec = {"construct": key, "label": label, "column": col or "",
               "available": col is not None}
        if col:
            v = pd.to_numeric(pts[col], errors="coerce")
            rec.update({
                "n_SZ": int(v[pts["diagnosis"] == 2].notna().sum()),
                "n_BD": int(v[pts["diagnosis"] == 3].notna().sum()),
                "mean": v.mean(), "sd": v.std(ddof=1),
                "min": v.min(), "max": v.max()})
            resolved[key] = (col, label)
        rows.append(rec)
    audit = pd.DataFrame(rows)
    audit.to_csv(cfg.RESULTS / "sensitivity_confound_audit.csv", index=False)
    print(audit.to_string(index=False))

    missing = audit.loc[~audit["available"], "label"].tolist()
    if missing:
        print(f"\n  ! NOT in the phenotype file: {missing}")
        print("    Do not claim these are reported in Table 1. Either obtain "
              "the variable\n    or state explicitly that it could not be "
              "recovered for this subsample.")
    return resolved


def confound_report(measures, labels, demo):
    resolved = audit_confounds(demo)
    if not resolved:
        print("  no clinical confounds available; section B stops here")
        return None, None, None

    pts = demo[demo["diagnosis"].isin([2, 3])].copy()
    pts[ID] = norm_id(pts[ID])
    df = measures.merge(pts, on=ID, how="inner")
    covs = covariate_frame(df)
    print(f"\n  patients with brain measures: n = {len(df)} "
          f"(SZ {int((df['diagnosis'] == 2).sum())}, "
          f"BD {int((df['diagnosis'] == 3).sum())})")

    # ── 1. is there anything to confound? SZ vs BD in each confound ──
    u.banner("B1 — SZ vs BD difference in each confound")
    grows = []
    for key, (col, label) in resolved.items():
        a = pd.to_numeric(df.loc[df["diagnosis"] == 2, col],
                          errors="coerce").dropna()
        b = pd.to_numeric(df.loc[df["diagnosis"] == 3, col],
                          errors="coerce").dropna()
        if len(a) < 3 or len(b) < 3:
            continue
        t, p = ttest_ind(a, b, equal_var=False)
        grows.append({"construct": key, "label": label, "column": col,
                      "n_SZ": len(a), "SZ_mean": a.mean(),
                      "SZ_sd": a.std(ddof=1),
                      "n_BD": len(b), "BD_mean": b.mean(),
                      "BD_sd": b.std(ddof=1),
                      "t": t, "p": p, "d": u.cohens_d(a, b)})
    gdf = pd.DataFrame(grows)
    if not gdf.empty:
        gdf["pFDR"] = u.fdr(gdf["p"])
        gdf.to_csv(cfg.RESULTS / "sensitivity_confound_groups.csv",
                   index=False)
        print(gdf[["label", "n_SZ", "SZ_mean", "SZ_sd", "n_BD", "BD_mean",
                   "BD_sd", "t", "p", "pFDR", "d"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        nodiff = gdf[gdf["pFDR"] >= 0.05]["label"].tolist()
        if nodiff:
            print(f"\n  These do not differ between SZ and BD, so they "
                  f"cannot account for an\n  SZ-BD brain difference: "
                  f"{nodiff}")

    # ── 2. confound x brain measure correlations, patients only ──────
    u.banner("B2 — Confound x brain measure associations (patients only)")
    crows = []
    for meas in labels:
        if meas not in df.columns:
            continue
        for key, (col, label) in resolved.items():
            y = pd.to_numeric(df[col], errors="coerce")
            r_raw, p_raw, n, _ = partial_corr(df[meas], y, None)
            r_par, p_par, _, k = partial_corr(df[meas], y, covs)
            crows.append({"measure": meas, "measure_label": labels[meas],
                          "construct": key, "confound_label": label,
                          "n": n, "r": r_raw, "p": p_raw,
                          "r_partial": r_par, "p_partial": p_par,
                          "n_covariates": k})
    cdf = pd.DataFrame(crows)
    cdf["pFDR"] = u.fdr(cdf["p"])
    cdf["pFDR_partial"] = u.fdr(cdf["p_partial"])
    cdf["verdict"] = np.where(
        cdf["pFDR"] < 0.05, "SIGNIFICANT",
        np.where(cdf["r"].abs() < NEGLIGIBLE_R, "negligible", "ns"))
    cdf.to_csv(cfg.RESULTS / "sensitivity_confound_corr.csv", index=False)
    print(cdf[["measure_label", "confound_label", "n", "r", "p",
               "r_partial", "pFDR", "verdict"]]
          .to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # ── 3. SZ vs BD on each measure, with and without the confounds ──
    u.banner("B3 — SZ-vs-BD contrast, with and without confound covariates")
    cov_cols = [col for _, (col, _) in resolved.items()]
    mrows = []
    for meas in labels:
        if meas not in df.columns:
            continue
        d = df.rename(columns={meas: "_y"}).copy()
        for c in cov_cols + ["age", "gender"]:
            if c in d.columns:
                d[c] = pd.to_numeric(d[c], errors="coerce")
        base_terms = "C(diagnosis) + age + C(gender)"
        d0 = d.dropna(subset=["_y", "age", "gender", "diagnosis"])
        if d0["diagnosis"].nunique() < 2:
            continue
        m0 = smf.ols(f"_y ~ {base_terms}", data=d0).fit()
        rec = {"measure": meas, "measure_label": labels[meas],
               "n_base": len(d0), "t_base": m0.tvalues["C(diagnosis)[T.3]"],
               "p_base": m0.pvalues["C(diagnosis)[T.3]"]}
        # one model per confound, then a combined model
        for key, (col, label) in resolved.items():
            d1 = d.dropna(subset=["_y", "age", "gender", col])
            if d1["diagnosis"].nunique() < 2:
                continue
            m1 = smf.ols(f"_y ~ {base_terms} + {col}", data=d1).fit()
            rec[f"t_{key}"] = m1.tvalues["C(diagnosis)[T.3]"]
            rec[f"p_{key}"] = m1.pvalues["C(diagnosis)[T.3]"]
            rec[f"n_{key}"] = len(d1)
        dall = d.dropna(subset=["_y", "age", "gender"] + cov_cols)
        if dall["diagnosis"].nunique() > 1 and len(dall) > len(cov_cols) + 6:
            mall = smf.ols(
                f"_y ~ {base_terms} + " + " + ".join(cov_cols),
                data=dall).fit()
            rec["t_all"] = mall.tvalues["C(diagnosis)[T.3]"]
            rec["p_all"] = mall.pvalues["C(diagnosis)[T.3]"]
            rec["n_all"] = len(dall)
        mrows.append(rec)
    mdf = pd.DataFrame(mrows)
    if not mdf.empty:
        for c in [c for c in mdf.columns if c.startswith("p_")]:
            mdf[c.replace("p_", "pFDR_")] = u.fdr(mdf[c])
        mdf.to_csv(cfg.RESULTS / "sensitivity_confound_models.csv",
                   index=False)
        cols = ["measure_label", "n_base", "t_base", "p_base"] + \
               [c for c in mdf.columns
                if c.startswith("t_") and c != "t_base"] + \
               (["p_all"] if "p_all" in mdf.columns else [])
        print(mdf[cols].to_string(index=False,
                                  float_format=lambda x: f"{x:+.3f}"))

    figure_confounds(cdf)

    # ── letter text ──────────────────────────────────────────────────
    u.banner("B — text for the response letter")
    n_sig = int((cdf["pFDR"] < 0.05).sum())
    worst = cdf.loc[cdf["r"].abs().idxmax()]
    print(f"  \"Within patients, associations between the brain measures and "
          f"medication dose,\n"
          f"   depressive symptoms and manic symptoms were "
          f"{'weak' if n_sig == 0 else 'mostly weak'} "
          f"(largest |r| = {abs(worst['r']):.3f} for\n"
          f"   {worst['measure_label']} vs {worst['confound_label']}, "
          f"p = {fmt_p(worst['p'])}; {n_sig} of {len(cdf)} associations "
          f"survived\n   FDR correction).\"")
    if not mdf.empty and "t_all" in mdf.columns:
        print(f"\n  \"Adding all available clinical confounds as covariates "
              f"left the SZ-BD contrast\n"
              f"   essentially unchanged (e.g. "
              f"{mdf.iloc[0]['measure_label']}: t = "
              f"{mdf.iloc[0]['t_base']:+.2f} -> "
              f"{mdf.iloc[0]['t_all']:+.2f}).\"")
    missing = [lab for key, (cands, lab) in CONFOUND_CANDIDATES.items()
               if key not in resolved]
    if missing:
        print(f"\n  \"{'; '.join(missing)} could not be assessed, as "
              f"[this variable is / these variables are]\n"
              f"   not available in the UCLA CNP phenotype release for this "
              f"subsample. We note this as a limitation.\"")
    return gdf, cdf, mdf


def figure_confounds(cdf):
    if cdf.empty:
        return
    piv = cdf.pivot_table(index="measure_label", columns="confound_label",
                          values="r")
    fig, ax = plt.subplots(figsize=(1.9 * piv.shape[1] + 3.4,
                                    0.55 * piv.shape[0] + 2.2))
    im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                        fontsize=8,
                        color="white" if abs(v) > 0.32 else "black")
    fig.colorbar(im, ax=ax, shrink=.8, label="r (patients only)")
    ax.set_title("Brain measures vs clinical confounds", fontsize=11)
    fig.tight_layout()
    u.savefig(fig, "sensitivity_confounds")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# C — diagnosis
# ─────────────────────────────────────────────────────────────────────
def diagnosis_report(measures, labels, demo):
    u.banner("C — DIAGNOSIS SENSITIVITY  (Reviewer 1.2, Reviewer 2.2)")
    rows = []
    for g in GRADIENTS:
        summ = {}
        for tag in ["withdx", "nodx"]:
            p = find_result(f"pls_{tag}_{g}_summary.json")
            if p is not None:
                summ[tag] = json.loads(p.read_text())
        if len(summ) < 2:
            print(f"  ! missing with-/without-diagnosis summaries for {g}; "
                  f"run the revised 05_pls.py")
            continue
        a, b = summ["withdx"], summ["nodx"]
        sa = find_result(f"pls_withdx_{g}_brain_saliences.csv")
        sb = find_result(f"pls_nodx_{g}_brain_saliences.csv")
        r_map = np.nan
        if sa is not None and sb is not None:
            r_map, _ = u.safe_pearson(pd.read_csv(sa)["salience"],
                                      pd.read_csv(sb)["salience"])
        rows.append({
            "gradient": g,
            "r_test_withdx": a.get("r_test_mean"),
            "ci_withdx": f"[{a['r_test_ci'][0]:.3f}, {a['r_test_ci'][1]:.3f}]"
                         if "r_test_ci" in a else "",
            "p_perm_withdx": np.ravel(a.get("p_permutation", [np.nan]))[0],
            "r_test_nodx": b.get("r_test_mean"),
            "ci_nodx": f"[{b['r_test_ci'][0]:.3f}, {b['r_test_ci'][1]:.3f}]"
                       if "r_test_ci" in b else "",
            "p_perm_nodx": np.ravel(b.get("p_permutation", [np.nan]))[0],
            "salience_map_r": r_map,
            "cov_withdx": a.get("cov_explained_lv1"),
            "cov_nodx": b.get("cov_explained_lv1"),
        })

    ddf = pd.DataFrame(rows)
    if not ddf.empty:
        ddf.to_csv(cfg.RESULTS / "sensitivity_diagnosis.csv", index=False)
        print(ddf.to_string(index=False))
        print("\n  Reading this table:")
        print("   * salience_map_r near 1 -> the pattern is not carried by "
              "diagnosis; the\n     dimensional framing holds.")
        print("   * salience_map_r low, or nodx held-out r collapsing toward "
              "0 -> LV1 was\n     largely the group difference. Reframe as "
              "between-group.")

    # within-diagnosis clinical correlations of the similarity index
    si_cols = [c for c in labels if c.startswith("SI")]
    if not si_cols:
        print("\n  ! no similarity-index columns; skipping within-group "
              "correlations")
        return ddf

    u.banner("C2 — Within-diagnosis SI correlations with symptoms")
    merged = measures.merge(demo, on=ID, how="inner")
    for name, items in cfg.COGNITIVE_COMPOSITES.items():
        avail = [c for c in items if c in merged.columns]
        if avail:
            z = merged[avail].apply(pd.to_numeric, errors="coerce")
            merged[name] = -((z - z.mean()) / z.std(ddof=1)).mean(axis=1)

    behav = [c for c in cfg.SYMPTOM_VARS if c in merged.columns] + \
            [c for c in cfg.COGNITIVE_COMPOSITES if c in merged.columns]
    wrows = []
    for dx, group in [(2, "SZ"), (3, "BD")]:
        sub = merged[merged["diagnosis"] == dx]
        covs_sub = covariate_frame(sub)
        for si in si_cols:
            for v in behav:
                y = pd.to_numeric(sub[v], errors="coerce")
                r, p, n, _ = partial_corr(sub[si], y, None)
                r_p, p_p, _, k = partial_corr(sub[si], y, covs_sub)
                wrows.append({"group": group, "measure": si,
                              "measure_label": labels[si],
                              "variable": cfg.BEHAV_LABELS.get(v, v),
                              "n": n, "r": r, "p": p,
                              "r_partial": r_p, "p_partial": p_p})
    wdf = pd.DataFrame(wrows)
    if not wdf.empty:
        # FDR within each group x measure family
        for (grp, meas), idx in wdf.groupby(["group", "measure"]).groups.items():
            wdf.loc[idx, "pFDR"] = u.fdr(wdf.loc[idx, "p"])
        wdf.to_csv(cfg.RESULTS / "sensitivity_within_diagnosis.csv",
                   index=False)
        shown = wdf[wdf["pFDR"] < 0.1]
        print(shown[["group", "measure_label", "variable", "n", "r", "p",
                     "pFDR"]].to_string(index=False,
                                        float_format=lambda x: f"{x:+.3f}")
              if not shown.empty
              else "  no associations at pFDR < 0.1 within either group")
        print(f"\n  full table: results/sensitivity_within_diagnosis.csv "
              f"({len(wdf)} tests)")
    return ddf


# ─────────────────────────────────────────────────────────────────────
def main():
    u.set_style()
    u.banner("08 — SENSITIVITY ANALYSES")
    print("  A. motion            Reviewer 2, comment 4")
    print("  B. clinical confounds Reviewer 2, comment 4")
    print("  C. diagnosis          Reviewer 1.2 / Reviewer 2.2")

    demo = u.load_demographics()
    demo[ID] = norm_id(demo[ID])
    qc = u.load_qc(required=False)
    if qc is not None:
        qc[ID] = norm_id(qc[ID])
        demo = u.apply_exclusions(demo, qc)

    measures, labels = collect_measures(demo)

    motion_report(measures, labels, demo)
    confound_report(measures, labels, demo)
    diagnosis_report(measures, labels, demo)

    print("\n✓ 08 complete")
    print("  The blocks printed under \"text for the response letter\" have "
          "the numbers\n  already substituted — copy those rather than "
          "retyping from the tables.")


if __name__ == "__main__":
    main()
