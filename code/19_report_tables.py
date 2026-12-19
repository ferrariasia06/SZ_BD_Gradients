"""
19_report_tables.py
===================
The reporting tables the revision needs: every categorical contrast with its
effect size, confidence interval, UNCORRECTED p and FDR-corrected p side by
side.

    python 19_report_tables.py            # all three
    python 19_report_tables.py N S P      # network / subcortical / procrustes

Why this exists
---------------
Reviewer 1 comment 5 asks for effect sizes and confidence intervals on the
primary results, which the published tables do not carry.

It also fixes a reporting error. The Results section reports seven
network-level contrasts as "pFDR", but those values are the UNCORRECTED p from
results/original_network_stats.csv. Only one of the seven survives FDR
correction (gradient 2, frontoparietal, HC vs patients). The same applies to
the subcortical table, where no contrast survives FDR anywhere and the
significant-looking rows are flagged 'u' for uncorrected in the file itself.

The decision (Asia, 23 Oct) is to KEEP these results and report them honestly
rather than drop them: uncorrected p and FDR-corrected p in the same table,
with the surviving contrast marked, and the text describing the rest as
uncorrected trends. Every column below is written so that the text can be
written straight off the table without a judgement call.

Outputs, in results/:
    table_network_full.csv       56 contrasts: beta, 95% CI, d, t, p, pFDR
    table_subcortical_full.csv   56 contrasts: d, bootstrap 95% CI, t, p, pFDR
    table_procrustes_full.csv     8 contrasts: d, bootstrap 95% CI, U, p, pFDR
"""

import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import ttest_ind, mannwhitneyu

import config as cfg
import utils as u

N_BOOT = 5000
SEED = 20260914
REGIONS = ["Thalamus", "Caudate", "Putamen", "Pallidum", "Hippocampus",
           "Amygdala", "Accumbens"]

# (label, group coded 0, group coded 1) — diagnosis 1 = HC, 2 = SZ, 3 = BD.
# Names match 03_network_models.py and original_subcortical_stats.py.
CONTRASTS = [("HC_vs_SCZ", [1], [2]),
             ("HC_vs_BD", [1], [3]),
             ("HC_vs_PT", [1], [2, 3]),
             ("SZ_vs_BD", [2], [3])]


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def boot_ci_d(a, b, n=N_BOOT, seed=SEED):
    """Percentile CI on Cohen's d, resampling within each group."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    vals = np.empty(n)
    for i in range(n):
        vals[i] = cohens_d(rng.choice(a, len(a), replace=True),
                           rng.choice(b, len(b), replace=True))
    ok = np.isfinite(vals)
    return (np.percentile(vals[ok], 2.5), np.percentile(vals[ok], 97.5))


def add_fdr(df, within=("Contrast",)):
    """FDR within each contrast, across every row of that contrast."""
    df["p_FDR"] = np.nan
    for _, idx in df.groupby(list(within)).groups.items():
        df.loc[idx, "p_FDR"] = u.fdr(df.loc[idx, "p_unc"].values)
    df["survives_FDR"] = df["p_FDR"] < .05
    return df


def report(df, name, path):
    df.to_csv(cfg.RESULTS / path, index=False)
    n_raw = int((df["p_unc"] < .05).sum())
    n_fdr = int(df["survives_FDR"].sum())
    print(f"  saved results/{path}  ({len(df)} contrasts)")
    print(f"  p_unc < .05: {n_raw}     survives FDR: {n_fdr}")
    sig = df[df["p_unc"] < .05].sort_values("p_unc")
    if len(sig):
        cols = [c for c in ("Gradient", "Network", "Region", "Contrast", "d",
                            "ci_lo", "ci_hi", "t", "p_unc", "p_FDR",
                            "survives_FDR") if c in sig.columns]
        print(sig[cols].to_string(index=False,
                                  float_format=lambda v: f"{v:.4f}"))
    print(f"\n  → In the text, report p_unc as uncorrected and p_FDR as corrected. "
          f"{n_fdr} of {len(df)} {name} contrasts survive correction.\n")


# ═════════════════════════════════════════════════════════════════════
def section_N():
    u.banner("N — network-level contrasts, with effect sizes and both p values")
    rows = []
    for g in ["G1", "G2"]:
        df = pd.read_csv(cfg.GRAD_COG_CSV[g])
        df["diagnosis2"] = np.where(df["diagnosis"] == 1, 1, 2)
        net, pcols = u.load_networks(), u.parcel_cols()
        for i in range(cfg.N_NETWORKS):
            cols = [pcols[j] for j in range(cfg.N_PARCELS) if net[j] == i + 1]
            df[f"net_{i+1}"] = df[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)

        for i in range(cfg.N_NETWORKS):
            for name, g0, g1 in CONTRASTS:
                d = df[df["diagnosis"].isin(g0 + g1)].copy()
                d["grp"] = d["diagnosis"].isin(g1).astype(int)
                d = d.dropna(subset=[f"net_{i+1}"] + list(cfg.COVARIATES))
                if d["grp"].nunique() < 2:
                    continue
                m = smf.ols(f"net_{i+1} ~ grp + age + C(gender)", data=d).fit()
                ci = m.conf_int().loc["grp"]
                t = m.tvalues["grp"]
                n0 = int((d["grp"] == 0).sum()); n1 = int((d["grp"] == 1).sum())
                a = d.loc[d["grp"] == 0, f"net_{i+1}"]
                b = d.loc[d["grp"] == 1, f"net_{i+1}"]
                lo, hi = boot_ci_d(a, b)
                rows.append(dict(Gradient=g, Network=cfg.NET_NAMES[i],
                                 Contrast=name, n_0=n0, n_1=n1,
                                 beta=m.params["grp"], beta_lo=ci[0], beta_hi=ci[1],
                                 d=t * np.sqrt(1/n0 + 1/n1), ci_lo=lo, ci_hi=hi,
                                 t=t, p_unc=m.pvalues["grp"]))
    report(add_fdr(pd.DataFrame(rows)), "network", "table_network_full.csv")


def section_S():
    u.banner("S — subcortical projections, with effect sizes and both p values")
    df = pd.read_csv(u.require_file(cfg.RESULTS / "original_subcortical_projections.csv",
                                    "04_subcortical.py"))
    rows = []
    for g in ["G1", "G2"]:
        for reg in REGIONS:
            col = f"{g}_{reg}"
            if col not in df.columns:
                continue
            for name, g0, g1 in CONTRASTS:
                a = df.loc[df["diagnosis"].isin(g0), col].dropna().values
                b = df.loc[df["diagnosis"].isin(g1), col].dropna().values
                if len(a) < 3 or len(b) < 3:
                    continue
                t, p = ttest_ind(a, b, equal_var=True)
                lo, hi = boot_ci_d(a, b)
                rows.append(dict(Gradient=g, Region=reg, Contrast=name,
                                 n_0=len(a), n_1=len(b), d=cohens_d(a, b),
                                 ci_lo=lo, ci_hi=hi, t=t, p_unc=p))
    report(add_fdr(pd.DataFrame(rows)), "subcortical", "table_subcortical_full.csv")


def section_P():
    u.banner("P — Procrustes disparity, the primary categorical measure")
    df = pd.read_csv(u.require_file(cfg.RESULTS / "procrustes_disparity.csv",
                                    "00_gradients.py"))
    rows = []
    for g in ["G1", "G2"]:
        col = f"Dproc_{g}"
        for name, g0, g1 in CONTRASTS:
            a = df.loc[df["diagnosis"].isin(g0), col].dropna().values
            b = df.loc[df["diagnosis"].isin(g1), col].dropna().values
            U, p = mannwhitneyu(a, b, alternative="two-sided")
            lo, hi = boot_ci_d(a, b)
            rows.append(dict(Gradient=g, Contrast=name, n_0=len(a), n_1=len(b),
                             d=cohens_d(a, b), ci_lo=lo, ci_hi=hi,
                             U=U, t=np.nan, p_unc=p))
    out = add_fdr(pd.DataFrame(rows), within=("Gradient",))
    report(out, "Procrustes", "table_procrustes_full.csv")
    print("  These are the contrasts the paper's categorical claims rest on, and the")
    print("  ones Reviewer 1 comment 5 asks for intervals on. They involve no PLS.")


SECTIONS = {"N": section_N, "S": section_S, "P": section_P}

if __name__ == "__main__":
    which = [a.upper() for a in sys.argv[1:]] or list(SECTIONS)
    bad = [w for w in which if w not in SECTIONS]
    if bad:
        raise SystemExit(f"unknown section(s) {bad}; choose from {list(SECTIONS)}")
    for w in which:
        SECTIONS[w]()
    print("Done. Every table carries p_unc and p_FDR side by side — report both.")
