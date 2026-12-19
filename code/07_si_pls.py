"""
07_si_pls.py
============
PLS-derived similarity index (SI-PLS), computed OUT OF FOLD.

The circularity Reviewer 1 comment 3 identified is that SI-PLS was previously
correlated with symptoms in the same patients whose data produced the salience
map. Here each patient's SI-PLS comes only from folds in which that patient was
held out: the salience map is estimated on the training fold, the patient's
residualized gradient map is correlated with it, and the values are averaged
across the repeats in which the patient was in the test set.

Healthy controls never enter any PLS fit, so their SI-PLS uses the full-sample
patient salience map. HC comparisons remain the inferentially clean contrast,
as the manuscript already argues.

The in-sample (descriptive) version is also computed so the two can be compared
directly. Report the held-out version for anything inferential.

Outputs
-------
results/si_pls.csv
results/si_pls_group_stats.csv
results/si_pls_clinical.csv        -> Supplementary Figure S3
figures/si_pls_space.png           -> Figure 4A
figures/si_pls_groups.png          -> Figure 4B
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.model_selection import RepeatedStratifiedKFold
from scipy.stats import f_oneway, ttest_ind, chi2

import config as cfg
import utils as u


def _load_script(name, required_attrs=()):
    """
    Import a sibling pipeline script by file path.

    Defined locally rather than imported from utils so that an out-of-date
    utils.py cannot break this script. Module names starting with a digit
    cannot be imported with a normal import statement.
    """
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parent / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(
            f"\n  Missing: {path}"
            f"\n  {name}.py must sit in the same folder as this script.")

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)

    missing = [a for a in required_attrs if not hasattr(mod, a)]
    if missing:
        raise AttributeError(
            f"\n  {path} loaded but is missing: {missing}"
            f"\n  That copy is out of date. Replace it with the current"
            f" version and delete\n  any __pycache__ folder alongside it.")
    return mod


# plsc_bridge.py exposes the PLS-C engine from ucla_pls/scripts/plsc_core.py,
# which is what every number in the revision comes from. It replaces the
# former "05_pls" import: 05_pls_original.py defines none of these functions
# and 05_pls_inner.py defaults to sklearn PLSRegression. See plsc_bridge.py.
pls = _load_script("plsc_bridge", required_attrs=(
    "build_matrices", "fit_fold", "plsc", "zscore_fit", "zscore_apply",
    "align_sign"))

MODEL = "withdx"


def heldout_si(gradient):
    """Per-patient out-of-fold SI-PLS, plus HC values from the full-sample map."""
    X, Y, C, strata, y_cols, sub = pls.build_matrices(
        gradient, include_diagnosis=(MODEL == "withdx"))

    # full-sample reference solution, for HC and for the descriptive version
    # X is residualised for covariates then z-scored; Y is z-scored only.
    # That is the plsc_core convention and the one the reported results use.
    # (Previously Y was residualised here too, which made this reference
    # solution differ from the PLS-C solution in the response letter.)
    Xr = u.residualize(X, C)
    Xs = pls.zscore_apply(Xr, pls.zscore_fit(Xr))
    Ys = pls.zscore_apply(Y, pls.zscore_fit(Y))
    U, _, V = pls.plsc(Xs, Ys)
    u_ref = U[:, 0]

    cv = RepeatedStratifiedKFold(n_splits=cfg.CV_OUTER_FOLDS,
                                 n_repeats=cfg.CV_REPEATS,
                                 random_state=cfg.CV_SEED)
    acc = {i: [] for i in range(len(X))}
    for tr, te in cv.split(X, strata):
        f = pls.fit_fold(X[tr], Y[tr], C[tr], X[te], Y[te], C[te])
        uu, _ = pls.align_sign(f["u"], f["v"], u_ref)
        Xte = u.apply_residualizer(X[te], C[te], f["resid_x"])
        Xte = pls.zscore_apply(Xte, f["scaler_x"])
        for row, i in enumerate(te):
            acc[i].append(u.safe_pearson(Xte[row], uu)[0])

    si_out = np.array([np.nanmean(acc[i]) if acc[i] else np.nan
                       for i in range(len(X))])
    si_in = np.array([u.safe_pearson(Xs[i], u_ref)[0] for i in range(len(X))])

    pat = pd.DataFrame({
        "participant_id_num": sub["participant_id_num"].values,
        "diagnosis": sub["diagnosis"].values,
        f"SI_{gradient}_heldout": si_out,
        f"SI_{gradient}_insample": si_in,
    })

    # ── healthy controls ─────────────────────────────────────────────
    dfg = u.load_gradient_table(gradient)
    qc = u.load_qc(required=False)
    if qc is not None:
        dfg = u.apply_exclusions(dfg, qc, verbose=False)
    hc = dfg[dfg["diagnosis"] == 1].dropna(subset=u.parcel_cols() + cfg.COVARIATES)

    # residualization fitted on patients, applied to HC — HC must not
    # influence the space they are being compared against
    rx = u.fit_residualizer(X, C)
    Xhc = u.apply_residualizer(
        hc[u.parcel_cols()].values.astype(float),
        hc[cfg.COVARIATES].values.astype(float), rx)
    Xhc = pls.zscore_apply(Xhc, pls.zscore_fit(Xr))
    si_hc = np.array([u.safe_pearson(row, u_ref)[0] for row in Xhc])

    ctrl = pd.DataFrame({
        "participant_id_num": hc["participant_id_num"].values,
        "diagnosis": 1,
        f"SI_{gradient}_heldout": si_hc,     # HC are always out of sample
        f"SI_{gradient}_insample": si_hc,
    })
    return pd.concat([pat, ctrl], ignore_index=True)


def group_tests(df, col):
    groups = {g: df.loc[df["diagnosis_label"] == g, col].dropna().values
              for g in ["HC", "SZ", "BD"]}
    F, p = f_oneway(*groups.values())
    rows = [{"measure": col, "test": "ANOVA", "stat": F, "p": p}]
    for a, b in [("HC", "SZ"), ("HC", "BD"), ("SZ", "BD")]:
        t, pp = ttest_ind(groups[a], groups[b], equal_var=False)
        rows.append({"measure": col, "test": f"{a}_vs_{b}", "stat": t, "p": pp,
                     "d": u.cohens_d(groups[a], groups[b])})
    return rows


def main():
    u.set_style()
    u.banner("07 — SI-PLS (held out)")

    si = None
    for g in ["G1", "G2"]:
        print(f"  {g} ...")
        part = heldout_si(g)
        si = part if si is None else si.merge(
            part.drop(columns=["diagnosis"]), on="participant_id_num", how="outer")

    si["diagnosis_label"] = si["diagnosis"].map(cfg.DIAG_LABEL)
    si.to_csv(cfg.RESULTS / "si_pls.csv", index=False)
    print(f"  saved results/si_pls.csv  ({len(si)} subjects)")

    for g in ["G1", "G2"]:
        a = si[f"SI_{g}_heldout"]
        b = si[f"SI_{g}_insample"]
        r, _ = u.safe_pearson(a, b)
        print(f"  {g}: held-out vs in-sample r = {r:.3f}")

    # ── group comparisons ────────────────────────────────────────────
    u.banner("Group differences")
    rows = []
    for g in ["G1", "G2"]:
        for suffix in ["heldout", "insample"]:
            rows += group_tests(si, f"SI_{g}_{suffix}")
    stats = pd.DataFrame(rows)
    stats["pFDR"] = u.fdr(stats["p"])
    stats["sig"] = stats["pFDR"].apply(u.stars)
    stats.to_csv(cfg.RESULTS / "si_pls_group_stats.csv", index=False)
    print(stats.to_string(index=False))

    # ── clinical correlations, patients only, held-out values ────────
    u.banner("Clinical correlations (held-out SI-PLS)")
    demo = u.load_demographics()
    for name, items in cfg.COGNITIVE_COMPOSITES.items():
        avail = [c for c in items if c in demo.columns]
        if avail:
            z = demo[avail].apply(pd.to_numeric, errors="coerce")
            z = (z - z.mean()) / z.std(ddof=1)
            demo[name] = -z.mean(axis=1)

    merged = si.merge(demo, on="participant_id_num", how="left",
                      suffixes=("", "_demo"))
    pts = merged[merged["diagnosis"] != 1]

    behav = [c for c in cfg.SYMPTOM_VARS if c in pts.columns] + \
            [c for c in cfg.COGNITIVE_COMPOSITES if c in pts.columns]

    crows = []
    for g in ["G1", "G2"]:
        for v in behav:
            r, p = u.safe_pearson(pts[f"SI_{g}_heldout"],
                                  pd.to_numeric(pts[v], errors="coerce"))
            lo, hi = u.corr_ci(r, pts[v].notna().sum())
            crows.append({"gradient": g, "variable": v,
                          "label": cfg.BEHAV_LABELS.get(v, v),
                          "r": r, "p": p, "ci_lo": lo, "ci_hi": hi})
    cdf = pd.DataFrame(crows)
    for g in cdf["gradient"].unique():
        m = cdf["gradient"] == g
        cdf.loc[m, "pFDR"] = u.fdr(cdf.loc[m, "p"])
    cdf["sig"] = cdf["pFDR"].apply(u.stars)
    cdf.to_csv(cfg.RESULTS / "si_pls_clinical.csv", index=False)
    print(cdf.to_string(index=False))

    # ── Figure 4A ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for g in ["HC", "SZ", "BD"]:
        d = si[si["diagnosis_label"] == g]
        x, y = d["SI_G1_heldout"], d["SI_G2_heldout"]
        ax.scatter(x, y, s=26, alpha=.75, label=g, color=cfg.GROUP_COLORS[g],
                   edgecolor="white", linewidth=.5)
        ok = x.notna() & y.notna()
        if ok.sum() > 3:
            cov = np.cov(x[ok], y[ok])
            vals, vecs = np.linalg.eigh(cov)
            order = vals.argsort()[::-1]
            vals, vecs = vals[order], vecs[:, order]
            ang = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
            w, h = 2 * np.sqrt(vals * chi2.ppf(0.95, 2))
            ax.add_patch(Ellipse((x[ok].mean(), y[ok].mean()), w, h, angle=ang,
                                 facecolor="none", edgecolor=cfg.GROUP_COLORS[g],
                                 lw=1.6, ls="--", alpha=.8))
    ax.axhline(0, c="grey", lw=.8)
    ax.axvline(0, c="grey", lw=.8)
    ax.set_xlabel("SI-PLS G1 (held out)")
    ax.set_ylabel("SI-PLS G2 (held out)")
    ax.legend(frameon=False)
    fig.tight_layout()
    u.savefig(fig, "si_pls_space")
    plt.close(fig)

    # ── Figure 4B ────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, g in zip(axes, ["G1", "G2"]):
        data = [si.loc[si["diagnosis_label"] == grp, f"SI_{g}_heldout"].dropna()
                for grp in ["HC", "SZ", "BD"]]
        parts = ax.violinplot(data, showmedians=True, widths=.8)
        for pc, grp in zip(parts["bodies"], ["HC", "SZ", "BD"]):
            pc.set_facecolor(cfg.GROUP_COLORS[grp])
            pc.set_alpha(.6)
        for i, (d, grp) in enumerate(zip(data, ["HC", "SZ", "BD"]), 1):
            ax.scatter(np.random.normal(i, .05, len(d)), d, s=8,
                       color=cfg.GROUP_COLORS[grp], alpha=.8, zorder=3)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["HC", "SZ", "BD"])
        ax.set_ylabel(f"SI-PLS {g}")
    fig.tight_layout()
    u.savefig(fig, "si_pls_groups")
    plt.close(fig)

    print("\n✓ 07 complete")


if __name__ == "__main__":
    main()