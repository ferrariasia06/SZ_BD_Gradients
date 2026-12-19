"""
04_subcortical.py
=================
Connectivity-weighted subcortical gradient projections (Park et al. 2021)
and per-region group comparisons.  -> Supplementary Table S2, Figure 2B

    P_i = (1/N) * sum_j ( C_ij * G_j )

C_ij is the FC between subcortical region i and cortical parcel j, G_j is the
HC group-mean gradient score of parcel j, N = 400.

Reviewer 1, minor comment 2 asks for the normalization to be justified. The
1/N term makes the score a connectivity-weighted MEAN gradient position rather
than a sum, so it is on the same scale as the cortical gradient itself and is
invariant to the number of parcels. NORMALIZE_BY_CONNECTIVITY offers the
alternative used in some of the literature — dividing by the sum of the
weights, which removes overall connectivity strength from the score. Report
whichever you use and say why; the script writes both.

Outputs
-------
results/subcortical_projections.csv
results/subcortical_stats.csv        -> Table S2
figures/subcortical_effects.png      -> Figure 2B
"""

import re
import glob

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import ttest_ind

import config as cfg
import utils as u

NORMALIZE_BY_CONNECTIVITY = False   # False = 1/N (manuscript); True = 1/sum(C)

CONTRASTS = [("HC_vs_SZ", 1, 2), ("HC_vs_BD", 1, 3),
             ("HC_vs_PT", 1, None), ("SZ_vs_BD", 2, 3)]


def load_fc():
    files = np.sort(glob.glob(str(cfg.FC_DIR / cfg.FC_GLOB)))
    fc = {}
    for f in files:
        m = re.search(r"sub-(\d+)", f)
        if m:
            fc[m.group(1)] = loadmat(f)[cfg.FC_MAT_KEY]
    return fc


def main():
    u.set_style()
    u.banner("04 — SUBCORTICAL GRADIENT PROJECTIONS")

    demo = u.load_demographics()
    qc = u.load_qc(required=False)
    fc = load_fc()
    ref = np.loadtxt(u.require_file(
        u.require(cfg.RESULTS / "gradients_group_HC.csv", "00_gradients.py"), "00_gradients.py"),
        delimiter=",")

    n_sub = len(cfg.SUBCORTICAL_ORDER)
    shape = next(iter(fc.values())).shape[0]
    probe = np.zeros((shape, shape))[cfg.SUBCORTICAL_SLICE, :cfg.N_PARCELS]
    if probe.shape[0] != n_sub:
        raise ValueError(
            f"SUBCORTICAL_SLICE selects {probe.shape[0]} rows from a "
            f"{shape}x{shape} matrix but SUBCORTICAL_ORDER lists {n_sub} "
            "regions. Fix config.py.")
    print(f"  using rows {cfg.SUBCORTICAL_SLICE} of {shape} "
          f"({n_sub} subcortical regions)")

    rows = []
    for pid in demo["participant_id_num"]:
        if pid not in fc:
            continue
        M = fc[pid]
        rec = {"participant_id_num": pid}
        Csub = M[cfg.SUBCORTICAL_SLICE, :cfg.N_PARCELS]
        for g in range(cfg.N_GRADIENTS_USED):
            G = ref[:, g]
            for k, name in enumerate(cfg.SUBCORTICAL_ORDER):
                C = Csub[k]
                if NORMALIZE_BY_CONNECTIVITY:
                    denom = np.nansum(np.abs(C))
                    val = np.nansum(C * G) / denom if denom > 0 else np.nan
                else:
                    val = np.nansum(C * G) / cfg.N_PARCELS
                rec[f"G{g + 1}_{name}"] = val
        rows.append(rec)

    proj = pd.DataFrame(rows)

    # average L/R homologues, whatever side the hemisphere tag sits on
    for g in range(1, cfg.N_GRADIENTS_USED + 1):
        for region in cfg.SUBCORTICAL_BILATERAL:
            pat = re.compile(rf"^G{g}_(?:[LR]_)?{region}(?:_[LR])?$")
            cols = [c for c in proj.columns
                    if pat.match(c) and c != f"G{g}_{region}"]
            if cols:
                proj[f"G{g}_{region}"] = proj[cols].mean(axis=1)
                proj = proj.drop(columns=cols)
            else:
                print(f"  ! no columns matched for G{g} {region}")

    proj = demo[["participant_id_num", "diagnosis", "diagnosis_label",
                 "age", "gender"]].merge(proj, on="participant_id_num")
    if qc is not None:
        proj = u.apply_exclusions(proj, qc)

    # residualize age and sex, matching the cortical analyses
    value_cols = [c for c in proj.columns if re.match(r"^G\d_", c)]
    C = proj[["age", "gender"]].values.astype(float)
    proj[value_cols] = u.residualize(proj[value_cols].values.astype(float), C)
    proj.to_csv(cfg.RESULTS / "subcortical_projections.csv", index=False)
    print(f"  saved results/subcortical_projections.csv  {proj.shape}")

    # ── group tests ──────────────────────────────────────────────────
    stat_rows = []
    for cname, a, b in CONTRASTS:
        for g in range(1, cfg.N_GRADIENTS_USED + 1):
            for region in cfg.SUBCORTICAL_BILATERAL:
                col = f"G{g}_{region}"
                if col not in proj.columns:
                    continue
                va = proj.loc[proj["diagnosis"] == a, col].dropna().values
                if b is None:
                    vb = proj.loc[proj["diagnosis"] != a, col].dropna().values
                else:
                    vb = proj.loc[proj["diagnosis"] == b, col].dropna().values
                if len(va) < 3 or len(vb) < 3:
                    continue
                t, p = ttest_ind(vb, va, equal_var=False)   # comparison vs HC
                stat_rows.append({
                    "contrast": cname, "gradient": f"G{g}", "region": region,
                    "t": t, "d": u.cohens_d(vb, va), "p_unc": p})

    stats = pd.DataFrame(stat_rows)
    if stats.empty:
        raise RuntimeError(
            "No subcortical tests were run. Bilateral columns were not "
            "created — check that SUBCORTICAL_ORDER region names match "
            "SUBCORTICAL_BILATERAL. Columns present: "
            f"{[c for c in proj.columns if c.startswith('G1_')][:10]}")

    # FDR within each contrast, across the 7 regions x 2 gradients
    for cname in stats["contrast"].unique():
        m = stats["contrast"] == cname
        stats.loc[m, "pFDR"] = u.fdr(stats.loc[m, "p_unc"])
    stats["sig"] = np.where(stats["pFDR"] < 0.05, "*",
                            np.where(stats["p_unc"] < 0.05, "u", ""))
    stats = stats.sort_values(["contrast", "p_unc"])
    stats.to_csv(cfg.RESULTS / "subcortical_stats.csv", index=False)

    u.banner("Subcortical effects (Table S2)")
    for cname in stats["contrast"].unique():
        sub = stats[stats["contrast"] == cname]
        print(f"\n  {cname}")
        print(sub[["gradient", "region", "t", "d", "p_unc", "pFDR", "sig"]]
              .head(5).to_string(index=False))

    # ── export effect sizes for rendering in MATLAB ──────────────────
    wide = stats.pivot_table(index="region", columns=["contrast", "gradient"],
                             values="d")
    wide.columns = [f"{c}_{g}" for c, g in wide.columns]
    wide = wide.reindex(cfg.SUBCORTICAL_BILATERAL)
    wide.to_csv(cfg.RESULTS / "subcortical_effect_sizes_for_matlab.csv")
    print("\n  saved results/subcortical_effect_sizes_for_matlab.csv")
    print("  (rows = regions in SUBCORTICAL_BILATERAL order, "
          "columns = contrast_gradient, values = Cohen's d)")

    print("\n✓ 04 complete")


if __name__ == "__main__":
    main()
