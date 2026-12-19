"""
03a_original_categorical.py
===========================
Faithful reproduction of the categorical analyses as originally run, for the
record. Ported from `Gradient_Analysis_BD_SCZ_Reorganized.ipynb` cells 43–56
and `Comprehensive_Gradient_Analysis_Pipeline_G1_G2_updated.ipynb` Part 5.

Reproduces Supplementary Tables S1 and S2 and the statistics behind Figure 2.

What is reproduced exactly
--------------------------
  * network-mean G1 and G2 per subject across the 7 Schaefer networks
  * OLS `net_i ~ C(diagnosis) + age + C(gender)` per network and contrast
  * FDR applied PER CONTRAST across the concatenated G1 + G2 rows (14 tests),
    which is what the notebook did — note the main text describes a joint
    correction across networks and contrasts, which is stricter and which
    03_network_models.py implements
  * subcortical projections from fc_matrix[-14:, :400] @ gradient / 400
  * Welch t-tests per region, Cohen's d from the pooled SD, FDR within each
    contrast across 14 region x gradient tests

Outputs
-------
results/original_network_stats.csv        -> Supplementary Table S1
results/original_subcortical_stats.csv    -> Supplementary Table S2
results/original_subcortical_projections.csv
results/original_procrustes_stats.csv
"""

import re
import glob

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.io import loadmat
from scipy.stats import ttest_ind, mannwhitneyu

import config as cfg
import utils as u

CONTRASTS = [
    ("HC_vs_SCZ", [1, 2], "C(diagnosis)", "C(diagnosis)[T.2]"),
    ("HC_vs_BD", [1, 3], "C(diagnosis)", "C(diagnosis)[T.3]"),
    ("HC_vs_PT", None, "C(diagnosis2)", "C(diagnosis2)[T.2]"),
    ("SZ_vs_BD", [2, 3], "C(diagnosis)", "C(diagnosis)[T.3]"),
]


def load_grad_cog(gradient):
    """Original per-gradient CSV with parcel scores and phenotype."""
    path = u.require(cfg.GRAD_COG_CSV[gradient], "the original notebook Part 1")
    df = pd.read_csv(path)
    # diagnosis2: 1 = HC, 2 = any patient (the original's HC vs PT coding)
    df["diagnosis2"] = np.where(df["diagnosis"] == 1, 1, 2)
    return df


# ─────────────────────────────────────────────────────────────────────
def network_stats():
    u.banner("Network-level gradient statistics (Table S1)")
    net = u.load_networks()
    pcols = u.parcel_cols()
    frames = []

    for g in ["G1", "G2"]:
        df = load_grad_cog(g)
        for i in range(cfg.N_NETWORKS):
            cols = [pcols[j] for j in range(cfg.N_PARCELS) if net[j] == i + 1]
            df[f"net_{i + 1}"] = df[cols].mean(axis=1)

        rows = []
        for i in range(cfg.N_NETWORKS):
            rec = {"Gradient": g, "Network": cfg.NET_NAMES[i]}
            for name, subset, predictor, term in CONTRASTS:
                d = df if subset is None else df[df["diagnosis"].isin(subset)]
                m = smf.ols(f"net_{i + 1} ~ {predictor} + age + C(gender)",
                            data=d).fit()
                rec[f"{name}_t"] = m.tvalues[term]
                rec[f"{name}_p"] = m.pvalues[term]
            rows.append(rec)
        frames.append(pd.DataFrame(rows))

    full = pd.concat(frames, ignore_index=True)

    # FDR per contrast across the 14 concatenated rows — as in the notebook
    for name, *_ in CONTRASTS:
        full[f"{name}_p_fdr"] = u.fdr(full[f"{name}_p"])
        full[f"{name}_sig"] = full[f"{name}_p_fdr"].apply(
            lambda p: "*" if p < 0.05 else "")

    full.to_csv(cfg.RESULTS / "original_network_stats.csv", index=False)

    for name, *_ in CONTRASTS:
        sub = full[["Gradient", "Network", f"{name}_t", f"{name}_p",
                    f"{name}_p_fdr", f"{name}_sig"]].copy()
        sub = sub.reindex(sub[f"{name}_t"].abs().sort_values(
            ascending=False).index)
        n_sig = int((sub[f"{name}_p_fdr"] < 0.05).sum())
        print(f"\n  {name}  ({n_sig} significant)")
        print(sub.head(6).to_string(index=False))
    return full


# ─────────────────────────────────────────────────────────────────────
def subcortical_stats():
    u.banner("Subcortical gradient projections (Table S2)")

    files = np.sort(glob.glob(str(cfg.FC_DIR / cfg.FC_GLOB)))
    fc = {}
    for f in files:
        m = re.search(r"sub-(\d+)", f)
        if m:
            fc[m.group(1)] = loadmat(f)[cfg.FC_MAT_KEY]
    if not fc:
        raise FileNotFoundError(f"No FC files at {cfg.FC_DIR / cfg.FC_GLOB}")
    shape = next(iter(fc.values())).shape[0]
    print(f"  {len(fc)} FC matrices, {shape} x {shape}")
    print(f"  using rows {cfg.SUBCORTICAL_SLICE} (the last 14)")

    ref = np.loadtxt(u.require(cfg.RESULTS / "gradients_group_HC.csv",
                               "00_gradients.py"), delimiter=",")

    base = load_grad_cog("G1")[["participant_id_num", "diagnosis",
                                "diagnosis2", "age", "gender"]].copy()
    base["participant_id_num"] = base["participant_id_num"].astype(str)

    rows = []
    for pid in base["participant_id_num"]:
        if pid not in fc:
            continue
        M = fc[pid]
        rec = {"participant_id_num": pid}
        for gi, g in enumerate(["G1", "G2"]):
            C = M[cfg.SUBCORTICAL_SLICE, :cfg.N_PARCELS]
            proj = (C @ ref[:, gi]) / cfg.N_PARCELS
            for k, name in enumerate(cfg.SUBCORTICAL_ORDER):
                rec[f"{g}_{name}"] = proj[k]
        rows.append(rec)

    proj = base.merge(pd.DataFrame(rows), on="participant_id_num")

    # average L/R homologues into the 7 bilateral structures
    for g in ["G1", "G2"]:
        for region in cfg.SUBCORTICAL_BILATERAL:
            cols = [c for c in proj.columns
                    if c.startswith(f"{g}_") and c.endswith(f"_{region}")]
            if cols:
                proj[f"{g}_{region}"] = proj[cols].mean(axis=1)
                proj = proj.drop(columns=cols)

    proj.to_csv(cfg.RESULTS / "original_subcortical_projections.csv",
                index=False)
    print(f"  saved projections {proj.shape}")

    stat_rows = []
    for name, subset, _, _ in CONTRASTS:
        if name == "HC_vs_PT":
            a = proj[proj["diagnosis"] == 1]
            b = proj[proj["diagnosis"] != 1]
        else:
            a = proj[proj["diagnosis"] == subset[0]]
            b = proj[proj["diagnosis"] == subset[1]]
        for g in ["G1", "G2"]:
            for region in cfg.SUBCORTICAL_BILATERAL:
                col = f"{g}_{region}"
                if col not in proj.columns:
                    continue
                va = a[col].dropna().values
                vb = b[col].dropna().values
                t, p = ttest_ind(vb, va, equal_var=False)
                stat_rows.append({
                    "contrast": name, "Gradient": g, "Region": region,
                    "t": t, "d": u.cohens_d(vb, va), "p_unc": p})

    stats = pd.DataFrame(stat_rows)
    for name in stats["contrast"].unique():
        m = stats["contrast"] == name
        stats.loc[m, "p_fdr"] = u.fdr(stats.loc[m, "p_unc"])
    stats["sig"] = np.where(stats["p_fdr"] < 0.05, "*",
                            np.where(stats["p_unc"] < 0.05, "u", ""))
    stats = stats.sort_values(["contrast", "p_unc"])
    stats.to_csv(cfg.RESULTS / "original_subcortical_stats.csv", index=False)

    for name in stats["contrast"].unique():
        sub = stats[stats["contrast"] == name]
        print(f"\n  {name}")
        print(sub[["Gradient", "Region", "t", "d", "p_unc", "p_fdr", "sig"]]
              .head(5).to_string(index=False))
    return stats


# ─────────────────────────────────────────────────────────────────────
def procrustes_stats():
    """Original disparity comparison: Mann-Whitney, as in notebook cell 27."""
    u.banner("Procrustes disparity (original test)")
    disp = pd.read_csv(u.require(cfg.RESULTS / "procrustes_disparity.csv",
                                 "00_gradients.py"),
                       dtype={"participant_id_num": str})
    rows = []
    for g in [1, 2]:
        col = f"Dproc_G{g}"
        groups = {lab: disp.loc[disp["diagnosis_label"] == lab, col].dropna()
                  for lab in ["HC", "SZ", "BD"]}
        pt = disp.loc[disp["diagnosis_label"] != "HC", col].dropna()
        for a, b, lab in [("HC", "SZ", "HC_vs_SCZ"), ("HC", "BD", "HC_vs_BD"),
                          ("SZ", "BD", "SZ_vs_BD")]:
            stat, p = mannwhitneyu(groups[a], groups[b])
            rows.append({"Gradient": f"G{g}", "contrast": lab, "U": stat,
                         "p_unc": p, "d": u.cohens_d(groups[b], groups[a])})
        stat, p = mannwhitneyu(groups["HC"], pt)
        rows.append({"Gradient": f"G{g}", "contrast": "HC_vs_PT", "U": stat,
                     "p_unc": p, "d": u.cohens_d(pt, groups["HC"])})
    df = pd.DataFrame(rows)
    for c in df["contrast"].unique():
        m = df["contrast"] == c
        df.loc[m, "p_fdr"] = u.fdr(df.loc[m, "p_unc"])
    df.to_csv(cfg.RESULTS / "original_procrustes_stats.csv", index=False)
    print(df.to_string(index=False))
    return df


def main():
    u.banner("03a — ORIGINAL CATEGORICAL ANALYSES (reproduction)")
    print("  FDR per contrast across G1+G2 rows, as in the original notebook.")
    print("  03_network_models.py applies the stricter joint correction that")
    print("  the main text describes; the two disagree.\n")
    network_stats()
    procrustes_stats()
    try:
        subcortical_stats()
    except FileNotFoundError as e:
        print(f"\n  ! subcortical skipped: {e}")
    print("\n✓ 03a complete")


if __name__ == "__main__":
    main()