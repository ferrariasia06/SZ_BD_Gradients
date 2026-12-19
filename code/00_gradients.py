"""
00_gradients.py
===============
Connectome loading, group-level and individual gradient estimation,
Procrustes alignment, Procrustes disparity, scree plot.

Outputs
-------
results/gradients_group_HC.csv        400 x N_COMPONENTS  (reference)
results/gradients_group_{HC,SZ,BD}.csv
results/g1_aligned.csv, g2_aligned.csv    subject x 400 (+ metadata)
results/procrustes_disparity.csv
results/variance_explained.csv
figures/scree.png                     (Reviewer 2, minor comment 3)

[CHANGED vs notebook]
  * individual gradients use INDIVIDUAL_APPROACH ('dm'), not 'pca'
  * Procrustes disparity follows the Supplementary Methods formula
  * eccentricity is not computed — it appears nowhere in the manuscript
"""

import re
import glob
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.spatial import procrustes as sp_procrustes
from brainspace.gradient import GradientMaps

import config as cfg
import utils as u


# ─────────────────────────────────────────────────────────────────────
def load_fc():
    """Return {participant_id_num: full FC matrix}."""
    files = np.sort(glob.glob(str(cfg.FC_DIR / cfg.FC_GLOB)))
    if len(files) == 0:
        raise FileNotFoundError(f"No FC files matched {cfg.FC_DIR / cfg.FC_GLOB}")
    fc = {}
    for f in files:
        m = re.search(r"sub-(\d+)", f)
        if m is None:
            print(f"  ! could not parse ID from {f}")
            continue
        fc[m.group(1)] = loadmat(f)[cfg.FC_MAT_KEY]
    print(f"  loaded {len(fc)} FC matrices, shape {next(iter(fc.values())).shape}")
    return fc


def fit_group_gradients(fc_stack):
    gm = GradientMaps(approach=cfg.GRADIENT_APPROACH,
                      kernel=cfg.GRADIENT_KERNEL,
                      n_components=cfg.N_COMPONENTS,
                      random_state=cfg.RANDOM_STATE)
    gm.fit(fc_stack.mean(0), sparsity=cfg.GRADIENT_SPARSITY)
    return gm


def procrustes_disparity(subject_grad, template):
    """
    Supplementary Methods definition:

        D = ||Z - X||^2 / ||X - mean(X)||^2

    where Z is the subject vector after Procrustes rotation/reflection/scaling
    to the template X. Unit-less, >= 0, larger = worse alignment.
    """
    x = np.asarray(template, float).reshape(-1, 1)
    z = np.asarray(subject_grad, float).reshape(-1, 1)
    ok = np.isfinite(x).ravel() & np.isfinite(z).ravel()
    if ok.sum() < 3:
        return np.nan
    # scipy returns both matrices in a standardised space; use its aligned Z
    x_std, z_aln, _ = sp_procrustes(x[ok], z[ok])
    num = np.sum((z_aln - x_std) ** 2)
    den = np.sum((x_std - x_std.mean()) ** 2)
    return num / den if den > 0 else np.nan


def procrustes_disparity_scipy(subject_grad, template):
    """scipy's own disparity, as used in the original notebook. For comparison."""
    x = np.asarray(template, float).reshape(-1, 1)
    z = np.asarray(subject_grad, float).reshape(-1, 1)
    ok = np.isfinite(x).ravel() & np.isfinite(z).ravel()
    if ok.sum() < 3:
        return np.nan
    return sp_procrustes(x[ok], z[ok])[2]


# ─────────────────────────────────────────────────────────────────────
def main():
    u.set_style()
    u.banner("00 — GRADIENT ESTIMATION")

    demo = u.load_demographics()
    fc = load_fc()

    demo = demo[demo["participant_id_num"].isin(fc.keys())].reset_index(drop=True)
    print(f"  matched demographics: {len(demo)} subjects")
    for code, label in cfg.DIAG_LABEL.items():
        print(f"    {label}: {(demo['diagnosis'] == code).sum()}")

    ids = demo["participant_id_num"].tolist()
    diag = dict(zip(demo["participant_id_num"], demo["diagnosis"]))

    # ── group reference from HC ──────────────────────────────────────
    u.banner("Group-level gradients (HC reference)")
    fc_ctx = {i: fc[i][:cfg.N_PARCELS, :cfg.N_PARCELS] for i in ids}
    hc_stack = np.array([fc_ctx[i] for i in ids if diag[i] == 1])
    gm_hc = fit_group_gradients(hc_stack)

    lam = gm_hc.lambdas_
    var_exp = lam / lam.sum()
    pd.DataFrame({
        "component": np.arange(1, len(lam) + 1),
        "lambda": lam,
        "variance_explained": var_exp,
        "cumulative": np.cumsum(var_exp),
    }).to_csv(cfg.RESULTS / "variance_explained.csv", index=False)
    print(f"  G1 {var_exp[0]:.1%}, G2 {var_exp[1]:.1%}, "
          f"G1+G2 {var_exp[:2].sum():.1%}")

    ref = gm_hc.gradients_[:, :cfg.N_COMPONENTS]
    np.savetxt(cfg.RESULTS / "gradients_group_HC.csv", ref, delimiter=",")

    # per-group means, for Figure 1 surfaces
    for code, label in cfg.DIAG_LABEL.items():
        stack = np.array([fc_ctx[i] for i in ids if diag[i] == code])
        gm_g = fit_group_gradients(stack)
        np.savetxt(cfg.RESULTS / f"gradients_group_{label}.csv",
                   gm_g.gradients_[:, :cfg.N_COMPONENTS], delimiter=",")

    # ── scree plot (Reviewer 2) ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 3.4))
    k = np.arange(1, len(var_exp) + 1)
    ax.plot(k, var_exp * 100, "o-", color="#444", lw=1.6, ms=5)
    ax.fill_between(k[:2], 0, var_exp[:2] * 100, color="#D06726", alpha=.25)
    ax.set_xlabel("Component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_xticks(k)
    ax.set_title("Connectome gradient eigenspectrum (HC)", fontsize=11)
    u.savefig(fig, "scree")
    plt.close(fig)

    # ── individual gradients ─────────────────────────────────────────
    u.banner(f"Individual gradients (approach='{cfg.INDIVIDUAL_APPROACH}')")
    aligned = {}
    for n, pid in enumerate(ids, 1):
        if n % 25 == 0:
            print(f"    {n}/{len(ids)}")
        gm_i = GradientMaps(approach=cfg.INDIVIDUAL_APPROACH,
                            kernel=cfg.GRADIENT_KERNEL,
                            n_components=cfg.N_COMPONENTS,
                            alignment=cfg.ALIGNMENT,
                            random_state=cfg.RANDOM_STATE)
        gm_i.fit(fc_ctx[pid], sparsity=cfg.GRADIENT_SPARSITY, reference=ref)
        aligned[pid] = gm_i.aligned_

    with open(cfg.RESULTS / "individual_gradients.pkl", "wb") as f:
        pickle.dump({"aligned": aligned, "reference": ref}, f)

    # ── save per-gradient subject x parcel tables ────────────────────
    meta = demo[["participant_id_num", "diagnosis", "diagnosis_label",
                 "is_patient", "age", "gender"]].copy()
    for g in range(cfg.N_GRADIENTS_USED):
        mat = np.array([aligned[p][:, g] for p in ids])
        df = pd.DataFrame(mat, columns=u.parcel_cols())
        df.insert(0, "participant_id_num", ids)
        df = meta.merge(df, on="participant_id_num", how="right")
        df.to_csv(cfg.RESULTS / f"g{g + 1}_aligned.csv", index=False)
        print(f"  saved results/g{g + 1}_aligned.csv  {df.shape}")

    # ── Procrustes disparity ─────────────────────────────────────────
    u.banner("Procrustes disparity")
    hc_ids = [i for i in ids if diag[i] == 1]
    hc_template = np.mean([aligned[i][:, :cfg.N_GRADIENTS_USED]
                           for i in hc_ids], axis=0)

    rows = []
    for pid in ids:
        row = {"participant_id_num": pid, "diagnosis": diag[pid],
               "diagnosis_label": cfg.DIAG_LABEL[diag[pid]]}
        for g in range(cfg.N_GRADIENTS_USED):
            row[f"Dproc_G{g + 1}"] = procrustes_disparity(
                aligned[pid][:, g], hc_template[:, g])
            row[f"Dproc_scipy_G{g + 1}"] = procrustes_disparity_scipy(
                aligned[pid][:, g], hc_template[:, g])
        rows.append(row)

    disp = pd.DataFrame(rows)
    disp.to_csv(cfg.RESULTS / "procrustes_disparity.csv", index=False)

    for g in range(cfg.N_GRADIENTS_USED):
        col = f"Dproc_G{g + 1}"
        print(f"\n  {col}")
        for code, label in cfg.DIAG_LABEL.items():
            v = disp.loc[disp["diagnosis"] == code, col]
            print(f"    {label}: {v.mean():.3f} ± {v.std():.3f}")

    print("\n  Group tests are run in 03_network_models.py so that the "
          "motion-covaried version sits alongside the uncorrected one.")
    print("\n✓ 00 complete")


if __name__ == "__main__":
    main()
