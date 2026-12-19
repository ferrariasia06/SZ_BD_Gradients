"""
11_plsc_bootstrap.py
====================
Bootstrap ratios for the brain and behaviour saliences of LV1.

WHAT THIS REPLACES
------------------
Figure 3C currently marks behavioural variables with asterisks taken from the
notebook's per-variable permutation test. That test correlates the brain latent
score with each behavioural variable in turn -- but the brain latent score was
built from those same variables, in those same subjects, on a split chosen for
its performance. The asterisks are therefore circular, which is Reviewer 1
comment 3 and part of comment 5. Bootstrap ratios are the standard replacement
in behavioural PLS (McIntosh & Lobaugh 2004): they ask how stable each salience
is under resampling of the subjects, which is a question the data can answer.

    BSR_j = salience_j / SE_bootstrap(salience_j)

BSR is read like a z-score: |BSR| > 1.96 ~ p < .05, > 2.58 ~ p < .01,
> 3.29 ~ p < .001. Percentile confidence intervals on the saliences are
reported alongside, because an interval is easier to interpret honestly than a
threshold and does not invite a second round of asterisks.

TWO THINGS THAT ARE EASY TO GET WRONG, AND ARE HANDLED HERE
-----------------------------------------------------------
1. Sign and axis alignment. Each resample returns its own SVD, and latent
   variables come back sign-flipped or with adjacent axes swapped more or less
   at random. Taking an SD across resamples without correcting for this
   inflates every SE and pushes every BSR toward zero. Each resample is rotated
   onto the observed solution by Procrustes (plsc_core.procrustes_align), which
   is what McIntosh's implementation does, and the rotation is applied to the
   brain and behaviour blocks together so u and v stay paired.
2. Stratification. Resampling is stratified by diagnosis, so every resample
   keeps the SZ:BD ratio of the real sample. Without that, resamples drawn with
   a lopsided group balance change the diagnosis column's variance and the
   diagnosis salience becomes an artefact of the resampling scheme.

INTERPRETATION IS GATED ON 10_plsc_omnibus.py
---------------------------------------------
In behavioural PLS the omnibus test comes first: if LV1 is not significant,
salience-level bootstrap ratios describe the structure of a latent variable
that has not been shown to exist, and they are reported as descriptive. The
script reads the omnibus result and prints which regime it is in, so the number
is never presented as more than it is.

Outputs
-------
results/bootstrap_behaviour_saliences.csv    the table behind the new Fig 3C
results/bootstrap_brain_saliences.csv        400 parcels x model
figures/bootstrap_behaviour_saliences.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plsc_core as core

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS, FIGURES = ROOT / "data", ROOT / "results", ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

N_BOOT = 5_000
SEED = 20260914
GRADIENTS = ["G1", "G2"]
MODELS = [("withdx", True, (2, 3)), ("nodx", False, (2, 3))]

BSR_THRESHOLDS = {1.96: "*", 2.58: "**", 3.29: "***"}


def bsr_label(b):
    if not np.isfinite(b):
        return ""
    a = abs(b)
    for t in sorted(BSR_THRESHOLDS, reverse=True):
        if a >= t:
            return BSR_THRESHOLDS[t]
    return "ns"


def bootstrap(design, n_boot=N_BOOT, seed=SEED):
    """
    Stratified bootstrap of LV1 saliences, Procrustes-aligned to the observed
    solution before any standard error is computed.
    """
    X, Y, C, dx = design["X"], design["Y"], design["C"], design["diagnosis"]
    Xz, Yz = core.preprocess(X, Y, C)
    U_obs, s_obs, V_obs = core.plsc(Xz, Yz)

    strata = [np.flatnonzero(dx == g) for g in np.unique(dx)]
    rng = np.random.default_rng(seed)

    U_boot = np.empty((n_boot, X.shape[1]))
    V_boot = np.empty((n_boot, Y.shape[1]))
    n_failed = 0

    for i in range(n_boot):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True)
                              for s in strata])
        try:
            Xb, Yb = core.preprocess(X[idx], Y[idx], C[idx])
            Ub, sb, Vb = core.plsc(Xb, Yb)
            Ur, Vr = core.procrustes_align(U_obs, Ub, Vb)
        except np.linalg.LinAlgError:
            n_failed += 1
            U_boot[i] = np.nan
            V_boot[i] = np.nan
            continue
        U_boot[i] = Ur[:, 0]
        V_boot[i] = Vr[:, 0]

    def summarise(obs, boot):
        se = np.nanstd(boot, axis=0, ddof=1)
        se[se == 0] = np.nan
        return (obs / se, se,
                np.nanpercentile(boot, 2.5, axis=0),
                np.nanpercentile(boot, 97.5, axis=0))

    return {
        "U_obs": U_obs[:, 0], "V_obs": V_obs[:, 0], "s1": s_obs[0],
        "brain": summarise(U_obs[:, 0], U_boot),
        "behav": summarise(V_obs[:, 0], V_boot),
        "n_failed": n_failed,
    }


def main():
    core.banner("11 -- BOOTSTRAP RATIOS FOR THE LV1 SALIENCES")
    print(f"  {N_BOOT:,} resamples, stratified by diagnosis, "
          f"Procrustes-aligned")
    print("  BSR = salience / bootstrap SE   "
          "(|BSR| > 1.96 ~ p<.05, > 2.58 ~ p<.01, > 3.29 ~ p<.001)")

    omni_path = RESULTS / "omnibus_summary.csv"
    omni = pd.read_csv(omni_path) if omni_path.exists() else None
    if omni is None:
        print("\n  ! omnibus_summary.csv not found -- run 10_plsc_omnibus.py "
              "first.")

    behav_rows, brain_rows = [], []

    for grad in GRADIENTS:
        for key, include_dx, restrict in MODELS:
            design = core.build_design(grad, DATA, include_diagnosis=include_dx,
                                       restrict_diagnosis=restrict)
            print(f"\n  {grad} / {key}: n = {design['n_used']}")

            p_omni = np.nan
            if omni is not None:
                m = omni[(omni.gradient == grad) & (omni.model == key)]
                if not m.empty:
                    p_omni = float(m.p_perm.iloc[0])
            if np.isfinite(p_omni):
                regime = ("INFERENTIAL -- omnibus LV1 significant"
                          if p_omni < .05 else
                          "DESCRIPTIVE -- omnibus LV1 not significant "
                          f"(p = {p_omni:.3f}); report these as descriptive")
                print(f"    {regime}")

            res = bootstrap(design)
            if res["n_failed"]:
                print(f"    ! {res['n_failed']} resamples failed to converge")

            bsr_b, se_b, lo_b, hi_b = res["behav"]
            for j, col in enumerate(design["y_cols"]):
                behav_rows.append({
                    "gradient": grad, "model": key, "n": design["n_used"],
                    "variable": col,
                    "label": core.BEHAV_LABELS.get(col, col),
                    "salience": res["V_obs"][j], "boot_se": se_b[j],
                    "BSR": bsr_b[j], "ci_lo": lo_b[j], "ci_hi": hi_b[j],
                    "bsr_flag": bsr_label(bsr_b[j]),
                    "ci_excludes_zero": bool(lo_b[j] * hi_b[j] > 0),
                    "p_omnibus_LV1": p_omni,
                    "status": "inferential" if p_omni < .05 else "descriptive",
                })

            bsr_x, se_x, lo_x, hi_x = res["brain"]
            for j in range(core.N_PARCELS):
                brain_rows.append({
                    "gradient": grad, "model": key,
                    "parcel": j + 1, "salience": res["U_obs"][j],
                    "boot_se": se_x[j], "BSR": bsr_x[j],
                    "ci_lo": lo_x[j], "ci_hi": hi_x[j],
                })
            n_rel = int(np.sum(np.abs(bsr_x) >= 2.58))
            print(f"    parcels with |BSR| >= 2.58: {n_rel} of "
                  f"{core.N_PARCELS}")

            show = pd.DataFrame(
                [r for r in behav_rows
                 if r["gradient"] == grad and r["model"] == key])
            print(show[["label", "salience", "BSR", "ci_lo", "ci_hi",
                        "bsr_flag"]]
                  .to_string(index=False,
                             float_format=lambda v: f"{v:+.3f}"))

    bdf = pd.DataFrame(behav_rows)
    bdf.to_csv(RESULTS / "bootstrap_behaviour_saliences.csv", index=False)
    pd.DataFrame(brain_rows).to_csv(
        RESULTS / "bootstrap_brain_saliences.csv", index=False)
    _figure(bdf)

    print("\n  saved results/bootstrap_behaviour_saliences.csv, "
          "results/bootstrap_brain_saliences.csv")


def _figure(bdf):
    combos = [(g, m) for g in GRADIENTS for m, _, _ in MODELS]
    fig, axes = plt.subplots(1, len(combos), figsize=(4.1 * len(combos), 5.0),
                             squeeze=False)
    for ax, (grad, model) in zip(axes[0], combos):
        d = bdf[(bdf.gradient == grad) & (bdf.model == model)]
        if d.empty:
            ax.axis("off")
            continue
        y = np.arange(len(d))[::-1]
        reliable = d.bsr_flag.ne("ns") & d.bsr_flag.ne("")
        colors = np.where(reliable, "#1a7f6f", "#c9d4d2")
        ax.barh(y, d.BSR, color=colors, height=.68)
        for t, ls in ((1.96, "--"), (-1.96, "--"), (2.58, ":"), (-2.58, ":")):
            ax.axvline(t, color="#999999", lw=.9, ls=ls)
        ax.axvline(0, color="black", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(d.label, fontsize=8.5)
        ax.set_xlabel("bootstrap ratio", fontsize=9)
        descriptive = (d.status == "descriptive").all()
        ax.set_title(f"{grad} · {model}" + ("\n(descriptive)" if descriptive
                                            else "\n(inferential)"),
                     fontsize=10, fontweight="bold")
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Bootstrap ratios for the behavioural saliences of LV1\n"
                 f"({N_BOOT:,} stratified resamples; dashed |BSR| = 1.96, "
                 "dotted = 2.58)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .90))
    fig.savefig(FIGURES / "bootstrap_behaviour_saliences.png", dpi=220,
                bbox_inches="tight")
    plt.close(fig)
    print("  saved figures/bootstrap_behaviour_saliences.png")


if __name__ == "__main__":
    main()
