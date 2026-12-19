"""
10_plsc_omnibus.py
==================
PRIMARY INFERENCE. Full-sample behavioural PLS with a permutation test on the
singular values.

This is the test the submitted manuscript never ran. The notebook's only
permutation (cells 26, 32, 44, 48, 52, 60, 64, 129) shuffles the *already
computed* brain latent score against one behavioural variable at a time. The
saliences stay fixed at the selected split's solution and the decomposition is
never recomputed, so those p-values test a correlation, not the model, and the
null holds the very step that produced the effect constant. The eigenstrapping
in cells 66-71 is a spatial null for the salience map, a different question
again.

So there is no prior omnibus result to contradict. That is the useful part:
this test is untouched by the split-selection problem Reviewer 1 raised,
because it uses the whole sample and selects nothing.

WHAT IS TESTED
--------------
H0: there is no association between the brain block and the behaviour block.
Statistic: s_k, the k-th singular value of the cross-covariance matrix.
Null: rows of Y permuted against X; residualisation, scaling and the SVD are
recomputed inside every permutation, through the same code path as the
observed data.

Singular values for k > 1 are tested against their own null distributions, so
this doubles as the latent-variable selection Reviewer 1 comment 5 asks for.

MODELS
------
withdx   patients (SZ + BD), Y = diagnosis + 6 symptom + 4 cognitive measures
nodx     patients, diagnosis dropped from Y            (Reviewer 1 comment 2)
SZ_only  within schizophrenia, diagnosis dropped
BD_only  within bipolar disorder, diagnosis dropped
fd       withdx with mean FD added to the covariates, IF a motion column is
         present in the input (see below)

ON MEAN FD
----------
Mean FD is a SENSITIVITY analysis, not the primary model. Motion correlates
with diagnosis -- patients move more, which is why Reviewer 2 comment 1 exists
-- and diagnosis is in Y. Residualising FD out of X therefore removes variance
that is partly real diagnosis signal and biases the omnibus test toward the
null. Declaring it up front as a sensitivity check is a strength; reaching for
it after a weak primary result is not. The script runs it automatically as
soon as a mean-FD column appears in the gradient CSVs.

PRE-COMMITTED, BEFORE ANY RESULT WAS SEEN
-----------------------------------------
Statistic s1; 10,000 permutations; 400 parcels (not networks); two-block
significance read as p < .05, with .05 <= p < .10 reported as borderline and
described as such rather than promoted. If LV1 is not significant, the
bootstrap ratios in 11_plsc_bootstrap.py are descriptive and are reported as
descriptive.

Outputs
-------
results/omnibus_latent_variables.csv    every LV of every model
results/omnibus_summary.csv             LV1 only, the table for the letter
results/omnibus_null_{gradient}_{model}.npy
figures/omnibus_null_distributions.png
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
for d in (RESULTS, FIGURES):
    d.mkdir(parents=True, exist_ok=True)

N_PERM = 10_000
SEED = 20260914
GRADIENTS = ["G1", "G2"]

# Candidate names for a mean-FD column; the sensitivity model runs if found.
FD_CANDIDATES = ["mean_fd", "meanFD", "mean_FD", "FD_mean", "fd_mean"]

MODELS = [
    # key,        include_dx, restrict,   label
    ("withdx",    True,       (2, 3), "Patients, diagnosis in Y"),
    ("nodx",      False,      (2, 3), "Patients, diagnosis dropped"),
    ("SZ_only",   False,      (2,),   "Within schizophrenia"),
    ("BD_only",   False,      (3,),   "Within bipolar disorder"),
]


def run_permutation(design, n_perm=N_PERM, seed=SEED):
    """
    Observed singular values plus their permutation null.

    Y rows are permuted against X. Everything downstream -- the residual
    projector, both z-scorings, the SVD -- is recomputed each time by calling
    the same functions the observed data used.
    """
    X, Y, C = design["X"], design["Y"], design["C"]
    n = len(X)

    Xz, Yz = core.preprocess(X, Y, C)
    U, s_obs, V = core.plsc(Xz, Yz)
    k = len(s_obs)

    rng = np.random.default_rng(seed)
    null = np.empty((n_perm, k))
    for i in range(n_perm):
        Y_perm = Y[rng.permutation(n)]
        Xp, Yp = core.preprocess(X, Y_perm, C)
        null[i] = core.plsc(Xp, Yp)[1]

    return U, s_obs, V, null


def main():
    core.banner("10 -- FULL-SAMPLE PLS-C WITH OMNIBUS PERMUTATION TEST")
    print(f"  {N_PERM:,} permutations | statistic: singular value s_k")
    print("  residualisation, scaling and SVD recomputed inside every "
          "permutation")

    probe = pd.read_csv(DATA / core.GRAD_FILES["G1"], nrows=1)
    fd_col = next((c for c in FD_CANDIDATES if c in probe.columns), None)
    models = list(MODELS)
    if fd_col:
        print(f"\n  mean-FD column '{fd_col}' found -> sensitivity model added")
        models.append(("withdx_fd", True, (2, 3),
                       f"Patients, diagnosis in Y, + {fd_col} as covariate"))
    else:
        print("\n  ! no mean-FD column in the gradient CSVs -- the FD "
              "sensitivity model is")
        print("    skipped. Add mean FD to g1/g2_aligned_cog.csv (or point "
              "this script at")
        print("    01_motion_qc.py's motion_qc.csv) and rerun; nothing else "
              "changes.")

    rows, summary = [], []

    for grad in GRADIENTS:
        for key, include_dx, restrict, label in models:
            extra = [fd_col] if key.endswith("_fd") else None
            design = core.build_design(
                grad, DATA, include_diagnosis=include_dx,
                restrict_diagnosis=restrict, extra_covariate_cols=extra)

            n, q = design["n_used"], len(design["y_cols"])
            print(f"\n  {grad} / {key}: n = {n} "
                  f"(of {design['n_total']}, {design['n_dropped']} dropped "
                  f"for missing data), {q} behavioural variables")

            if n < 20:
                print("    ! too few subjects, skipped")
                continue

            U, s_obs, V, null = run_permutation(design)
            cov = core.covariance_explained(s_obs)
            np.save(RESULTS / f"omnibus_null_{grad}_{key}.npy", null)

            for k in range(len(s_obs)):
                p = core.perm_pvalue(s_obs[k], null[:, k])
                r_lat = core.latent_correlation(
                    *core.preprocess(design["X"], design["Y"], design["C"]),
                    U, V, k)
                rows.append({
                    "gradient": grad, "model": key, "model_label": label,
                    "LV": k + 1, "n": n, "n_behav": q,
                    "singular_value": s_obs[k],
                    "pct_covariance": 100 * cov[k],
                    "r_latent": r_lat,
                    "p_perm": p, "sig": core.stars(p),
                    "null_mean": null[:, k].mean(),
                    "null_p95": np.percentile(null[:, k], 95),
                })
                if k == 0:
                    summary.append(rows[-1])
                    print(f"    LV1: s1 = {s_obs[k]:.3f}  "
                          f"({100 * cov[k]:.1f}% of covariance)  "
                          f"r_latent = {r_lat:+.3f}  "
                          f"p_perm = {p:.4f} {core.stars(p)}")
                    print(f"         null s1: mean {null[:, k].mean():.3f}, "
                          f"95th pct {np.percentile(null[:, k], 95):.3f}")

            n_sig = sum(1 for k in range(len(s_obs))
                        if core.perm_pvalue(s_obs[k], null[:, k]) < .05)
            print(f"    latent variables surviving p < .05: {n_sig} "
                  f"of {len(s_obs)}")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "omnibus_latent_variables.csv", index=False)
    pd.DataFrame(summary).to_csv(RESULTS / "omnibus_summary.csv", index=False)

    _figure(df, models)

    core.banner("LV1 SUMMARY -- this is the table for Matthias")
    show = ["gradient", "model", "n", "singular_value", "pct_covariance",
            "r_latent", "p_perm", "sig"]
    print(pd.DataFrame(summary)[show].to_string(index=False,
                                                float_format=lambda v: f"{v:.3f}"))
    print("\n  saved results/omnibus_summary.csv, "
          "results/omnibus_latent_variables.csv")


def _figure(df, models):
    keys = [m[0] for m in models]
    fig, axes = plt.subplots(len(GRADIENTS), len(keys),
                             figsize=(3.6 * len(keys), 3.2 * len(GRADIENTS)),
                             squeeze=False)
    for i, grad in enumerate(GRADIENTS):
        for j, key in enumerate(keys):
            ax = axes[i][j]
            f = RESULTS / f"omnibus_null_{grad}_{key}.npy"
            sub = df[(df.gradient == grad) & (df.model == key) & (df.LV == 1)]
            if not f.exists() or sub.empty:
                ax.axis("off")
                continue
            null = np.load(f)[:, 0]
            obs = float(sub.singular_value.iloc[0])
            p = float(sub.p_perm.iloc[0])

            ax.hist(null, bins=60, color="#b9c6d9", edgecolor="white",
                    linewidth=.3)
            ax.axvline(np.percentile(null, 95), color="#8a8a8a", ls="--",
                       lw=1.1)
            ax.axvline(obs, color="#c2410c", lw=2.2)
            ax.set_title(f"{grad} · {key}", fontsize=10, fontweight="bold")
            ax.text(.97, .93, f"p = {p:.3f} {core.stars(p)}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=9,
                    bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))
            ax.set_xlabel("s₁", fontsize=9)
            ax.set_ylabel("permutations", fontsize=9)
            ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Omnibus permutation null for the first singular value\n"
                 f"({N_PERM:,} permutations of the complete pipeline; "
                 "dashed line = 95th percentile of the null)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(FIGURES / "omnibus_null_distributions.png", dpi=220,
                bbox_inches="tight")
    plt.close(fig)
    print("\n  saved figures/omnibus_null_distributions.png")


if __name__ == "__main__":
    main()
