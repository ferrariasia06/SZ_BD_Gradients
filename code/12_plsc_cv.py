"""
12_plsc_cv.py
=============
Repeated stratified cross-validation, done properly, against a permutation null.

This is the direct answer to Reviewer 1 comment 1. It differs from the
submitted analysis in four ways, each of which was a specific criticism:

1. NOTHING IS SELECTED. The original drew 100 random 50/50 splits and kept the
   one minimising proportional overfitting, and the outer search in notebook
   cell 19 went further: it looped over up to 100 random seed pairs and stopped
   at the first attempt where test r >= 0.45, overfitting <= 0.38, AND the
   diagnosis correlations of G1 and G2 had OPPOSITE SIGNS. The test set entered
   model selection, so the reported test r is the maximum of a large number of
   draws, not an estimate of out-of-sample performance. Here every fold of every
   repeat is kept and the whole distribution is reported.

2. RESIDUALISATION AND SCALING HAPPEN INSIDE THE FOLDS. Covariate betas, means
   and SDs are estimated on the training rows and applied to the held-out rows
   (plsc_core.fit_transform_folds). The original fitted both on the full patient
   sample before any split existed -- its own comments say so.

3. FOLDS ARE STRATIFIED BY DIAGNOSIS. The original used
   ``np.random.randint(0, 2, n)``, which is neither a balanced split nor
   stratified: fold sizes and the SZ:BD ratio wander from split to split, and
   with diagnosis in Y that alone moves the latent correlation around.

4. THE RESULT IS COMPARED TO A NULL, NOT TO ZERO. A pooled out-of-fold
   correlation is not centred on zero under H0 in a high-dimensional problem,
   so "r = 0.3" means nothing without its null. The same CV pipeline is rerun on
   permuted Y to build one.

SIGN HANDLING
-------------
Each fold's SVD returns (u, v) with an arbitrary but paired sign. Out-of-fold
scores are pooled across folds, so each fold's solution is flipped to match the
first fold of its repeat before pooling -- the flip is applied to u and v
together, which leaves the within-fold relationship untouched. The pooled
correlation is then reported SIGNED. A negative pooled r is evidence against the
model and is reported as such, never absolutised.

COST
----
The observed run is 100 repeats x 5 folds. The null is N_PERM_CV permutations x
NULL_REPEATS repeats each -- fewer repeats per permutation, because the null
needs a distribution of the statistic, not a precise estimate of each draw.

Outputs
-------
results/cv_repeat_distribution.csv    every repeat of every model
results/cv_summary.csv                the table for the letter
figures/cv_distributions.png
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

N_FOLDS = 5
N_REPEATS = 100
N_PERM_CV = 1_000
NULL_REPEATS = 5
SEED = 20260914

GRADIENTS = ["G1", "G2"]
MODELS = [("withdx", True, (2, 3)), ("nodx", False, (2, 3))]


def stratified_folds(labels, n_folds, rng):
    """Fold assignment that keeps the group proportions of the full sample."""
    fold = np.empty(len(labels), int)
    for g in np.unique(labels):
        idx = np.flatnonzero(labels == g)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % n_folds
    return fold


def one_repeat(X, Y, C, dx, rng, n_folds=N_FOLDS):
    """
    One repeat of stratified k-fold CV. Returns the signed correlation between
    pooled out-of-fold brain and behaviour latent scores, or NaN if a fold
    fails.
    """
    fold = stratified_folds(dx, n_folds, rng)
    Lx, Ly, u_ref = [], [], None

    for f in range(n_folds):
        te, tr = fold == f, fold != f
        if te.sum() < 3 or tr.sum() < 10:
            return np.nan
        try:
            Xz_tr, Yz_tr, Xz_te, (mu_y, sd_y) = core.fit_transform_folds(
                X[tr], Y[tr], C[tr], X[te], C[te])
            U, s, V = core.plsc(Xz_tr, Yz_tr)
        except np.linalg.LinAlgError:
            return np.nan

        u, v = U[:, 0], V[:, 0]
        # Flip (u, v) together so scores from different folds can be pooled.
        if u_ref is None:
            u_ref = u
        elif np.dot(u, u_ref) < 0:
            u, v = -u, -v

        Yz_te = (Y[te] - mu_y) / sd_y          # training moments, test rows
        Lx.append(Xz_te @ u)
        Ly.append(Yz_te @ v)

    Lx, Ly = np.concatenate(Lx), np.concatenate(Ly)
    if Lx.std() == 0 or Ly.std() == 0:
        return np.nan
    return float(np.corrcoef(Lx, Ly)[0, 1])


def cv_distribution(design, n_repeats, seed):
    X, Y, C, dx = design["X"], design["Y"], design["C"], design["diagnosis"]
    rng = np.random.default_rng(seed)
    return np.array([one_repeat(X, Y, C, dx, rng) for _ in range(n_repeats)])


def cv_null(design, n_perm=N_PERM_CV, n_repeats=NULL_REPEATS, seed=SEED + 1):
    """Mean pooled out-of-fold r under permuted Y, same pipeline throughout."""
    X, Y, C, dx = design["X"], design["Y"], design["C"], design["diagnosis"]
    rng = np.random.default_rng(seed)
    out = np.empty(n_perm)
    for i in range(n_perm):
        Yp = Y[rng.permutation(len(Y))]
        out[i] = np.nanmean([one_repeat(X, Yp, C, dx, rng)
                             for _ in range(n_repeats)])
    return out


def main():
    core.banner("12 -- REPEATED STRATIFIED CV WITH A PERMUTATION NULL")
    print(f"  observed: {N_REPEATS} repeats x {N_FOLDS} folds, stratified by "
          f"diagnosis")
    print(f"  null:     {N_PERM_CV:,} permutations x {NULL_REPEATS} repeats")
    print("  residualisation and scaling fitted inside training folds only")
    print("  correlations are SIGNED and nothing is selected")

    rep_rows, summary = [], []

    for grad in GRADIENTS:
        for key, include_dx, restrict in MODELS:
            design = core.build_design(grad, DATA, include_diagnosis=include_dx,
                                       restrict_diagnosis=restrict)
            print(f"\n  {grad} / {key}: n = {design['n_used']}")

            obs = cv_distribution(design, N_REPEATS, SEED)
            null = cv_null(design)

            mean_obs = float(np.nanmean(obs))
            lo, hi = np.nanpercentile(obs, [2.5, 97.5])
            p = core.perm_pvalue(mean_obs, null)

            for r_i, val in enumerate(obs):
                rep_rows.append({"gradient": grad, "model": key,
                                 "repeat": r_i + 1, "r_oof": val})

            summary.append({
                "gradient": grad, "model": key, "n": design["n_used"],
                "r_oof_mean": mean_obs, "r_oof_sd": float(np.nanstd(obs, ddof=1)),
                "r_oof_lo": float(lo), "r_oof_hi": float(hi),
                "r_oof_min": float(np.nanmin(obs)),
                "r_oof_max": float(np.nanmax(obs)),
                "null_mean": float(np.nanmean(null)),
                "null_p95": float(np.nanpercentile(null, 95)),
                "p_perm": p, "sig": core.stars(p),
                "pct_repeats_negative": float(100 * np.nanmean(obs < 0)),
            })
            s = summary[-1]
            print(f"    out-of-fold r: mean {mean_obs:+.3f} "
                  f"[95% interval {lo:+.3f}, {hi:+.3f}], "
                  f"range {s['r_oof_min']:+.3f} to {s['r_oof_max']:+.3f}")
            print(f"    null:          mean {s['null_mean']:+.3f}, "
                  f"95th pct {s['null_p95']:+.3f}")
            print(f"    p vs null = {p:.4f} {core.stars(p)}   "
                  f"({s['pct_repeats_negative']:.0f}% of repeats negative)")

    rdf = pd.DataFrame(rep_rows)
    sdf = pd.DataFrame(summary)
    rdf.to_csv(RESULTS / "cv_repeat_distribution.csv", index=False)
    sdf.to_csv(RESULTS / "cv_summary.csv", index=False)
    _figure(rdf, sdf)

    core.banner("CV SUMMARY")
    print(sdf[["gradient", "model", "n", "r_oof_mean", "r_oof_lo", "r_oof_hi",
               "null_mean", "p_perm", "sig"]]
          .to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print("\n  saved results/cv_summary.csv, "
          "results/cv_repeat_distribution.csv")


def _figure(rdf, sdf):
    combos = [(g, m) for g in GRADIENTS for m, _, _ in MODELS]
    fig, axes = plt.subplots(1, len(combos), figsize=(3.9 * len(combos), 3.4),
                             squeeze=False)
    for ax, (grad, model) in zip(axes[0], combos):
        d = rdf[(rdf.gradient == grad) & (rdf.model == model)].r_oof.dropna()
        s = sdf[(sdf.gradient == grad) & (sdf.model == model)]
        if d.empty or s.empty:
            ax.axis("off")
            continue
        s = s.iloc[0]
        ax.hist(d, bins=24, color="#7fa8c9", edgecolor="white", linewidth=.4)
        ax.axvline(0, color="black", lw=1.0)
        ax.axvline(s.null_mean, color="#8a8a8a", lw=1.4, ls="--",
                   label=f"null mean {s.null_mean:+.2f}")
        ax.axvline(s.r_oof_mean, color="#c2410c", lw=2.2,
                   label=f"observed {s.r_oof_mean:+.2f}")
        ax.set_title(f"{grad} · {model}", fontsize=10, fontweight="bold")
        ax.set_xlabel("pooled out-of-fold r", fontsize=9)
        ax.set_ylabel("repeats", fontsize=9)
        ax.legend(fontsize=7.5, frameon=False)
        ax.text(.97, .72, f"p = {s.p_perm:.3f} {s.sig}",
                transform=ax.transAxes, ha="right", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(f"Out-of-fold latent correlation across {N_REPEATS} repeats of "
                 f"stratified {N_FOLDS}-fold CV\n"
                 "(nothing selected; residualisation and scaling inside folds)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .86))
    fig.savefig(FIGURES / "cv_distributions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("\n  saved figures/cv_distributions.png")


if __name__ == "__main__":
    main()
