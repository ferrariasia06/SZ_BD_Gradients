"""
24_si_external.py
=================
Apply UCLA's LV1 brain salience to a replication cohort and test the resulting
similarity index.

    python 24_si_external.py SYMONE
    python 24_si_external.py TRANS

Read `SUCCESS_CRITERIA.md` before running this. It names the primary outcome and
what will not be claimed; the point of having written it first is lost if it is
read afterwards.

What happens
------------
1. The UCLA solution is recomputed from `g{1,2}_aligned_cog.csv` with
   `plsc_core`, for both `withdx` and `nodx`. Nothing from the replication
   cohort enters it.
2. The sign of LV1 is anchored the way the manuscript's direction check does:
   so that the UCLA brain latent score correlates POSITIVELY with the diagnosis
   code (2 = SZ, 3 = BD). The published value is +0.512. Without this the SVD's
   arbitrary sign would flip the meaning of every correlation below.
3. In the replication cohort, X is residualised for covariates and z-scored
   parcel-wise, both fitted on that cohort's PATIENTS and applied to its
   controls — the same asymmetry `07_si_pls.py` uses, so controls never
   influence the space they are compared against.
4. SI_i = corr(X_i, u_ref) across the 400 parcels.
5. Group contrasts, SI–symptom correlations within patients, and a motion check.

Outputs
-------
out/<COHORT>/si_external.csv          per subject, per gradient, per model
out/<COHORT>/si_external_groups.csv   group contrasts with Cohen's d and CIs
out/<COHORT>/si_external_clinical.csv SI vs each usable Y column, FDR corrected
out/<COHORT>/si_external_motion.csv   SI vs mean FD — read this before the rest
figures/si_external_<COHORT>.png
"""

import sys
import json
import importlib.util

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, ttest_ind, f_oneway

import rconfig as rc

GRADIENTS = ["G1", "G2"]
MODELS = ["nodx", "withdx"]          # nodx is primary; see SUCCESS_CRITERIA.md
DIAG_LABEL = {1: "HC", 2: "SZ", 3: "BD"}


def load_plsc_core():
    core_path = rc.PLSC_CORE_PATH
    if not core_path.exists():
        raise SystemExit(f"plsc_core.py not found at {core_path}. Set "
                         f"PLSC_CORE_PATH in rconfig.py.")
    spec = importlib.util.spec_from_file_location("plsc_core", core_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["plsc_core"] = mod
    spec.loader.exec_module(mod)
    return mod


def ucla_salience(core, gradient, model, data_dir):
    """LV1 brain salience from UCLA, sign-anchored to the diagnosis code."""
    d = core.build_design(gradient, str(data_dir),
                          include_diagnosis=(model == "withdx"))
    Xz, Yz = core.preprocess(d["X"], d["Y"], d["C"])
    U, s, V = core.plsc(Xz, Yz)
    u = U[:, 0]
    Lx = Xz @ u
    r_dx = np.corrcoef(Lx, d["diagnosis"])[0, 1]
    if r_dx < 0:                      # published convention: +0.512
        u, v = -u, -V[:, 0]
    else:
        v = V[:, 0]
    return {"u": u, "v": v, "s": s, "y_cols": d["y_cols"], "n": d["n_used"],
            "r_latent_diagnosis": float(abs(r_dx)),
            "pct_cov": float(core.covariance_explained(s)[0])}


def fit_residualizer(X, C):
    C1 = np.column_stack([np.ones(len(C)), C])
    beta, *_ = np.linalg.lstsq(C1, X, rcond=None)
    return beta


def apply_residualizer(X, C, beta):
    C1 = np.column_stack([np.ones(len(C)), C])
    return X - C1 @ beta


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1)
                  + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def corr_ci(r, n, alpha=0.05):
    if not np.isfinite(r) or n < 4:
        return np.nan, np.nan
    from scipy.stats import norm
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    lo, hi = z - norm.ppf(1 - alpha / 2) * se, z + norm.ppf(1 - alpha / 2) * se
    return float(np.tanh(lo)), float(np.tanh(hi))


def fdr(p):
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out = np.full(len(p), np.nan)
    q = p[ok]
    if len(q) == 0:
        return out
    order = np.argsort(q)
    ranked = q[order] * len(q) / (np.arange(len(q)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(len(q))
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else \
        "." if p < .10 else "ns"


# ─────────────────────────────────────────────────────────────────────
def main(name):
    c = rc.cohort(name)
    core = load_plsc_core()
    ucla_data = rc.UCLA_DATA_DIR
    if not (ucla_data / "g1_aligned_cog.csv").exists():
        raise SystemExit(f"UCLA data not found in {ucla_data}. Set "
                         f"UCLA_DATA_DIR in rconfig.py.")

    ycols = json.load(open(c["out"] / "ycols.json"))
    usable = ycols["usable"]
    print(f"{name}: usable Y columns ({len(usable)}): {', '.join(usable)}")

    si_rows, grp_rows, cli_rows, mot_rows = [], [], [], []

    for gradient in GRADIENTS:
        path = c["out"] / f"{gradient.lower()}_aligned_cog_{name}.csv"
        if not path.exists():
            print(f"  ! {path.name} missing — run 23_build_tables.py")
            continue
        t = pd.read_csv(path, dtype={"participant_id_num": str})
        pcols = [f"node_{i+1}" for i in range(rc.N_PARCELS)]
        if not all(p in t.columns for p in pcols):
            raise SystemExit(f"{path.name} has no node_* columns")

        base_covs = ["age", "gender"]
        if "site" in t.columns and t["site"].nunique(dropna=True) > 1:
            base_covs.append("site")
            print(f"  {gradient}: covarying site "
                  f"({t['site'].nunique()} levels)")

        ok = t[pcols + base_covs].notna().all(axis=1)
        if "group" in t.columns:
            ok &= t["group"].notna()
        t = t[ok].reset_index(drop=True)
        X = t[pcols].to_numpy(float)
        is_pat = (t["group"] == 2).to_numpy()
        if is_pat.sum() < 10:
            raise SystemExit(f"only {is_pat.sum()} patients — cannot fit the "
                             f"residualiser on patients")

      # SUCCESS_CRITERIA.md §5: mean FD is not a covariate in the primary
      # analysis, matching UCLA, but every result is repeated with it covaried
      # and both are reported. SI correlates with mean FD at r = -0.24 in
      # SYMONE, so this is not a formality.
    # (loop opened below; indentation of the original block is preserved)
        for fd_cov in (False, True):
          covs = list(base_covs)
          if fd_cov:
              if "mean_FD" not in t.columns or t["mean_FD"].isna().all():
                  continue
              covs.append("mean_FD")
          keep = t[covs].notna().all(axis=1).to_numpy()
          Xk, tk, pat_k = X[keep], t[keep].reset_index(drop=True), is_pat[keep]
          C = tk[covs].apply(pd.to_numeric, errors="coerce").to_numpy(float)

          # residualiser and scaler fitted on PATIENTS, applied to everyone
          beta = fit_residualizer(Xk[pat_k], C[pat_k])
          Xr = apply_residualizer(Xk, C, beta)
          mu, sd = Xr[pat_k].mean(0), Xr[pat_k].std(0, ddof=1)
          sd[sd == 0] = 1.0
          Xz = (Xr - mu) / sd
          X_sav, t_sav, is_pat_sav = X, t, is_pat
          X, t, is_pat = Xk, tk, pat_k

          for model in MODELS:
            ref = ucla_salience(core, gradient, model, ucla_data)
            si = np.array([pearsonr(Xz[i], ref["u"])[0] for i in range(len(Xz))])
            print(f"  {gradient} {model:7s}: UCLA n={ref['n']}, "
                  f"LV1 {100*ref['pct_cov']:.1f}% of cross-block covariance, "
                  f"|r(latent, diagnosis)| = {ref['r_latent_diagnosis']:.3f}")

            for i, row in t.iterrows():
                si_rows.append({
                    "participant_id_num": row["participant_id_num"],
                    "gradient": gradient, "model": model,
                    "fd_covaried": fd_cov, "SI": si[i],
                    "group": row.get("group"), "diagnosis": row.get("diagnosis"),
                    "dx_label": row.get("dx_label"),
                    "mean_FD": row.get("mean_FD")})

            # ── group contrasts ──────────────────────────────────────
            pat, ctl = si[is_pat], si[~is_pat]
            if len(ctl) >= 2:
                tt = ttest_ind(pat, ctl, equal_var=False)
                grp_rows.append({
                    "gradient": gradient, "model": model, "fd_covaried": fd_cov,
                    "contrast": "patients_vs_controls",
                    "n_a": int(is_pat.sum()), "n_b": int((~is_pat).sum()),
                    "mean_a": pat.mean(), "mean_b": ctl.mean(),
                    "t": tt.statistic, "p": tt.pvalue,
                    "d": cohens_d(pat, ctl)})
            # by diagnostic label where there are enough of each
            if "diagnosis" in t.columns:
                codes = [x for x in (1, 2, 3)
                         if (t["diagnosis"] == x).sum() >= 5]
                groups = [si[(t["diagnosis"] == x).to_numpy()] for x in codes]
                if len(groups) >= 3:
                    F, p = f_oneway(*groups)
                    grp_rows.append({"gradient": gradient, "model": model,
                                     "fd_covaried": fd_cov,
                                     "contrast": "ANOVA_" +
                                     "_".join(DIAG_LABEL[x] for x in codes),
                                     "n_a": int(len(si)), "n_b": np.nan,
                                     "mean_a": np.nan, "mean_b": np.nan,
                                     "t": F, "p": p, "d": np.nan})
                for a in range(len(codes)):
                    for b in range(a + 1, len(codes)):
                        A, B = groups[a], groups[b]
                        tt = ttest_ind(A, B, equal_var=False)
                        grp_rows.append({
                            "gradient": gradient, "model": model,
                            "fd_covaried": fd_cov,
                            "contrast": f"{DIAG_LABEL[codes[a]]}_vs_"
                                        f"{DIAG_LABEL[codes[b]]}",
                            "n_a": len(A), "n_b": len(B),
                            "mean_a": A.mean(), "mean_b": B.mean(),
                            "t": tt.statistic, "p": tt.pvalue,
                            "d": cohens_d(A, B)})

            # ── SI vs symptoms, patients only ────────────────────────
            for col in usable:
                v = pd.to_numeric(t.loc[is_pat, col], errors="coerce")
                s_ = pd.Series(si[is_pat], index=v.index)
                m = v.notna() & s_.notna()
                if m.sum() < 10:
                    continue
                r, p = pearsonr(s_[m], v[m])
                lo, hi = corr_ci(r, int(m.sum()))
                cli_rows.append({"gradient": gradient, "model": model,
                                 "fd_covaried": fd_cov,
                                 "variable": col, "n": int(m.sum()),
                                 "r": r, "p": p, "ci_lo": lo, "ci_hi": hi})

            # ── motion check ─────────────────────────────────────────
            if "mean_FD" in t.columns:
                fd = pd.to_numeric(t["mean_FD"], errors="coerce")
                m = fd.notna()
                if m.sum() > 10:
                    r, p = pearsonr(si[m.to_numpy()], fd[m])
                    mot_rows.append({"gradient": gradient, "model": model,
                                     "fd_covaried": fd_cov,
                                     "n": int(m.sum()), "r_SI_meanFD": r,
                                     "p": p})
          X, t, is_pat = X_sav, t_sav, is_pat_sav

    if not si_rows:
        raise SystemExit("nothing computed — are the g*_aligned_cog_*.csv there?")

    si_df = pd.DataFrame(si_rows)
    si_df.to_csv(c["out"] / "si_external.csv", index=False)

    grp = pd.DataFrame(grp_rows)
    for (g, m, f), idx in grp.groupby(["gradient","model","fd_covaried"]).groups.items():
        grp.loc[idx, "pFDR"] = fdr(grp.loc[idx, "p"].to_numpy())
    grp["sig"] = grp["pFDR"].map(stars)
    grp.to_csv(c["out"] / "si_external_groups.csv", index=False)

    cli = pd.DataFrame(cli_rows)
    if len(cli):
        # SUCCESS_CRITERIA.md corrects within a family; the family actually run
        # is both gradients. Correcting within gradient alone is more lenient
        # than the plan, so report both and lead with the stricter one.
        prim = cli[(cli["model"] == "nodx") & (~cli["fd_covaried"])]
        if len(prim):
            cli.loc[prim.index, "pFDR_both_gradients"] = fdr(
                prim["p"].to_numpy())
        for (g, m, f), idx in cli.groupby(["gradient","model","fd_covaried"]).groups.items():
            cli.loc[idx, "pFDR"] = fdr(cli.loc[idx, "p"].to_numpy())
        cli["sig"] = cli["pFDR"].map(stars)
        cli.to_csv(c["out"] / "si_external_clinical.csv", index=False)

    mot = pd.DataFrame(mot_rows)
    if len(mot):
        mot.to_csv(c["out"] / "si_external_motion.csv", index=False)

    # ── report ───────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("MOTION CHECK — read this first")
    print("=" * 70)
    if len(mot):
        print(mot.to_string(index=False))
        worst = mot["r_SI_meanFD"].abs().max()
        if worst > 0.3:
            print(f"\n  ! |r| up to {worst:.2f} between SI and mean FD. Motion "
                  f"is a live alternative explanation for anything below; the "
                  f"FD-covaried version is not optional.")
    print("\n" + "=" * 70)
    print("GROUP CONTRASTS")
    print("=" * 70)
    print(grp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if len(cli):
        print("\n" + "=" * 70)
        print("SI vs SYMPTOMS, patients only (primary: nodx, G1)")
        print("=" * 70)
        show = cli[(cli["model"] == "nodx")].sort_values(["fd_covaried",
                                                           "gradient", "p"])
        print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("\n  (withdx rows are in si_external_clinical.csv)")
        if "pFDR_both_gradients" in cli.columns:
            best = cli["pFDR_both_gradients"].min()
            print(f"\n  Corrected across the full primary family (both "
                  f"gradients, nodx, FD not covaried):")
            print(f"  smallest q = {best:.3f} — "
                  f"{'something survives' if best < .05 else 'nothing survives'}")

    # ── figure ───────────────────────────────────────────────────────
    sub = si_df[(si_df["model"] == "nodx")]
    if len(sub):
        fig, axes = plt.subplots(1, len(GRADIENTS),
                                 figsize=(5 * len(GRADIENTS), 4), squeeze=False)
        for ax, g in zip(axes[0], GRADIENTS):
            d = sub[sub["gradient"] == g]
            labs = [l for l in ["HC", "SZ", "BD"]
                    if (d["diagnosis"].map(DIAG_LABEL) == l).sum() >= 3]
            if not labs:
                d = d.assign(lab=np.where(d["group"] == 2, "patients", "controls"))
                labs = ["controls", "patients"]
            else:
                d = d.assign(lab=d["diagnosis"].map(DIAG_LABEL))
            data = [d.loc[d["lab"] == l, "SI"].dropna() for l in labs]
            parts = ax.violinplot(data, showmedians=True, widths=.8)
            for pc in parts["bodies"]:
                pc.set_alpha(.5)
            for i, dd in enumerate(data, 1):
                ax.scatter(np.random.normal(i, .04, len(dd)), dd, s=10, alpha=.8)
            ax.set_xticks(range(1, len(labs) + 1))
            ax.set_xticklabels(labs)
            ax.set_ylabel(f"SI {g} (UCLA salience, nodx)")
            ax.axhline(0, c="grey", lw=.8)
        fig.suptitle(f"{name}: similarity index from the UCLA LV1 salience")
        fig.tight_layout()
        out = rc.ROOT / "figures"
        out.mkdir(exist_ok=True)
        fig.savefig(out / f"si_external_{name}.png", dpi=200)
        plt.close(fig)
        print(f"\nwrote figures/si_external_{name}.png")

    print(f"\nwrote {c['out'] / 'si_external.csv'} and three summary tables")
    print("\nInterpret against SUCCESS_CRITERIA.md, not against what the "
          "numbers suggest now.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python 24_si_external.py <COHORT>")
    main(sys.argv[1])
