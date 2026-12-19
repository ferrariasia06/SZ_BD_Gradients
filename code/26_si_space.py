"""
26_si_space.py
==============
The SI-PLS gradient space (Figure 4A) for the replication cohorts.

    python 26_si_space.py                 # every cohort with results, one panel each
    python 26_si_space.py SYMONE TRANS

Each participant is placed at (SI-PLS G1, SI-PLS G2), where both indices come
from UCLA's LV1 brain saliences — nothing is refitted. 95% confidence ellipses
per group, as in the manuscript.

A UCLA panel is included when `First_round_reviews/results/si_pls.csv` exists
(run `python 07_si_pls.py` there to produce it), so the cohorts can be compared
against the original rather than to each other in isolation.

Read before interpreting
------------------------
The manuscript's Discussion reads this space as "BD toward positive SI-PLS G1,
SZ toward positive SI-PLS G2, HC between them". Two things stand against
repeating that here:

1. The revised PLS-C retired the G1/G2 dissociation (item 13). The two
   gradients' behavioural saliences correlate r = +0.980 after alignment and
   carry the same sign on every variable, so there is no axis on which SZ and
   BD load oppositely. The 2D space itself is fine — the two BRAIN saliences
   are near-orthogonal (r = 0.17) — but the opposite-directions reading is not.
2. SYMONE contains no bipolar participants and TCP contains nine. Neither
   cohort can display an SZ-versus-BD separation whatever the analysis says.

What the figure can show is whether patients and controls occupy different
regions of the space. The script prints the group centroids, the separation
along each axis, and a Hotelling T-squared on the two indices jointly, so the
picture is backed by a number rather than read off the ellipses.

Outputs
-------
figures/si_space_<COHORT>.png and .pdf
figures/si_space_all.png            every panel side by side
out/<COHORT>/si_space_stats.csv
"""

import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import chi2, f as fdist

import rconfig as rc

# the manuscript's palette (config.py COLOR_HC / COLOR_SZ / COLOR_BD)
COLORS = {"HC": "#EFB840", "SZ": "#D06726", "BD": "#5C1A8A",
          "other patient": "#7A8B99"}
ORDER = ["HC", "SZ", "BD", "other patient"]
DIAG = {1: "HC", 2: "SZ", 3: "BD"}
# A 95% ellipse from 9 points is almost meaningless but looks
# authoritative, which is the worst combination. TCP's 9 bipolar
# participants fall below this deliberately.
MIN_FOR_ELLIPSE = 10
MODEL = "nodx"          # primary, per SUCCESS_CRITERIA.md


def ellipse(ax, x, y, color):
    """95% confidence ellipse of the bivariate distribution."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return
    cov = np.cov(x[ok], y[ok])
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    ang = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * np.sqrt(np.maximum(vals, 0) * chi2.ppf(0.95, 2))
    ax.add_patch(Ellipse((x[ok].mean(), y[ok].mean()), w, h, angle=ang,
                         facecolor="none", edgecolor=color, lw=1.7,
                         ls="--", alpha=.85, zorder=2))


def hotelling(A, B):
    """Two-sample Hotelling T^2 on the 2D indices. Returns (F, p, df1, df2)."""
    A = A[np.isfinite(A).all(1)]
    B = B[np.isfinite(B).all(1)]
    n1, n2 = len(A), len(B)
    p = A.shape[1]
    if min(n1, n2) <= p + 1:
        return (np.nan,) * 4
    d = A.mean(0) - B.mean(0)
    S = ((n1 - 1) * np.cov(A, rowvar=False)
         + (n2 - 1) * np.cov(B, rowvar=False)) / (n1 + n2 - 2)
    try:
        T2 = (n1 * n2) / (n1 + n2) * d @ np.linalg.inv(S) @ d
    except np.linalg.LinAlgError:
        return (np.nan,) * 4
    df1, df2 = p, n1 + n2 - p - 1
    F = T2 * df2 / (df1 * (n1 + n2 - 2))
    return float(F), float(fdist.sf(F, df1, df2)), df1, df2


def load_cohort(name):
    c = rc.cohort(name)
    f = c["out"] / "si_external.csv"
    if not f.exists():
        return None, None
    d = pd.read_csv(f)
    if "fd_covaried" in d.columns:          # primary analysis, FD not covaried
        d = d[~d["fd_covaried"].astype(bool)]
    d = d[d["model"] == MODEL]
    w = d.pivot_table(index="participant_id_num", columns="gradient",
                      values="SI", aggfunc="first").reset_index()
    meta = (d.drop_duplicates("participant_id_num")
             [["participant_id_num", "diagnosis", "group", "dx_label"]])
    w = w.merge(meta, on="participant_id_num", how="left")
    w["label"] = w["diagnosis"].map(DIAG)
    w.loc[w["label"].isna() & (w["group"] == 2), "label"] = "other patient"
    w.loc[w["label"].isna() & (w["group"] == 1), "label"] = "HC"
    return c, w.dropna(subset=["G1", "G2", "label"])


def load_ucla():
    f = rc.UCLA_PIPELINE / "results" / "si_pls.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    col = ("SI_G1_heldout" if "SI_G1_heldout" in d.columns else None)
    if col is None:
        return None
    w = pd.DataFrame({
        "G1": d["SI_G1_heldout"], "G2": d["SI_G2_heldout"],
        "label": d["diagnosis"].map(DIAG)})
    return w.dropna()


def panel(ax, w, title, note=""):
    present = [g for g in ORDER if (w["label"] == g).sum() > 0]
    for g in present:
        d = w[w["label"] == g]
        ax.scatter(d["G1"], d["G2"], s=30, alpha=.8, label=f"{g} (n={len(d)})",
                   color=COLORS[g], edgecolor="white", linewidth=.5, zorder=3)
        if len(d) >= MIN_FOR_ELLIPSE:
            ellipse(ax, d["G1"].to_numpy(), d["G2"].to_numpy(), COLORS[g])
    ax.axhline(0, c="grey", lw=.8, zorder=1)
    ax.axvline(0, c="grey", lw=.8, zorder=1)
    ax.set_xlabel("SI-PLS G1")
    ax.set_ylabel("SI-PLS G2")
    ax.set_title(title, fontsize=12)
    ax.legend(frameon=False, fontsize=8, loc="best")
    if note:
        ax.text(.02, .02, note, transform=ax.transAxes, fontsize=7.5,
                color="#555", va="bottom", ha="left", style="italic")
    small = [g for g in present if (w["label"] == g).sum() < MIN_FOR_ELLIPSE]
    if small:
        ax.text(.98, .02, "no ellipse: " + ", ".join(
            f"{g} n={(w['label'] == g).sum()}" for g in small),
            transform=ax.transAxes, fontsize=7.5, color="#B23A48",
            va="bottom", ha="right")


def stats_for(c, w, name):
    rows = []
    r_axes = np.corrcoef(w["G1"], w["G2"])[0, 1]
    for g in ORDER:
        d = w[w["label"] == g]
        if len(d):
            rows.append({"cohort": name, "group": g, "n": len(d),
                         "mean_G1": d["G1"].mean(), "sd_G1": d["G1"].std(),
                         "mean_G2": d["G2"].mean(), "sd_G2": d["G2"].std()})
    pat = w[w["label"] != "HC"][["G1", "G2"]].to_numpy(float)
    ctl = w[w["label"] == "HC"][["G1", "G2"]].to_numpy(float)
    F, p, df1, df2 = hotelling(pat, ctl)
    print(f"\n  {name}")
    print(f"    corr(SI G1, SI G2) across subjects: {r_axes:+.3f}")
    for r in rows:
        print(f"    {r['group']:14s} n={r['n']:3d}   "
              f"G1 {r['mean_G1']:+.4f}   G2 {r['mean_G2']:+.4f}")
    if np.isfinite(F):
        print(f"    patients vs HC, Hotelling T2: F({df1:.0f},{df2:.0f}) = "
              f"{F:.2f}, p = {p:.4f}")
    else:
        print("    patients vs HC: too few subjects for Hotelling T2")
    sz, bd = w[w["label"] == "SZ"], w[w["label"] == "BD"]
    if len(sz) >= 5 and len(bd) >= 5:
        F2, p2, d1, d2 = hotelling(sz[["G1", "G2"]].to_numpy(float),
                                   bd[["G1", "G2"]].to_numpy(float))
        print(f"    SZ vs BD, Hotelling T2: F({d1:.0f},{d2:.0f}) = {F2:.2f}, "
              f"p = {p2:.4f}")
    else:
        print(f"    SZ vs BD: NOT TESTABLE (SZ n={len(sz)}, BD n={len(bd)}) — "
              f"the dissociation this figure is meant to show cannot be\n"
              f"      assessed in this cohort, independently of whether it "
              f"survived the revised UCLA analysis.")
    out = pd.DataFrame(rows)
    out["corr_G1_G2"] = r_axes
    out["hotelling_F_pat_vs_HC"] = F
    out["hotelling_p_pat_vs_HC"] = p
    out.to_csv(c["out"] / "si_space_stats.csv", index=False)
    return rows


def main(names):
    panels = []
    u = load_ucla()
    if u is not None:
        panels.append(("UCLA (held-out SI)", u, None))
        print("  including the UCLA panel from results/si_pls.csv")
    else:
        print("  no UCLA panel — run `python 07_si_pls.py` in "
              "First_round_reviews to produce results/si_pls.csv")

    for n in names:
        c, w = load_cohort(n)
        if w is None or not len(w):
            print(f"  {n}: no si_external.csv — run 24_si_external.py")
            continue
        stats_for(c, w, n)
        panels.append((n, w, c))

    if not panels:
        raise SystemExit("nothing to plot")

    figdir = rc.ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    for title, w, c in panels:
        fig, ax = plt.subplots(figsize=(5.4, 5))
        panel(ax, w, title)
        fig.tight_layout()
        tag = title.split()[0]
        fig.savefig(figdir / f"si_space_{tag}.png", dpi=300)
        fig.savefig(figdir / f"si_space_{tag}.pdf")
        plt.close(fig)

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5),
                             squeeze=False)
    for ax, (title, w, c) in zip(axes[0], panels):
        panel(ax, w, title)
    fig.suptitle("SI-PLS gradient space — UCLA LV1 saliences applied unchanged",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(figdir / "si_space_all.png", dpi=300)
    fig.savefig(figdir / "si_space_all.pdf")
    plt.close(fig)
    print(f"\n  wrote {figdir / 'si_space_all.png'} and one panel per cohort")


if __name__ == "__main__":
    main(sys.argv[1:] or list(rc.COHORTS))
