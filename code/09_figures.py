"""
09_figures_original.py
======================
Regenerates Figures 1-4 of the submitted manuscript from the original
analysis outputs.

These are the ORIGINAL figures, reproduced for the record. Figures 2A, 3 and 4
depict results that do not survive the revised validation (see
PROJECT_CONTEXT.md §2.4-2.6), so they are written to `figures/original_*` and
should not be used in the revised manuscript without that being resolved.
Figure 1 is the gradient decomposition and is unaffected.

Prerequisites
-------------
  00_gradients.py            gradients, disparity
  03a_original_categorical.py  network + subcortical statistics
  05a_pls_original.py        PLS saliences and latent scores

Outputs
-------
figures/original_figure1.png    group gradients + gradient space
figures/original_figure2A.png   network raincloud plots
figures/original_figure3.png    PLS saliences, spatial correspondence, loadings
figures/original_figure4.png    SI-PLS space and group differences
figures/surfaces/*.png          intermediate surface renderings
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
from scipy.stats import chi2, gaussian_kde

import config as cfg
import utils as u

SURFDIR = cfg.FIGURES / "surfaces"
SURFDIR.mkdir(exist_ok=True)

NETWORK_COLORS = {
    "VIS": "#781286", "SMN": "#4682B4", "DAN": "#00760E", "SN": "#C43AFA",
    "LIM": "#DCF8A4", "FPN": "#E69422", "DMN": "#CD3E4E",
}


# ─────────────────────────────────────────────────────────────────────
def render_surface(values, name, cmap="viridis"):
    """Render a 400-parcel map onto the conte69 surface. Returns a PNG path."""
    out = SURFDIR / f"{name}.png"
    if out.exists():
        return out
    try:
        from brainspace.datasets import load_conte69, load_parcellation
        from brainspace.utils.parcellation import map_to_labels
        from brainspace.plotting import plot_hemispheres
        surf_lh, surf_rh = load_conte69()
        labeling = load_parcellation("schaefer", scale=cfg.N_PARCELS,
                                     join=True)
        mask = labeling != 0
        full = map_to_labels(np.asarray(values, float), labeling, mask=mask,
                             fill=np.nan)
        plot_hemispheres(surf_lh, surf_rh, array_name=full, size=(1200, 300),
                         cmap=cmap, color_bar=True, nan_color=(1, 1, 1, 1),
                         zoom=1.25, screenshot=True, filename=str(out),
                         transparent_bg=False)
        return out
    except Exception as e:
        print(f"    ! surface render failed for {name}: {e}")
        return None


def show_surface(ax, path):
    if path is None or not path.exists():
        ax.text(.5, .5, "surface unavailable", ha="center", va="center",
                fontsize=8, color="grey")
        ax.axis("off")
        return
    img = plt.imread(str(path))
    m = np.any(img[..., :3] < 0.99, axis=-1)
    rows, cols = np.any(m, axis=1), np.any(m, axis=0)
    if rows.any() and cols.any():
        r0, r1 = np.where(rows)[0][[0, -1]]
        c0, c1 = np.where(cols)[0][[0, -1]]
        pad = 20
        img = img[max(0, r0 - pad):r1 + pad, max(0, c0 - pad):c1 + pad]
    ax.imshow(img)
    ax.axis("off")


def raincloud(ax, data, labels, colors, ylabel=""):
    """Half violin + box + jittered points, as in the original Figure 2A."""
    for i, (d, lab) in enumerate(zip(data, labels)):
        d = np.asarray(d, float)
        d = d[np.isfinite(d)]
        if len(d) < 3:
            continue
        kde = gaussian_kde(d)
        ys = np.linspace(d.min(), d.max(), 200)
        xs = kde(ys)
        xs = xs / xs.max() * 0.32
        ax.fill_betweenx(ys, i + 0.08, i + 0.08 + xs, color=colors[lab],
                         alpha=.55, lw=0)
        ax.scatter(np.random.normal(i - 0.18, .045, len(d)), d, s=7,
                   color=colors[lab], alpha=.75, zorder=3, edgecolor="none")
        bp = ax.boxplot(d, positions=[i], widths=.10, vert=True,
                        showfliers=False, patch_artist=True,
                        medianprops=dict(color="black", lw=1.2))
        for box in bp["boxes"]:
            box.set(facecolor="white", edgecolor="black", lw=.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)


def sig_bracket(ax, x1, x2, y, text, dashed=False, color="black"):
    ax.plot([x1, x1, x2, x2], [y, y * 1.0 + abs(y) * .02 + .01,
                               y * 1.0 + abs(y) * .02 + .01, y],
            lw=1, c=color, ls="--" if dashed else "-")
    ax.text((x1 + x2) / 2, y + abs(y) * .03 + .015, text, ha="center",
            va="bottom", fontsize=9, color=color)


# ─────────────────────────────────────────────────────────────────────
def figure1():
    u.banner("Figure 1 — group gradients")
    net = u.load_networks()
    net_lab = np.array([cfg.NET_NAMES[k - 1] for k in net])

    grads = {}
    for lab in ["HC", "SZ", "BD"]:
        path = cfg.RESULTS / f"gradients_group_{lab}.csv"
        if path.exists():
            grads[lab] = np.loadtxt(path, delimiter=",")
    if not grads:
        print("  ! no group gradient files; run 00_gradients.py")
        return

    paths = {}
    for lab, G in grads.items():
        for gi in range(2):
            print(f"  rendering {lab} G{gi + 1}...")
            paths[(lab, gi)] = render_surface(
                G[:, gi], f"{lab}_G{gi + 1}",
                cmap="viridis" if gi == 0 else "plasma")

    fig = plt.figure(figsize=(15, 10))
    gs = GridSpec(3, 3, figure=fig, width_ratios=[2.2, 2.2, 1.5],
                  hspace=.25, wspace=.15)

    for r, lab in enumerate(["HC", "SZ", "BD"]):
        if lab not in grads:
            continue
        G = grads[lab]
        for gi in range(2):
            ax = fig.add_subplot(gs[r, gi])
            show_surface(ax, paths.get((lab, gi)))
            if r == 0:
                ax.set_title(f"G{gi + 1}", fontsize=12)
        ax = fig.add_subplot(gs[r, 2])
        for name in cfg.NET_NAMES:
            m = net_lab == name
            ax.scatter(G[m, 0], G[m, 1], s=9, color=NETWORK_COLORS[name],
                       alpha=.85, label=name, edgecolor="none")
        ax.set_xlabel("G1")
        ax.set_ylabel("G2")
        ax.axhline(0, c="grey", lw=.6)
        ax.axvline(0, c="grey", lw=.6)
        if r == 0:
            ax.legend(frameon=False, fontsize=6.5, ncol=2,
                      loc="upper left", bbox_to_anchor=(1.02, 1))
        fig.text(0.055, 0.87 - r * 0.315, "ABC"[r], fontsize=15,
                 fontweight="bold")
        fig.text(0.085, 0.87 - r * 0.315, lab, fontsize=11)

    u.savefig(fig, "original_figure1")
    plt.close(fig)


def figure2a():
    u.banner("Figure 2A — network raincloud plots")
    path = cfg.RESULTS / "original_network_stats.csv"
    if not path.exists():
        print("  ! run 03a_original_categorical.py first")
        return
    stats = pd.read_csv(path)

    # the network x gradient combinations significant in any contrast
    sig = []
    for c in ["HC_vs_SCZ", "HC_vs_BD", "HC_vs_PT", "SZ_vs_BD"]:
        col = f"{c}_p_fdr"
        if col in stats:
            for _, r in stats[stats[col] < 0.05].iterrows():
                sig.append((r["Gradient"], r["Network"], c,
                            r[f"{c}_t"], r[col]))
    if not sig:
        print("  no FDR-significant network effects to plot")
        return
    seen, panels = set(), []
    for g, n, c, t, p in sig:
        if (g, n) not in seen:
            seen.add((g, n))
            panels.append((g, n))
    print(f"  {len(panels)} panel(s): {panels}")

    netnum = {n: i + 1 for i, n in enumerate(cfg.NET_NAMES)}
    netmap = u.load_networks()
    pcols = u.parcel_cols()

    fig, axes = plt.subplots(1, len(panels),
                             figsize=(3.4 * len(panels), 4.0))
    axes = np.atleast_1d(axes)
    for ax, (g, n) in zip(axes, panels):
        df = pd.read_csv(cfg.GRAD_COG_CSV[g])
        cols = [pcols[j] for j in range(cfg.N_PARCELS)
                if netmap[j] == netnum[n]]
        df["val"] = df[cols].mean(axis=1)
        df["lab"] = df["diagnosis"].map(cfg.DIAG_LABEL)
        data = [df.loc[df["lab"] == lab, "val"].values
                for lab in ["HC", "SZ", "BD"]]
        raincloud(ax, data, ["HC", "SZ", "BD"], cfg.GROUP_COLORS,
                  ylabel=f"{n} mean {g}")
        ax.set_title(f"{g} — {n}", fontsize=11)

        top = max(d.max() for d in data if len(d))
        rows = stats[(stats["Gradient"] == g) & (stats["Network"] == n)]
        step = 0
        for c, x1, x2, dash in [("HC_vs_SCZ", 0, 1, False),
                                ("HC_vs_BD", 0, 2, False),
                                ("HC_vs_PT", 0, 1.5, True)]:
            col = f"{c}_p_fdr"
            if col in rows and len(rows) and rows[col].iloc[0] < 0.05:
                step += 1
                sig_txt = u.stars(rows[col].iloc[0])
                sig_bracket(ax, x1, x2, top + step * abs(top) * .10,
                            sig_txt, dashed=dash)
    fig.tight_layout()
    u.savefig(fig, "original_figure2A")
    plt.close(fig)


def figure3():
    u.banner("Figure 3 — PLS")
    refp = cfg.RESULTS / "gradients_group_HC.csv"
    if not refp.exists():
        print("  ! run 00_gradients.py first")
        return
    net = u.load_networks()
    net_lab = np.array([cfg.NET_NAMES[k - 1] for k in net])
    ref = np.loadtxt(refp, delimiter=",")

    sal, meta = {}, {}
    for g in ["G1", "G2"]:
        sp = cfg.RESULTS / f"original_pls_{g}_saliences.csv"
        jp = cfg.RESULTS / f"original_pls_{g}.json"
        if not sp.exists():
            print("  ! run 05a_pls_original.py first")
            return
        sal[g] = pd.read_csv(sp)["salience"].values
        meta[g] = json.loads(jp.read_text()) if jp.exists() else {}

    paths = {g: render_surface(sal[g], f"salience_{g}", cmap="RdBu_r")
             for g in ["G1", "G2"]}

    fig = plt.figure(figsize=(14, 9))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.3, 1.2],
                  hspace=.35, wspace=.25)

    for j, g in enumerate(["G1", "G2"]):
        ax = fig.add_subplot(gs[0, j])
        show_surface(ax, paths[g])
        ax.set_title(f"{g}-LV1 brain salience", fontsize=11)

    for j, g in enumerate(["G1", "G2"]):
        ax = fig.add_subplot(gs[1, j])
        x, y = ref[:, j], sal[g]
        for name in cfg.NET_NAMES:
            m = net_lab == name
            ax.scatter(x[m], y[m], s=11, color=NETWORK_COLORS[name],
                       alpha=.85, label=name, edgecolor="none")
        b, a = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, b * xs + a, "k-", lw=1.4)
        r, _ = u.safe_pearson(x, y)
        ax.set_xlabel(f"HC group-mean {g}")
        ax.set_ylabel("LV1 brain salience")
        ax.set_title(f"r = {r:+.3f}", fontsize=10)
        ax.axhline(0, c="grey", lw=.6)
        ax.axvline(0, c="grey", lw=.6)
        if j == 1:
            ax.legend(frameon=False, fontsize=6.5, ncol=2,
                      loc="upper left", bbox_to_anchor=(1.02, 1))

    bp = cfg.RESULTS / "reviewer_loading_permutation.csv"
    for j, g in enumerate(["G1", "G2"]):
        ax = fig.add_subplot(gs[2, j])
        if bp.exists():
            d = pd.read_csv(bp)
            d = d[d["gradient"] == g]
            y = np.arange(len(d))
            ax.barh(y, d["r"], color=[cfg.COLOR_BD if v < 0 else cfg.COLOR_SZ
                                      for v in d["r"]], alpha=.85)
            ax.set_yticks(y)
            ax.set_yticklabels(d["label"], fontsize=8)
            for i, (_, r) in enumerate(d.iterrows()):
                if r.get("sig", "ns") not in ("ns", ""):
                    ax.text(r["r"] + np.sign(r["r"]) * .02, i, r["sig"],
                            va="center", fontsize=8)
            ax.invert_yaxis()
            ax.axvline(0, c="k", lw=.8)
            ax.set_xlabel("r with brain latent score")
        else:
            ax.text(.5, .5, "run 05b_pls_reviewer_tests.py\nfor loadings",
                    ha="center", va="center", fontsize=8, color="grey")
            ax.axis("off")
        ax.set_title(f"{g}-LV1 behavioural correlations", fontsize=10)

    for lab, ypos in zip("ABC", [0.90, 0.60, 0.31]):
        fig.text(0.06, ypos, lab, fontsize=15, fontweight="bold")
    u.savefig(fig, "original_figure3")
    plt.close(fig)


def figure4():
    u.banner("Figure 4 — SI-PLS")
    path = cfg.RESULTS / "si_pls.csv"
    if not path.exists():
        print("  ! run 07_si_pls.py first")
        return
    si = pd.read_csv(path, dtype={"participant_id_num": str})
    # the original figure used the in-sample index
    cols = {g: f"SI_{g}_insample" for g in ["G1", "G2"]}
    if not all(c in si.columns for c in cols.values()):
        cols = {g: f"SI_{g}_heldout" for g in ["G1", "G2"]}

    fig = plt.figure(figsize=(13, 4.6))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1, 1], wspace=.3)

    ax = fig.add_subplot(gs[0, 0])
    for g in ["HC", "SZ", "BD"]:
        d = si[si["diagnosis_label"] == g]
        x, y = d[cols["G1"]], d[cols["G2"]]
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
                                 facecolor="none",
                                 edgecolor=cfg.GROUP_COLORS[g],
                                 lw=1.6, ls="--", alpha=.85))
    ax.axhline(0, c="grey", lw=.7)
    ax.axvline(0, c="grey", lw=.7)
    ax.set_xlabel("SI-PLS G1")
    ax.set_ylabel("SI-PLS G2")
    ax.legend(frameon=False)

    sp = cfg.RESULTS / "si_pls_group_stats.csv"
    stats = pd.read_csv(sp) if sp.exists() else None
    for j, g in enumerate(["G1", "G2"]):
        ax = fig.add_subplot(gs[0, j + 1])
        data = [si.loc[si["diagnosis_label"] == lab, cols[g]].dropna().values
                for lab in ["HC", "SZ", "BD"]]
        raincloud(ax, data, ["HC", "SZ", "BD"], cfg.GROUP_COLORS,
                  ylabel=f"SI-PLS {g}")
        if stats is not None:
            rows = stats[stats["measure"] == cols[g]]
            top = max(d.max() for d in data if len(d))
            step = 0
            for test, x1, x2, col in [
                    ("HC_vs_SZ", 0, 1, cfg.COLOR_SZ),
                    ("HC_vs_BD", 0, 2, cfg.COLOR_BD),
                    ("SZ_vs_BD", 1, 2, "grey")]:
                rr = rows[rows["test"] == test]
                if len(rr) and rr["pFDR"].iloc[0] < 0.05:
                    step += 1
                    sig_bracket(ax, x1, x2, top + step * abs(top) * .12,
                                u.stars(rr["pFDR"].iloc[0]), color=col)
    fig.text(0.06, 0.93, "A", fontsize=15, fontweight="bold")
    fig.text(0.40, 0.93, "B", fontsize=15, fontweight="bold")
    u.savefig(fig, "original_figure4")
    plt.close(fig)


def main():
    u.set_style()
    u.banner("09 — MANUSCRIPT FIGURES (original analysis)")
    print("  Figures 2A, 3 and 4 depict results that do not survive the")
    print("  revised validation. They are reproduced here for the record.\n")
    figure1()
    figure2a()
    figure3()
    figure4()
    print("\n✓ 09 complete")


if __name__ == "__main__":
    main()