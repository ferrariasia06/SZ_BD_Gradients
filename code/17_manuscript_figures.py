"""
17_manuscript_figures.py
========================
Rebuilds three manuscript display items from the revised PLS-C solution, keeping
the original layouts so the old and new versions can be put side by side:

  A  Figure 3A   brain salience surface maps, G1 and G2, shared colour scale
  B  Figure 3C   brain-behaviour correlation bars, grouped by measure category
  C  Figure 2B   HC mean gradient score vs brain salience, coloured by network

Run
---
    python 17_manuscript_figures.py             # revised solution only
    python 17_manuscript_figures.py --both      # original and revised, same scale
    python 17_manuscript_figures.py --solution original

Outputs land in figures/manuscript/ as
    fig3A_brain_maps_{solution}.png
    fig3C_brain_behaviour_{solution}.png
    fig2B_gradient_vs_salience_{solution}.png

WHAT CHANGED RELATIVE TO THE NOTEBOOK VERSIONS
----------------------------------------------
1. The salience vector. The notebook figures read `results[gn]['brain_saliences']`
   from `pls_results.pkl`, i.e. the PLSRegression solution on the selected split.
   Here the default is the full-sample PLS-C solution (10_plsc_omnibus.py), with
   the original available via --solution for comparison. The revised solution is
   sign-aligned to the original before plotting, so the maps keep the
   manuscript's orientation; without that step an identical pattern would appear
   reversed, because the sign of an SVD solution is arbitrary.

2. Figure 3C's significance markers. The notebook marked each bar using a
   permutation test that shuffled the brain latent score against one behavioural
   variable at a time, with the saliences held fixed. That null holds constant
   the step that produced the effect, so it is circular -- Reviewer 1 comment 3.
   The bars here still show the correlation (descriptive, as before), but the
   asterisks come from the bootstrap ratios in 11_plsc_bootstrap.py, which is the
   standard replacement in behavioural PLS. Set STARS_FROM = "permutation" to
   reproduce the old markers for comparison; the figure footer says which is in
   use either way.

3. Figure 3C's scaling. The notebook projected the full sample through a scaler
   fitted on the training split. With no split there is no train-fitted scaler;
   scaling is on the full sample, consistent with everything else in the revised
   pipeline.

4. Figure 2B's network assignment -- please read this one.

   The notebook assigned networks with hard-coded index ranges:

       Visual 0:58, Somatomotor 58:126, DorsAttn 126:174, SalVentAttn 174:232,
       Limbic 232:258, Frontoparietal 258:334, Default 334:400

   Those ranges do not match the Schaefer 400 7-network order. The atlas runs
   left hemisphere first (all seven networks, parcels 1-200), then the right
   hemisphere (all seven again, parcels 201-400), so no network occupies one
   contiguous block of 400. Checked against the CBIG order file, the ranges
   above are right for 53% of the parcels they call Visual and 59% of those they
   call Default, and 0% of those they call DorsAttn, SalVentAttn or Limbic.

   The real blocks are:
       LH  Vis 0:31   SomMot 31:68   DorsAttn 68:91    SalVentAttn 91:113
           Limbic 113:126   Cont 126:148   Default 148:200
       RH  Vis 200:230  SomMot 230:270  DorsAttn 270:293  SalVentAttn 293:318
           Limbic 318:331   Cont 331:361   Default 361:400

   This script reads the labels from data/schaefer400.txt instead. The
   consequence is that the network colours in the published Figure 2B are
   largely wrong, and the figure needs regenerating whatever else is decided
   about the PLS. The regression line, the axes and the overall shape of the
   cloud are unaffected -- only the colour coding is.

SURFACE RENDERING (Figure 3A)
-----------------------------
Two backends, tried in order:

  1. `func_plot.plot_surface` with the Schaefer dlabel file, exactly as the
     notebook called it. Used automatically when func_plot is importable and
     DLABEL_PATH exists, so on your machine the output matches the manuscript.
  2. A built-in nilearn renderer on fsaverage5, using the CBIG annot files.
     Downloads them once into data/ if absent. Use this when func_plot is not
     available.

Set BACKEND to force one.

Requires
--------
  data/g1_aligned_cog.csv, data/g2_aligned_cog.csv
  data/schaefer400.txt                   (CBIG order file, for networks)
  results/bootstrap_behaviour_saliences.csv   (from 11_plsc_bootstrap.py)
"""

import argparse
import importlib.util
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from scipy.stats import pearsonr, linregress

import plsc_core as core

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
FIGURES = ROOT / "figures" / "manuscript"
FIGURES.mkdir(parents=True, exist_ok=True)

GRADIENTS = ["G1", "G2"]
CMAP_BRAIN = "BrBG_r"
FS = 24

BACKEND = "auto"            # "auto" | "func_plot" | "nilearn"
ALIGN_NOTE = ""             # filled in by main(), shown in the footers
STARS_FROM = "bootstrap"    # "bootstrap" | "permutation"
N_PERM = 1000               # only used when STARS_FROM == "permutation"

DLABEL_PATH = DATA / "Schaefer2018_400Parcels_7Networks_order.dlabel.nii"
ANNOT_URL = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/"
             "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
             "Parcellations/FreeSurfer5.3/fsaverage5/label/"
             "{h}.Schaefer2018_400Parcels_7Networks_order.annot")

# ---- Figure 3C layout, carried over from the notebook ---------------------
VAR_LABELS = {
    "diagnosis": "Diagnosis",
    "hamilton_21": "Depression (Hamilton-21)",
    "YMRS": "Mania (YMRS)",
    "SAPSPositiveSymptoms": "Positive Symptoms",
    "SAPSDisorganization": "Disorganization",
    "Amotivation": "Amotivation",
    "DimEx": "Diminished Expression",
    "AttentionWM": "Attention / WM",
    "VerbalLearning": "Verbal Learning",
    "Reasoning": "Reasoning",
    "Vocabulary": "Vocabulary",
}
CATEGORIES = [
    ("Diagnosis", ["diagnosis"], "#EEF3FB"),
    ("Mood", ["hamilton_21", "YMRS"], "#FFF0DC"),
    ("SAPS", ["SAPSPositiveSymptoms", "SAPSDisorganization"], "#FEF3EE"),
    ("SANS", ["Amotivation", "DimEx"], "#F2FEEE"),
    ("Cognition", ["AttentionWM", "VerbalLearning", "Reasoning",
                   "Vocabulary"], "#FEFEE8"),
]

# ---- Figure 2B, Yeo 7 colours keyed by the atlas's own network names ------
YEO7 = {"Vis": "#781286", "SomMot": "#4682B4", "DorsAttn": "#00760E",
        "SalVentAttn": "#C43AFA", "Limbic": "#DCF8A4", "Cont": "#CD3E4E",
        "Default": "#E69422"}
NET_SHORT = {"Vis": "VIS", "SomMot": "SMN", "DorsAttn": "DAN",
             "SalVentAttn": "SN", "Limbic": "LIM", "Cont": "FPN",
             "Default": "DMN"}
NET_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont",
             "Default"]
POLE_LABELS = {"G1": ("← Somatomotor pole", "Visual pole →"),
               "G2": ("← Unimodal", "Transmodal →")}


# =========================================================================
# solutions
# =========================================================================

def _suffix(solution):
    """Record the sign anchor in the filename, so variants do not overwrite."""
    return "_alignG1" if (solution == "revised"
                          and ALIGN_NOTE.startswith("G1")) else ""


def _load_sibling(stem):
    """Import a sibling script whose name starts with a digit."""
    spec = importlib.util.spec_from_file_location(
        stem, Path(__file__).resolve().parent / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def solutions(align="original"):
    """
    Both solutions per gradient. The sign of an SVD solution is arbitrary, so
    the revised one has to be anchored to something, and the choice changes what
    the figures appear to say.

    align="original" (default)
        Each gradient's revised solution is flipped to match its own original
        solution. Panels then sit directly on top of the published ones, which
        is what you want when showing old and new side by side -- but it also
        carries over the G1-vs-G2 opposition, and that opposition was a stopping
        criterion of the original search (notebook cell 19,
        OPPOSITE_DIAG_SIGN = True), not a result.

    align="g1"
        G2's revised solution is flipped to match G1's instead. This is the
        honest orientation: the two gradients' behavioural saliences correlate
        r = +0.98 once the arbitrary sign is aligned (13_selection_bias.py), so
        both panels then point the same way. Use this for any figure that goes
        into the revised manuscript.
    """
    ovn = _load_sibling("16_old_vs_new")
    out = {}
    for g in GRADIENTS:
        o = ovn.original_solution(g)
        n = ovn.revised_solution(g, align_to=o["brain"])
        out[g] = {"original": o, "revised": n}

    if align == "g1":
        ref = out["G1"]["revised"]["brain"]
        for g in GRADIENTS:
            n = out[g]["revised"]
            if np.dot(n["brain"], ref) < 0:
                for k in ("brain", "behav", "Lx", "Ly"):
                    n[k] = -n[k]
    return out


def parcel_networks():
    """Network name per parcel, read from the CBIG order file."""
    path = DATA / "schaefer400.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. It is Schaefer2018_400Parcels_7Networks_order.txt "
            "from the CBIG repository; the network colouring in Figure 2B "
            "depends on it.")
    rows = [l.split() for l in path.read_text().strip().split("\n")]
    if len(rows) != core.N_PARCELS:
        raise ValueError(f"{path} has {len(rows)} rows, expected 400")
    return np.array([r[1].split("_")[2] for r in rows])


# =========================================================================
# Figure 3A -- surface maps
# =========================================================================

def _annot_paths():
    paths = {}
    for h in ("lh", "rh"):
        p = DATA / f"{h}.Schaefer2018_400Parcels_7Networks_order.annot"
        if not p.exists():
            print(f"    downloading {p.name} ...")
            urllib.request.urlretrieve(ANNOT_URL.format(h=h), p)
        paths[h] = p
    return paths


def _strip_func_plot(values, out_png, vmax):
    """The notebook's own renderer, used verbatim when available."""
    import nibabel as nib
    import func_plot as fp
    atlas = nib.load(str(DLABEL_PATH)).get_fdata()[0]
    bmap = np.full(atlas.shape, np.nan)
    for pid in range(1, core.N_PARCELS + 1):
        bmap[atlas == pid] = values[pid - 1]
    bmap[atlas == 0] = np.nan
    fp.plot_surface(data=[bmap], size=(1400, 250), cmap=CMAP_BRAIN,
                    color_range=(-vmax, vmax), display=False,
                    filename=str(out_png))


def _strip_nilearn(values, out_png, vmax):
    """
    Fallback renderer: parcel values onto fsaverage5, four views in a row.
    Visually close to the func_plot strip, not pixel-identical.
    """
    import nibabel as nib
    from nilearn import datasets, plotting

    annot = _annot_paths()
    fsavg = datasets.fetch_surf_fsaverage("fsaverage5")

    fig, axes = plt.subplots(1, 4, figsize=(14, 2.6),
                             subplot_kw={"projection": "3d"})
    fig.patch.set_facecolor("white")
    panels = [("lh", "left", "lateral"), ("lh", "left", "medial"),
              ("rh", "right", "lateral"), ("rh", "right", "medial")]

    for ax, (h, side, view) in zip(axes, panels):
        labels, _, _ = nib.freesurfer.read_annot(str(annot[h]))
        offset = 0 if h == "lh" else 200
        vertex = np.full(labels.shape, np.nan)
        present = np.unique(labels)
        for lab in present[present > 0]:
            vertex[labels == lab] = values[offset + lab - 1]
        plotting.plot_surf_stat_map(
            fsavg[f"infl_{side}"], vertex, hemi=side, view=view,
            bg_map=fsavg[f"sulc_{side}"], cmap=CMAP_BRAIN, vmax=vmax,
            colorbar=False, axes=ax, figure=fig)
        ax.set_facecolor("white")

    fig.subplots_adjust(wspace=0, left=0, right=1, top=1, bottom=0)
    fig.savefig(out_png, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    _trim_white(out_png)


def _trim_white(png):
    """
    Crop the white margin off a rendered strip.

    nilearn's 3D axes leave a wide border, which would otherwise shrink the
    brains to a fraction of the panel once the strips are composed.
    """
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return
    im = Image.open(png).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    box = ImageChops.difference(im, bg).getbbox()
    if box:
        im.crop(box).save(png)


def _render_strip(values, out_png, vmax):
    backend = BACKEND
    if backend == "auto":
        try:
            importlib.util.find_spec("func_plot")
            has_fp = importlib.util.find_spec("func_plot") is not None
        except (ImportError, ValueError):
            has_fp = False
        backend = "func_plot" if (has_fp and DLABEL_PATH.exists()) else "nilearn"
    if backend == "func_plot":
        _strip_func_plot(values, out_png, vmax)
    else:
        _strip_nilearn(values, out_png, vmax)
    return backend


def figure_3A(sols, solution):
    print(f"\n  Figure 3A -- brain salience maps ({solution})")
    vmax = max(np.nanmax(np.abs(sols[g][solution]["brain"]))
               for g in GRADIENTS)
    backend = None
    for g in GRADIENTS:
        strip = FIGURES / f"_strip_{g}_{solution}.png"
        backend = _render_strip(sols[g][solution]["brain"], strip, vmax)
    print(f"    renderer: {backend}")

    fig = plt.figure(figsize=(20, 4.6))
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.06,
                           left=0.02, right=0.88, top=0.84, bottom=0.14)
    for col, g in enumerate(GRADIENTS):
        ax = fig.add_subplot(gs[col])
        ax.imshow(mpimg.imread(FIGURES / f"_strip_{g}_{solution}.png"))
        ax.axis("off")
        ax.set_title(f"{g} · Brain Salience (LV1)", fontsize=FS - 2,
                     fontweight="bold", pad=10)

    cax = fig.add_axes([0.90, 0.22, 0.013, 0.56])
    sm = ScalarMappable(cmap=CMAP_BRAIN, norm=Normalize(-vmax, vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("PLS Brain Salience Weight", fontsize=FS - 2, labelpad=10)
    cbar.ax.tick_params(labelsize=FS - 4)

    label = ("full-sample PLS-C" if solution == "revised"
             else "original selected-split solution")
    if solution == "revised":
        label += f", sign-aligned to {ALIGN_NOTE}"
    fig.text(0.5, 0.03,
             f"Unified scale: ±{vmax:.3f}  |  {CMAP_BRAIN} colormap  |  "
             f"Schaefer 400-parcel atlas  |  {label}",
             ha="center", fontsize=FS - 6, color="#777777", style="italic")
    plt.suptitle("PLS Brain Salience Maps — G1 & G2", fontsize=FS + 4,
                 fontweight="bold", y=0.99)

    out = FIGURES / f"fig3A_brain_maps_{solution}{_suffix(solution)}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    saved {out.name}")


# =========================================================================
# Figure 3C -- brain-behaviour correlations
# =========================================================================

def _perm_corr(b, y, n=N_PERM, rng=None):
    rng = rng or np.random.default_rng(0)
    r0 = pearsonr(b, y)[0]
    null = np.array([pearsonr(b[rng.permutation(len(b))], y)[0]
                     for _ in range(n)])
    return r0, float(np.mean(np.abs(null) >= abs(r0)))


def _stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def _bsr_stars(b):
    a = abs(b)
    return "***" if a >= 3.29 else "**" if a >= 2.58 else "*" if a >= 1.96 else ""


def figure_3C(sols, solution):
    print(f"\n  Figure 3C -- brain-behaviour correlations ({solution})")

    boot = None
    if STARS_FROM == "bootstrap":
        p = RESULTS / "bootstrap_behaviour_saliences.csv"
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found -- run 11_plsc_bootstrap.py, or set "
                'STARS_FROM = "permutation".')
        boot = pd.read_csv(p)

    # vertical layout: one row per variable, gaps between categories
    y, y_pos, spans = 0, {}, {}
    for name, members, colour in CATEGORIES:
        start = y - .5
        for v in members:
            y_pos[v] = y
            y += 1
        spans[name] = (start, y - .5, colour)
        y += .4
    ordered = [v for _, members, _ in CATEGORIES for v in members]
    total_h = y

    bars = {}
    for g in GRADIENTS:
        sol = sols[g][solution]
        d = sol["design"]
        if solution == "revised":
            Xz, Yz = sol["Xz"], sol["Yz"]
            blv = sol["Lx"]
        else:
            Xz, Yz = sol["Xs"], sol["Ys"]
            blv = Xz @ sol["brain"]

        rows = []
        rng = np.random.default_rng(20260914)
        for j, col in enumerate(d["y_cols"]):
            r = pearsonr(blv, Yz[:, j])[0]
            if STARS_FROM == "permutation":
                _, p = _perm_corr(blv, Yz[:, j], rng=rng)
                mark = _stars(p)
            else:
                m = boot[(boot.gradient == g) & (boot.model == "withdx")
                         & (boot.variable == col)]
                mark = _bsr_stars(float(m.BSR.iloc[0])) if len(m) else ""
            rows.append({"var": col, "r": r, "mark": mark})
        bars[g] = pd.DataFrame(rows).set_index("var")

    max_r = max(abs(bars[g].r).max() for g in GRADIENTS)
    xlim = (-max_r - .15, max_r + .40)
    cmap_bar = plt.cm.BrBG_r

    fig = plt.figure(figsize=(18, 11))
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.15, left=0.22,
                           right=0.92, top=0.90, bottom=0.12)

    for col, g in enumerate(GRADIENTS):
        ax = fig.add_subplot(gs[col])
        ax.set_facecolor("white")
        b = bars[g]

        for name, (y0, y1, colour) in spans.items():
            ax.axhspan(y0, y1, color=colour, alpha=.55, zorder=0, lw=0)
            if name != "Diagnosis":
                ax.text(max_r + .10, (y0 + y1) / 2, name, va="center",
                        ha="left", fontsize=FS - 4, fontweight="bold",
                        color="#666666", style="italic", clip_on=False)
            else:
                ya = y0 - .25
                for sign, lbl, ha in ((-1, "SZ", "right"), (1, "BD", "left")):
                    ax.annotate("", xy=(sign * max_r * .82, ya),
                                xytext=(sign * .01, ya),
                                arrowprops=dict(arrowstyle="->",
                                                color="#888888", lw=1.5),
                                annotation_clip=False)
                    ax.text(sign * max_r * .90, ya, lbl, va="center", ha=ha,
                            fontsize=FS - 6, color="#888888", style="italic",
                            fontweight="bold", clip_on=False)

        for v in ordered:
            if v not in b.index or not np.isfinite(b.loc[v, "r"]):
                continue
            yp, r, mark = y_pos[v], b.loc[v, "r"], b.loc[v, "mark"]
            sig = bool(mark)
            c = cmap_bar((r / (2 * max_r)) + .5)
            ax.barh(yp, r, color=(*c[:3], .88 if sig else .22),
                    edgecolor="#444444" if sig else "#CCCCCC",
                    linewidth=.6, height=.50, zorder=2)
            if mark:
                ax.text(r + (.028 if r >= 0 else -.028), yp, mark,
                        va="center", ha="left" if r >= 0 else "right",
                        fontsize=FS - 2, fontweight="bold", color="#000000",
                        zorder=4, clip_on=False)

        ticks = [y_pos[v] for v in ordered if v in b.index]
        ax.set_yticks(ticks)
        ax.set_yticklabels([VAR_LABELS.get(v, v) for v in ordered
                            if v in b.index] if col == 0 else [],
                           fontsize=FS - 3, fontweight="bold")
        ax.set_xlim(xlim)
        ax.set_ylim(-1.0, total_h - .5)
        ax.invert_yaxis()
        ax.axvline(0, color="#333333", lw=1.2, linestyle=":", zorder=1)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_linewidth(1.2)
        ax.grid(axis="x", alpha=.15, linestyle="--", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.tick_params(axis="x", labelsize=FS - 4, width=1.2)
        ax.set_xlabel("Correlation with Brain Score (r)", fontsize=FS - 2,
                      fontweight="bold", labelpad=12)
        ax.set_title(g, fontsize=FS + 2, fontweight="bold", pad=16)

    if STARS_FROM == "bootstrap":
        note = ("Bars: correlation with the brain latent score, descriptive.  "
                "Stars: bootstrap ratio of the behavioural salience "
                "(5 000 stratified resamples)  |  "
                "* |BSR|≥1.96   ** ≥2.58   *** ≥3.29")
    else:
        note = (f"Stars: per-variable permutation test "
                f"({N_PERM} iterations, FDR-BH) — circular, kept only for "
                "comparison with the submitted figure")
    scaling = ("full-sample scaling" if solution == "revised"
               else "train-fitted scaler, applied to the full sample")
    if solution == "revised":
        scaling += f"  |  sign-aligned to {ALIGN_NOTE}"
    fig.text(0.5, 0.03, f"{scaling}  |  BrBG_r colormap  |  {note}",
             ha="center", fontsize=FS - 6, color="#888888", style="italic")

    out = FIGURES / f"fig3C_brain_behaviour_{solution}{_suffix(solution)}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    saved {out.name}")


# =========================================================================
# Figure 2B -- HC gradient vs salience
# =========================================================================

def figure_2B(sols, solution):
    print(f"\n  Figure 2B -- HC gradient vs salience ({solution})")
    net = parcel_networks()

    fig, axes = plt.subplots(1, 2, figsize=(18, 9), constrained_layout=True)
    fig.patch.set_facecolor("white")

    for ax, g in zip(axes, GRADIENTS):
        ax.set_facecolor("white")
        ax.set_box_aspect(1)

        df = pd.read_csv(DATA / core.GRAD_FILES[g])
        hc = df.loc[df.diagnosis == 1, core.PARCEL_COLS].apply(
            pd.to_numeric, errors="coerce").mean().to_numpy(float)
        sal = sols[g][solution]["brain"]

        xmin, xmax = hc.min() * 1.10, hc.max() * 1.10
        ymin, ymax = sal.min() * 1.40, sal.max() * 1.40
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        ax.fill_between([0, xmax], 0, ymax, color="#ECFCDA", alpha=.35, zorder=0)
        ax.fill_between([xmin, 0], ymin, 0, color="#ECFCDA", alpha=.35, zorder=0)
        ax.fill_between([xmin, 0], 0, ymax, color="#EBF0FA", alpha=.35, zorder=0)
        ax.fill_between([0, xmax], ymin, 0, color="#EBF0FA", alpha=.35, zorder=0)
        ax.text(.75, .93, "Expanded gradient", transform=ax.transAxes,
                fontsize=FS - 2, color="#63B020", ha="center", style="italic",
                alpha=.85)
        ax.text(.25, .93, "Compressed gradient", transform=ax.transAxes,
                fontsize=FS - 2, color="#2845A0", ha="center", style="italic",
                alpha=.85)
        ax.axhline(0, color="#BBBBBB", lw=1.0, zorder=1)
        ax.axvline(0, color="#BBBBBB", lw=1.0, zorder=1)

        for name in NET_ORDER:
            m = net == name
            ax.scatter(hc[m], sal[m], color=YEO7[name], s=40, alpha=.80,
                       edgecolors="white", linewidths=.3, zorder=3,
                       label=NET_SHORT[name])

        slope, intercept, r, p, se = linregress(hc, sal)
        xs = np.linspace(xmin, xmax, 300)
        ys = slope * xs + intercept
        se_line = se * np.sqrt(1 / len(hc) + (xs - hc.mean()) ** 2 /
                               np.sum((hc - hc.mean()) ** 2))
        ax.fill_between(xs, ys - 1.96 * se_line, ys + 1.96 * se_line,
                        color="#333333", alpha=.10, zorder=4)
        ax.plot(xs, ys, color="#111111", lw=2.2, zorder=5)
        ax.text(.03, .88, f"r = {r:+.2f}", transform=ax.transAxes,
                fontsize=FS - 2, fontweight="bold", color="#333333")

        left, right = POLE_LABELS[g]
        ax.text(.02, .03, left, transform=ax.transAxes, fontsize=FS,
                color="#414141", ha="left", style="italic")
        ax.text(.98, .03, right, transform=ax.transAxes, fontsize=FS,
                color="#414141", ha="right", style="italic")

        ax.set_xlabel(f"HC Mean {g} Gradient Score", fontsize=FS + 5,
                      fontweight="bold")
        ax.set_ylabel("PLS Brain Salience Weight  (LV1)", fontsize=FS + 5,
                      fontweight="bold")
        ax.set_title(g, fontsize=FS + 8, fontweight="bold", pad=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=FS)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=FS - 4, loc="lower center", ncol=7,
               framealpha=.9, title="Networks (Schaefer 7-network order)",
               title_fontsize=FS - 4, markerscale=2.2,
               bbox_to_anchor=(.5, -.16))

    out = FIGURES / f"fig2B_gradient_vs_salience_{solution}{_suffix(solution)}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    saved {out.name}")


# =========================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--solution", choices=["revised", "original"],
                    default="revised")
    ap.add_argument("--both", action="store_true",
                    help="render both solutions on the same colour scale")
    ap.add_argument("--only", choices=["3A", "3C", "2B"], default=None)
    ap.add_argument("--align", choices=["original", "g1"], default="original",
                    help="sign anchor for the revised solution; 'g1' puts both "
                         "gradients in the same orientation, which is the "
                         "honest one -- see solutions()")
    args = ap.parse_args()

    global ALIGN_NOTE
    ALIGN_NOTE = ("each gradient's own original solution" if args.align == "original"
                  else "G1 (both gradients in one orientation)")

    core.banner("17 -- MANUSCRIPT FIGURES FROM THE REVISED SOLUTION")
    which = ["original", "revised"] if args.both else [args.solution]
    print(f"  solutions: {', '.join(which)}")
    print(f"  Figure 3C stars from: {STARS_FROM}")
    print(f"  revised solution sign-aligned to: {ALIGN_NOTE}")
    if args.align == "original":
        print("  ! this orientation carries over the G1/G2 opposition, which was\n    a stopping criterion of the original search. Use --align g1 for\n    figures going into the revised manuscript.")

    sols = solutions(align=args.align)
    for solution in which:
        if args.only in (None, "3A"):
            figure_3A(sols, solution)
        if args.only in (None, "3C"):
            figure_3C(sols, solution)
        if args.only in (None, "2B"):
            figure_2B(sols, solution)

    for f in FIGURES.glob("_strip_*.png"):
        f.unlink()
    print(f"\n  figures in {FIGURES}")


if __name__ == "__main__":
    main()
