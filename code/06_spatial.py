"""
06_spatial.py
=============
Spatial correspondence between the PLS brain salience map (LV1) and the
normative HC group-mean gradient map.

  * whole-brain Pearson r against a spin permutation null
  * within-network r for each of the 7 Schaefer networks, using the SAME
    spin nulls so global spatial autocorrelation is preserved
    (Supplementary Figure S2A)

Spin nulls follow Alexander-Bloch et al. (2018), applied to parcel centroids:
each Schaefer parcel is represented by the centroid of its vertices on the
spherical surface, a random rotation is applied to the left hemisphere and
mirrored to the right, and each rotated centroid is matched to its nearest
original centroid. This yields a permutation of parcel labels that preserves
spatial contiguity. Rotating 400 centroids rather than ~64,000 vertices is
what makes this tractable; it is the same procedure implemented in the
ENIGMA Toolbox's spin_test.

Nearest-neighbour matching can assign the same parcel more than once, which
is expected behaviour for this null and does not bias the test.

Outputs
-------
results/spatial_correspondence.csv
results/spatial_network.csv
results/spin_indices.npy          cached, delete to regenerate
figures/spatial_network.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

import config as cfg
import utils as u

MODEL = "withdx"     # switch to "nodx" to test the diagnosis-free solution


# ─────────────────────────────────────────────────────────────────────
# Spin nulls on parcel centroids
# ─────────────────────────────────────────────────────────────────────
def _random_rotation(rng):
    """Uniformly distributed 3D rotation via QR of a Gaussian matrix."""
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def parcel_centroids():
    """
    Unit-sphere centroid per Schaefer parcel, plus a hemisphere indicator.

    Returns (centroids [400 x 3], hemi [400], ok [400 bool]).
    Parcels whose label is absent from the surface are marked not-ok and are
    excluded from rotation matching.
    """
    from brainspace.datasets import load_conte69, load_parcellation
    from brainspace.mesh.mesh_elements import get_points

    sph_lh, sph_rh = load_conte69(as_sphere=True)
    lab_lh, lab_rh = load_parcellation("schaefer", scale=cfg.N_PARCELS,
                                       join=False)
    pts = {"L": np.asarray(get_points(sph_lh)),
           "R": np.asarray(get_points(sph_rh))}
    lab = {"L": np.asarray(lab_lh), "R": np.asarray(lab_rh)}

    cent = np.full((cfg.N_PARCELS, 3), np.nan)
    hemi = np.array([""] * cfg.N_PARCELS, dtype=object)
    for h in ("L", "R"):
        for label in np.unique(lab[h]):
            if label <= 0 or label > cfg.N_PARCELS:
                continue          # 0 is the medial wall
            m = lab[h] == label
            if m.sum() == 0:
                continue
            c = pts[h][m].mean(0)
            n = np.linalg.norm(c)
            cent[label - 1] = c / n if n > 0 else c
            hemi[label - 1] = h

    ok = np.isfinite(cent).all(1) & (hemi != "")
    if ok.sum() < cfg.N_PARCELS:
        print(f"  ! {cfg.N_PARCELS - ok.sum()} parcels had no surface "
              f"vertices and are excluded from the spin")
    return cent, hemi, ok


def build_spins(n_spin=None, cache=True):
    """
    (n_spin x N_PARCELS) array of parcel indices defining each rotation.

    Falls back to naive label shuffling only if the surface data cannot be
    loaded, and says so — those p-values must not be reported.
    """
    n_spin = cfg.N_SPIN if n_spin is None else n_spin
    cache_path = cfg.RESULTS / "spin_indices.npy"
    if cache and cache_path.exists():
        idx = np.load(cache_path)
        if idx.shape == (n_spin, cfg.N_PARCELS):
            print(f"  spin nulls: loaded cached {cache_path.name}")
            return idx, "spin"

    try:
        cent, hemi, ok = parcel_centroids()
    except Exception as e:
        print(f"  ! could not build parcel centroids ({e})")
        print("  ! FALLING BACK TO NAIVE SHUFFLING — this does not control "
              "spatial autocorrelation. Do not report these p-values.")
        rng = np.random.default_rng(cfg.CV_SEED)
        return np.array([rng.permutation(cfg.N_PARCELS)
                         for _ in range(n_spin)]), "naive"

    rng = np.random.default_rng(cfg.CV_SEED)
    idx_L = np.where(ok & (hemi == "L"))[0]
    idx_R = np.where(ok & (hemi == "R"))[0]
    tree_L = cKDTree(cent[idx_L])
    tree_R = cKDTree(cent[idx_R])
    # mirror the left-hemisphere rotation onto the right
    flip = np.diag([-1.0, 1.0, 1.0])

    spins = np.tile(np.arange(cfg.N_PARCELS), (n_spin, 1))
    for i in range(n_spin):
        if (i + 1) % 250 == 0:
            print(f"      spin {i + 1}/{n_spin}")
        Q = _random_rotation(rng)
        Qr = flip @ Q @ flip
        _, nn_L = tree_L.query(cent[idx_L] @ Q.T)
        _, nn_R = tree_R.query(cent[idx_R] @ Qr.T)
        spins[i, idx_L] = idx_L[nn_L]
        spins[i, idx_R] = idx_R[nn_R]

    if cache:
        np.save(cache_path, spins)
        print(f"  spin nulls: built and cached to {cache_path.name}")
    return spins, "spin"


# ─────────────────────────────────────────────────────────────────────
def main():
    u.set_style()
    u.banner("06 — SPATIAL CORRESPONDENCE")
    print(f"  PLS model: {MODEL}")

    net = u.load_networks()
    ref = np.loadtxt(u.require(cfg.RESULTS / "gradients_group_HC.csv",
                               "00_gradients.py"), delimiter=",")
    spins, kind = build_spins()

    rows, net_rows = [], []
    for gi, g in enumerate(["G1", "G2"]):
        sal_path = u.require(
            cfg.RESULTS / f"pls_{MODEL}_{g}_brain_saliences.csv", "05_pls.py")
        sal = pd.read_csv(sal_path)["salience"].values
        grad = ref[:, gi]

        r_obs, _ = u.safe_pearson(sal, grad)
        perm_maps = grad[spins]                      # (n_spin, 400)
        null = np.array([u.safe_pearson(sal, m)[0] for m in perm_maps])
        p_spin = (np.sum(np.abs(null) >= abs(r_obs)) + 1) / (len(null) + 1)
        lo, hi = u.corr_ci(r_obs, cfg.N_PARCELS)
        beta = np.polyfit(grad, sal, 1)[0]

        rows.append({"gradient": g, "r": r_obs, "p_spin": p_spin,
                     "ci_lo": lo, "ci_hi": hi, "slope": beta,
                     "null_type": kind, "n_spin": len(null)})
        print(f"  {g}: r = {r_obs:+.3f} [{lo:+.3f}, {hi:+.3f}], "
              f"p_spin = {p_spin:.4f}, slope = {beta:+.3f}")

        for i in range(cfg.N_NETWORKS):
            m = net == i + 1
            r_net, _ = u.safe_pearson(sal[m], grad[m])
            null_net = np.array([u.safe_pearson(sal[m], pm[m])[0]
                                 for pm in perm_maps])
            p_net = (np.sum(np.abs(null_net) >= abs(r_net)) + 1) / (len(null_net) + 1)
            net_rows.append({"gradient": g, "network": cfg.NET_NAMES[i],
                             "n_parcels": int(m.sum()),
                             "r": r_net, "p_spin": p_net})

    pd.DataFrame(rows).to_csv(cfg.RESULTS / "spatial_correspondence.csv",
                              index=False)

    ndf = pd.DataFrame(net_rows)
    for g in ndf["gradient"].unique():
        mask = ndf["gradient"] == g
        ndf.loc[mask, "pFDR"] = u.fdr(ndf.loc[mask, "p_spin"])
    ndf["sig"] = ndf["pFDR"].apply(u.stars)
    ndf.to_csv(cfg.RESULTS / "spatial_network.csv", index=False)

    u.banner("Within-network correspondence (Figure S2A)")
    print(ndf.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, g in zip(axes, ["G1", "G2"]):
        sub = ndf[ndf["gradient"] == g]
        y = np.arange(len(sub))
        colors = [cfg.COLOR_SZ if v < 0 else cfg.COLOR_BD for v in sub["r"]]
        ax.barh(y, sub["r"], color=colors, alpha=.85)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["network"])
        ax.axvline(0, color="k", lw=1)
        ax.set_xlabel("Within-network r (salience vs HC gradient)")
        ax.set_title(g)
        for i, (_, r) in enumerate(sub.iterrows()):
            if r["sig"] not in ("ns", ""):
                ax.text(r["r"] + np.sign(r["r"]) * .02, i, r["sig"],
                        va="center", fontsize=9)
        ax.invert_yaxis()
    fig.tight_layout()
    u.savefig(fig, "spatial_network")
    plt.close(fig)

    if kind == "spin":
        print("\n  Note: 05_pls.py found no significant latent variable, so "
              "these\n  saliences describe an unvalidated solution. Report "
              "the correspondence\n  as descriptive unless the PLS itself "
              "becomes defensible.")
    print("\n✓ 06 complete")


if __name__ == "__main__":
    main()