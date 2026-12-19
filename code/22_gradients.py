"""
22_gradients.py
===============
Individual gradients for the replication cohort, Procrustes-aligned to the
UCLA HC reference.

This is the step the whole validation rests on. The new subjects' gradients
must live in UCLA's gradient space, or UCLA's brain saliences cannot be
applied to them and the similarity index is not comparable. So the reference
is UCLA's results/gradients_group_HC.csv — NOT a reference re-estimated from
these subjects (decision, 14 Oct).

Settings are copied from config.py and must not be changed:
approach 'dm', kernel 'normalized_angle', sparsity 0.9, 10 components,
Procrustes alignment, random_state 0.

    python 22_gradients.py SYMONE

Writes
------
out/<COHORT>/g1_aligned_parcels.csv   subject x 400, node_1..node_400
out/<COHORT>/g2_aligned_parcels.csv
out/<COHORT>/alignment_qc.csv         per-subject Procrustes disparity
out/<COHORT>/gradients_group.csv      this cohort's own group gradients, for
                                      the alignment check only

The alignment check at the end is a gate, not a formality. If the cohort-mean
gradient does not correlate with the UCLA reference, everything downstream is
numbers in the wrong space and will still look plausible.
"""

import sys
import glob

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.spatial import procrustes as sp_procrustes

import rconfig as rc


def parcel_cols():
    return [f"node_{i + 1}" for i in range(rc.N_PARCELS)]


def fit_gradients(fc, reference=None):
    from brainspace.gradient import GradientMaps
    gm = GradientMaps(
        approach=(rc.INDIVIDUAL_APPROACH if reference is not None
                  else rc.GRADIENT_APPROACH),
        kernel=rc.GRADIENT_KERNEL,
        n_components=rc.N_COMPONENTS,
        alignment=(rc.ALIGNMENT if reference is not None else None),
        random_state=rc.RANDOM_STATE)
    gm.fit(fc, sparsity=rc.GRADIENT_SPARSITY, reference=reference)
    return gm.aligned_ if reference is not None else gm.gradients_


def procrustes_disparity(subject_grad, template):
    """||Z - X||^2 / ||X - mean(X)||^2, the Supplementary Methods definition."""
    x = np.asarray(template, float).reshape(-1, 1)
    z = np.asarray(subject_grad, float).reshape(-1, 1)
    ok = np.isfinite(x).ravel() & np.isfinite(z).ravel()
    if ok.sum() < 3:
        return np.nan
    x_std, z_aln, _ = sp_procrustes(x[ok], z[ok])
    den = np.sum((x_std - x_std.mean()) ** 2)
    return float(np.sum((z_aln - x_std) ** 2) / den) if den > 0 else np.nan


def main(name):
    c = rc.cohort(name)

    if not rc.UCLA_HC_REFERENCE.exists():
        raise SystemExit(
            f"\n  UCLA HC reference not found:\n    {rc.UCLA_HC_REFERENCE}"
            f"\n  Run 00_gradients.py in First_round_reviews first.")
    ref = np.loadtxt(rc.UCLA_HC_REFERENCE, delimiter=",")
    if ref.shape[0] != rc.N_PARCELS:
        raise SystemExit(f"reference has {ref.shape[0]} rows, expected "
                         f"{rc.N_PARCELS}")
    ref = ref[:, :rc.N_COMPONENTS]
    print(f"  UCLA HC reference: {ref.shape}")

    files = sorted(glob.glob(str(c["out"] / "fc" / "sub-*.mat")))
    if not files:
        raise SystemExit("no FC matrices — run 21_connectivity.py first")
    print(f"  {len(files)} subjects\n")

    aligned, ids, stack = {}, [], []
    for n, f in enumerate(files, 1):
        subj = f.split("sub-")[-1].replace(".mat", "")
        M = loadmat(f)["subj_final_corr_mat"][:rc.N_PARCELS, :rc.N_PARCELS]
        stack.append(M)
        try:
            aligned[subj] = fit_gradients(M, reference=ref)
            ids.append(subj)
        except Exception as e:                      # noqa: BLE001
            print(f"  sub-{subj}: FAILED — {type(e).__name__}: {e}")
        if n % 25 == 0:
            print(f"    {n}/{len(files)}")

    if not ids:
        raise SystemExit("no subject gradients were produced")

    # ── cohort's own group gradients, for the alignment check ────────
    group = fit_gradients(np.mean(stack, axis=0))
    pd.DataFrame(group, columns=[f"G{i + 1}" for i in range(group.shape[1])]
                 ).to_csv(c["out"] / "gradients_group.csv", index=False)

    # ── per-gradient subject x parcel tables ─────────────────────────
    for g in range(rc.N_GRADIENTS_USED):
        mat = np.array([aligned[s][:, g] for s in ids])
        df = pd.DataFrame(mat, columns=parcel_cols())
        df.insert(0, "participant_id_num", ids)
        df.to_csv(c["out"] / f"g{g + 1}_aligned_parcels.csv", index=False)
        print(f"  wrote g{g + 1}_aligned_parcels.csv  {df.shape}")

    # ── Procrustes disparity, against this cohort's aligned mean ─────
    tmpl = np.mean([aligned[s][:, :rc.N_GRADIENTS_USED] for s in ids], axis=0)
    rows = []
    for s in ids:
        row = {"participant_id_num": s}
        for g in range(rc.N_GRADIENTS_USED):
            row[f"Dproc_G{g + 1}"] = procrustes_disparity(
                aligned[s][:, g], tmpl[:, g])
        rows.append(row)
    disp = pd.DataFrame(rows)
    disp.to_csv(c["out"] / "alignment_qc.csv", index=False)

    # ── the gate ─────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("ALIGNMENT CHECK — cohort-mean aligned gradient vs UCLA HC reference")
    print("=" * 70)
    ok = True
    for g in range(rc.N_GRADIENTS_USED):
        mean_g = np.mean([aligned[s][:, g] for s in ids], axis=0)
        r = float(np.corrcoef(mean_g, ref[:, g])[0, 1])
        r_un = float(np.corrcoef(group[:, g], ref[:, g])[0, 1])
        flag = "" if abs(r) >= rc.MIN_ALIGNMENT_R else "   <-- TOO LOW"
        print(f"  G{g + 1}: aligned r = {r:+.3f}{flag}      "
              f"(before alignment, this cohort's own group gradient "
              f"vs UCLA: r = {r_un:+.3f})")
        if abs(r) < rc.MIN_ALIGNMENT_R:
            ok = False
        if r < 0:
            print(f"      ! NEGATIVE. The axis is reversed relative to UCLA. "
                  f"Do not 'fix' this by flipping the sign without "
                  f"understanding why — it usually means the gradient order "
                  f"differs in this cohort.")
        print(f"      Procrustes disparity: "
              f"{disp[f'Dproc_G{g + 1}'].mean():.3f} +/- "
              f"{disp[f'Dproc_G{g + 1}'].std():.3f}")

    # ── axis correspondence, done rather than advised ───────────────
    # Procrustes rotates in the full component space, so aligned_[:, 0] is
    # whatever best matches the reference's first axis — possibly a blend of
    # this cohort's own axes. The only way to know is to correlate the
    # UNALIGNED group gradients against the reference component by component.
    K = min(4, group.shape[1], ref.shape[1])
    M = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            M[i, j] = np.corrcoef(group[:, i], ref[:, j])[0, 1]

    print("\n" + "=" * 70)
    print("AXIS CORRESPONDENCE — cohort group gradients (unaligned) vs UCLA")
    print("=" * 70)
    header = "        " + "".join(f"  UCLA G{j+1:<5d}" for j in range(K))
    print(header)
    for i in range(K):
        row = "".join(f"  {M[i, j]:+8.3f}" for j in range(K))
        best = int(np.argmax(np.abs(M[i])))
        mark = "" if best == i else f"   <-- best match is UCLA G{best+1}"
        print(f"  G{i+1:<4d}{row}{mark}")

    swapped = [i for i in range(min(K, rc.N_GRADIENTS_USED))
               if int(np.argmax(np.abs(M[i]))) != i]
    flipped = [i for i in range(min(K, rc.N_GRADIENTS_USED))
               if int(np.argmax(np.abs(M[i]))) == i and M[i, i] < 0]
    if flipped:
        print(f"\n  Sign flips on G{', G'.join(str(i+1) for i in flipped)} "
              f"— harmless. Diffusion-embedding polarity is arbitrary and "
              f"Procrustes reflects.")
    if swapped:
        print(f"\n  ! AXIS SWAP: this cohort's G"
              f"{', G'.join(str(i+1) for i in swapped)} matches a DIFFERENT "
              f"UCLA component.\n    Procrustes will rotate one onto the "
              f"other and the result will look fine.\n    It is not fine: the "
              f"saliences would be applied to the wrong axis.")
    else:
        print("\n  No axis swap: each cohort component matches the UCLA "
              "component of the same rank.")

    # how consistent is the alignment across individuals, not just at the mean
    print("\n  per-subject corr(aligned Gk, UCLA reference Gk):")
    for g in range(rc.N_GRADIENTS_USED):
        rs = np.array([np.corrcoef(aligned[s][:, g], ref[:, g])[0, 1]
                       for s in ids])
        print(f"    G{g+1}: median {np.median(rs):+.3f}, "
              f"IQR {np.percentile(rs, 25):+.3f} to {np.percentile(rs, 75):+.3f}, "
              f"min {rs.min():+.3f}, {(rs < 0).sum()} subject(s) negative")

    # keep the numbers: these belong in the Methods, not just the terminal
    rows_al = []
    for g in range(rc.N_GRADIENTS_USED):
        mean_g = np.mean([aligned[s][:, g] for s in ids], axis=0)
        rs = np.array([np.corrcoef(aligned[s][:, g], ref[:, g])[0, 1]
                       for s in ids])
        rows_al.append({
            "gradient": f"G{g + 1}", "n": len(ids),
            "r_cohortmean_vs_ucla_aligned":
                float(np.corrcoef(mean_g, ref[:, g])[0, 1]),
            "r_cohortmean_vs_ucla_unaligned":
                float(np.corrcoef(group[:, g], ref[:, g])[0, 1]),
            "r_per_subject_median": float(np.median(rs)),
            "r_per_subject_q25": float(np.percentile(rs, 25)),
            "r_per_subject_q75": float(np.percentile(rs, 75)),
            "r_per_subject_min": float(rs.min()),
            "n_subjects_negative": int((rs < 0).sum()),
            "procrustes_disparity_mean": float(disp[f"Dproc_G{g + 1}"].mean()),
            "procrustes_disparity_sd": float(disp[f"Dproc_G{g + 1}"].std()),
        })
    pd.DataFrame(rows_al).to_csv(c["out"] / "alignment_summary.csv", index=False)
    pd.DataFrame(M, index=[f"cohort_G{i+1}" for i in range(K)],
                 columns=[f"ucla_G{j+1}" for j in range(K)]
                 ).to_csv(c["out"] / "axis_correspondence.csv")
    print(f"\n  wrote alignment_summary.csv and axis_correspondence.csv")

    if not ok:
        print(f"\n  STOP. Alignment below |r| = {rc.MIN_ALIGNMENT_R}. Do not "
              f"run 23-25 on this.\n  Likely causes, in order: parcel order "
              f"mismatch, a connectivity construction\n  that differs from "
              f"UCLA's (check fc_qc.csv against the UCLA off-diagonal mean),\n"
              f"  or genuinely different cohort connectivity.")
        sys.exit(1)

    print(f"\n  Alignment acceptable. Next: 23_build_tables.py {name}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python 22_gradients.py <COHORT>")
    main(sys.argv[1])
