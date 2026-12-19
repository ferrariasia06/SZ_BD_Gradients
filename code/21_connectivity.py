"""
21_connectivity.py
==================
Preprocessed BOLD -> Schaefer-400 parcel timeseries -> 400 x 400 matrices.

The HALFpipe spec ran fMRIPrep + ICA-AROMA, 6 mm smoothing and a 125 s
high-pass, and produced no connectivity features, so everything from
parcellation onward happens here. The aim is to reach matrices comparable with
UCLA's, which came from the Kebets et al. (2019) pipeline.

What is matched
---------------
  first 4 volumes discarded            rconfig.DROP_FIRST_VOLUMES
  WM + ventricular signal + derivatives regressed
  band-pass 0.009-0.08 Hz
  FD/DVARS censoring with 1-before / 2-after padding
  Pearson r, 400 parcels, Schaefer 2018 7-network order
  no global signal regression

What is not, and must be reported
---------------------------------
  * ICA-AROMA here vs a 16-regressor nuisance model at source. The 6 motion
    parameters are not re-added (see rconfig.NUISANCE_MODEL); "ucla16" adds
    them for the sensitivity run.
  * 6 mm smoothing applied before parcellation. UCLA parcellated unsmoothed
    fsLR-32k surface timeseries. Smoothing inflates correlations between
    neighbouring parcels; the off-diagonal summary below is how we measure it.
  * volumetric MNI parcellation rather than the CIFTI dlabel.
  * linear interpolation of flagged volumes rather than least-squares
    spectral estimation.

    python 21_connectivity.py SYMONE

Writes
------
out/<COHORT>/fc/sub-<ID>.mat    key 'subj_final_corr_mat', 400 x 400
out/<COHORT>/fc_qc.csv          per-subject off-diagonal summary
Already-written subjects are skipped, so the script can be interrupted.
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat
from scipy.signal import butter, filtfilt

import rconfig as rc

# nilearn 0.14 deprecates standardize=False in favour of None, but older
# versions do not accept None. Keep False and silence the notice.
warnings.filterwarnings("ignore", message=".*standardize.*")


def _load_qc_module():
    """
    Import 20_qc.py by path so that censoring is defined in exactly one place.

    This script used to recompute the censor mask from the raw
    `framewise_displacement` column while 20_qc.py used the respiratory-notch
    filtered FD. The two disagreed badly: at TR = 1.0 s raw FD flags ~78% of
    volumes against ~18% filtered, so subjects that 20 reported as fine were
    silently reduced to a handful of volumes here, and patients — who move
    more — were lost at three times the rate of controls. Never reimplement it.
    """
    import importlib.util
    path = Path(__file__).resolve().parent / "20_qc.py"
    if not path.exists():
        raise SystemExit(f"20_qc.py must sit beside this script: {path}")
    spec = importlib.util.spec_from_file_location("qc20", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qc20"] = mod
    spec.loader.exec_module(mod)
    for attr in ("filtered_fd", "censor_mask"):
        if not hasattr(mod, attr):
            raise SystemExit(f"20_qc.py is out of date: no {attr}()")
    return mod


QC = _load_qc_module()

MOTION_COLS = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
PHYS_COLS = ["white_matter", "csf"]


# ─────────────────────────────────────────────────────────────────────
def load_atlas():
    """Schaefer 400 / 7 networks in MNI, verified against UCLA's parcel order."""
    from nilearn import datasets, image

    if rc.ATLAS_NII:
        atlas_img = image.load_img(str(rc.ATLAS_NII))
        names = None
    else:
        kw = {}
        if getattr(rc, "ATLAS_CACHE", None):
            cache = Path(rc.ATLAS_CACHE)
            cache.mkdir(parents=True, exist_ok=True)
            kw["data_dir"] = str(cache)
        try:
            a = datasets.fetch_atlas_schaefer_2018(
                n_rois=rc.N_PARCELS, yeo_networks=7,
                resolution_mm=rc.ATLAS_RESOLUTION_MM, **kw)
        except Exception as e:                        # noqa: BLE001
            raise SystemExit(
                f"\n  Could not fetch the Schaefer atlas: "
                f"{type(e).__name__}: {e}\n"
                f"\n  On Windows this is usually the 260-character path limit "
                f"(the atlas unpacks\n  into a deeply nested hashed folder) or "
                f"a blocked download.\n"
                f"\n  Fix either way: download\n"
                f"    Schaefer2018_400Parcels_7Networks_order_FSLMNI152_"
                f"{rc.ATLAS_RESOLUTION_MM}mm.nii.gz\n"
                f"  from the CBIG repository (stable_projects/"
                f"brain_parcellation/Schaefer2018_LocalGlobal/\n"
                f"  Parcellations/MNI/), put it somewhere with a short path "
                f"such as C:\\atlas\\,\n  and set ATLAS_NII to it in "
                f"rconfig.py.")
        atlas_img = image.load_img(a.maps)
        names = [n.decode() if isinstance(n, bytes) else str(n)
                 for n in a.labels]

    labels = np.unique(np.asarray(atlas_img.dataobj))
    labels = labels[labels != 0]
    if len(labels) != rc.N_PARCELS:
        raise SystemExit(f"atlas has {len(labels)} parcels, expected "
                         f"{rc.N_PARCELS}")

    # The whole replication rests on these 400 columns meaning the same thing
    # as UCLA's 400 columns. Check the order against the file utils.py uses.
    if names and rc.ATLAS_INFO and rc.ATLAS_INFO.exists():
        lut = pd.read_csv(rc.ATLAS_INFO, header=None)
        ucla_names = [str(x) for x in np.array(lut.iloc[::2])[:, 0]]
        if len(ucla_names) == rc.N_PARCELS:
            a_short = [n.split("7Networks_")[-1] for n in names]
            u_short = [n.split("7Networks_")[-1] for n in ucla_names]
            bad = [i for i, (x, y) in enumerate(zip(a_short, u_short)) if x != y]
            if bad:
                i = bad[0]
                raise SystemExit(
                    f"\n  PARCEL ORDER MISMATCH at index {i}:"
                    f"\n    atlas : {a_short[i]}"
                    f"\n    UCLA  : {u_short[i]}"
                    f"\n  {len(bad)} of {rc.N_PARCELS} differ. Applying UCLA's"
                    f" saliences to these parcels would be meaningless.")
            print(f"  parcel order verified against {rc.ATLAS_INFO.name}")
        else:
            print(f"  ! {rc.ATLAS_INFO.name} parsed to {len(ucla_names)} names,"
                  f" skipping the order check")
    else:
        print("  ! parcel order NOT verified (no atlas info file) — do this "
              "before trusting any result")

    return atlas_img


def build_nuisance(conf, n_vols, drop):
    """Nuisance matrix for the parcel timeseries, already volume-trimmed."""
    if rc.NUISANCE_MODEL == "none":
        cols = []
    elif rc.NUISANCE_MODEL == "aroma_2phys":
        cols = PHYS_COLS
    elif rc.NUISANCE_MODEL == "ucla16":
        cols = PHYS_COLS + MOTION_COLS
    else:
        raise SystemExit(f"unknown NUISANCE_MODEL {rc.NUISANCE_MODEL!r}")

    present = [c for c in cols if c in conf.columns]
    missing = [c for c in cols if c not in conf.columns]
    blocks = []
    if present:
        M = conf[present].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        M = M[drop:drop + n_vols]
        M = np.nan_to_num(M, nan=np.nanmean(M) if np.isfinite(M).any() else 0.0)
        d = np.vstack([np.zeros((1, M.shape[1])), np.diff(M, axis=0)])
        blocks += [M, d]

    t = np.arange(n_vols, dtype=float)
    blocks.append(np.ones((n_vols, 1)))
    if rc.ADD_LINEAR_TREND:
        blocks.append(((t - t.mean()) / (t.std() or 1.0))[:, None])
    return np.column_stack(blocks), missing


def regress_out(Y, C):
    beta, *_ = np.linalg.lstsq(C, Y, rcond=None)
    return Y - C @ beta


def interpolate_flagged(Y, bad):
    """Linear interpolation across flagged volumes, column by column."""
    if not bad.any() or bad.all():
        return Y
    t = np.arange(len(Y))
    out = Y.copy()
    good = ~bad
    for j in range(Y.shape[1]):
        out[bad, j] = np.interp(t[bad], t[good], Y[good, j])
    return out


def bandpass(Y, tr):
    if not np.isfinite(tr) or tr <= 0:
        raise SystemExit("TR unknown — set tr_fallback in rconfig.py")
    nyq = 0.5 / tr
    low = rc.BANDPASS_LOW / nyq
    high = min(rc.BANDPASS_HIGH / nyq, 0.99)
    if low >= high:
        raise SystemExit(f"band-pass impossible at TR = {tr}s")
    b, a = butter(rc.BANDPASS_ORDER, [low, high], btype="band")
    pad = 3 * max(len(a), len(b))
    if len(Y) <= pad:
        warnings.warn(f"run too short ({len(Y)} volumes) to filter; skipped")
        return Y
    return filtfilt(b, a, Y, axis=0)


# ─────────────────────────────────────────────────────────────────────
def main(name, force=False):
    from nilearn.maskers import NiftiLabelsMasker

    c = rc.cohort(name)
    fcdir = c["out"] / "fc"
    fcdir.mkdir(exist_ok=True)

    man = pd.read_csv(c["out"] / "manifest.csv")
    qc_path = c["out"] / "motion_qc.csv"
    if not qc_path.exists():
        raise SystemExit("run 20_qc.py first — censoring needs its output")
    qc = pd.read_csv(qc_path).set_index("subject")

    print(f"{name}: loading atlas")
    atlas_img = load_atlas()
    masker = NiftiLabelsMasker(labels_img=atlas_img, standardize=False,
                               detrend=False, memory=None, verbose=0)

    for col in ("bold", "mask", "confounds", "json"):
        man[col] = man[col].fillna("").astype(str)
    todo = man[(man["bold"] != "") & (man["confounds"] != "")]
    print(f"{name}: {len(todo)} subjects with usable files")
    print(f"  censoring: FD_SOURCE={rc.FD_SOURCE!r}, FD > {rc.FD_THRESH} mm, "
          f"{rc.DVARS_COLUMN} > {rc.DVARS_THRESH}, "
          f"pad {rc.CENSOR_PAD_BEFORE}/{rc.CENSOR_PAD_AFTER} "
          f"(shared with 20_qc.py)")
    if force:
        print("  --force: existing matrices will be RECOMPUTED\n")
    else:
        print("")

    rows, skipped, t0 = [], [], time.time()
    for k, (_, r) in enumerate(todo.iterrows(), 1):
        subj = r["subject"]
        out_mat = fcdir / f"{subj}.mat"
        if out_mat.exists() and not force:
            continue
        if subj in qc.index and bool(qc.loc[subj, "exclude"]):
            print(f"  [{k}/{len(todo)}] {subj}: excluded by QC, skipped")
            skipped.append({"subject": subj, "reason": "excluded by motion QC",
                            "detail": ""})
            continue

        try:
            Y = masker.fit_transform(r["bold"])              # (T, 400)
            drop = rc.DROP_FIRST_VOLUMES
            Y = Y[drop:]
            n_vols = len(Y)

            conf = pd.read_csv(r["confounds"], sep="\t")
            C, missing = build_nuisance(conf, n_vols, drop)
            if missing and k == 1:
                print(f"    ! nuisance columns absent: {missing}")
            Y = regress_out(Y, C)

            # identical censoring to 20_qc.py, by construction
            tr = float(r["tr"])
            fd_filt, _note = QC.filtered_fd(conf, tr)
            if fd_filt is None or rc.FD_SOURCE == "raw":
                fd_filt = pd.to_numeric(conf.get("framewise_displacement"),
                                        errors="coerce").to_numpy(float)
            fd = fd_filt[drop:drop + n_vols]
            dv = (pd.to_numeric(conf[rc.DVARS_COLUMN], errors="coerce")
                  .to_numpy(float)[drop:drop + n_vols]
                  if rc.DVARS_COLUMN in conf.columns else None)
            bad = QC.censor_mask(fd, dv, rc.FD_THRESH, rc.DVARS_THRESH,
                                 rc.CENSOR_PAD_BEFORE, rc.CENSOR_PAD_AFTER)

            Y = interpolate_flagged(Y, bad)
            Y = bandpass(Y, float(r["tr"]))
            use = ~bad if rc.CENSOR_BEFORE_CORRELATION else np.ones(len(Y), bool)
            if use.sum() < 30:
                print(f"  [{k}/{len(todo)}] {subj}: only {int(use.sum())} "
                      f"volumes left, skipped")
                skipped.append({"subject": subj,
                                "reason": "too few volumes after censoring",
                                "detail": f"{int(use.sum())} retained"})
                continue

            M = np.corrcoef(Y[use].T)
            M = np.nan_to_num(M, nan=0.0)
            np.fill_diagonal(M, 1.0)
            savemat(out_mat, {"subj_final_corr_mat": M})

            off = M[~np.eye(len(M), dtype=bool)]
            rows.append({"subject": subj, "n_volumes_used": int(use.sum()),
                         "mean_offdiag": float(off.mean()),
                         "sd_offdiag": float(off.std()),
                         "frac_negative": float((off < 0).mean())})
            el = time.time() - t0
            print(f"  [{k}/{len(todo)}] {subj}: {int(use.sum())} vols, "
                  f"mean off-diag {off.mean():+.3f}  "
                  f"({el / k:.1f}s/subject)")
        except Exception as e:                      # noqa: BLE001
            print(f"  [{k}/{len(todo)}] {subj}: FAILED — {type(e).__name__}: {e}")
            skipped.append({"subject": subj, "reason": type(e).__name__,
                            "detail": str(e)[:300]})

    if rows:
        fcqc = pd.DataFrame(rows)
        path = c["out"] / "fc_qc.csv"
        if path.exists():
            fcqc = pd.concat([pd.read_csv(path), fcqc], ignore_index=True)
            fcqc = fcqc.drop_duplicates("subject", keep="last")
        fcqc.to_csv(path, index=False)

        m = fcqc["mean_offdiag"].mean()
        print(f"\n  mean off-diagonal r across subjects: {m:+.3f}")
        print(f"  UCLA, same statistic              : "
              f"{rc.UCLA_MEAN_OFFDIAG:+.3f}")
        if m < 0.05:
            print("  ! Near zero. Something has removed the global signal — "
                  "these matrices are NOT comparable with UCLA's. Check that "
                  "no global-signal regressor entered NUISANCE_MODEL.")
        elif abs(m - rc.UCLA_MEAN_OFFDIAG) > 0.15:
            print("  ! Far from UCLA's value. Most likely the 6 mm smoothing "
                  "or the AROMA/16-regressor difference. Report it, and check "
                  "whether the gradient alignment in 22 still holds.")
        else:
            print("  Comparable with UCLA.")

    if skipped:
        sk = pd.DataFrame(skipped)
        path = c["out"] / "fc_failures.csv"
        if path.exists():
            sk = pd.concat([pd.read_csv(path), sk], ignore_index=True)
            sk = sk.drop_duplicates("subject", keep="last")
        sk.to_csv(path, index=False)
        print(f"\n  {len(skipped)} subjects produced no matrix this run. "
              f"Reasons:")
        for reason, n in sk["reason"].value_counts().items():
            print(f"    {n:4d}  {reason}")
            ex = sk.loc[sk["reason"] == reason, "detail"].iloc[0]
            if str(ex).strip():
                print(f"          e.g. {str(ex)[:150]}")
        print(f"  full list in {path.name}")

    n_done = len(list(fcdir.glob("sub-*.mat")))
    print(f"\n{n_done} matrices in {fcdir}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        raise SystemExit("usage: python 21_connectivity.py <COHORT> [--force]")
    main(args[0], force="--force" in sys.argv)
