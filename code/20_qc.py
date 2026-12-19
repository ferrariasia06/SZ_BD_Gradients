"""
20_qc.py
========
Motion QC on the replication cohort, using UCLA's rule.

UCLA (Kebets et al. 2019, at source): volumes with FD > 0.2 mm or DVARS > 50
were flagged together with the preceding volume and the two following ones,
and a participant with more than 50% flagged volumes was excluded. This study
added a mean FD > 0.30 mm screen.

Two things differ here and both are improvements:

1. UCLA only had subject-level summary motion, which is why the manuscript
   states censoring burden and retained scan duration as a limitation
   (Reviewer 1 comment 4). fMRIPrep writes per-volume FD and DVARS, so for
   these cohorts we CAN report both. They go in the output table.

2. DVARS > 50 is not portable. In UCLA's matrices mean DVARS was 27.3
   (17.1-42.3) in raw intensity units that depend on the pipeline's intensity
   normalisation. We threshold fMRIPrep's standardised DVARS at 1.5 instead
   (rconfig.DVARS_THRESH), or calibrate it to flag the same fraction of
   control volumes (DVARS_CALIBRATE).

    python 20_qc.py SYMONE

Writes
------
out/<COHORT>/motion_qc.csv     one row per subject, same column names as
                               01_motion_qc.py plus the censoring columns
                               UCLA could not produce
out/<COHORT>/motion_summary.csv  Subject / Mean_FD / Mean_DVARS, the format
                               config.MOTION_SUMMARY_CSV expects
"""

import sys

import numpy as np
import pandas as pd

import rconfig as rc

FD_CANDIDATES = ["framewise_displacement", "FramewiseDisplacement", "fd"]


def pick(df, candidates, what):
    for c in candidates:
        if c in df.columns:
            return c
    raise SystemExit(
        f"\n  No {what} column in the confounds file."
        f"\n  Looked for: {candidates}"
        f"\n  Available : {list(df.columns)[:40]}")


def censor_mask(fd, dvars, fd_thr, dv_thr, pad_before, pad_after):
    """Flagged-volume mask with UCLA's padding (1 before, 2 after)."""
    bad = np.zeros(len(fd), bool)
    hit = (np.nan_to_num(fd, nan=0.0) > fd_thr)
    if dvars is not None:
        hit |= (np.nan_to_num(dvars, nan=0.0) > dv_thr)
    idx = np.where(hit)[0]
    for i in idx:
        lo = max(0, i - pad_before)
        hi = min(len(bad), i + pad_after + 1)
        bad[lo:hi] = True
    return bad


MOTION_COLS = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]


def filtered_fd(conf, tr):
    """
    Recompute FD from the realignment parameters after removing the
    respiratory band.

    Returns (fd, note). fd is None when the motion parameters are absent or
    the TR cannot support the filter, in which case the caller falls back to
    fMRIPrep's own framewise_displacement column.
    """
    from scipy.signal import butter, filtfilt

    missing = [c for c in MOTION_COLS if c not in conf.columns]
    if missing:
        return None, f"no motion parameters ({missing[:3]}...)"
    if not np.isfinite(tr) or tr <= 0:
        return None, "TR unknown"

    M = conf[MOTION_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    M = np.nan_to_num(M, nan=0.0)
    nyq = 0.5 / tr

    if rc.FD_FILTER == "none":
        note = "unfiltered"
    elif rc.FD_FILTER == "notch":
        lo, hi = rc.FD_NOTCH_BAND
        if hi >= nyq:
            return None, (f"TR {tr}s gives Nyquist {nyq:.2f} Hz < "
                          f"{hi} Hz, respiratory notch impossible")
        b, a = butter(2, [lo / nyq, hi / nyq], btype="bandstop")
        if len(M) > 3 * max(len(a), len(b)):
            M = filtfilt(b, a, M, axis=0)
        note = f"notch {lo}-{hi} Hz"
    elif rc.FD_FILTER == "lowpass":
        wn = min(rc.FD_LOWPASS_HZ / nyq, 0.99)
        b, a = butter(2, wn, btype="low")
        if len(M) > 3 * max(len(a), len(b)):
            M = filtfilt(b, a, M, axis=0)
        note = f"low-pass {rc.FD_LOWPASS_HZ} Hz"
    else:
        raise SystemExit(f"unknown FD_FILTER {rc.FD_FILTER!r}")

    d = np.vstack([np.zeros((1, 6)), np.diff(M, axis=0)])
    fd = (np.abs(d[:, :3]).sum(1)
          + rc.FD_HEAD_RADIUS * np.abs(d[:, 3:]).sum(1))
    fd[0] = np.nan
    return fd, note


def _as_tr(v):
    try:
        tr = float(v)
        return tr if np.isfinite(tr) and tr > 0 else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_confounds(path):
    df = pd.read_csv(path, sep="\t")
    # fMRIPrep leaves the first FD/DVARS value blank
    return df


def main(name):
    c = rc.cohort(name)
    man = pd.read_csv(c["out"] / "manifest.csv")
    # empty cells come back as NaN, not "" — normalise before filtering
    for col in ("bold", "mask", "confounds", "json"):
        man[col] = man[col].fillna("").astype(str)
    man = man[man["confounds"] != ""]
    if man.empty:
        raise SystemExit("manifest has no confounds files — run 19_discover.py")

    # ── pass 1: read every subject's traces ──────────────────────────
    traces, raw_traces, notes = {}, {}, set()
    for _, r in man.iterrows():
        df = load_confounds(r["confounds"])
        fd_col = pick(df, FD_CANDIDATES, "framewise displacement")
        dv_col = (rc.DVARS_COLUMN
                  if rc.DVARS_COLUMN in df.columns else None)
        if dv_col is None:
            print(f"  ! {r['subject']}: no '{rc.DVARS_COLUMN}' column, "
                  f"FD-only censoring for this subject")
        fd_raw = pd.to_numeric(df[fd_col], errors="coerce").to_numpy(float)
        dv = (pd.to_numeric(df[dv_col], errors="coerce").to_numpy(float)
              if dv_col else None)
        tr = _as_tr(r["tr"])
        fd_filt, note = filtered_fd(df, tr)
        notes.add(note)
        if fd_filt is None:
            fd_filt = fd_raw
        fd = fd_filt if rc.FD_SOURCE == "filtered" else fd_raw
        n_drop = rc.DROP_FIRST_VOLUMES
        traces[r["subject"]] = (fd[n_drop:], None if dv is None else dv[n_drop:],
                                tr)
        raw_traces[r["subject"]] = fd_raw[n_drop:]

    # ── optional: calibrate the DVARS threshold ──────────────────────
    dv_thr = rc.DVARS_THRESH
    if rc.DVARS_CALIBRATE:
        pooled = np.concatenate([d for _, d, _ in traces.values()
                                 if d is not None])
        pooled = pooled[np.isfinite(pooled)]
        # UCLA's rule flagged volumes above a cut-off 1.83x its cohort mean
        # DVARS (50 / 27.3). Apply the same ratio here.
        dv_thr = float(np.nanmean(pooled) * (50.0 / 27.3))
        print(f"  calibrated DVARS threshold: {dv_thr:.3f} "
              f"(cohort mean std_dvars {np.nanmean(pooled):.3f})")

    # ── pass 2: per-subject QC ───────────────────────────────────────
    rows = []
    for subj, (fd, dv, tr) in traces.items():
        n = len(fd)
        bad = censor_mask(fd, dv, rc.FD_THRESH, dv_thr,
                          rc.CENSOR_PAD_BEFORE, rc.CENSOR_PAD_AFTER)
        frac = float(bad.mean()) if n else np.nan
        mean_fd = float(np.nanmean(fd)) if n else np.nan
        mean_dv = float(np.nanmean(dv)) if dv is not None and n else np.nan
        retained = int((~bad).sum())
        rows.append({
            "participant_id_num": subj.replace("sub-", ""),
            "subject": subj,
            "n_volumes": n,
            "mean_fd": mean_fd,
            "max_fd": float(np.nanmax(fd)) if n else np.nan,
            "mean_dvars": mean_dv,
            # the three UCLA could not report
            "flagged_fraction": frac,
            "n_retained_volumes": retained,
            "retained_minutes": retained * tr / 60.0 if np.isfinite(tr) else np.nan,
            "exclude_fd": int(np.isfinite(mean_fd)
                              and mean_fd > rc.EXCLUDE_MEAN_FD),
            "exclude_frac": int(np.isfinite(frac)
                                and frac > rc.MAX_FLAGGED_FRACTION),
        })

    qc = pd.DataFrame(rows)
    qc["exclude_kebets"] = qc["exclude_frac"]
    qc["no_motion_data"] = (~np.isfinite(qc["mean_fd"])).astype(int)
    qc["exclude"] = ((qc["exclude_fd"] | qc["exclude_frac"]
                      | qc["no_motion_data"]) > 0)

    qc.to_csv(c["out"] / "motion_qc.csv", index=False)
    qc.rename(columns={"subject": "Subject", "mean_fd": "Mean_FD",
                       "mean_dvars": "Mean_DVARS"})[
        ["Subject", "Mean_FD", "Mean_DVARS"]].to_csv(
        c["out"] / "motion_summary.csv", index=False)

    # ── report ───────────────────────────────────────────────────────
    print(f"\n{name}: {len(qc)} subjects")
    print(f"  FD filter: {', '.join(sorted(notes))}   "
          f"(exclusion uses FD_SOURCE = {rc.FD_SOURCE!r})")
    raw_mean = np.nanmean([np.nanmean(v) for v in raw_traces.values()])
    filt_mean = np.nanmean([np.nanmean(v) for v, _, _ in traces.values()])
    print(f"  mean FD, as fMRIPrep wrote it : {raw_mean:.3f}")
    print(f"  mean FD, after filtering      : {filt_mean:.3f}  "
          f"({100 * (1 - filt_mean / raw_mean):.0f}% of the apparent motion "
          f"was respiratory)")
    print(f"  mean FD      {qc['mean_fd'].mean():.3f} +/- "
          f"{qc['mean_fd'].std():.3f}  "
          f"(range {qc['mean_fd'].min():.3f}-{qc['mean_fd'].max():.3f})")
    print(f"               UCLA for comparison: 0.070 +/- 0.033 "
          f"(0.026-0.196)")
    if qc["mean_dvars"].notna().any():
        print(f"  mean {rc.DVARS_COLUMN:12s} {qc['mean_dvars'].mean():.3f} "
              f"+/- {qc['mean_dvars'].std():.3f}")
    print(f"  flagged volumes {100 * qc['flagged_fraction'].mean():.1f}% "
          f"on average (UCLA: not reportable)")
    print(f"  retained scan   {qc['retained_minutes'].mean():.1f} min "
          f"on average")
    # ── threshold screen (UCLA item 10 did the same at TR = 2.0 s) ───
    # At TR = 1.0 s the same head motion yields roughly half the FD value, so
    # UCLA's 0.20 mm is about twice as lenient here. 0.10 mm is the
    # TR-scaled equivalent. Report both; decide once the numbers are visible.
    print("\n  FD threshold screen (flagged %, and subjects excluded by the "
          ">50% rule):")
    screen = []
    for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.50):
        fr, ex = [], 0
        for subj, (fd, dv, _tr) in traces.items():
            b = censor_mask(fd, dv, thr, dv_thr,
                            rc.CENSOR_PAD_BEFORE, rc.CENSOR_PAD_AFTER)
            f = float(b.mean()) if len(b) else np.nan
            fr.append(f)
            ex += int(np.isfinite(f) and f > rc.MAX_FLAGGED_FRACTION)
        n_ok = 0
        for subj, (fd, dv, _t) in traces.items():
            b = censor_mask(fd, dv, thr, dv_thr,
                            rc.CENSOR_PAD_BEFORE, rc.CENSOR_PAD_AFTER)
            mins = (~b).sum() * (_t / 60.0 if np.isfinite(_t) else np.nan)
            n_ok += int(np.isfinite(mins) and mins >= rc.MIN_RETAINED_MINUTES)
        note = ""
        if abs(thr - rc.FD_THRESH) < 1e-9:
            note = "   <- UCLA's nominal threshold, in use"
        if abs(thr - 0.10) < 1e-9:
            note += "   <- TR-scaled equivalent of UCLA's 0.20 at TR 2.0s"
        print(f"    FD > {thr:.2f} mm : {100 * np.nanmean(fr):5.1f}% flagged, "
              f"{ex:3d} excluded, {n_ok:3d} keep "
              f">={rc.MIN_RETAINED_MINUTES:.0f} min{note}")
        screen.append({"fd_threshold": thr,
                       "mean_flagged_fraction": float(np.nanmean(fr)),
                       "n_excluded": ex,
                       f"n_with_{rc.MIN_RETAINED_MINUTES:.0f}min": n_ok})
    pd.DataFrame(screen).to_csv(c["out"] / "fd_threshold_screen.csv",
                                index=False)

    print(f"\n  excluded, mean FD > {rc.EXCLUDE_MEAN_FD}: "
          f"{int(qc['exclude_fd'].sum())}")
    print(f"  excluded, >{100 * rc.MAX_FLAGGED_FRACTION:.0f}% flagged: "
          f"{int(qc['exclude_frac'].sum())}")
    print(f"  excluded, no motion data: {int(qc['no_motion_data'].sum())}")
    print(f"  EXCLUDED IN TOTAL: {int(qc['exclude'].sum())} -> "
          f"{int((~qc['exclude']).sum())} retained")

    if qc["mean_fd"].mean() > 0.15:
        print("\n  ! This cohort moves substantially more than UCLA "
              "(mean FD 0.070). Motion is a plausible alternative explanation "
              "for any group difference; plan the FD-covaried sensitivity "
              "analysis now, not later.")

    print(f"\nwrote {c['out'] / 'motion_qc.csv'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python 20_qc.py <COHORT>")
    main(sys.argv[1])
