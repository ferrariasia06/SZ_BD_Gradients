"""
01_motion_qc.py
===============
Head-motion quality control.

Two input modes, set by config.MOTION_MODE:

  "summary"    a per-subject CSV of mean FD and mean DVARS. This supports the
               group comparisons, the exclusion screen and the motion
               sensitivity analyses, but NOT the censoring burden — percentage
               of volumes flagged, retained scan duration and max FD cannot be
               recovered from subject means.

  "pervolume"  per-subject FD and DVARS time series. Everything above, plus
               the censoring burden Reviewer 2 asked for.

The script states which quantities are unavailable so nothing gets reported
that the data cannot support.

Outputs
-------
results/motion_qc.csv           joined by every downstream script
results/motion_group_stats.csv
results/motion_exclusion_screen.csv
figures/motion_qc.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import f_oneway, ttest_ind, kruskal

import config as cfg
import utils as u

GROUPS = ["HC", "SZ", "BD"]

# thresholds reported in the exclusion screen regardless of what is applied
FD_SCREEN = [0.15, 0.20, 0.25, 0.30, 0.50]


# ─────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────
def load_summary():
    """Per-subject mean FD / mean DVARS from one CSV."""
    df = pd.read_csv(cfg.MOTION_SUMMARY_CSV)
    missing = [c for c in (cfg.MOTION_ID_COL, cfg.MOTION_FD_COL)
               if c not in df.columns]
    if missing:
        raise KeyError(f"{cfg.MOTION_SUMMARY_CSV} is missing {missing}. "
                       f"Columns present: {list(df.columns)}")

    out = pd.DataFrame({
        "participant_id_num": (df[cfg.MOTION_ID_COL].astype(str)
                               .str.extract(r"(\d+)")[0]),
        "mean_fd": pd.to_numeric(df[cfg.MOTION_FD_COL], errors="coerce"),
    })
    if cfg.MOTION_DVARS_COL in df.columns:
        out["mean_dvars"] = pd.to_numeric(df[cfg.MOTION_DVARS_COL],
                                          errors="coerce")
    return out


def _read_series(path):
    if not path.exists():
        return None
    try:
        arr = np.loadtxt(path)
    except ValueError:
        d = pd.read_csv(path, sep=None, engine="python")
        arr = d.iloc[:, -1].values
    return np.asarray(arr, dtype=float).ravel()


def flag_volumes(fd, dvars):
    """Outlier mask with the (1 before, 2 after) padding, per Kebets 2019."""
    n = len(fd)
    raw = np.nan_to_num(fd, nan=0.0) > cfg.FD_THRESH
    if dvars is not None:
        d = np.nan_to_num(dvars, nan=0.0)
        if len(d) == n - 1:                # DVARS undefined for volume 1
            d = np.concatenate([[0.0], d])
        raw[:len(d)] |= d[:n] > cfg.DVARS_THRESH

    padded = raw.copy()
    for i in np.where(raw)[0]:
        padded[max(0, i - cfg.CENSOR_PAD_BEFORE):
               min(n, i + cfg.CENSOR_PAD_AFTER + 1)] = True
    return raw, padded


def load_pervolume(pids):
    rows, missing = [], []
    for pid in pids:
        fd = _read_series(cfg.MOTION_DIR / cfg.FD_PATTERN.format(pid=pid))
        dv = _read_series(cfg.MOTION_DIR / cfg.DVARS_PATTERN.format(pid=pid))
        if fd is None and dv is None:
            missing.append(pid)
            continue
        if fd is None:
            fd = np.zeros(len(dv))
        raw, padded = flag_volumes(fd, dv)
        n_vol = len(fd)
        rows.append({
            "participant_id_num": pid,
            "n_volumes": n_vol,
            "mean_fd": np.nanmean(fd),
            "sd_fd": np.nanstd(fd, ddof=1),
            "median_fd": np.nanmedian(fd),
            "max_fd": np.nanmax(fd),
            "mean_dvars": np.nanmean(dv) if dv is not None else np.nan,
            "n_flagged_raw": int(raw.sum()),
            "n_flagged": int(padded.sum()),
            "frac_flagged": padded.sum() / n_vol,
            "n_retained": int(n_vol - padded.sum()),
            "minutes_retained": (n_vol - padded.sum()) * cfg.TR / 60.0,
        })
    if missing:
        print(f"  ! no motion files for {len(missing)} subjects: "
              f"{missing[:8]}{' ...' if len(missing) > 8 else ''}")
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────
def main():
    u.set_style()
    u.banner("01 — MOTION QC")

    demo = u.load_demographics()
    demo["participant_id_num"] = demo["participant_id_num"].astype(str)
    print(f"  analysis sample: {len(demo)} subjects")

    mode = getattr(cfg, "MOTION_MODE", "pervolume")
    print(f"  input mode: {mode}")

    if mode == "summary":
        motion = load_summary()
        print(f"  motion file: {len(motion)} subjects")
    else:
        motion = load_pervolume(demo["participant_id_num"].tolist())

    qc = demo[["participant_id_num", "diagnosis", "diagnosis_label"]].merge(
        motion, on="participant_id_num", how="left")

    unmatched = int(qc["mean_fd"].isna().sum())
    extra = len(motion) - (len(qc) - unmatched)
    if unmatched:
        ids = qc.loc[qc["mean_fd"].isna(), "participant_id_num"].tolist()
        print(f"  ! {unmatched} analysis subjects have NO motion data: "
              f"{ids[:8]}{' ...' if len(ids) > 8 else ''}")
    if extra > 0:
        print(f"  {extra} subjects in the motion file are not in the "
              f"analysis sample (other diagnostic groups) — ignored")

    have_censoring = "frac_flagged" in qc.columns
    if not have_censoring:
        print("\n  ! Summary input: censoring burden, retained scan duration")
        print("    and max FD are NOT available. Reviewer 2 asked for these.")
        print("    Request the per-volume FD/DVARS traces or the CBIG outlier")
        print("    masks, or state in the response that they could not be")
        print("    recovered for this subsample.")

    # ── exclusion screen ─────────────────────────────────────────────
    u.banner("Exclusion screen")
    screen = []
    for thr in FD_SCREEN:
        flagged = qc["mean_fd"] > thr
        screen.append({
            "rule": f"mean FD > {thr} mm",
            "n_excluded": int(flagged.sum()),
            **{f"n_{g}": int((flagged & (qc["diagnosis_label"] == g)).sum())
               for g in GROUPS},
        })
    if have_censoring:
        for thr in (0.20, 0.30, cfg.MAX_FLAGGED_FRACTION):
            flagged = qc["frac_flagged"] > thr
            screen.append({
                "rule": f"> {thr:.0%} volumes flagged",
                "n_excluded": int(flagged.sum()),
                **{f"n_{g}": int((flagged & (qc["diagnosis_label"] == g)).sum())
                   for g in GROUPS},
            })
    screen = pd.DataFrame(screen)
    screen.to_csv(cfg.RESULTS / "motion_exclusion_screen.csv", index=False)
    print(screen.to_string(index=False))

    fd = qc["mean_fd"].dropna()
    print(f"\n  mean FD across the sample: {fd.mean():.3f} ± {fd.std(ddof=1):.3f}, "
          f"range [{fd.min():.3f}, {fd.max():.3f}]")
    if len(fd) and fd.max() <= 0.2:
        print("  No subject exceeds mean FD 0.2 mm. This is the sentence the")
        print("  response letter needs: additional exclusion removes nobody.")

    # ── applied exclusions ───────────────────────────────────────────
    qc["exclude_fd"] = (qc["mean_fd"] > cfg.EXCLUDE_MEAN_FD
                        if cfg.EXCLUDE_MEAN_FD is not None else False)
    if have_censoring and cfg.EXCLUDE_FLAGGED_FRACTION is not None:
        qc["exclude_frac"] = qc["frac_flagged"] > cfg.EXCLUDE_FLAGGED_FRACTION
        qc["exclude_kebets"] = qc["frac_flagged"] > cfg.MAX_FLAGGED_FRACTION
    else:
        qc["exclude_frac"] = False
        qc["exclude_kebets"] = False

    qc["no_motion_data"] = qc["mean_fd"].isna()
    qc["exclude"] = qc["exclude_fd"] | qc["exclude_frac"] | qc["exclude_kebets"]

    qc.to_csv(cfg.RESULTS / "motion_qc.csv", index=False)
    print(f"\n  applied exclusions: {int(qc['exclude'].sum())} subjects")
    print(f"  saved results/motion_qc.csv ({len(qc)} rows)")

    # ── group comparisons ────────────────────────────────────────────
    u.banner("Group comparisons")
    candidates = ["mean_fd", "mean_dvars", "sd_fd", "max_fd",
                  "frac_flagged", "minutes_retained"]
    variables = [v for v in candidates
                 if v in qc.columns and qc[v].notna().any()]

    rows = []
    for var in variables:
        vals = [qc.loc[qc["diagnosis_label"] == g, var].dropna().values
                for g in GROUPS]
        if any(len(v) < 2 for v in vals):
            continue
        F, p_a = f_oneway(*vals)
        H, p_k = kruskal(*vals)
        rec = {"variable": var, "F": F, "p_anova": p_a, "H": H, "p_kruskal": p_k}
        for g, v in zip(GROUPS, vals):
            rec.update({f"{g}_n": len(v), f"{g}_mean": v.mean(),
                        f"{g}_sd": v.std(ddof=1),
                        f"{g}_min": v.min(), f"{g}_max": v.max()})
        for a, b in [("HC", "SZ"), ("HC", "BD"), ("SZ", "BD")]:
            va = qc.loc[qc["diagnosis_label"] == a, var].dropna().values
            vb = qc.loc[qc["diagnosis_label"] == b, var].dropna().values
            t, p = ttest_ind(va, vb, equal_var=False)
            rec.update({f"{a}_vs_{b}_t": t, f"{a}_vs_{b}_p": p,
                        f"{a}_vs_{b}_d": u.cohens_d(va, vb)})
        rows.append(rec)

    stats = pd.DataFrame(rows)
    if not stats.empty:
        stats["p_anova_FDR"] = u.fdr(stats["p_anova"])
        for a, b in [("HC", "SZ"), ("HC", "BD"), ("SZ", "BD")]:
            stats[f"{a}_vs_{b}_pFDR"] = u.fdr(stats[f"{a}_vs_{b}_p"])
        stats.to_csv(cfg.RESULTS / "motion_group_stats.csv", index=False)

        for _, r in stats.iterrows():
            print(f"\n  {r['variable']}")
            for g in GROUPS:
                print(f"    {g} (n={int(r[f'{g}_n'])}): "
                      f"{r[f'{g}_mean']:.3f} ± {r[f'{g}_sd']:.3f}  "
                      f"[{r[f'{g}_min']:.3f}, {r[f'{g}_max']:.3f}]")
            print(f"    ANOVA F={r['F']:.2f}, p={r['p_anova']:.4f} "
                  f"(FDR {r['p_anova_FDR']:.4f});  Kruskal p={r['p_kruskal']:.4f}")
            for a, b in [("HC", "SZ"), ("HC", "BD"), ("SZ", "BD")]:
                print(f"    {a} vs {b}: t={r[f'{a}_vs_{b}_t']:+.2f}, "
                      f"p={r[f'{a}_vs_{b}_p']:.4f} "
                      f"(FDR {r[f'{a}_vs_{b}_pFDR']:.4f}), "
                      f"d={r[f'{a}_vs_{b}_d']:+.2f}")

    # ── figure ───────────────────────────────────────────────────────
    panels = [(v, lab) for v, lab in [
        ("mean_fd", "Mean FD (mm)"),
        ("mean_dvars", "Mean DVARS"),
        ("frac_flagged", "Fraction of volumes flagged"),
        ("minutes_retained", "Retained scan time (min)"),
    ] if v in qc.columns and qc[v].notna().any()]

    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.8))
    axes = np.atleast_1d(axes)
    for ax, (var, lab) in zip(axes, panels):
        data = [qc.loc[qc["diagnosis_label"] == g, var].dropna().values
                for g in GROUPS]
        parts = ax.violinplot(data, showmedians=True, widths=.8)
        for pc, g in zip(parts["bodies"], GROUPS):
            pc.set_facecolor(cfg.GROUP_COLORS[g])
            pc.set_alpha(.55)
        for i, (d, g) in enumerate(zip(data, GROUPS), 1):
            ax.scatter(np.random.normal(i, .05, len(d)), d, s=8,
                       color=cfg.GROUP_COLORS[g], alpha=.75, zorder=3)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(GROUPS)
        ax.set_ylabel(lab)
    if panels and panels[0][0] == "mean_fd" and cfg.EXCLUDE_MEAN_FD:
        axes[0].axhline(cfg.EXCLUDE_MEAN_FD, ls="--", c="k", lw=1)
    fig.suptitle("Head motion by diagnostic group", fontsize=12)
    fig.tight_layout()
    u.savefig(fig, "motion_qc")
    plt.close(fig)

    print("\n✓ 01 complete")


if __name__ == "__main__":
    main()