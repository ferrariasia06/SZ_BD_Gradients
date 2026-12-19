"""
02_demographics.py
==================
Table 1. Demographic, clinical and cognitive sample characteristics.

Adds the columns Reviewer 1 comment 4 asked for and that the response letter
currently claims are already present: mean FD, censoring burden, retained scan
duration, illness duration and medication (the last two only if the columns
exist in the demographics file).

Outputs
-------
results/table1.csv
results/table1.md
"""

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, ttest_ind, chi2_contingency

import config as cfg
import utils as u

GROUPS = ["HC", "SZ", "BD"]

# Optional columns — included only if present in the merged demographics.
OPTIONAL_CLINICAL = {
    "illness_duration": "Illness duration (years)",
    "duration_illness": "Illness duration (years)",
    "cpz_equivalent": "Chlorpromazine equivalent (mg)",
    "chlorpromazine": "Chlorpromazine equivalent (mg)",
    "medication_load": "Medication load",
    "RisperidoneEquivalentDose": "Risperidone equivalent dose (mg)",
}


def _decimals(series):
    """Enough decimals to be informative for the scale of the variable."""
    v = pd.to_numeric(series, errors="coerce").dropna()
    if v.empty:
        return 1
    spread = v.std(ddof=1)
    if not np.isfinite(spread) or spread == 0:
        spread = abs(v.mean())
    if spread >= 10:
        return 1
    if spread >= 1:
        return 1
    if spread >= 0.1:
        return 2
    return 3


def describe(df, var):
    nd = _decimals(df[var])
    out = {}
    for g in GROUPS:
        v = pd.to_numeric(df.loc[df["diagnosis_label"] == g, var],
                          errors="coerce").dropna()
        out[g] = (f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}"
                  if len(v) else "N.A.")
    return out


def test_continuous(df, var, patients_only=False):
    groups = ["SZ", "BD"] if patients_only else GROUPS
    vals = [pd.to_numeric(df.loc[df["diagnosis_label"] == g, var],
                          errors="coerce").dropna().values for g in groups]
    vals = [v for v in vals if len(v) > 1]
    if len(vals) < 2:
        return {}
    if patients_only:
        t, p = ttest_ind(vals[0], vals[1], equal_var=False)
        return {"stat": f"t={t:.1f}", "p": p, "SZ_vs_BD": p}
    F, p = f_oneway(*vals)
    rec = {"stat": f"F={F:.1f}", "p": p}
    for a, b in [("HC", "SZ"), ("HC", "BD"), ("SZ", "BD")]:
        va = pd.to_numeric(df.loc[df["diagnosis_label"] == a, var],
                           errors="coerce").dropna().values
        vb = pd.to_numeric(df.loc[df["diagnosis_label"] == b, var],
                           errors="coerce").dropna().values
        if len(va) > 1 and len(vb) > 1:
            rec[f"{a}_vs_{b}"] = ttest_ind(va, vb, equal_var=False)[1]
    return rec


def main():
    u.banner("02 — SAMPLE CHARACTERISTICS")

    demo = u.load_demographics()
    qc = u.load_qc(required=False)
    qc_vars = []
    if qc is not None:
        # only the QC columns that this input mode actually produced
        candidates = ["mean_fd", "mean_dvars", "sd_fd", "max_fd",
                      "frac_flagged", "minutes_retained"]
        qc_vars = [c for c in candidates
                   if c in qc.columns and qc[c].notna().any()]
        cols = ["participant_id_num"] + qc_vars + ["exclude"]
        demo = demo.merge(qc[cols], on="participant_id_num", how="left")
        demo = u.apply_exclusions(demo, qc)

    # cognitive composites, sign-flipped so higher = worse
    for name, items in cfg.COGNITIVE_COMPOSITES.items():
        avail = [c for c in items if c in demo.columns]
        if avail:
            z = demo[avail].apply(pd.to_numeric, errors="coerce")
            z = (z - z.mean()) / z.std(ddof=1)
            demo[name] = -z.mean(axis=1)

    blocks = [
        ("DEMOGRAPHICS", [("age", "Age (years)", False)]),
        ("CLINICAL", [(v, cfg.BEHAV_LABELS.get(v, v), True)
                      for v in cfg.SYMPTOM_VARS if v in demo.columns]),
        ("COGNITION", [(k, cfg.BEHAV_LABELS.get(k, k), False)
                       for k in cfg.COGNITIVE_COMPOSITES if k in demo.columns]),
    ]

    extra = [(c, lab, True) for c, lab in OPTIONAL_CLINICAL.items()
             if c in demo.columns]
    if extra:
        blocks.insert(2, ("MEDICATION & ILLNESS COURSE", extra))

    if qc_vars:
        qc_labels = {
            "mean_fd": "Mean framewise displacement (mm)",
            "mean_dvars": "Mean DVARS",
            "sd_fd": "SD of framewise displacement (mm)",
            "max_fd": "Maximum framewise displacement (mm)",
            "frac_flagged": "Volumes flagged (proportion)",
            "minutes_retained": "Retained scan duration (min)",
        }
        blocks.append(("IMAGING QUALITY CONTROL",
                       [(v, qc_labels[v], False) for v in qc_vars]))

    rows, pvals = [], []
    n = {g: int((demo["diagnosis_label"] == g).sum()) for g in GROUPS}

    for block, items in blocks:
        rows.append({"Variable": block})
        for var, label, patients_only in items:
            d = describe(demo, var)
            res = test_continuous(demo, var, patients_only)
            if not res:
                continue
            rows.append({
                "Variable": label,
                f"HC (N={n['HC']})": "N.A." if patients_only else d["HC"],
                f"SZ (N={n['SZ']})": d["SZ"],
                f"BD (N={n['BD']})": d["BD"],
                "Statistic": res["stat"],
                "_p": res["p"],
                "_HC_SZ": res.get("HC_vs_SZ", np.nan),
                "_HC_BD": res.get("HC_vs_BD", np.nan),
                "_SZ_BD": res.get("SZ_vs_BD", np.nan),
            })
            pvals.append(res["p"])

    # sex, chi-square
    ct = pd.crosstab(demo["diagnosis_label"], demo["gender"])
    chi2, p_sex, *_ = chi2_contingency(ct)
    male = {g: int((demo.loc[demo["diagnosis_label"] == g, "gender"] == 1).sum())
            for g in GROUPS}
    rows.insert(2, {
        "Variable": "Sex (% male)",
        f"HC (N={n['HC']})": f"{male['HC']} ({male['HC'] / n['HC']:.0%})",
        f"SZ (N={n['SZ']})": f"{male['SZ']} ({male['SZ'] / n['SZ']:.0%})",
        f"BD (N={n['BD']})": f"{male['BD']} ({male['BD'] / n['BD']:.0%})",
        "Statistic": f"chi2={chi2:.1f}", "_p": p_sex,
    })

    table = pd.DataFrame(rows)
    mask = table["_p"].notna()
    table.loc[mask, "p (FDR)"] = u.fdr(table.loc[mask, "_p"])

    for src, dst in [("_HC_SZ", "HC vs SZ"), ("_HC_BD", "HC vs BD"),
                     ("_SZ_BD", "SZ vs BD")]:
        m = table[src].notna()
        table.loc[m, dst] = u.fdr(table.loc[m, src])

    def fmt(p):
        if pd.isna(p):
            return ""
        s = "<.001" if p < 0.001 else f"{p:.3f}".rstrip("0")
        return f"{s}{u.stars(p) if u.stars(p) != 'ns' else ''}"

    for c in ["p (FDR)", "HC vs SZ", "HC vs BD", "SZ vs BD"]:
        if c in table:
            table[c] = table[c].apply(fmt)

    table = table.drop(columns=[c for c in table.columns if c.startswith("_")])
    table = table.fillna("")

    table.to_csv(cfg.RESULTS / "table1.csv", index=False)
    print(table.to_string(index=False))
    print("\n  saved results/table1.csv")
    try:
        (cfg.RESULTS / "table1.md").write_text(
            table.to_markdown(index=False), encoding="utf-8")
        print("  saved results/table1.md")
    except ImportError:
        print("  (skipped table1.md — run: pip install tabulate)")
    print("\n✓ 02 complete")


if __name__ == "__main__":
    main()