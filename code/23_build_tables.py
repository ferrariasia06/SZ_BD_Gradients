"""
23_build_tables.py
==================
Assemble the replication tables: UCLA's Y columns + covariates + the 400 parcel
gradient scores, one file per gradient per cohort.

    python 23_build_tables.py SYMONE
    python 23_build_tables.py TRANS
    python 23_build_tables.py SYMONE --phenotype-only   # before 21/22 have run

Writes
------
out/<COHORT>/g1_aligned_cog_<COHORT>.csv   UCLA schema + node_1..node_400
out/<COHORT>/g2_aligned_cog_<COHORT>.csv
out/<COHORT>/phenotype.csv                 the same table without the parcels
out/<COHORT>/ycols.json                    which Y columns this cohort can fill

Why this does NOT reuse plsc_core.build_design
----------------------------------------------
`build_design` constructs the four cognitive composites from UCLA's raw WAIS/WMS
items, z-scoring within sample and negating them. Neither replication cohort has
those items: SYMONE has BACS z-scores, TCP has TestMyBrain and Shipley scores. So
the composites are built here instead, from each cohort's own instruments, and
written out **already z-scored within cohort and negated so that higher = worse** —
the same orientation plsc_core produces. 24 and 25 must take them as given and
must not rebuild them.

Mania is absent from SYMONE (no mania scale was administered). The column is
written as NaN rather than dropped, so the two cohorts keep one schema.
"""

import re
import sys
import json

import numpy as np
import pandas as pd

import rconfig as rc

SENTINELS = [999, -999, 99, -99, 9999, -9999, 888, -888]

# UCLA's Y, in plsc_core's order. The four composites are already oriented
# higher = worse by the time they are written.
Y_COLUMNS = ["SAPSPositiveSymptoms", "SAPSDisorganization", "Amotivation",
             "DimEx", "hamilton_21", "YMRS",
             "AttentionWM", "VerbalLearning", "Reasoning", "Vocabulary"]

COVARIATES = ["age", "gender"]
EXTRA = ["site", "session", "mean_FD", "flagged_fraction", "retained_minutes",
         "RisperidoneEquivalentDose", "group", "dx_label"]


def num(s):
    return pd.to_numeric(s, errors="coerce").replace(SENTINELS, np.nan)


def orient_worse(z):
    """z-score within cohort, then negate: higher = worse performance."""
    z = pd.to_numeric(z, errors="coerce")
    sd = z.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.nan, index=z.index)
    return -((z - z.mean()) / sd)


# ─────────────────────────────────────────────────────────────────────
# SYMONE — REDCap export, Geneva + Berlin, SZ and HC only
# ─────────────────────────────────────────────────────────────────────
def build_symone(c, ids, sessions):
    path = rc.ROOT / "Demographics" / "SYMONE_Demographics.xlsx"
    if not path.exists():
        raise SystemExit(f"not found: {path}")
    d = pd.read_excel(path, sheet_name="DATA")
    d["record_id"] = d["record_id"].astype(str).str.strip()

    rows, unmatched = [], []
    for rid in ids:
        ses = sessions.get(rid, "T1") or "T1"
        want = f"t{ses[-1]}_arm_"
        g = d[(d["record_id"] == rid)
              & (d["redcap_event_name"].astype(str).str.startswith(want))]
        if g.empty:
            g = d[d["record_id"] == rid]
            if g.empty:
                unmatched.append(rid)
                continue
            g = g.head(1)
        r = g.iloc[0]

        # GC/BC = control, GS/BS = schizophrenia. record_group is only filled
        # on the patient arm, so the id prefix is the reliable label.
        is_hc = rid[1].upper() == "C"
        rows.append({
            "participant_id_num": rid,
            "diagnosis": 1 if is_hc else 2,          # UCLA codes: 1 HC, 2 SZ
            "group": 1 if is_hc else 2,
            "dx_label": "HC" if is_hc else "SZ",
            "age": num(pd.Series([r.get("db_age")])).iloc[0],
            # SYMONE codes sex 1 = male, 0 = female; UCLA uses 1 = M, 2 = F
            "gender": {1: 1, 0: 2}.get(r.get("db_sex"), np.nan),
            "site": r.get("site"),
            "session": ses,
            "RisperidoneEquivalentDose": num(pd.Series([r.get("ris_eqtot")])).iloc[0],
            "SAPSPositiveSymptoms": num(pd.Series([r.get("panss_pos_total")])).iloc[0],
            "SAPSDisorganization": sum(
                num(pd.Series([r.get(k)])).iloc[0]
                for k in ("panss_positiv_2", "panss_negativ_5", "panss_psych_11")),
            "Amotivation": num(pd.Series([r.get("bnss_apathy")])).iloc[0],
            "DimEx": num(pd.Series([r.get("bnss_dimexp")])).iloc[0],
            "hamilton_21": num(pd.Series([r.get("cds_total")])).iloc[0],
            "YMRS": np.nan,                 # no mania scale in SYMONE
            "_wm": num(pd.Series([r.get("bacs_workmem_z")])).iloc[0],
            "_att": num(pd.Series([r.get("bacs_att_z")])).iloc[0],
            "_vm": num(pd.Series([r.get("bacs_verbmem_z")])).iloc[0],
            "_ef": num(pd.Series([r.get("bacs_exefunc_z")])).iloc[0],
            "_vf": num(pd.Series([r.get("bacs_verbflu_total_z")])).iloc[0],
        })
    t = pd.DataFrame(rows)
    if unmatched:
        print(f"  ! not in the REDCap export, dropped ({len(unmatched)}): "
              f"{', '.join(unmatched)}")

    # BACS values are already z-scores against a norm; re-standardise within
    # this cohort and negate so the orientation matches plsc_core.
    t["AttentionWM"] = orient_worse(t[["_wm", "_att"]].mean(axis=1))
    t["VerbalLearning"] = orient_worse(t["_vm"])
    t["Reasoning"] = orient_worse(t["_ef"])
    t["Vocabulary"] = orient_worse(t["_vf"])
    sources = {
        "SAPSPositiveSymptoms": "panss_pos_total",
        "SAPSDisorganization": "PANSS P2 + N5 + G11",
        "Amotivation": "bnss_apathy", "DimEx": "bnss_dimexp",
        "hamilton_21": "cds_total (Calgary)", "YMRS": None,
        "AttentionWM": "mean(bacs_workmem_z, bacs_att_z)",
        "VerbalLearning": "bacs_verbmem_z", "Reasoning": "bacs_exefunc_z",
        "Vocabulary": "bacs_verbflu_total_z",
    }
    return t.drop(columns=[c for c in t.columns if c.startswith("_")]), sources


# ─────────────────────────────────────────────────────────────────────
# TRANS / TCP — NDA export (OpenNeuro ds005237)
# ─────────────────────────────────────────────────────────────────────
def _nda(folder, name, comma_header=False):
    p = folder / f"{name}.tsv"
    if not p.exists() or p.stat().st_size == 0:
        return None
    if comma_header:
        d = pd.read_csv(p, sep=",", skiprows=1, dtype=str, low_memory=False,
                        encoding="latin-1")
    else:
        d = pd.read_csv(p, sep="\t", dtype=str, low_memory=False,
                        encoding="latin-1")
        if len(d) and d.iloc[0].astype(str).str.len().mean() > 25:
            d = d.iloc[1:].reset_index(drop=True)
    d["k"] = d["subjectkey"].map(lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper()))
    return d.drop_duplicates("k").set_index("k")


def build_trans(c, ids, sessions):
    folder = rc.ROOT / "Demographics" / "phenotype_TRANS_new"
    if not folder.exists():
        raise SystemExit(f"not found: {folder}")
    dem = _nda(folder, "demos", comma_header=True)
    if dem is None:
        raise SystemExit("demos.tsv missing or empty")

    def grab(name, col):
        d = _nda(folder, name)
        if d is None or col not in d.columns:
            print(f"  ! {name}.{col} unavailable")
            return pd.Series(np.nan, index=ids)
        return num(d[col]).reindex(ids)

    pa = _nda(folder, "panss01")
    P = (lambda col: num(pa[col]).reindex(ids)) if pa is not None else \
        (lambda col: pd.Series(np.nan, index=ids))

    sils = _nda(folder, "sils01")
    if sils is not None:
        vcols = [x for x in sils.columns if re.fullmatch(r"shipley1_vocab\d+", x)]
        vocab = sils[vcols].apply(num).sum(axis=1, min_count=10).reindex(ids)
    else:
        vocab = pd.Series(np.nan, index=ids)

    dd = dem.reindex(ids)

    def bucket(x):
        s = str(x).upper().strip()
        if s.startswith("SZ"):
            return 2
        if s.startswith("BP"):
            return 3
        return np.nan

    t = pd.DataFrame(index=ids)
    t["participant_id_num"] = ids
    t["dx_label"] = dd["Primary_Dx"]
    t["diagnosis"] = dd["Primary_Dx"].map(bucket)
    t.loc[dd["Group"] == "GenPop", "diagnosis"] = 1
    t["group"] = np.where(dd["Group"] == "Patient", 2,
                          np.where(dd["Group"] == "GenPop", 1, np.nan))
    age = num(dd["Age"])
    age_m = num(dd["interview_age"]) / 12.0
    t["age"] = age.where(age.between(10, 100), age_m)
    t["gender"] = dd["sex"].map({"M": 1, "F": 2})     # 'O' -> NaN, by design
    t["site"] = dd["Site"]
    t["session"] = ""
    t["RisperidoneEquivalentDose"] = np.nan

    t["SAPSPositiveSymptoms"] = P("panss_positive")
    t["SAPSDisorganization"] = P("pos_p2") + P("neg_n5") + P("gps_g11")
    t["Amotivation"] = P("neg_n2") + P("neg_n4")
    t["DimEx"] = P("neg_n1") + P("neg_n3") + P("neg_n6")
    t["hamilton_21"] = grab("madrs01", "madrstot")
    t["YMRS"] = grab("ymrs01", "ymrstot")
    t["AttentionWM"] = orient_worse(grab("tmb_dsm01", "tmb_dsm_score"))
    t["VerbalLearning"] = orient_worse(grab("tmb_mer01", "tmb_mer_score"))
    t["Reasoning"] = orient_worse(grab("tmb_mr01", "tmb_matrix_score"))
    t["Vocabulary"] = orient_worse(vocab)

    sources = {
        "SAPSPositiveSymptoms": "panss_positive",
        "SAPSDisorganization": "PANSS pos_p2 + neg_n5 + gps_g11",
        "Amotivation": "PANSS neg_n2 + neg_n4",
        "DimEx": "PANSS neg_n1 + neg_n3 + neg_n6",
        "hamilton_21": "madrstot (MADRS)", "YMRS": "ymrstot",
        "AttentionWM": "tmb_dsm_score", "VerbalLearning": "tmb_mer_score",
        "Reasoning": "tmb_matrix_score", "Vocabulary": "Shipley vocabulary items",
    }
    return t.reset_index(drop=True), sources


BUILDERS = {"SYMONE": build_symone, "TRANS": build_trans}


# ─────────────────────────────────────────────────────────────────────
def main(name, phenotype_only=False):
    c = rc.cohort(name)
    if name not in BUILDERS:
        raise SystemExit(f"no builder for {name!r}; known: {list(BUILDERS)}")

    qc_path = c["out"] / "motion_qc.csv"
    if not qc_path.exists():
        raise SystemExit("run 20_qc.py first")
    qc = pd.read_csv(qc_path)
    qc["participant_id_num"] = qc["subject"].astype(str).str.replace(
        "sub-", "", regex=False)
    kept = qc.loc[qc["exclude"] != True, "participant_id_num"].tolist()  # noqa: E712

    man = pd.read_csv(c["out"] / "manifest.csv")
    man["participant_id_num"] = man["subject"].astype(str).str.replace(
        "sub-", "", regex=False)
    sessions = dict(zip(man["participant_id_num"],
                        man.get("session", pd.Series("", index=man.index)).fillna("")))

    print(f"{name}: {len(kept)} subjects passing motion QC")
    t, sources = BUILDERS[name](c, kept, sessions)

    t = t.merge(qc[["participant_id_num", "mean_fd", "flagged_fraction",
                    "retained_minutes"]].rename(columns={"mean_fd": "mean_FD"}),
                on="participant_id_num", how="left")

    meta = ["participant_id_num", "diagnosis", "age", "gender"] + EXTRA
    t = t[[x for x in meta if x in t.columns] + Y_COLUMNS]
    t.to_csv(c["out"] / "phenotype.csv", index=False)

    # ── report ───────────────────────────────────────────────────────
    print(f"\n  assembled {len(t)} rows")
    print("\n  by diagnosis (UCLA codes 1 HC, 2 SZ, 3 BD):")
    print(t["diagnosis"].value_counts(dropna=False).sort_index().to_string())
    if "dx_label" in t:
        lab = t["dx_label"].fillna("(none)").value_counts()
        if len(lab) <= 12:
            print("\n  dx_label:", lab.to_dict())

    print(f"\n  {'Y column':24s} {'n':>4s} {'mean':>9s} {'sd':>8s} "
          f"{'min':>8s} {'max':>8s}  source")
    usable = []
    for col in Y_COLUMNS:
        v = pd.to_numeric(t[col], errors="coerce")
        src = sources.get(col) or "— not available —"
        if v.notna().sum() == 0:
            print(f"  {col:24s} {0:4d} {'':>9s} {'':>8s} {'':>8s} {'':>8s}  {src}")
            continue
        print(f"  {col:24s} {v.notna().sum():4d} {v.mean():9.3f} {v.std():8.3f} "
              f"{v.min():8.2f} {v.max():8.2f}  {src}")
        # A column can have respectable variance and still be useless: a
        # symptom scale where most subjects sit on the scale minimum carries
        # almost no information, and z-scoring will not create any. Check the
        # floor directly rather than inferring it from the SD.
        vv = v.dropna()
        at_floor = float((vv == vv.min()).mean()) if len(vv) else 1.0
        if v.std() == 0 or v.nunique() <= 1:
            print(f"  {'':24s}      ^ constant in this cohort — dropped from Y")
        elif at_floor > 0.60:
            print(f"  {'':24s}      ^ {100 * at_floor:.0f}% of subjects sit on "
                  f"the scale minimum ({vv.min():g}) — effectively no variance;"
                  f" dropped from Y")
        else:
            usable.append(col)

    comp = t[Y_COLUMNS].notna().all(axis=1).sum()
    print(f"\n  complete on all {len(Y_COLUMNS)} Y columns: {comp}")
    print(f"  complete on the {len(usable)} usable columns: "
          f"{t[usable].notna().all(axis=1).sum() if usable else 0}")
    for col in COVARIATES:
        miss = t[col].isna().sum()
        if miss:
            print(f"  ! {col} missing for {miss}")

    json.dump({"cohort": name, "sources": sources, "usable": usable,
               "n_rows": int(len(t)),
               "n_complete_all": int(comp)},
              open(c["out"] / "ycols.json", "w"), indent=2)

    # ── join the parcels ─────────────────────────────────────────────
    if phenotype_only:
        print(f"\n  --phenotype-only: wrote {c['out'] / 'phenotype.csv'}")
        return
    for g in (1, 2):
        gp = c["out"] / f"g{g}_aligned_parcels.csv"
        if not gp.exists():
            print(f"\n  ! {gp.name} not found — run 22_gradients.py "
                  f"(or pass --phenotype-only)")
            continue
        par = pd.read_csv(gp, dtype={"participant_id_num": str})
        out = t.merge(par, on="participant_id_num", how="inner")
        dst = c["out"] / f"g{g}_aligned_cog_{name}.csv"
        out.to_csv(dst, index=False)
        print(f"  wrote {dst.name}  {out.shape}  "
              f"({len(t) - len(out)} phenotype rows had no gradients)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        raise SystemExit("usage: python 23_build_tables.py <COHORT> "
                         "[--phenotype-only]")
    main(args[0], phenotype_only="--phenotype-only" in sys.argv)
