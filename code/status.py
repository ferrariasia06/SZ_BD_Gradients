"""
status.py
=========
Where every subject went, from the manifest to the final table.

    python status.py SYMONE
    python status.py TRANS
    python status.py            # both

Run this after any pipeline step. It exists because the per-subject loss in
21_connectivity.py scrolls past: SYMONE went 68 -> 36 without anything saying
so afterwards.
"""

import sys
import glob

import numpy as np
import pandas as pd

import rconfig as rc

DIAG = {1: "HC", 2: "SZ", 3: "BD"}


def report(name):
    c = rc.cohort(name)
    out = c["out"]
    print("=" * 70)
    print(f"{name}   ({out})")
    print("=" * 70)

    stage = []

    man_p = out / "manifest.csv"
    if man_p.exists():
        man = pd.read_csv(man_p)
        for col in ("bold", "confounds"):
            if col in man:
                man[col] = man[col].fillna("").astype(str)
        usable = int(((man.get("bold", "") != "")
                      & (man.get("confounds", "") != "")).sum())
        stage.append(("19 manifest, subjects found", len(man)))
        stage.append(("19 with bold + confounds", usable))
    else:
        print("  no manifest — run 19_discover.py")
        return

    qc_p = out / "motion_qc.csv"
    qc = None
    if qc_p.exists():
        qc = pd.read_csv(qc_p)
        qc["id"] = qc["subject"].astype(str).str.replace("sub-", "", regex=False)
        stage.append(("20 QC rows", len(qc)))
        stage.append(("20 passing QC", int((qc["exclude"] != True).sum())))  # noqa: E712

    mats = sorted(glob.glob(str(out / "fc" / "sub-*.mat")))
    stage.append(("21 FC matrices written", len(mats)))

    gp = out / "g1_aligned_parcels.csv"
    if gp.exists():
        par = pd.read_csv(gp, dtype={"participant_id_num": str})
        stage.append(("22 subjects with gradients", len(par)))

    ph = out / "phenotype.csv"
    phe = None
    if ph.exists():
        phe = pd.read_csv(ph, dtype={"participant_id_num": str})
        stage.append(("23 phenotype rows", len(phe)))

    fin = out / f"g1_aligned_cog_{name}.csv"
    final = None
    if fin.exists():
        final = pd.read_csv(fin, dtype={"participant_id_num": str})
        stage.append(("23 FINAL analysis table", len(final)))

    width = max(len(s) for s, _ in stage)
    prev = None
    for label, n in stage:
        drop = "" if prev is None or n == prev else f"   ({n - prev:+d})"
        print(f"  {label:<{width}}  {n:5d}{drop}")
        prev = n

    # ── who is missing at the connectivity step ──────────────────────
    if qc is not None and mats is not None:
        kept = set(qc.loc[qc["exclude"] != True, "id"])          # noqa: E712
        have = {m.split("sub-")[-1].replace(".mat", "") for m in mats}
        lost = sorted(kept - have)
        if lost:
            print(f"\n  ! {len(lost)} subjects passed QC but have NO FC matrix.")
            print(f"    Re-run 21_connectivity.py — it skips what is already")
            print(f"    written, so it only processes these:")
            for i in range(0, min(len(lost), 60), 12):
                print("      " + ", ".join(lost[i:i + 12]))
            if len(lost) > 60:
                print(f"      ... and {len(lost) - 60} more")

    # ── composition of the final table ───────────────────────────────
    t = final if final is not None else phe
    if t is not None and "diagnosis" in t.columns:
        src = "FINAL table" if final is not None else "phenotype (no gradients yet)"
        print(f"\n  composition of the {src}:")
        vc = t["diagnosis"].map(DIAG).fillna("other patient").value_counts()
        for k, v in vc.items():
            print(f"    {k:16s} {v:4d}")
        if "group" in t.columns:
            g = t["group"].map({1: "controls", 2: "patients"}).value_counts()
            print("    " + "  ".join(f"{k}: {v}" for k, v in g.items()))
        if final is not None and phe is not None and len(final) < len(phe):
            missing = set(phe["participant_id_num"]) - set(final["participant_id_num"])
            sub = phe[phe["participant_id_num"].isin(missing)]
            lost_by = sub["diagnosis"].map(DIAG).fillna("other").value_counts()
            print(f"\n    of the {len(missing)} phenotype rows with no gradients: "
                  + ", ".join(f"{k} {v}" for k, v in lost_by.items()))

    print()


if __name__ == "__main__":
    names = sys.argv[1:] or list(rc.COHORTS)
    for n in names:
        report(n)
