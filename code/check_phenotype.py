"""
check_phenotype.py
==================
Validate a replication-cohort phenotype CSV against the UCLA PLS design
BEFORE any gradient is computed.

Run it as soon as the phenotype table exists. It does not need the imaging
data. It reports, and never modifies anything.

    python check_phenotype.py data/phenotype_MYCOHORT.csv

Column lists are imported from plsc_core.py so there is one source of truth.
"""

from __future__ import annotations

import sys
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

# --- locate plsc_core.py ---------------------------------------------------
PLSC_CORE = (Path(__file__).resolve().parents[4]
             / "Manuscript_analysis" / "ucla_pls" / "scripts" / "plsc_core.py")

if not PLSC_CORE.exists():
    sys.exit(f"Cannot find plsc_core.py at:\n  {PLSC_CORE}\n"
             "Edit PLSC_CORE at the top of this file.")

_spec = importlib.util.spec_from_file_location("plsc_core", PLSC_CORE)
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)

KEYS = ["participant_id_num", "diagnosis", "age", "gender"]
COG_ITEMS = [i for items in core.COGNITIVE_COMPOSITES.values() for i in items]
OPTIONAL = ["RisperidoneEquivalentDose", "ScannerSerialNumber", "site", "mean_FD"]

PROBLEMS: list[str] = []
WARNINGS: list[str] = []


def problem(msg):
    PROBLEMS.append(msg)
    print(f"  FAIL  {msg}")


def warn(msg):
    WARNINGS.append(msg)
    print(f"  WARN  {msg}")


def ok(msg):
    print(f"  ok    {msg}")


def section(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def main(path):
    df = pd.read_csv(path)
    print(f"\nFile: {path}\nRows: {len(df)}   Columns: {len(df.columns)}")

    # ── keys and covariates ──────────────────────────────────────────
    section("1. Keys and covariates")
    for c in KEYS:
        if c not in df.columns:
            problem(f"missing required column '{c}'")
    if PROBLEMS:
        print("\nStopping: required columns are missing.")
        return 1

    if df["participant_id_num"].duplicated().any():
        dup = df.loc[df["participant_id_num"].duplicated(), "participant_id_num"]
        problem(f"duplicate participant_id_num: {sorted(set(dup))[:10]}")
    else:
        ok("participant_id_num unique")

    diag = pd.to_numeric(df["diagnosis"], errors="coerce")
    bad = set(diag.dropna().unique()) - {1, 2, 3}
    if bad:
        problem(f"diagnosis must be 1=HC 2=SZ 3=BD; found also {sorted(bad)}")
    else:
        counts = {core.DIAG_LABEL[k]: int((diag == k).sum()) for k in (1, 2, 3)}
        ok(f"diagnosis coding valid — {counts}")
        if counts["SZ"] == 0 or counts["BD"] == 0:
            warn("no SZ or no BD: the withdx model and the SZ/BD contrast "
                 "cannot be run in this cohort")
        if counts["HC"] == 0:
            warn("no HC: the group ANOVA on SI cannot be run, and there is no "
                 "cohort HC reference for the secondary alignment")

    age = pd.to_numeric(df["age"], errors="coerce")
    if age.notna().any() and (age.min() < 5 or age.max() > 100):
        warn(f"age range {age.min():g}-{age.max():g} looks wrong (years expected)")
    else:
        ok(f"age range {age.min():g}-{age.max():g}")

    gen = pd.to_numeric(df["gender"], errors="coerce")
    bad_g = set(gen.dropna().unique()) - {1, 2}
    if bad_g:
        problem(f"gender must be 1=M 2=F; found also {sorted(bad_g)}")
    else:
        ok(f"gender coding valid — M={int((gen == 1).sum())} F={int((gen == 2).sum())}")

    # ── Y block ──────────────────────────────────────────────────────
    section("2. Behavioural block (Y)")
    have_sx = [c for c in core.SYMPTOM_VARS if c in df.columns]
    miss_sx = [c for c in core.SYMPTOM_VARS if c not in df.columns]
    for c in have_sx:
        ok(f"symptom  {c}")
    for c in miss_sx:
        warn(f"symptom  {c} ABSENT — Y will be one column shorter than UCLA")

    have_cog = [c for c in COG_ITEMS if c in df.columns]
    for name, items in core.COGNITIVE_COMPOSITES.items():
        avail = [i for i in items if i in df.columns]
        if not avail:
            warn(f"composite {name} ABSENT — no items present")
        elif len(avail) < len(items):
            warn(f"composite {name} built from {len(avail)}/{len(items)} items "
                 f"({', '.join(avail)}) — not identical to UCLA")
        else:
            ok(f"composite {name} — all {len(items)} items present")

    clash = [c for c in have_cog if c in core.COGNITIVE_COMPOSITES]
    if clash:
        print(f"\n  note  {', '.join(clash)}: raw item and composite share a "
              "name. build_design uses df.assign(), which overwrites the raw\n"
              "        column in place — correct, and the reason the 15 Sep "
              "duplicate-column bug was possible. Supply the RAW item.")

    n_y = len(have_sx) + sum(
        1 for items in core.COGNITIVE_COMPOSITES.values()
        if any(i in df.columns for i in items))
    print(f"\n  Y will have {n_y} columns + diagnosis = {n_y + 1} in 'withdx' "
          f"(UCLA: 10 + 1 = 11)")

    # ── direction and distribution checks ────────────────────────────
    section("3. Direction and distribution")
    print("  Cognitive items must be scored HIGHER = BETTER performance;")
    print("  plsc_core z-scores and NEGATES them. Symptoms: higher = worse.\n")
    rows = []
    for c in have_sx + have_cog:
        v = pd.to_numeric(df[c], errors="coerce")
        rows.append({
            "column": c,
            "kind": "symptom" if c in have_sx else "cognition",
            "n": int(v.notna().sum()),
            "missing": int(v.isna().sum()),
            "min": v.min(), "max": v.max(),
            "mean": v.mean(), "sd": v.std(ddof=1),
        })
    summ = pd.DataFrame(rows)
    if not summ.empty:
        print(summ.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    for r in rows:
        if r["n"] == 0:
            problem(f"{r['column']} is entirely missing")
        elif r["sd"] == 0 or not np.isfinite(r["sd"]):
            problem(f"{r['column']} has zero variance — it would break z-scoring")
        if r["kind"] == "symptom" and r["min"] is not None and r["min"] < 0:
            warn(f"{r['column']} has negative values — check the scoring")

    # ── listwise deletion ────────────────────────────────────────────
    section("4. Listwise deletion (patients only, as in build_design)")
    pats = df[diag.isin([2, 3])]
    y_cols = have_sx + have_cog
    need = y_cols + ["age", "gender"]
    complete = pats[need].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    print(f"  patients in file           : {len(pats)}")
    print(f"  complete on Y + covariates : {int(complete.sum())}")
    print(f"  dropped                    : {int((~complete).sum())}")
    if len(pats) and complete.sum() < 0.6 * len(pats):
        warn("more than 40% of patients would be dropped — check which column "
             "is driving it before computing anything")
    if complete.sum() < 30:
        warn(f"n = {int(complete.sum())} patients entering the PLS; UCLA had 73. "
             "Power for the SI-symptom correlations will be limited — worth "
             "stating up front rather than after the fact")
    if len(pats):
        worst = (pats[need].apply(pd.to_numeric, errors="coerce")
                 .isna().sum().sort_values(ascending=False))
        worst = worst[worst > 0]
        if len(worst):
            print("\n  missing counts by column:")
            print(worst.to_string())

    # ── extras ───────────────────────────────────────────────────────
    section("5. Optional columns")
    for c in OPTIONAL:
        (ok if c in df.columns else warn)(
            f"{c} {'present' if c in df.columns else 'absent'}")

    unexpected = [c for c in df.columns
                  if c not in KEYS + core.SYMPTOM_VARS + COG_ITEMS + OPTIONAL
                  and not c.startswith("node_")]
    if unexpected:
        print(f"\n  not used by the pipeline (harmless): {unexpected}")

    # ── verdict ──────────────────────────────────────────────────────
    section("Verdict")
    print(f"  {len(PROBLEMS)} failures, {len(WARNINGS)} warnings")
    for p in PROBLEMS:
        print(f"    FAIL  {p}")
    for w in WARNINGS:
        print(f"    WARN  {w}")
    if not PROBLEMS:
        print("\n  Phenotype table is compatible with the UCLA design.")
    return 1 if PROBLEMS else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
