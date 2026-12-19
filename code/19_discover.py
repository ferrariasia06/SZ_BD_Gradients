"""
19_discover.py
==============
Walk a cohort's HALFpipe derivatives and write a per-subject manifest.

Nothing downstream globs the filesystem: 20, 21 and 22 all read
out/<COHORT>/manifest.csv. That keeps one place to fix when the layout is not
what this script guessed, and means the slow NAS walk happens once.

    python 19_discover.py SYMONE
    python 19_discover.py SYMONE --survey    # print the real file layout

The survey runs automatically whenever a pattern matches nothing, so a failed
run tells you what the files are actually called rather than only that the
guess was wrong.

Writes
------
out/<COHORT>/manifest.csv      subject, bold, mask, confounds, json, tr, n_vols
out/<COHORT>/discover_log.txt  what matched, what did not, and why
"""

import re
import sys
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

import rconfig as rc

# Tried in order, first match wins. HALFpipe names its own outputs with
# setting-<name> (the spec's setting is called "preproc"); fMRIPrep's own
# derivatives use desc-preproc and live in a parallel subtree. Both spellings
# are accepted, and the last pattern in each list is a catch-all.
BOLD_PATTERNS = [
    "*task-rest*setting-*_bold.nii*",
    "*task-rest*desc-preproc_bold.nii*",
    "*setting-*_bold.nii*",
    "*desc-preproc_bold.nii*",
    "*task-rest*_bold.nii*",
    "*_bold.nii*",
]
MASK_PATTERNS = [
    "*task-rest*desc-brain_mask.nii*",
    "*task-rest*_mask.nii*",
    "*desc-brain_mask.nii*",
    "*_mask.nii*",
]
CONFOUND_PATTERNS = [
    "*task-rest*desc-confounds_timeseries.tsv",
    "*task-rest*desc-confounds_regressors.tsv",
    "*desc-confounds_timeseries.tsv",
    "*desc-confounds_regressors.tsv",
    "*confounds*.tsv",
]

SUBJECT_RE = re.compile(r"^sub-([A-Za-z0-9]+)$")
MAX_SURVEY_SUBJECTS = 3
MAX_SURVEY_FILES = 60


def norm_id(s):
    """'sub-XX001_ses_T2-T1' and 'sub-XX001' both reduce to 'XX001'."""
    s = str(s).strip()
    s = re.sub(r"^sub-", "", s)
    s = re.split(r"[_/\\]ses[-_]", s)[0]
    return s


def first_match(folders, patterns):
    """Search several folders for the first pattern that hits anywhere."""
    for pat in patterns:
        hits = []
        for f in folders:
            hits += sorted(f.rglob(pat))
        if not hits:
            continue
        run1 = [h for h in hits if "run-1" in h.name or "run-01" in h.name]
        hits = run1 or hits
        # prefer a standard-space image when several spaces are present
        std = [h for h in hits if "space-" in h.name]
        hits = std or hits
        return hits[0], pat
    return None, None


def read_tr(bold_path):
    """RepetitionTime from a JSON sidecar beside the image, else (None, None)."""
    if bold_path is None:
        return None, None
    stem = str(bold_path)
    for suffix in (".nii.gz", ".nii"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    cand = Path(stem + ".json")
    if cand.exists():
        try:
            return json.loads(cand.read_text()).get("RepetitionTime"), cand
        except Exception:
            return None, cand
    return None, None


def survey(folders_by_id, deriv, log):
    """Print what the files are actually called, so the patterns can be fixed."""
    log.append("")
    log.append("=" * 70)
    log.append("LAYOUT SURVEY")
    log.append("=" * 70)

    ext = Counter()
    for sid, folders in list(folders_by_id.items())[:20]:
        for f in folders:
            for p in f.rglob("*"):
                if p.is_file():
                    name = p.name
                    e = (".nii.gz" if name.endswith(".nii.gz")
                         else "".join(Path(name).suffixes[-1:]) or "(none)")
                    ext[e] += 1
    log.append("file extensions across the first 20 subjects:")
    for e, n in ext.most_common(15):
        log.append(f"  {n:7d}  {e}")

    log.append("")
    for sid, folders in list(folders_by_id.items())[:MAX_SURVEY_SUBJECTS]:
        log.append(f"--- sub-{sid}: {len(folders)} folder(s) on disk")
        shown = 0
        for f in folders:
            log.append(f"    [{f.relative_to(deriv)}]")
            for p in sorted(f.rglob("*")):
                if not p.is_file():
                    continue
                if shown >= MAX_SURVEY_FILES:
                    log.append("      ... (truncated)")
                    break
                log.append(f"      {p.relative_to(f)}")
                shown += 1
            if shown >= MAX_SURVEY_FILES:
                break
        log.append("")

    log.append("Send this section back and the patterns at the top of this "
               "script will be set to match.")


def main(name, force_survey=False):
    c = rc.cohort(name)
    deriv = Path(c["derivatives"])
    if not deriv.exists():
        raise SystemExit(f"derivatives not found: {deriv}")

    log = [f"cohort      : {name}", f"derivatives : {deriv}", ""]

    # Every folder named sub-<ID>, grouped by subject. A subject can appear in
    # more than one subtree (halfpipe/ and fmriprep/); all are searched.
    folders_by_id = defaultdict(list)
    for p in deriv.rglob("sub-*"):
        if p.is_dir():
            m = SUBJECT_RE.match(p.name)
            if m:
                folders_by_id[m.group(1)].append(p)
    folders_by_id = dict(sorted(folders_by_id.items()))
    log.append(f"subjects found: {len(folders_by_id)}")
    multi = {k: len(v) for k, v in folders_by_id.items() if len(v) > 1}
    if multi:
        ex = list(multi.items())[:3]
        log.append(f"  {len(multi)} appear in more than one subtree "
                   f"(e.g. {ex}) — all are searched")

    # ── sessions ────────────────────────────────────────────────────
    # These cohorts are longitudinal; UCLA is not. One scan per subject.
    sessions_by_id = {}
    for sid, folders in folders_by_id.items():
        ses = set()
        for f in folders:
            for d in f.rglob("ses-*"):
                if d.is_dir():
                    ses.add(d.name.replace("ses-", ""))
        sessions_by_id[sid] = sorted(ses)

    have_sessions = any(sessions_by_id.values())
    chosen, substituted, no_session = {}, [], []
    if have_sessions:
        counts = Counter(tuple(v) for v in sessions_by_id.values())
        log.append("")
        log.append("sessions on disk:")
        for combo, n in counts.most_common():
            log.append(f"  {n:4d} subjects with {list(combo) or '(none)'}")
        want = str(rc.SESSION_POLICY)
        for sid, ses in sessions_by_id.items():
            if not ses:
                no_session.append(sid)
                chosen[sid] = None
            elif want == "first":
                chosen[sid] = ses[0]
            elif want in ses:
                chosen[sid] = want
            elif rc.SESSION_FALLBACK:
                chosen[sid] = ses[0]
                substituted.append(f"{sid}:{ses[0]}")
            else:
                chosen[sid] = None
                no_session.append(sid)
        log.append(f"SESSION_POLICY = {want!r} "
                   f"(SESSION_FALLBACK = {rc.SESSION_FALLBACK})")
        log.append(f"  {sum(1 for v in chosen.values() if v == want)} subjects "
                   f"take ses-{want}")
        if substituted:
            log.append(f"  {len(substituted)} SUBSTITUTED, no ses-{want} "
                       f"available: {', '.join(substituted[:20])}"
                       + (" ..." if len(substituted) > 20 else ""))
            log.append("  -> state this count in the Methods")
        if no_session:
            log.append(f"  {len(no_session)} with no usable session, dropped: "
                       f"{', '.join(no_session[:20])}")
    else:
        chosen = {sid: None for sid in folders_by_id}

    if c.get("subject_list") and Path(c["subject_list"]).exists():
        listed = [norm_id(l) for l in
                  Path(c["subject_list"]).read_text().split() if l.strip()]
        log.append(f"subject-list.txt : {len(listed)} entries "
                   f"(session suffixes stripped for comparison)")
        missing = sorted(set(listed) - set(folders_by_id))
        extra = sorted(set(folders_by_id) - set(listed))
        if missing:
            log.append(f"  LISTED BUT NOT ON DISK ({len(missing)}): "
                       f"{', '.join(missing[:20])}")
        if extra:
            log.append(f"  ON DISK BUT NOT LISTED ({len(extra)}): "
                       f"{', '.join(extra[:20])}")
        if not missing and not extra:
            log.append("  matches the folders on disk")

    rows, patterns_used, examples = [], defaultdict(Counter), {}
    for sid, folders in folders_by_id.items():
        ses = chosen.get(sid)
        if ses is not None:
            search = [d for f in folders for d in f.rglob(f"ses-{ses}")
                      if d.is_dir()] or folders
        else:
            search = folders
        bold, bp = first_match(search, BOLD_PATTERNS)
        mask, mp = first_match(search, MASK_PATTERNS)
        conf, cp = first_match(search, CONFOUND_PATTERNS)
        for k, v, hit in (("bold", bp, bold), ("mask", mp, mask),
                          ("confounds", cp, conf)):
            if v:
                patterns_used[k][v] += 1
                examples.setdefault(k, hit)
        tr, jpath = read_tr(bold)
        rows.append({
            "subject": f"sub-{sid}",
            "session": ses or "",
            "bold": str(bold) if bold else "",
            "mask": str(mask) if mask else "",
            "confounds": str(conf) if conf else "",
            "json": str(jpath) if jpath else "",
            "tr": tr if tr is not None else (c.get("tr_fallback") or ""),
            "complete": int(bool(bold and conf)),
        })

    man = pd.DataFrame(rows)
    man.to_csv(c["out"] / "manifest.csv", index=False)

    log.append("")
    log.append("filename patterns that matched:")
    nothing = []
    for k in ("bold", "mask", "confounds"):
        if patterns_used[k]:
            for pat, n in patterns_used[k].most_common():
                log.append(f"  {k:10s} {n:4d}  {pat}")
        elif k == "mask":
            log.append(f"  {k:10s}    0  none found — not a problem, the "
                       f"parcellation does not use one")
        else:
            log.append(f"  {k:10s}    0  NOTHING MATCHED")
            nothing.append(k)

    if examples:
        log.append("")
        log.append("one matched file of each kind (check these are the right "
                   "images before going further):")
        for k, hit in examples.items():
            log.append(f"  {k:10s} {hit.name}")

    log.append("")
    log.append(f"usable (bold + confounds): {int(man['complete'].sum())} "
               f"of {len(man)}")
    for col in ("bold", "mask", "confounds"):
        bad = man.loc[man[col] == "", "subject"].tolist()
        if bad:
            log.append(f"  no {col}: {len(bad)} — {', '.join(bad[:15])}"
                       + (" ..." if len(bad) > 15 else ""))

    trs = pd.to_numeric(man["tr"], errors="coerce").dropna().unique()
    log.append("")
    if len(trs) == 0:
        log.append("TR: no JSON sidecar found beside any image. Either the "
                   "sidecars sit elsewhere (the survey below will show) or "
                   "they were not written — set tr_fallback in rconfig.py. "
                   "The band-pass filter needs it.")
    elif len(trs) == 1:
        log.append(f"TR: {trs[0]} s for every run")
    else:
        log.append(f"TR: MORE THAN ONE VALUE {sorted(trs)} — multi-site or "
                   "multi-protocol. The filter handles it per subject, but "
                   "scan length and degrees of freedom differ; add site as a "
                   "covariate and say so in the Methods.")

    if nothing or force_survey:
        survey(folders_by_id, deriv, log)

    text = "\n".join(log)
    (c["out"] / "discover_log.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwrote {c['out'] / 'manifest.csv'}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        raise SystemExit("usage: python 19_discover.py <COHORT> [--survey]")
    main(args[0], force_survey="--survey" in sys.argv)
