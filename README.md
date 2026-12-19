# Cortical gradients across the schizophrenia–bipolar spectrum — analysis code

Analysis code for *Categorical and Dimensional Alterations Along Two Principal Cortical
Gradient Axes Across the Schizophrenia–Bipolar Spectrum* (Ferrari et al., manuscript, under review in *Schizophrenia Bulletin*).

| | |
|---|---|
| Repository | https://github.com/ferrariasia06/SZ_BD_Gradients |
| Version | **v1.0.0** — the state of the code at the revised submission |
| Licence | MIT (see `LICENSE`) |
| Citation | see `CITATION.cff` |

---

| Range | Stage | Sample |
|---|---|---|
| `00`–`09` | discovery analysis — gradients, QC, network and subcortical models, SI-PLS | UCLA CNP, n = 187 |
| `10`–`12` | PLS-C — omnibus, bootstrap, cross-validation | UCLA patients, n = 73 |
| `17`–`19` | figures and supplementary tables | — |
| `19`–`26` | replication and external validation — preprocessing through SI projection | Symone |

## Scripts

### Stage 1 — discovery analysis (UCLA CNP)

| Script | Produces |
|---|---|---|
| `00_gradients.py` | aligned gradient tables, HC reference map, Procrustes disparity, scree plot | 
| `01_motion_qc.py` | FD and DVARS by group, exclusion screens at 0.15–0.50 mm |
| `02_demographics.py` | Table 1 (demographics, medication, HAM-D, YMRS) | 
| `03_network_models.py` | network-level group contrasts with Cohen's d and 95% CIs — Supplementary Table S1 |
| `04_subcortical.py` | subcortical gradient projections — Supplementary Table S2, Figure 2B | 
| `06_spatial.py` | spin-permutation spatial correspondence, whole-cortex and per-network — Supplementary Figure S2A | 
| `07_si_pls.py` | out-of-fold SI-PLS per participant — Figures 4A, 4B, Supplementary Figure S3 |
| `08_sensitivity.py` | contrasts refitted with FD, DVARS and clinical confounds covaried |
| `09_figures.py` | Stage 1 manuscript figures | — |

### Stage 2 — PLS-C 

| Script | Produces | 
|---|---|---|
| `plsc_core.py` | PLS-C engine: SVD, fold-safe residualisation, sign alignment | 
| `plsc_bridge.py` | exposes `plsc_core` under the names `07_si_pls.py` expects | 
| `10_plsc_omnibus.py` | permutation omnibus on the first singular value, all LVs against their own null | 
| `11_plsc_bootstrap.py` | bootstrap ratios and 95% CIs for brain and behaviour saliences — Figure 3C |
| `12_plsc_cv.py` | repeated stratified k-fold CV against a permutation null | 
| `17_manuscript_figures.py` | revised manuscript figures | 
| `19_report_tables.py` | supplementary tables |

### Stage 3 — replication and external validation (Symone cohort)

| Script | Produces | 
|---|---|---|
| `19_discover.py` | cohort layout survey | 
| `20_qc.py` | framewise displacement after respiratory band-stop filter, threshold screen | 
| `21_connectivity.py` | parcellated timeseries and connectivity matrices | 
| `22_gradients.py` | individual gradients aligned to the discovery HC reference |
| `23_build_tables.py` | phenotype tables mapped onto discovery behavioural columns | 
| `24_si_external.py` | SI-PLS from discovery saliences, group contrasts and symptom correlations |
| `26_si_space.py` | SI G1 × G2 space, group centroids and configuration tests |
| `check_phenotype.py` | validates a phenotype table before any imaging work |
| `status.py` | subject-level progress across pipeline steps | 

### Shared modules

| File | Role |
|---|---|
| `config.py` | all analysis parameters for the discovery stage (UCLA CNP) |
| `rconfig.py` | all analysis parameters for the replication stage (Symone) |
| `utils.py` | data-loading, exclusion, residualisation and figure-saving helpers (Stage 1) |
| `func_stats.py` | FDR, Cohen's d, Pearson r with CI, stars formatter |


## Environment

Python 3.10. Gradient estimation uses BrainSpace; spatial null models use BrainSMASH and
the ENIGMA Toolbox.
