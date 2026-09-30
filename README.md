# Specialization-Project-Fall-2026

Replicating and extending the LFP-based locomotor-state decoder (REST / WALK / STAND) from the
activity-dependent DBS paper, then reducing features, trying other models, and fusing other sensors.

## Setup (do this once on each computer)

All scripts find files **relative to the repository folder**, so nothing needs editing as long as
the folder layout below is the same on every machine.

1. **Clone the repo**
   ```
   git clone https://github.com/tuvats/Specialization-Project-Fall-2026.git
   ```

2. **Put the dataset in `data/`** (not tracked by git, ~1.7 GB + the conda env).
   Unzip the published dataset so that this path exists:
   ```
   Specialization-Project-Fall-2026/
   └── data/
       └── ActivityDependentDBS_DATA_CODE/
           ├── 1_DATA_and_SCRIPTS/
           └── 2_CODE/
   ```
   Then unzip `2_CODE/DECODER/conda_env/NeuroPDdecoder.zip` in place, so that
   `2_CODE/DECODER/conda_env/NeuroPDdecoder/python.exe` exists (only needed to run the authors'
   original code).

3. **Create the Python environment** (from the repo folder, Python 3.10+):
   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
   Any venv or conda env works - the scripts don't depend on its name or location - as long as it
   is installed from `requirements.txt`, which pins the versions so we get identical results.
   Commands below use `.venv\Scripts\python`; replace it with your own env's `python` if different.

4. **Check that everything works**:
   ```
   .venv\Scripts\python code\view_fif.py data\ActivityDependentDBS_DATA_CODE\2_CODE\DECODER\Data\P4\OFF\fif\dataFile_7.fif
   ```
   This should print 3 channels (TRIGGER, LEFT, RIGHT), 250 Hz, 124.1 s.

## Scripts (`code/`)

| Script | What it does |
|---|---|
| `replicate_lfp_decoder.py` | Our Python re-implementation of the authors' decoder; reproduces P4's published CV results |
| `run_authors_trainer.ps1` | Runs the authors' own trainer on P4 in their old env and checks the output matches the published files |
| `view_fif.py` | Summary / CSV export / plot of a `.fif` recording |
| `extract_authors_models.py` | Run with `with_neuropd_env.bat`: saves the structure/input-output dimensions of all ~40 trained models and the trained P4 models' predictions on P4's recordings to `results/authors_models/` |
| `with_neuropd_env.bat` | Runs a command with the authors' old Python env (needed for their code and `.pkl` classifiers) |
| `inspect_pretrained_classifier.py` | Prints what is inside an authors' `classifier-64bit.pkl` |
| `load_gait_kinematics.py`, `check_gait_data_quality.py`, `explore_feature_distributions.py` | FIG6 gait-kinematics data loading and exploration |
| `inspect_fogstar.py` | Structure, timing, missing data, label and per-participant summary of the FoG-STAR dataset (download the 5 files from [Zenodo 17838806](https://zenodo.org/records/17838806) into `data/FoG-STAR/`) |
| `inspect_zhang2022.py` | Per-task summary of the filtered Zhang/Li et al. 2022 FoG dataset (EEG+EMG+IMU+SC, 500 Hz) in `data/Zhang2022-filtered/` → `results/zhang2022/task_summary.csv` |
| `load_weargait.py` | WearGait-PD loader: clinical tables, index of all task recordings, one task as a DataFrame, PKMAS walkway gait metrics as a feature table. Run it for a summary of what's available |
| `healthy_like_score.py` | First healthy-like score P_H on the WearGait-PD PKMAS walking metrics (PD vs control, grouped CV), validated against MDS-UPDRS III / H&Y → `results/healthy_like/`, `figures/healthy_like_pkmas.png` |
| `healthy_like_imu.py` | Activity-dependent healthy-like score P_H(x, a) from the IMU/insole features (walk, turn, sit-to-stand, turn-to-sit, all combined), raw and age/sex/site-normative, validated per site and against H&Y / MDS-UPDRS III (+ gait items) → `results/healthy_like/imu_*.csv` |
| `imu_features.py` | Activity-specific features (walk, turn, sit-to-stand, turn-to-sit) from the raw WearGait-PD recordings: gait timing from the insole foot contacts, trunk and arm features from the IMUs → `results/weargait_imu_features.csv` (+ sensor inventory, label durations). `--limit N` for a quick test |
| `matlab/export_dabi.m` | Exports the time-aligned DABI recordings (Louie et al. 2026; `data/DABI-Louie2026/`, unzipped from DABI project F3RE38A785JW) to CSV per recording: LFP, implant accelerometer, Delsys EMG/IMU/FSR/goniometers, Xsens, gait events, adaptive-DBS state |
| `load_dabi.py` | Loads the exported DABI recordings (sessions, overlaps, gait events limited to each recording) |
| `download_weargait.py` | Downloads the WearGait-PD Version 1 task CSVs (or your Synapse download cart) with your own Synapse token, straight into the organized layout |
| `organize_weargait.py` | Sorts WearGait-PD downloads into a Synapse-like folder layout (dry run by default, `--apply`, `--undo`) |
| `matlab/inspect_weargait.m` | Tasks per participant and activity/clinical label counts for the WearGait-PD per-participant `.mat` files in `data/WearGait-PD/` |
| `matlab/` | MATLAB helpers (e.g. exporting MATLAB `table` files to CSV) |

## WearGait-PD data

On Synapse ([syn52540892](https://www.synapse.org/Synapse:syn52540892/wiki/623751)) the data is in folders,
but downloads from several folders arrive flat. Put everything under `data/WearGait-PD/` and run
`organize_weargait.py --apply` to get:

```
data/WearGait-PD/
├── clinical/                 PD + CONTROLS demographic/clinical tables (100 PD, 85 controls, MDS-UPDRS …)
├── walkway_metrics/          PKMAS gait metrics per participant x task (ready-made features)
├── maps/                     FreeWalk route maps (2 sites)
├── v1/PD|control/csv|mat/    Version 1 recordings (v2/ for the longitudinal Version 2, if downloaded)
└── real_world/freewalk|doorframe/PD|control/
```

- **CSV and MAT hold the same data.** A CSV is one participant × one task (`<ID>_<Task>.csv`); a MAT is one participant with
  all tasks inside, readable only in MATLAB. For Python, download the CSVs.
- **Tasks:** `SelfPace`, `HurriedPace` (walking), `*_mat` (the part across the walkway), `SelfPace_matTURN`, `TandemGait`,
  `TUG`, `Balance`, `SelfPace_doorpat` (mock door frame), `FreeWalk`. Each CSV has 100 Hz rows with `Time` ("0.01 sec"),
  `GeneralEvent` (activity: Walk, Turn, Standing, Sitting, …), `ClinicalEvent` (FoG, Stagger, …), walkway, 13 IMUs, insoles.
- **Group (PD/control):** use the clinical tables, not the ID prefix (`load_weargait.participant_groups()`).
- **Complete download:** `.venv\Scripts\python code\download_weargait.py` (asks for your own Synapse personal access
  token, hidden; downloads folders `syn61370558` (PD CSV) and `syn61370552` (control CSV), skipping files you already have).
- **Terms:** only registered Synapse users may receive the data, so each of us downloads it ourselves. Never commit it.

## Notebooks (`notebooks/`)

| Notebook | What it shows |
|---|---|
| `02_healthy_like_score_pkmas.ipynb` | Healthy-like score P_H on the WearGait-PD PKMAS walking metrics: participants and confounders (age, sex, site), feature analysis per site, classifier results, P_H vs MDS-UPDRS III / H&Y / DBS. Loads `results/healthy_like/` (run `code/healthy_like_score.py` first, or set `RECOMPUTE = True`) |
| `05_dabi_overview.ipynb` | DABI (Louie et al. 2026): recordings and sessions, all signals of one recording on one time axis, gait-cycle-locked LFP/EMG, adaptive-DBS amplitude during walking, gait outcome tables. Run `matlab/export_dabi.m` first |
| `04_healthy_like_score_activities.ipynb` | P_H per activity: AUC overall and per site, correlation with disease severity, main features per activity, agreement between activities. Loads `results/healthy_like/imu_*.csv` (run `code/healthy_like_imu.py` first, or set `RECOMPUTE = True`) |
| `03_imu_features_weargait.ipynb` | Raw WearGait-PD recordings: sensor availability, activity labels, activity-specific features PD vs controls, and a check of the insole gait features against the walkway (PKMAS). Run `code/imu_features.py` first |
| `01_dataset_overview.ipynb` | Dataset map, raw LFP, signal → features, the authors' trained models (structure, input/output dimensions), model output on P4, what other data exists and why it can't be used for fusion yet |

Before opening it, run once: `code\with_neuropd_env.bat code\extract_authors_models.py`. Select the project
`.venv` as the notebook kernel. Keep the logic in `code/*.py` and the notebook for calling functions, plots and
explanations. Clear the outputs before committing (or use `nbstripout`) to avoid merge conflicts.

## Not in git (regenerate locally)

`data/`, `.venv/`, `results/`, `figures/` are ignored. Anything in `results/` and `figures/` should be
reproducible by running a script in `code/`.
