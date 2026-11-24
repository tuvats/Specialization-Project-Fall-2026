# FoG-STAR notebooks

Research question: *does activity context improve sensor-based estimation of FoG severity compared with a model that does not use activity information?*

The notebooks follow the pipeline: data → activity classification → FoG detection → severity estimation → full system. Each notebook ends with a summary of its results. Shared code is in `code/fogstar/`; all generated files go to `results/fogstar/` (not in git).

## Main notebooks (run in this order)

| # | Notebook | Content | Run time |
|---|---|---|---|
| 01 | `01_overview` | Dataset description, data quirks, clinical data | < 1 min |
| 02 | `02_windows_and_features` | 2-s windows (0.5-s step), 97 features → `windows_features.csv` | ~5 min |
| 03 | `03_activity_classification` | Random forest, 7 activities, participant folds | ~2 min |
| 04 | `04_activity_model_comparison` | RF, gradient boosting, SVM, logistic regression; sensors; effect of FoG | ~10 min |
| 05 | `05_detection_model_comparison` | FoG detection: RF, RBF-SVM, 1D CNN (original CNN) | ~1 h |
| 06 | `06_cnn_detection` | Improved CNN (training fixes, normalization, architecture, sensors, seeds); SVM + CNN | reads results* |
| 07 | `07_detection_augmentation` | Augmentation and ROS/SMOTE for detection (RF, SVM, CNN) | reads results* |
| 08 | `08_detection_activity_context` | Detection with annotated vs predicted activity | ~20 min |
| 09 | `09_activity_temporal_context` | Activity classification with context of the previous 8 s, and its effect on FoG detection | ~30 min |
| 10 | `10_severity_estimation` | The severity model with M0/M1/M2 under perfect detection (three seeds, three models, bootstrap) | ~1 h first run, minutes when cached |
| 12 | `12_severity_within_participant` | Severity within vs between participants | ~10 min |
| 13 | `13_full_pipeline` | **Main result:** complete system (detection → severity) with vs without activity context; nine detectors, nested 80% thresholds | ~15 min (needs*) |

\* Long computations run as scripts in `code/fogstar/` (from that folder, with the project environment):

| Script | Needed by | Run time |
|---|---|---|
| `python cnn_experiments.py stage1 stage2 seeds augment` | 06, 07, 13 | ~5 h |
| `python cnn_experiments.py svm_augment` | 07, 13 | ~3 h |
| `python nested_thresholds.py svm svm_rot15 cnn combine` | 13 | ~1.5 h |
| `python detector_activity.py outer inner combine` | 13 | ~2 h |

Notebook 06 must be run before 13 (it writes `detection_oof_cnn_best.csv`).

## `supplementary/`

Experiments that support the discussion but are not needed for the main results.

| Notebook | Content |
|---|---|
| `S1_fog_detection_rf` | First detection analysis with an RF: freeze-index baseline, origin of the nested 80% threshold, sensors |
| `S2_activity_augmentation` | Augmentation and ROS/SMOTE for activity classification (no effect) |
| `S3_severity_activity_models` | Separate severity models per activity group (no robust gain) |
| `S4_severity_episode_features` | Severity per episode from episode-level features |
| `S5_severity_personalization` | Calibrating the severity model on a participant's first episodes |
| `S6_severity_window_length` | 1-, 2- and 4-s windows for severity |
| `S7_activity_tuning` | Nested hyperparameter tuning and class weights for activity classification |
| `S8_activity_merged_classes` | 7 vs 5 vs 4 activity classes, and their effect on detection and severity (keep 7) |
| `S9_activity_filtering_features` | Heartbeat check, 15-Hz low-pass, 59 extra features, feature selection (no gain) |
| `S10_detection_postprocessing_episodes` | Requiring consecutive FoG windows; episode-level detection metrics (comparison with Borzì et al. 2025) |
| `S11_severity_hierarchical` | Moving-vs-akinesia then shuffling-vs-trembling severity (worse than flat; comparison with Ielo et al. 2026) |
| `S12_activity_transformer` | Transformer over the sequence of the last 16 windows for activity classification (clearly worse than the RF with context) |
| `S13_cnn_borzi_comparison` | The CNN choices of Borzì et al. (2025) in our evaluation, and their 11/6 evaluation on 20 matching splits |
| `S14_severity_augmentation` | Rotation and scaling augmentation of the severity training windows (no gain) |

## `archive/`

`fog_prediction`: predicting FoG before onset, from before the research question was changed to severity. Kept for reference only.

## Notes

- Run notebooks with the project kernel (`specialization-project-2026`, i.e. the `.venv`). From the command line pass `--ExecutePreprocessor.kernel_name=specialization-project-2026`; the plain `python3` kernel may resolve to another Python with other library versions and give different numbers.
- All evaluations keep participants apart (5 shared participant folds, saved in `results/fogstar/folds.csv`; leave-one-subject-out for severity).
