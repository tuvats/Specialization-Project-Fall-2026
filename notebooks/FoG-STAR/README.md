# FoG-STAR notebooks

Research question: *does activity context improve sensor-based estimation of FoG severity compared with a model that does not use activity information?*

The pipeline starts with 2-second IMU windows and runs in two stages. An RBF-SVM, a 1D CNN, or an ensemble detects freezing of gait (FoG), then a random forest grades detected windows as shuffling, trembling, or akinesia. The temporal activity classifier uses the previous 8 seconds of features. Notebook 11 tests whether adding its activity probabilities to the detector, the severity model, or both improves the full pipeline.

Shared code is in `code/fogstar/`. Generated results are stored locally in `results/fogstar/`.

## Main notebooks (run in this order)

| # | Notebook | Content | Run time |
|---|---|---|---|
| 01 | `01_overview` | Dataset description, data quirks, clinical data | < 1 min |
| 02 | `02_windows_and_features` | 2-s windows (0.5-s step), 97 features → `windows_features.csv` | ~5 min |
| 03 | `03_activity_classification` | Random forest, 7 activities, participant folds | ~2 min |
| 04 | `04_activity_model_comparison` | RF, gradient boosting, SVM, logistic regression; sensors; effect of FoG | ~10 min |
| 05 | `05_cnn_detection` | CNN training, normalization, architecture and sensor comparisons, plus an RBF-SVM + CNN ensemble | reads script results |
| 06 | `06_detection_augmentation` | Raw-signal augmentation and ROS/SMOTE for RF, SVM, and CNN detection | reads script results |
| 07 | `07_detection_activity_context` | FoG detection without activity, with annotated activity, and with predicted activity probabilities | ~20 min |
| 08 | `08_activity_temporal_context` | Activity classification using the previous 8 seconds and its effect on FoG detection | ~30 min |
| 09 | `09_severity_estimation` | Grades known FoG windows with IMU features alone (M0), annotated activity (M1), or predicted activity (M2) | ~1 h first run, minutes when cached |
| 10 | `10_severity_within_participant` | Compares severity estimation within participants and on held-out participants | ~10 min |
| 11 | `11_full_pipeline` | Compares detection and severity estimation with and without predicted activity, using nested thresholds targeting 80% sensitivity | ~15 min after prerequisites |

## Generating results for the main notebooks

Run notebook 02 first to generate the window feature table. Run the commands below from `code/fogstar/` with the project environment active.

| Script | Needed by | Run time |
|---|---|---|
| `python cnn_experiments.py stage1 stage2 seeds` | 05, 06, 11 | |
| `python cnn_experiments.py augment` | 06 | |
| `python cnn_experiments.py svm_augment` | 06, 11 | ~3 h |
| `python nested_thresholds.py svm svm_rot15 cnn combine` | 11 | ~1.5 h |
| `python detector_activity.py outer inner combine` | 11 | ~2 h |

The CNN stages and augmentation take about five hours in total. Before running notebook 11, run notebooks 02, 05, 06, 08, and 09. Run the threshold and activity-aware detector commands after notebook 05, which generates `detection_oof_baselines.csv` through the baseline helper and exports `detection_oof_cnn_best.csv`.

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
| `S12_windows_and_features` | Windowing and feature extraction |
| `S13_activity_model_comparison_with_HGBC` | Activity model comparison including histogram-based gradient boosting |
| `S13_cnn_borzi_comparison` | The CNN choices of Borzì et al. (2025) in our evaluation, and their 11/6 evaluation on 20 matching splits |
| `S14_severity_augmentation` | Rotation and scaling augmentation of the severity training windows (no gain) |

## `archive/`

`fog_prediction`: predicting FoG before onset, from before the research question was changed to severity. Kept for reference only.

## Notes

- Run notebooks with the project kernel (`specialization-project-2026`, i.e. the `.venv`). From the command line pass `--ExecutePreprocessor.kernel_name=specialization-project-2026`; the plain `python3` kernel may resolve to another Python with other library versions and give different numbers.
- The main activity and detection experiments use five shared participant folds saved in `results/fogstar/folds.csv`. Notebook 09 uses leave-one-subject-out for severity. Notebook 10 also evaluates within-participant performance, grouping windows by episode.
