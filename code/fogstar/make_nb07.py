"""Generate notebooks/FoG-STAR/07_fog_severity_estimation.ipynb (run once; then edit the notebook)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# FoG-STAR: Severity Estimation

**Research question:** does activity context improve sensor-based estimation of FoG severity compared with a model that does not use activity information?

Severity is FoG-STAR's per-sample grade, treated as **ordinal**: 1 = shuffling < 2 = trembling < 3 = akinesia. Each 2-s window (0.5 s step, as in notebook 02) with more than half of its samples labelled FoG is a *FoG window*. Its grade is the majority grade of its FoG samples. Severity is estimated per window, and per episode by averaging window probabilities.

| Condition | Input |
|---|---|
| M0 | 97 movement features only (no activity) |
| M1 | M0 + one-hot **annotated** activity (upper bound for activity context) |
| M2 | M0 + **predicted** activity probabilities (realistic) |
| A_true / A_pred | activity only, annotated or predicted (how much the activity *prior* alone explains) |
| Majority | most common grade in the training participants |

Two settings are evaluated:
- **Oracle detection** uses true FoG windows only.
- **Full pipeline** runs the detector first, then estimates severity for the windows flagged as FoG. It is scored as a 4-class problem (no FoG / 1 / 2 / 3).

**Evaluation:** leave-one-subject-out (LOSO) over the 16 participants with FoG. Groups of 4–5 participants per fold would leave some grades absent from training. In M2, the activity classifier never sees the test participant. The predicted activities used as *training* inputs are also out-of-fold, so training and test inputs carry the same kind of errors. Code lives in `code/fogstar/severity.py`. Run notebook 02 first.
""")

code(r"""
import sys, warnings
sys.path.insert(0, "../../code/fogstar")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.metrics import ConfusionMatrixDisplay

from data import full_table, SEVERITY_NAMES, RESULTS_DIR
from detection import baseline_detection_oof
import severity as S

table, features, _ = full_table()
sev = table[(table["fog_share"] > 0.5) & (table["severity"] > 0)]
sev_rows = sev.index.to_numpy()
print(len(sev), "FoG windows from", sev["subjectID"].nunique(), "participants,",
      sev["episode_id"].nunique(), "episodes")
""")

md(r"""
## 1. Inventory: grades per participant, activity and episode

Grade varies strongly *between* participants. Many participants show only one or two grades. A LOSO model must therefore recognize a grade in a participant whose own data it has never seen, which is the realistic but difficult case.
""")

code(r"""
names = sev["severity"].map(SEVERITY_NAMES)
display(pd.crosstab(sev["subjectID"], names, margins=True))
episodes = sev.groupby("episode_id").agg(subject=("subjectID", "first"), grade=("episode_severity", "first"),
                                         grades_in_episode=("severity", "nunique"), windows=("severity", "size"))
print("Episodes per grade:", episodes["grade"].map(SEVERITY_NAMES).value_counts().to_dict())
print("Episodes with more than one window grade:", (episodes["grades_in_episode"] > 1).sum())
print(f"FoG windows containing more than one grade: {(sev['severity_share'] < 1).mean():.1%}")
""")

code(r"""
# How does severity vary across activities? (supporting question)
ct = pd.crosstab(sev["activity_name"], names)
chi2, p, dof, _ = chi2_contingency(ct)
cramers_v = np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))
display(ct)
display((ct.div(ct.sum(axis=1), axis=0)).round(2))
print(f"chi2 = {chi2:.1f}, dof = {dof}, p = {p:.2g}, Cramer's V = {cramers_v:.2f}")
print("Note: windows overlap and cluster within participants, so this p-value is optimistic; "
      "the effect size (Cramer's V) is the more useful number.")
# Same at participant level: share of each grade by activity, averaged over participants
display(sev.assign(grade=names).groupby(["subjectID", "activity_name"])["grade"].value_counts(normalize=True)
        .unstack(fill_value=0).groupby("activity_name").mean().round(2))
""")

md(r"""
## 2. Predicted activity without leakage

For each participant *s*, an activity random forest (the model from notebooks 03 and 05) is trained on the labelled windows of all other participants and applied to every window of *s*. The severity training windows of the other participants receive activity probabilities from an inner `GroupKFold(5)` that also excludes *s*. The results are cached in `results/fogstar/severity_activity_probs.pkl`, so the first run takes a few minutes.

Also saved: global out-of-fold activity predictions for every window (`results/fogstar/activity_oof.csv`), for reuse in other notebooks.
""")

code(r"""
act_probs = S.predicted_activity_by_subject(table, features, sev_rows)
oof = S.activity_oof(table, features)

# Activity accuracy on FoG windows vs non-FoG windows (does freezing hurt activity recognition?)
test_pred = pd.concat([act_probs[s][0] for s in act_probs]).sort_index()
pred_name = test_pred.idxmax(axis=1).str.replace("pact_", "")
labelled = table["activity_name"].isin(S.ACTIVITIES)
for label, mask in {"FoG windows": table.index.isin(sev_rows), "non-FoG windows": table["fog_share"] == 0}.items():
    m = mask & labelled
    print(f"Activity accuracy (LOSO), {label}: {(pred_name[m] == table.loc[m, 'activity_name']).mean():.3f}")
display(pd.crosstab(table.loc[sev_rows, "activity_name"], pred_name[sev_rows], normalize="index").round(2))
""")

md(r"""
## 3. Oracle detection: severity of true FoG windows

Each condition is crossed with three models:
- a random forest (300 trees, balanced classes)
- an RBF-SVM (median imputation, standardization, balanced classes)
- an ordinal random forest (Frank & Hall: two binary forests for P(grade > 1) and P(grade > 2))

Window metrics:
- macro-F1 (every grade counts equally)
- balanced accuracy
- MAE and quadratic weighted kappa (QWK), which reward predictions that are close on the ordinal scale

Episode metrics use the mean window probability per episode. The ordinal model's episode grade is its rounded expected grade.
""")

code(r"""
CONDITIONS = ["M0", "M1", "M2", "A_true", "A_pred"]
oracle = {}
rows = []
for model_name, factory in S.MODELS.items():
    for cond in CONDITIONS:
        proba = S.loso_predict(table, sev_rows, sev_rows, features, cond, factory,
                               activity_probs=act_probs if cond in ("M2", "A_pred") else None)
        pred = S.GRADES[proba.argmax(axis=1)]
        oracle[(model_name, cond)] = (proba, pred)
        ep = S.episode_predictions(sev, proba, ordinal=model_name.startswith("Ordinal"))
        rows.append({"setting": "oracle", "model": model_name, "condition": cond, "level": "window",
                     **S.severity_metrics(sev["severity"], pred)})
        rows.append({"setting": "oracle", "model": model_name, "condition": cond, "level": "episode",
                     **S.severity_metrics(ep["severity"], ep["pred"])})
maj = S.majority_baseline(table, sev_rows, sev_rows)
rows.append({"setting": "oracle", "model": "-", "condition": "Majority", "level": "window",
             **S.severity_metrics(sev["severity"], maj)})
results = pd.DataFrame(rows)
display(results.pivot_table(index=["level", "model"], columns="condition",
                            values=["macro_F1", "QWK"]).round(3))
""")

md(r"""
### Is the difference larger than participant-to-participant variation?

Windows are not independent: they overlap and cluster within participants. Uncertainty is therefore estimated by resampling **participants** with replacement (2,000 bootstrap samples), recomputing the metric on all windows of the sampled participants. Reported: the point difference, its 95% interval and the share of bootstrap samples in which the second condition is better. Per-participant paired differences show whether a gain is broad or driven by one or two people.
""")

code(r"""
sev_df = sev.reset_index(drop=True)
comparisons = [("M0", "M1"), ("M0", "M2"), ("M1", "M2"), ("A_true", "M1")]
boot = []
for model_name in S.MODELS:
    for a, b in comparisons:
        for metric in ["macro_F1", "QWK"]:
            d, lo, hi, share = S.participant_bootstrap(sev_df, oracle[(model_name, a)][1],
                                                       oracle[(model_name, b)][1], metric=metric)
            boot.append({"model": model_name, "comparison": f"{b} - {a}", "metric": metric,
                         "difference": d, "ci_low": lo, "ci_high": hi, "P(better)": share})
boot = pd.DataFrame(boot)
display(boot.round(3))

paired = pd.DataFrame({c: S.per_participant(sev_df, oracle[("RF", c)][1], metric="accuracy")
                       for c in ["M0", "M1", "M2"]})
paired["n_windows"] = sev_df.groupby("subjectID").size()
paired["M1-M0"] = paired["M1"] - paired["M0"]
paired["M2-M0"] = paired["M2"] - paired["M0"]
display(paired.round(3))
print("Participants improved by M1:", (paired["M1-M0"] > 0).sum(), "worse:", (paired["M1-M0"] < 0).sum())
print("Participants improved by M2:", (paired["M2-M0"] > 0).sum(), "worse:", (paired["M2-M0"] < 0).sum())
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, cond in zip(axes, ["M0", "M1", "M2"]):
    ConfusionMatrixDisplay.from_predictions(sev["severity"].map(SEVERITY_NAMES),
                                            pd.Series(oracle[("RF", cond)][1]).map(SEVERITY_NAMES),
                                            labels=list(SEVERITY_NAMES.values()), normalize="true",
                                            values_format=".2f", ax=ax, colorbar=False)
    ax.set_title(f"RF, {cond}")
plt.tight_layout(); plt.show()

# Per-activity accuracy: where does activity context help?
by_act = pd.DataFrame({c: pd.Series(oracle[("RF", c)][1] == sev["severity"].to_numpy())
                       .groupby(sev["activity_name"].to_numpy()).mean() for c in ["M0", "M1", "M2"]})
by_act["windows"] = sev["activity_name"].value_counts()
display(by_act.round(3))
""")

md(r"""
### How do activity-classification errors affect M2?

M2 windows are split by whether the activity classifier got their activity right. If M2 is worse mainly where the activity was wrong, better activity recognition would directly improve severity estimation.
""")

code(r"""
correct_act = (pred_name[sev_rows].to_numpy() == sev["activity_name"].to_numpy())
for model_name in S.MODELS:
    m2 = oracle[(model_name, "M2")][1] == sev["severity"].to_numpy()
    m1 = oracle[(model_name, "M1")][1] == sev["severity"].to_numpy()
    print(f"{model_name}: activity correct for {correct_act.mean():.1%} of FoG windows | "
          f"severity accuracy M2 {m2[correct_act].mean():.3f} (activity right) vs "
          f"{m2[~correct_act].mean():.3f} (activity wrong); M1 on the same windows "
          f"{m1[correct_act].mean():.3f} / {m1[~correct_act].mean():.3f}")
""")

md(r"""
## 4. Full pipeline: detection, then severity

The detector is the RBF-SVM from notebook 06. Its out-of-fold probabilities come from the shared five participant folds, cached by `detection.baseline_detection_oof`, and every participant is held out from the detector that scores it. Two operating points are used:
- the fixed threshold 0.5
- the nested 80%-sensitivity threshold of notebook 06_fog_detection, chosen on training participants only

Windows below the threshold are labelled *no FoG* (0). All others get the grade from the severity model, which was trained without that participant. The full 6 participants without FoG are included, so false alarms count. Partly-FoG windows (0 < fog_share ≤ 0.5) are excluded, as in detection.
""")

code(r"""
keep = ((table["fog_share"] > 0.5) | (table["fog_share"] == 0)).to_numpy()
det_rows = table.index[keep].to_numpy()
det = baseline_detection_oof()
assert (det["subjectID"].to_numpy() == table.loc[det_rows, "subjectID"].to_numpy()).all()
truth4 = np.where(table.loc[det_rows, "fog_share"].to_numpy() > 0.5, table.loc[det_rows, "severity"], 0)

LABELS4 = np.array([0, 1, 2, 3])
pipeline_pred = {}
for model_name in ["RF", "Ordinal RF"]:
    for cond in ["M0", "M1", "M2"]:
        proba = S.loso_predict(table, sev_rows, det_rows, features, cond, S.MODELS[model_name],
                               activity_probs=act_probs if cond == "M2" else None)
        grade = S.GRADES[proba.argmax(axis=1)]
        for op, thr in {"thr0.5": 0.5, "nested80": det["thr80_svm"].to_numpy()}.items():
            pred = np.where(det["p_svm"].to_numpy() >= thr, grade, 0)
            pipeline_pred[(model_name, cond, op)] = pred
            results = pd.concat([results, pd.DataFrame([{
                "setting": f"pipeline_{op}", "model": model_name, "condition": cond, "level": "window",
                **S.severity_metrics(truth4, pred, labels=LABELS4)}])], ignore_index=True)
display(results[results.setting.str.startswith("pipeline")]
        .pivot_table(index=["setting", "model"], columns="condition", values=["macro_F1", "QWK"]).round(3))
""")

code(r"""
# Where do the errors come from? Decompose true FoG windows into missed / wrong grade / right grade.
detected = None
rows_err = []
for (model_name, cond, op), pred in pipeline_pred.items():
    fog = truth4 > 0
    for g in [1, 2, 3]:
        m = truth4 == g
        rows_err.append({"model": model_name, "condition": cond, "threshold": op, "grade": SEVERITY_NAMES[g],
                         "missed": (pred[m] == 0).mean(), "wrong_grade": ((pred[m] > 0) & (pred[m] != g)).mean(),
                         "correct": (pred[m] == g).mean()})
    rows_err.append({"model": model_name, "condition": cond, "threshold": op, "grade": "false alarms per non-FoG window",
                     "missed": np.nan, "wrong_grade": np.nan, "correct": (pred[~fog] > 0).mean()})
errors = pd.DataFrame(rows_err)
display(errors[(errors.model == "RF")].pivot_table(index=["threshold", "grade"], columns="condition",
                                                   values=["missed", "correct"]).round(3))
""")

md(r"""
## 5. Sanity check: shuffled labels

Grades are permuted across the FoG windows and the M0 random forest is rerun. The score should fall to about chance: macro-F1 near 0.33 for three classes and QWK near 0. A clearly higher value would mean the evaluation leaks information.
""")

code(r"""
shuffled = table.copy()
rng = np.random.default_rng(0)
shuffled.loc[sev_rows, "severity"] = rng.permutation(shuffled.loc[sev_rows, "severity"].to_numpy())
proba = S.loso_predict(shuffled, sev_rows, sev_rows, features, "M0", S.make_rf)
print(S.severity_metrics(shuffled.loc[sev_rows, "severity"], S.GRADES[proba.argmax(axis=1)]))
""")

code(r"""
results.to_csv(RESULTS_DIR / "severity_results.csv", index=False)
boot.to_csv(RESULTS_DIR / "severity_bootstrap.csv", index=False)
print("Saved severity_results.csv and severity_bootstrap.csv")
""")

md(r"""
## 6. Interpretation

See the summary cell below, written after running. Keep these caveats in mind:
- Only 16 participants have FoG, and grades cluster strongly within participants.
- Shuffling is rare: 187 windows from 8 participants.
- Annotated activity (M1) is an upper bound.
- M2 shows how much of that benefit survives automatic activity recognition.
- The A_true baseline shows how much of the gain is simply the prior over grades given the activity.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "specialization-project-2026", "language": "python", "name": "specialization-project-2026"}})
path = Path(__file__).resolve().parents[2] / "notebooks" / "FoG-STAR" / "07_fog_severity_estimation.ipynb"
nbf.write(nb, path)
print("wrote", path)
