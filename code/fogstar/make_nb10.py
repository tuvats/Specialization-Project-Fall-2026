"""Generate notebooks/FoG-STAR/10_severity_improvements.ipynb (run once; then edit the notebook)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# FoG-STAR: improving severity estimation with the results of notebooks 08 and 09

Notebook 07 left two open problems:
1. **The severity model itself is weak** (window macro-F1 ~0.51), and the M1 - M0 gain from activity context is small compared with run-to-run variation.
2. **In the full pipeline, detection errors dominate.** The SVM misses most shuffling windows at threshold 0.5.

This notebook uses two findings from notebooks 08 and 09:
- **Augmentation:** rotation (±15°) and scaling (σ 0.1) of the raw signals before feature extraction improved the *detection* models consistently. Here the same augmentations are added to the *severity* training windows (one augmented copy per window and seed; test windows stay original).
- **Better detectors:** SVM with rotation augmentation (AUC 0.902), the improved CNN (0.871), and their probability averages. The CNN detects far more shuffling than the SVM.

To separate real effects from randomness, every severity model is run with **three seeds**, and the window probabilities are averaged over the seeds (equivalent to one larger forest). All evaluation is leave-one-subject-out over the 16 FoG participants, exactly as in notebook 07; augmented copies are only ever added for *training* participants.
""")

code(r"""
import sys, warnings
sys.path.insert(0, "../../code/fogstar")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from data import full_table, SEVERITY_NAMES, RESULTS_DIR
from detection import baseline_detection_oof, detection_metrics
import severity as S

table, features, X_raw = full_table()
sev = table[(table["fog_share"] > 0.5) & (table["severity"] > 0)]
sev_rows = sev.index.to_numpy()
sev_df = sev.reset_index(drop=True)
act_probs = S.predicted_activity_by_subject(table, features, sev_rows)
SEEDS = [0, 1, 2]
CONDITIONS = ["M0", "M1", "M2"]
print(len(sev), "FoG windows,", sev["subjectID"].nunique(), "participants")
""")

md(r"""
## 1. Augmented copies of the FoG windows

Each augmentation is applied once per seed to every FoG window and the 97 features are recomputed. Because augmenting a window never uses other windows, this is done once up front; inside each LOSO fold only the copies of the training participants are used.
""")

code(r"""
AUG_SETS = {"none": [], "rot15": ["rot15"], "scaling": ["scaling"], "rot15+scaling": ["rot15", "scaling"]}
aug_feat = {(a, s): S.augmented_features(table, X_raw, sev_rows, features, a, s)
            for a in ["rot15", "scaling"] for s in SEEDS}
# Sanity: augmented features differ from the originals but stay in a similar range
for (a, s), f in aug_feat.items():
    if s == 0:
        d = (f[features] - table.loc[sev_rows, features]).abs().median().median()
        print(f"{a}: median absolute feature change {d:.3f}")
""")

md(r"""
## 2. Oracle detection: seeds × augmentation × activity condition

Random forest (notebook 07's model) on true FoG windows. Rows report the mean ± std of the metric over the three seeds, and the metric of the seed-averaged probabilities ("ensemble").
""")

code(r"""
proba = {}
rows = []
for aug, names in AUG_SETS.items():
    for cond in CONDITIONS:
        per_seed = []
        for seed in SEEDS:
            p = S.loso_predict(table, sev_rows, sev_rows, features, cond, S.make_rf,
                               activity_probs=act_probs if cond == "M2" else None, seed=seed,
                               augmented=[aug_feat[(n, seed)] for n in names])
            per_seed.append(p)
            rows.append({"augmentation": aug, "condition": cond, "seed": seed,
                         **S.severity_metrics(sev["severity"], S.GRADES[p.argmax(1)])})
        proba[(aug, cond)] = np.mean(per_seed, axis=0)
        print(aug, cond, "done", flush=True)
seed_runs = pd.DataFrame(rows)
summary = seed_runs.groupby(["augmentation", "condition"])[["macro_F1", "QWK", "balanced_acc", "MAE"]].agg(["mean", "std"])
display(summary.round(3))
""")

code(r"""
ens_rows = []
for (aug, cond), p in proba.items():
    pred = S.GRADES[p.argmax(1)]
    ep = S.episode_predictions(sev, p)
    ens_rows.append({"augmentation": aug, "condition": cond, "level": "window",
                     **S.severity_metrics(sev["severity"], pred)})
    ens_rows.append({"augmentation": aug, "condition": cond, "level": "episode",
                     **S.severity_metrics(ep["severity"], ep["pred"])})
ensemble = pd.DataFrame(ens_rows)
display(ensemble.pivot_table(index=["level", "augmentation"], columns="condition",
                             values=["macro_F1", "QWK"]).round(3))
""")

md(r"""
### Are the differences larger than participant-to-participant variation?

Participant bootstrap (2,000 resamples) on the seed-averaged predictions, as in notebook 07:
- **activity context** (M1 - M0, M2 - M0) for each augmentation setting
- **augmentation** (each setting minus *none*) for each condition
""")

code(r"""
pred = {k: S.GRADES[p.argmax(1)] for k, p in proba.items()}
boot = []
for aug in AUG_SETS:
    for a, b in [("M0", "M1"), ("M0", "M2")]:
        for metric in ["macro_F1", "QWK"]:
            d, lo, hi, share = S.participant_bootstrap(sev_df, pred[(aug, a)], pred[(aug, b)], metric=metric)
            boot.append({"question": "activity", "setting": aug, "comparison": f"{b} - {a}", "metric": metric,
                         "difference": d, "ci_low": lo, "ci_high": hi, "P(better)": share})
for aug in [a for a in AUG_SETS if a != "none"]:
    for cond in CONDITIONS:
        for metric in ["macro_F1", "QWK"]:
            d, lo, hi, share = S.participant_bootstrap(sev_df, pred[("none", cond)], pred[(aug, cond)], metric=metric)
            boot.append({"question": "augmentation", "setting": cond, "comparison": f"{aug} - none", "metric": metric,
                         "difference": d, "ci_low": lo, "ci_high": hi, "P(better)": share})
boot = pd.DataFrame(boot)
display(boot.round(3))
""")

code(r"""
# Per-grade recall: does augmentation help the rare shuffling grade?
recall = pd.DataFrame({f"{aug} {cond}": [(pred[(aug, cond)][sev["severity"].to_numpy() == g] == g).mean() for g in S.GRADES]
                       for aug in AUG_SETS for cond in ["M0", "M1"]},
                      index=[SEVERITY_NAMES[g] for g in S.GRADES]).T
display(recall.round(3))
print(sev["severity"].map(SEVERITY_NAMES).value_counts().to_dict())
""")

md(r"""
## 3. Full pipeline with the better detectors

Detectors (all out-of-fold over the shared five participant folds, so no participant is scored by a detector trained on it):

| Name | Source |
|---|---|
| SVM | notebook 06 / `detection_oof_baselines.csv` |
| SVM + rot15 | notebook 09, rotation ±15° on all training windows, mean of 3 seeds |
| CNN | notebook 08, best variant (B1), mean of 3 seeds |
| SVM + CNN | average of the two probabilities |
| SVM rot15 + CNN | average of the two probabilities |

All detectors use the fixed threshold 0.5, so no threshold is tuned on the test data. The SVM's nested 80%-sensitivity threshold from notebook 07 is kept as a reference. The severity model is the seed-averaged random forest, without augmentation and with the augmentation setting chosen *a priori* from detection (rot15+scaling). Scoring is the 4-class problem of notebook 07 (no FoG / 1 / 2 / 3).
""")

code(r"""
keep = ((table["fog_share"] > 0.5) | (table["fog_share"] == 0)).to_numpy()
det_rows = table.index[keep].to_numpy()
base = baseline_detection_oof()
key = ["subjectID", "t_start"]

def load_p(path):
    d = pd.read_csv(path)
    assert (d[key].to_numpy() == base[key].to_numpy()).all()
    return d["p"].to_numpy()

p_svm = base["p_svm"].to_numpy()
p_svm_rot = np.mean([load_p(RESULTS_DIR / "augmentation" / f"svm__rot15__all__s{s}.csv") for s in SEEDS], axis=0)
p_cnn = load_p(RESULTS_DIR / "detection_oof_cnn_best.csv")
DETECTORS = {"SVM": p_svm, "SVM rot15": p_svm_rot, "CNN": p_cnn,
             "SVM + CNN": (p_svm + p_cnn) / 2, "SVM rot15 + CNN": (p_svm_rot + p_cnn) / 2}
assert (base["subjectID"].to_numpy() == table.loc[det_rows, "subjectID"].to_numpy()).all()
truth4 = np.where(table.loc[det_rows, "fog_share"].to_numpy() > 0.5, table.loc[det_rows, "severity"], 0)

det_table = []
for name, p in DETECTORS.items():
    m = detection_metrics(base["y"].to_numpy(), p)
    row = {"detector": name, "AUC": m["ROC_AUC"], "AP": m["average_precision"], "F1@0.5": m["F1"],
           "false alarms (share of non-FoG)": (p[truth4 == 0] >= 0.5).mean()}
    for g in S.GRADES:
        row[f"sens {SEVERITY_NAMES[g]}"] = (p[truth4 == g] >= 0.5).mean()
    det_table.append(row)
display(pd.DataFrame(det_table).set_index("detector").round(3))
""")

code(r"""
LABELS4 = np.array([0, 1, 2, 3])
pipe_rows = []
grade_det = {}
for aug in ["none", "rot15+scaling"]:
    for cond in CONDITIONS:
        ps = [S.loso_predict(table, sev_rows, det_rows, features, cond, S.make_rf,
                             activity_probs=act_probs if cond == "M2" else None, seed=seed,
                             augmented=[aug_feat[(n, seed)] for n in AUG_SETS[aug]]) for seed in SEEDS]
        grade_det[(aug, cond)] = S.GRADES[np.mean(ps, axis=0).argmax(1)]
        print(aug, cond, "done", flush=True)

pipe_pred = {}
operating = {name: (p, 0.5) for name, p in DETECTORS.items()}
operating["SVM (nested 80% sens.)"] = (p_svm, base["thr80_svm"].to_numpy())
for (aug, cond), grade in grade_det.items():
    for name, (p, thr) in operating.items():
        pr = np.where(p >= thr, grade, 0)
        pipe_pred[(aug, cond, name)] = pr
        pipe_rows.append({"severity aug": aug, "condition": cond, "detector": name,
                          **S.severity_metrics(truth4, pr, labels=LABELS4)})
pipeline = pd.DataFrame(pipe_rows)
display(pipeline.pivot_table(index=["severity aug", "detector"], columns="condition",
                             values=["macro_F1", "QWK"]).round(3))
""")

code(r"""
# Where do the errors go? True FoG windows split into missed / wrong grade / correct (M1, rot15+scaling)
err = []
for name in operating:
    pr = pipe_pred[("rot15+scaling", "M1", name)]
    for g in S.GRADES:
        m = truth4 == g
        err.append({"detector": name, "grade": SEVERITY_NAMES[g], "missed": (pr[m] == 0).mean(),
                    "wrong grade": ((pr[m] > 0) & (pr[m] != g)).mean(), "correct": (pr[m] == g).mean()})
display(pd.DataFrame(err).pivot_table(index="detector", columns="grade",
                                      values=["missed", "correct"]).round(3))
""")

md(r"""
### Nested 80%-sensitivity thresholds for every detector

The fixed threshold 0.5 misses many freezes for every detector. Here each detector gets its own threshold, chosen per outer fold as in notebook 06_fog_detection: the detector is refitted with an inner `GroupKFold(4)` over the training participants, and the threshold is the one at which 80% of their FoG windows are detected. Test participants never influence their own threshold. The thresholds are computed by `code/fogstar/nested_thresholds.py` (the SVM thresholds reproduce `thr80_svm` from notebook 07 as a check). Severity model: seed-averaged random forest without augmentation.
""")

code(r"""
nested = pd.read_csv(RESULTS_DIR / "detection_nested_thresholds.csv")
assert (nested[key].to_numpy() == base[key].to_numpy()).all()
print("SVM thresholds reproduce notebook 07:", np.allclose(nested["thr80_SVM"], base["thr80_svm"]))
fold_of = nested["subjectID"].map(pd.read_csv(RESULTS_DIR / "folds.csv").set_index("subjectID")["fold"])
display(pd.DataFrame({name: nested.groupby(fold_of)[f"thr80_{name}"].first() for name in DETECTORS})
        .rename_axis("outer fold").round(3))

nested_rows, err_rows = [], []
for name, p in DETECTORS.items():
    thr = nested[f"thr80_{name}"].to_numpy()
    flagged = p >= thr
    for cond in CONDITIONS:
        pr = np.where(flagged, grade_det[("none", cond)], 0)
        nested_rows.append({"detector": name, "condition": cond,
                            **S.severity_metrics(truth4, pr, labels=LABELS4)})
        if cond == "M0":
            row = {"detector": name, "false alarms (share of non-FoG)": flagged[truth4 == 0].mean()}
            for g in S.GRADES:
                m = truth4 == g
                row[f"missed {SEVERITY_NAMES[g]}"] = (pr[m] == 0).mean()
                row[f"correct {SEVERITY_NAMES[g]}"] = (pr[m] == g).mean()
            err_rows.append(row)
nested_pipeline = pd.DataFrame(nested_rows)
display(nested_pipeline.pivot_table(index="detector", columns="condition", values=["macro_F1", "QWK"]).round(3))
display(pd.DataFrame(err_rows).set_index("detector").round(3))
nested_pipeline.to_csv(RESULTS_DIR / "severity_improvements_pipeline_nested.csv", index=False)
""")

code(r"""
seed_runs.to_csv(RESULTS_DIR / "severity_improvements_seeds.csv", index=False)
ensemble.to_csv(RESULTS_DIR / "severity_improvements_oracle.csv", index=False)
boot.to_csv(RESULTS_DIR / "severity_improvements_bootstrap.csv", index=False)
pipeline.to_csv(RESULTS_DIR / "severity_improvements_pipeline.csv", index=False)
print("saved")
""")

md(r"""
## 4. Interpretation

See the summary cell below, written after running. Caveats:
- The augmentation setting for the pipeline (rot15+scaling) was fixed in advance from the detection results, not picked on these severity results.
- Augmented copies keep the original window's activity inputs (true activity for M1, predicted probabilities for M2).
- The CNN and SVM rot15 probabilities are seed means, which is a slight advantage over a single SVM run.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "specialization-project-2026", "language": "python",
                   "name": "specialization-project-2026"}})
path = Path(__file__).resolve().parents[2] / "notebooks" / "FoG-STAR" / "10_severity_improvements.ipynb"
nbf.write(nb, path)
print("wrote", path)
