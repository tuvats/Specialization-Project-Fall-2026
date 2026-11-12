"""Generate notebooks/FoG-STAR/18_pipeline_activity_aware.ipynb."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# FoG-STAR: the full pipeline with and without activity context

The most direct test of the research question is the complete system: **detection → severity**, scored as a four-class problem (no FoG / shuffling / trembling / akinesia) on all 10,218 windows of the 22 participants, so that missed freezes and false alarms count as errors.

**Detectors** (all out-of-fold on the shared participant folds, each at its own nested 80%-sensitivity threshold):

| Detector | Activity | Source |
|---|---|---|
| SVM | – | notebook 06 |
| SVM rot15 + CNN | – | best detector without activity (notebooks 09, 08, 10) |
| SVM act | predicted | SVM + probabilities of the context-based activity classifier (notebook 17) |
| SVM rot15 act + CNN | predicted | the same with rotation augmentation, averaged with the CNN |

Detectors with activity are computed by `code/fogstar/detector_activity.py` (outer predictions and nested thresholds without leakage).

**Severity models** (random forest of notebook 07, LOSO, three seeds averaged): M0 (features), M2 (+ predicted activity from the context-based activity classifier) and M0 + context (features of the previous 8 s, no activity; best severity model of notebook 17). M1 (annotated activity) is included as an upper bound.
""")

code(r"""
import sys, warnings
sys.path.insert(0, "../../code/fogstar")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score, f1_score
from data import full_table, RESULTS_DIR, SEVERITY_NAMES
import severity as S
import extensions as E
SEEDS = [0, 1, 2]

table, features, _ = full_table()
ctx = E.context_features(table, features, blocks=((1, 4), (5, 8), (9, 16)))
T = pd.concat([table, ctx], axis=1)
CTX = list(ctx.columns)
keep = ((T["fog_share"] > 0.5) | (T["fog_share"] == 0)).to_numpy()
det_rows = T.index[keep].to_numpy()
truth4 = np.where(T.loc[det_rows, "fog_share"].to_numpy() > 0.5, T.loc[det_rows, "severity"], 0)

base = pd.read_csv(RESULTS_DIR / "detection_oof_baselines.csv")
nested = pd.read_csv(RESULTS_DIR / "detection_nested_thresholds.csv")
aware = pd.read_csv(RESULTS_DIR / "detection_activity_aware.csv")
key = ["subjectID", "t_start"]
for d in (nested, aware):
    assert (d[key].to_numpy() == base[key].to_numpy()).all()
lp = lambda f: pd.read_csv(f)["p"].to_numpy()
p_rot = np.mean([lp(RESULTS_DIR / "augmentation" / f"svm__rot15__all__s{s}.csv") for s in SEEDS], axis=0)
p_cnn = lp(RESULTS_DIR / "detection_oof_cnn_best.csv")
DET = {
    "SVM": (base["p_svm"].to_numpy(), nested["thr80_SVM"].to_numpy(), "no"),
    "SVM rot15 + CNN": ((p_rot + p_cnn) / 2, nested["thr80_SVM rot15 + CNN"].to_numpy(), "no"),
    "SVM act": (aware["p_SVM act"].to_numpy(), aware["thr80_SVM act"].to_numpy(), "predicted"),
    "SVM rot15 act": (aware["p_SVM rot15 act"].to_numpy(), aware["thr80_SVM rot15 act"].to_numpy(), "predicted"),
    "SVM act + CNN": (aware["p_SVM act + CNN"].to_numpy(), aware["thr80_SVM act + CNN"].to_numpy(), "predicted"),
    "SVM rot15 act + CNN": (aware["p_SVM rot15 act + CNN"].to_numpy(), aware["thr80_SVM rot15 act + CNN"].to_numpy(), "predicted"),
}
y = base["y"].to_numpy()
""")

md("## 1. Detection")

code(r"""
rows = []
for name, (p, thr, act) in DET.items():
    f = p >= thr
    row = {"detector": name, "activity": act, "AUC": roc_auc_score(y, p), "AP": average_precision_score(y, p),
           "sensitivity": f[y == 1].mean(), "specificity": 1 - f[y == 0].mean(),
           "balanced acc.": balanced_accuracy_score(y, f), "F1": f1_score(y, f)}
    for g in S.GRADES:
        row[f"sens {SEVERITY_NAMES[g]}"] = f[truth4 == g].mean()
    rows.append(row)
det_res = pd.DataFrame(rows).set_index("detector")
display(det_res.round(3))

groups = base["subjectID"].to_numpy()
det_boot = []
for a, b in [("SVM", "SVM act"), ("SVM rot15 + CNN", "SVM rot15 act + CNN")]:
    for metric, fn in {"AUC": roc_auc_score, "AP": average_precision_score}.items():
        d, lo, hi, share = E.auc_bootstrap(y, groups, DET[a][0], DET[b][0], metric=fn)
        det_boot.append({"comparison": f"{b} - {a}", "metric": metric, "difference": d, "ci_low": lo, "ci_high": hi, "P(better)": share})
det_boot = pd.DataFrame(det_boot)
display(det_boot.round(3))
""")

md("## 2. Severity predictions for every detection window")

code(r"""
sev = T[(T["fog_share"] > 0.5) & (T["severity"] > 0)]
sev_rows = sev.index.to_numpy()
act_new = S.predicted_activity_by_subject(T, features + CTX, sev_rows, cache_name="severity_activity_probs_context.pkl")
SEV = {"M0": (features, "M0", None), "M1": (features, "M1", None),
       "M2": (features, "M2", act_new), "M0 + context": (features + CTX, "M0", None)}
grade = {}
for name, (cols, cond, ap) in SEV.items():
    p = np.mean([S.loso_predict(T, sev_rows, det_rows, cols, cond, S.make_rf, activity_probs=ap, seed=s) for s in SEEDS], axis=0)
    grade[name] = S.GRADES[p.argmax(1)]
    print(name, "done", flush=True)
""")

md("## 3. Full pipeline")

code(r"""
LABELS4 = np.array([0, 1, 2, 3])
pipe, pipe_pred = [], {}
for dname, (p, thr, act) in DET.items():
    flagged = p >= thr
    for sname, g in grade.items():
        pr = np.where(flagged, g, 0)
        pipe_pred[(dname, sname)] = pr
        pipe.append({"detector": dname, "severity model": sname, **S.severity_metrics(truth4, pr, labels=LABELS4)})
pipe = pd.DataFrame(pipe)
display(pipe.pivot(index="detector", columns="severity model", values=["macro_F1", "QWK"]).round(3))
""")

md(r"""
### With vs without activity context

Participant bootstrap (2,000 resamples) of the four-class metrics for:
- **detection only:** the same severity model (M0), detector with vs without predicted activity
- **complete system:** best system without activity (SVM rot15 + CNN, M0) vs with activity everywhere (SVM rot15 act + CNN, M2)
- **context without activity:** best system without activity vs the same detector with the M0 + context severity model
""")

code(r"""
df4 = pd.DataFrame({"subjectID": T.loc[det_rows, "subjectID"].to_numpy(), "truth4": truth4})
comparisons = [
    (("SVM", "M0"), ("SVM act", "M0")),
    (("SVM rot15 + CNN", "M0"), ("SVM rot15 act + CNN", "M0")),
    (("SVM rot15 + CNN", "M0"), ("SVM rot15 act + CNN", "M2")),
    (("SVM rot15 + CNN", "M0"), ("SVM rot15 + CNN", "M0 + context")),
    (("SVM rot15 + CNN", "M0"), ("SVM rot15 act + CNN", "M0 + context")),
]
pipe_boot = []
for a, b in comparisons:
    for metric in ["macro_F1", "QWK"]:
        d, lo, hi, share = S.participant_bootstrap(df4, pipe_pred[a], pipe_pred[b], metric=metric,
                                                   truth="truth4", labels=LABELS4)
        pipe_boot.append({"comparison": f"{b[0]} / {b[1]}  vs  {a[0]} / {a[1]}", "metric": metric, "difference": d,
                          "ci_low": lo, "ci_high": hi, "P(better)": share})
pipe_boot = pd.DataFrame(pipe_boot)
display(pipe_boot.round(3))
""")

code(r"""
# Error decomposition of true FoG windows for the main systems
err = []
for key_ in [("SVM", "M0"), ("SVM rot15 + CNN", "M0"), ("SVM rot15 act + CNN", "M2"), ("SVM rot15 act + CNN", "M0 + context")]:
    pr = pipe_pred[key_]
    row = {"system": f"{key_[0]} / {key_[1]}", "false alarms": (pr[truth4 == 0] > 0).mean()}
    for g in S.GRADES:
        m = truth4 == g
        row[f"missed {SEVERITY_NAMES[g]}"] = (pr[m] == 0).mean()
        row[f"correct {SEVERITY_NAMES[g]}"] = (pr[m] == g).mean()
    err.append(row)
display(pd.DataFrame(err).set_index("system").round(3))

det_res.to_csv(RESULTS_DIR / "pipeline_activity_detection.csv")
pipe.to_csv(RESULTS_DIR / "pipeline_activity.csv", index=False)
pipe_boot.to_csv(RESULTS_DIR / "pipeline_activity_bootstrap.csv", index=False)
print("saved")
""")

md("## Interpretation\n\nSee the summary cell below, written after running.")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {
    "display_name": "specialization-project-2026", "language": "python", "name": "specialization-project-2026"}})
path = Path(__file__).resolve().parents[2] / "notebooks" / "FoG-STAR" / "18_pipeline_activity_aware.ipynb"
nbf.write(nb, path)
print("wrote", path)
