"""Generate notebooks/FoG-STAR/17_activity_classification_improvements.ipynb."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# FoG-STAR: improving activity classification, and what it does downstream

The activity RF of notebook 03 reaches macro-F1 ≈ 0.67, and only ≈ 0.68 accuracy on FoG windows, where freezes are often mistaken for standing. Notebook 12 showed that this is why *predicted* activity does not help FoG detection, while *annotated* activity does (SVM AUC 0.884 → 0.956). Three ideas are tested here:

1. **Temporal context:** the mean of each feature over earlier windows of the same recording (0.5–2 s, 2.5–4 s and 4.5–8 s back). Only past windows are used, so it would work in real time. A person who freezes during a turn *was turning* just before.
2. **Posture:** pitch and roll of the back and ankle sensors from the mean acceleration vector, and their change over the last 2 s (aimed at sitting vs standing).
3. **FoG-aware:** the FoG probability of an RF detector as an extra input (nested, so no test participant influences it).

Also tested: causal smoothing of the predicted probabilities over the last four windows.

Evaluation as in notebook 03 (RF with 100 trees, windows with purity ≥ 0.7), on the shared five participant folds, three seeds. Then the best activity model replaces the old one in the **detection** test of notebook 12 and in the **severity** condition M2.
""")

code(r"""
import sys, warnings
sys.path.insert(0, "../../code/fogstar")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from data import full_table, detection_dataset, RESULTS_DIR
from detection import detection_metrics, make_rf, make_svm
import severity as S
import extensions as E
SEEDS = [0, 1, 2]

table, features, _ = full_table()
ctx = E.context_features(table, features, blocks=((1, 4), (5, 8), (9, 16)))
tilt = E.tilt_features(table)
T = pd.concat([table, ctx, tilt], axis=1)
CTX, TILT = list(ctx.columns), list(tilt.columns)
fold_of = E.fold_assignment(T)
fog_mask = (T["fog_share"] > 0.5).to_numpy()
fog_prob = E.nested_fog_probability(T, features, fold_of)
print(len(features), "features +", len(CTX), "context +", len(TILT), "posture")
""")

md("## 1. Activity classification")

code(r"""
VARIANTS = {"baseline": (features, False), "context": (features + CTX, False), "posture": (features + TILT, False),
            "context + posture": (features + CTX + TILT, False), "context + FoG prob.": (features + CTX, True),
            "context + posture + FoG prob.": (features + CTX + TILT, True)}
probs, rows = {}, []
for name, (cols, use_fog) in VARIANTS.items():
    ps = [E.activity_cv(T, cols, fold_of, seed=s, fog_prob=fog_prob if use_fog else None) for s in SEEDS]
    probs[name] = sum(ps) / len(ps)
    for s, P in zip(SEEDS, ps):
        rows.append({"variant": name, "seed": s, **E.activity_scores(T, P),
                     "accuracy FoG windows": E.activity_scores(T, P, fog_mask)["accuracy"],
                     "accuracy non-FoG windows": E.activity_scores(T, P, ~fog_mask)["accuracy"]})
    print(name, "done", flush=True)
for name in ["baseline", "context"]:
    P = E.smooth_causal(probs[name], T)
    probs[f"{name}, smoothed"] = P
    rows.append({"variant": f"{name}, smoothed", "seed": "mean", **E.activity_scores(T, P),
                 "accuracy FoG windows": E.activity_scores(T, P, fog_mask)["accuracy"],
                 "accuracy non-FoG windows": E.activity_scores(T, P, ~fog_mask)["accuracy"]})
act_res = pd.DataFrame(rows)
display(act_res.drop(columns=["seed", "n"]).groupby("variant", sort=False).agg(["mean", "std"]).round(3))
""")

code(r"""
pool = ((T["purity"] >= 0.7) & T["activity_name"].isin(S.ACTIVITIES)).to_numpy()
truth = T.loc[pool, "activity_name"].to_numpy()
pred = {n: P.loc[pool].idxmax(axis=1).str.replace("pact_", "").to_numpy() for n, P in probs.items()}
per_class = pd.DataFrame({n: f1_score(truth, p, labels=S.ACTIVITIES, average=None) for n, p in pred.items()
                          if n in ["baseline", "context", "context + FoG prob.", "context + posture + FoG prob."]},
                         index=S.ACTIVITIES).T
display(per_class.round(3))

# Recognition of the activity during FoG, by annotated activity
fog_pool = fog_mask[pool]
during = pd.DataFrame({n: pd.Series(pred[n][fog_pool] == truth[fog_pool]).groupby(truth[fog_pool]).mean()
                       for n in ["baseline", "context", "context + FoG prob."]})
during["FoG windows"] = pd.Series(truth[fog_pool]).value_counts()
display(during.round(3))

# Participant bootstrap of macro-F1 (seed-averaged probabilities)
pool_groups = T.loc[pool, "subjectID"].to_numpy()
METRICS = {"macro_F1": lambda t, p: f1_score(t, p, labels=S.ACTIVITIES, average="macro", zero_division=0),
           "accuracy": lambda t, p: (t == p).mean()}
boot = []
for b in ["context", "context + FoG prob.", "context + posture + FoG prob.", "baseline, smoothed"]:
    for metric, fn in METRICS.items():
        d, lo, hi, share = E.auc_bootstrap(truth, pool_groups, pred["baseline"], pred[b], metric=fn)
        boot.append({"comparison": f"{b} - baseline", "metric": metric, "difference": d, "ci_low": lo, "ci_high": hi, "P(better)": share})
boot = pd.DataFrame(boot)
display(boot.round(3))
""")

md(r"""
## 2. Does better activity recognition help FoG detection?

Repeats notebook 12 with the context-based activity classifier (best variant without the FoG probability, since the detector's own output should not be fed back into it). As a control, the detector also gets the context features *directly* (D0 + context), to separate the effect of better activity recognition from the effect of context itself.
""")

code(r"""
data, _, _, splits = detection_dataset()
det_rows = ((table["fog_share"] > 0.5) | (table["fog_share"] == 0)).to_numpy()
data = pd.concat([data, T.loc[det_rows, CTX].reset_index(drop=True)], axis=1)
y, groups = data["y"].to_numpy(), data["subjectID"].to_numpy()
ap_old = E.detection_activity_probs(data, features, splits)
ap_new = E.detection_activity_probs(data, features + CTX, splits)
for name, ap in {"old": ap_old, "context": ap_new}.items():
    pa = pd.concat([ap[k][1] for k in ap]).sort_index().idxmax(axis=1).str.replace("pact_", "")
    lab = (data["activity_name"].isin(S.ACTIVITIES) & (data["purity"] >= 0.7)).to_numpy()
    print(f"{name} activity model: accuracy FoG windows {(pa[lab & (y == 1)] == data.loc[lab & (y == 1), 'activity_name']).mean():.3f}, "
          f"non-FoG {(pa[lab & (y == 0)] == data.loc[lab & (y == 0), 'activity_name']).mean():.3f}")

det_prob, det_rows_out = {}, []
for mname, factory in {"RF": make_rf, "SVM": make_svm}.items():
    runs = {"D0": (features, "D0", None), "D0 + context": (features + CTX, "D0", None),
            "D1 (annotated)": (features, "D1", None), "D2 (old activity model)": (features, "D2", ap_old),
            "D2 (context activity model)": (features, "D2", ap_new)}
    for name, (cols, cond, ap) in runs.items():
        p = E.detection_cv(data, cols, splits, cond, factory, act_probs=ap)
        det_prob[(mname, name)] = p
        m = detection_metrics(y, p)
        det_rows_out.append({"model": mname, "condition": name, "AUC": m["ROC_AUC"], "AP": m["average_precision"], "F1@0.5": m["F1"]})
        print(mname, name, "done", flush=True)
det_res = pd.DataFrame(det_rows_out)
display(det_res.pivot(index="condition", columns="model", values=["AUC", "AP"]).round(3))
""")

code(r"""
from sklearn.metrics import average_precision_score, roc_auc_score
det_boot = []
for mname in ["RF", "SVM"]:
    for a, b in [("D0", "D2 (context activity model)"), ("D2 (old activity model)", "D2 (context activity model)"),
                 ("D0 + context", "D2 (context activity model)"), ("D0", "D0 + context")]:
        for metric, fn in {"AUC": roc_auc_score, "AP": average_precision_score}.items():
            d, lo, hi, share = E.auc_bootstrap(y, groups, det_prob[(mname, a)], det_prob[(mname, b)], metric=fn)
            det_boot.append({"model": mname, "comparison": f"{b} - {a}", "metric": metric, "difference": d,
                             "ci_low": lo, "ci_high": hi, "P(better)": share})
det_boot = pd.DataFrame(det_boot)
display(det_boot.round(3))
""")

md(r"""
## 3. Does it help severity estimation?

Condition M2 of notebook 07 with the context-based activity classifier (leakage-free per participant, cached separately). Control: the severity model gets the context features directly (M0 + context), without any activity.
""")

code(r"""
sev = T[(T["fog_share"] > 0.5) & (T["severity"] > 0)]
rows = sev.index.to_numpy()
sev_df = sev.reset_index(drop=True)
y_s = sev["severity"].to_numpy()
act_old = S.predicted_activity_by_subject(T, features, rows)
act_new = S.predicted_activity_by_subject(T, features + CTX, rows, cache_name="severity_activity_probs_context.pkl")
runs = {"M0": (features, "M0", None), "M0 + context": (features + CTX, "M0", None),
        "M1": (features, "M1", None), "M2 (old activity model)": (features, "M2", act_old),
        "M2 (context activity model)": (features, "M2", act_new)}
sev_pred, sev_rows_out = {}, []
for name, (cols, cond, ap) in runs.items():
    ps = [S.loso_predict(T, rows, rows, cols, cond, S.make_rf, activity_probs=ap, seed=s) for s in SEEDS]
    for s, p in zip(SEEDS, ps):
        sev_rows_out.append({"condition": name, "seed": s, **S.severity_metrics(y_s, S.GRADES[p.argmax(1)])})
    sev_pred[name] = S.GRADES[np.mean(ps, axis=0).argmax(1)]
    print(name, "done", flush=True)
sev_res = pd.DataFrame(sev_rows_out)
display(sev_res.groupby("condition", sort=False)[["macro_F1", "QWK"]].agg(["mean", "std"]).round(3))
sev_boot = []
for a, b in [("M0", "M2 (context activity model)"), ("M0", "M0 + context"), ("M2 (old activity model)", "M2 (context activity model)")]:
    for metric in ["macro_F1", "QWK"]:
        d, lo, hi, share = S.participant_bootstrap(sev_df, sev_pred[a], sev_pred[b], metric=metric)
        sev_boot.append({"comparison": f"{b} - {a}", "metric": metric, "difference": d, "ci_low": lo, "ci_high": hi, "P(better)": share})
sev_boot = pd.DataFrame(sev_boot)
display(sev_boot.round(3))
""")

code(r"""
act_res.to_csv(RESULTS_DIR / "activity_improvements.csv", index=False)
boot.to_csv(RESULTS_DIR / "activity_improvements_bootstrap.csv", index=False)
det_res.to_csv(RESULTS_DIR / "activity_improvements_detection.csv", index=False)
det_boot.to_csv(RESULTS_DIR / "activity_improvements_detection_bootstrap.csv", index=False)
sev_res.to_csv(RESULTS_DIR / "activity_improvements_severity.csv", index=False)
sev_boot.to_csv(RESULTS_DIR / "activity_improvements_severity_bootstrap.csv", index=False)
print("saved")
""")

md("## Interpretation\n\nSee the summary cell below, written after running.")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {
    "display_name": "specialization-project-2026", "language": "python", "name": "specialization-project-2026"}})
path = Path(__file__).resolve().parents[2] / "notebooks" / "FoG-STAR" / "17_activity_classification_improvements.ipynb"
nbf.write(nb, path)
print("wrote", path)
