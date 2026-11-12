"""Generate notebooks/FoG-STAR/12-16 (follow-up experiments; code in extensions.py)."""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[2] / "notebooks" / "FoG-STAR"
META = {"kernelspec": {"display_name": "specialization-project-2026", "language": "python",
                       "name": "specialization-project-2026"}}
SETUP = r"""
import sys, warnings
sys.path.insert(0, "../../code/fogstar")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from data import full_table, detection_dataset, SEVERITY_NAMES, RESULTS_DIR
from detection import detection_metrics, make_rf, make_svm
import severity as S
import extensions as E
SEEDS = [0, 1, 2]
"""


def write(name, blocks):
    cells = []
    for kind, src in blocks:
        cells.append((nbf.v4.new_markdown_cell if kind == "md" else nbf.v4.new_code_cell)(src.strip()))
    nbf.write(nbf.v4.new_notebook(cells=cells, metadata=META), OUT / name)
    print("wrote", name)


# ---------------------------------------------------------------- 12
write("12_detection_activity_context.ipynb", [
    ("md", r"""
# FoG-STAR: does activity context improve FoG *detection*?

Notebook 06_fog_detection found that adding the **annotated** activity to the random forest raises the detection AUC from 0.87 to 0.94. That is an upper bound: a real system has to predict the activity. Here the comparison is repeated for the RF and the RBF-SVM, on the shared five participant folds, with the same three conditions as for severity:

| Condition | Input |
|---|---|
| D0 | 97 features |
| D1 | + one-hot **annotated** activity |
| D2 | + **predicted** activity probabilities (leakage-free: test rows from an activity RF trained on the training participants, training rows out-of-fold from an inner GroupKFold(4)) |
| A_true / A_pred | activity only |

Differences are tested with a participant bootstrap (1,000 resamples). Code: `code/fogstar/extensions.py`.
"""),
    ("code", SETUP + r"""
data, features, X_raw, splits = detection_dataset()
y, groups = data["y"].to_numpy(), data["subjectID"].to_numpy()
act_probs = E.detection_activity_probs(data, features, splits)
pred_act = pd.concat([act_probs[k][1] for k in act_probs]).sort_index().idxmax(axis=1).str.replace("pact_", "")
lab = data["activity_name"].isin(S.ACTIVITIES) & (data["purity"] >= 0.7)
for name, m in {"FoG windows": (y == 1), "non-FoG windows": (y == 0)}.items():
    mm = m & lab.to_numpy()
    print(f"Activity accuracy, {name}: {(pred_act[mm] == data.loc[mm, 'activity_name']).mean():.3f}")
"""),
    ("md", "## 1. Detection with and without activity"),
    ("code", r"""
MODELS = {"RF": make_rf, "SVM": make_svm}
CONDS = ["D0", "D1", "D2", "A_true", "A_pred"]
prob, rows = {}, []
for mname, factory in MODELS.items():
    for cond in CONDS:
        p = E.detection_cv(data, features, splits, cond, factory, act_probs=act_probs if cond in ("D2", "A_pred") else None)
        prob[(mname, cond)] = p
        m = detection_metrics(y, p)
        rows.append({"model": mname, "condition": cond, "AUC": m["ROC_AUC"], "AP": m["average_precision"], "F1@0.5": m["F1"]})
        print(mname, cond, "done", flush=True)
res = pd.DataFrame(rows)
display(res.pivot(index="model", columns="condition").round(3))
"""),
    ("code", r"""
from sklearn.metrics import average_precision_score, roc_auc_score
boot = []
for mname in MODELS:
    for a, b in [("D0", "D1"), ("D0", "D2"), ("D1", "D2")]:
        for metric, fn in {"AUC": roc_auc_score, "AP": average_precision_score}.items():
            d, lo, hi, share = E.auc_bootstrap(y, groups, prob[(mname, a)], prob[(mname, b)], metric=fn)
            boot.append({"model": mname, "comparison": f"{b} - {a}", "metric": metric, "difference": d,
                         "ci_low": lo, "ci_high": hi, "P(better)": share})
boot = pd.DataFrame(boot)
display(boot.round(3))
"""),
    ("md", r"""
## 2. Where does activity help? AUC within each activity

Windows with purity ≥ 0.7. If the gain from activity came only from "FoG mostly happens during turns", the AUC *within* an activity would not change.
"""),
    ("code", r"""
within = []
for act, sub in data[lab].groupby("activity_name"):
    idx = sub.index.to_numpy()
    if sub["y"].sum() < 20 or (sub["y"] == 0).sum() < 20:
        continue
    row = {"activity": act, "FoG": int(sub["y"].sum()), "non-FoG": int((sub["y"] == 0).sum())}
    for mname in MODELS:
        for cond in ["D0", "D1", "D2"]:
            row[f"{mname} {cond}"] = roc_auc_score(y[idx], prob[(mname, cond)][idx])
    within.append(row)
display(pd.DataFrame(within).set_index("activity").round(3))
"""),
    ("code", r"""
res.to_csv(RESULTS_DIR / "detection_activity_context.csv", index=False)
boot.to_csv(RESULTS_DIR / "detection_activity_context_bootstrap.csv", index=False)
print("saved")
"""),
    ("md", "## 3. Interpretation\n\nSee the summary cell below, written after running."),
])

# ---------------------------------------------------------------- 13
write("13_severity_activity_models.ipynb", [
    ("md", r"""
# FoG-STAR: activity-specific severity models

Notebooks 07 and 10 added activity as an *input* (M1, M2) and found no significant gain. A second way to use activity context is to **route** each window to a severity model trained only on windows of the same activity group:
- **turning** (turn left / turn right; 1,917 of 2,105 FoG windows)
- **other** (walking, standing, transitions; 188 windows)

| Condition | Routing |
|---|---|
| M3_true | by annotated activity (upper bound) |
| M3_pred | by predicted activity, for training and test windows (leakage-free probabilities as in notebook 07) |

Compared with M0 and M1 from the same run. Random forest of notebook 07, LOSO over the 16 FoG participants, three seeds, probabilities averaged over seeds. A group with fewer than 30 training windows or only one grade falls back to the global model.
"""),
    ("code", SETUP + r"""
table, features, _ = full_table()
sev = table[(table["fog_share"] > 0.5) & (table["severity"] > 0)]
rows = sev.index.to_numpy()
sev_df = sev.reset_index(drop=True)
act_probs = S.predicted_activity_by_subject(table, features, rows)
print(pd.Series(E.route(sev["activity_name"])).value_counts().to_dict())
"""),
    ("code", r"""
per_seed, used_all = {}, []
for seed in SEEDS:
    per_seed.setdefault("M0", []).append(S.loso_predict(table, rows, rows, features, "M0", S.make_rf, seed=seed))
    per_seed.setdefault("M1", []).append(S.loso_predict(table, rows, rows, features, "M1", S.make_rf, seed=seed))
    for mode in ["true", "pred"]:
        p, used = E.loso_routed(table, rows, features, mode, seed=seed, activity_probs=act_probs)
        per_seed.setdefault(f"M3_{mode}", []).append(p)
        used_all.append(used.assign(mode=mode, seed=seed))
    print("seed", seed, "done", flush=True)
display(pd.concat(used_all).groupby(["mode", "group", "model"]).size().rename("participant folds").to_frame())

y = sev["severity"].to_numpy()
rows_out = []
for cond, ps in per_seed.items():
    for seed, p in zip(SEEDS, ps):
        rows_out.append({"condition": cond, "seed": seed, **S.severity_metrics(y, S.GRADES[p.argmax(1)])})
seed_table = pd.DataFrame(rows_out)
display(seed_table.groupby("condition")[["macro_F1", "QWK", "balanced_acc"]].agg(["mean", "std"]).round(3))
"""),
    ("code", r"""
mean_p = {c: np.mean(ps, axis=0) for c, ps in per_seed.items()}
pred = {c: S.GRADES[p.argmax(1)] for c, p in mean_p.items()}
ens = []
for c, p in mean_p.items():
    ep = S.episode_predictions(sev, p)
    ens.append({"condition": c, "level": "window", **S.severity_metrics(y, pred[c])})
    ens.append({"condition": c, "level": "episode", **S.severity_metrics(ep["severity"], ep["pred"])})
ens = pd.DataFrame(ens)
display(ens.pivot(index="condition", columns="level", values=["macro_F1", "QWK"]).round(3))

boot = []
for a, b in [("M0", "M3_true"), ("M0", "M3_pred"), ("M1", "M3_true")]:
    for metric in ["macro_F1", "QWK"]:
        d, lo, hi, share = S.participant_bootstrap(sev_df, pred[a], pred[b], metric=metric)
        boot.append({"comparison": f"{b} - {a}", "metric": metric, "difference": d, "ci_low": lo, "ci_high": hi, "P(better)": share})
boot = pd.DataFrame(boot)
display(boot.round(3))

grp = E.route(sev["activity_name"])
display(pd.DataFrame({c: {g: S.severity_metrics(y[grp == g], pred[c][grp == g])["macro_F1"] for g in ["turn", "other"]}
                      for c in pred}).round(3))
"""),
    ("code", r"""
seed_table.to_csv(RESULTS_DIR / "severity_activity_models_seeds.csv", index=False)
ens.to_csv(RESULTS_DIR / "severity_activity_models.csv", index=False)
boot.to_csv(RESULTS_DIR / "severity_activity_models_bootstrap.csv", index=False)
print("saved")
"""),
    ("md", "## Interpretation\n\nSee the summary cell below, written after running."),
])

# ---------------------------------------------------------------- 14
write("14_severity_episode_features.ipynb", [
    ("md", r"""
# FoG-STAR: severity per episode from episode-level features

The grade belongs to the whole episode, and a 2-s window may be too short to tell shuffling from trembling. Here each of the 97 episodes is described directly:
- mean, standard deviation, minimum and maximum of each window feature over the episode's FoG windows
- episode duration (from the per-sample annotation) and number of windows

| Condition | Extra input |
|---|---|
| E0 | none |
| E1 | share of the episode's windows in each **annotated** activity |
| E2 | mean **predicted** activity probabilities (activity model never saw the participant) |

Random forest (500 trees, balanced, min. 2 samples per leaf), LOSO over the 16 participants, ten seeds averaged. Compared with the episode predictions obtained by averaging the window model of notebook 07 (M0/M1/M2, three seeds). With only 97 episodes all differences are uncertain; see the bootstrap.
"""),
    ("code", SETUP + r"""
table, features, _ = full_table()
sev = table[(table["fog_share"] > 0.5) & (table["severity"] > 0)]
rows = sev.index.to_numpy()
act_probs = S.predicted_activity_by_subject(table, features, rows)
ep = E.episode_table(sev, features, act_probs)
base_cols = [c for c in ep.columns if c not in ("subjectID", "severity") and not c.startswith(("share_", "mean_pact"))]
COLS = {"E0": base_cols,
        "E1": base_cols + [c for c in ep.columns if c.startswith("share_")],
        "E2": base_cols + [c for c in ep.columns if c.startswith("mean_pact")]}
print(ep.shape, {k: len(v) for k, v in COLS.items()})
display(ep.groupby("severity")[["duration_s", "n_windows"]].describe().round(1))
"""),
    ("code", r"""
y_ep = ep["severity"].to_numpy()
pred, rows_out = {}, []
for cond, cols in COLS.items():
    p = np.mean([E.loso_episodes(ep, cols, seed=s) for s in range(10)], axis=0)
    pred[f"episode {cond}"] = S.GRADES[p.argmax(1)]
# Window model averaged per episode, as in notebook 07
for cond in ["M0", "M1", "M2"]:
    p = np.mean([S.loso_predict(table, rows, rows, features, cond, S.make_rf,
                                activity_probs=act_probs if cond == "M2" else None, seed=s) for s in SEEDS], axis=0)
    e = S.episode_predictions(sev, p)
    assert (e.index.to_numpy() == ep.index.to_numpy()).all()
    pred[f"window {cond}"] = e["pred"].to_numpy()
for name, pr in pred.items():
    rows_out.append({"model": name, **S.severity_metrics(y_ep, pr)})
res = pd.DataFrame(rows_out).set_index("model")
display(res.round(3))
"""),
    ("code", r"""
ep_df = ep.reset_index()[["subjectID", "severity"]]
boot = []
for a, b in [("window M0", "episode E0"), ("episode E0", "episode E1"), ("episode E0", "episode E2")]:
    for metric in ["macro_F1", "QWK"]:
        d, lo, hi, share = S.participant_bootstrap(ep_df, pred[a], pred[b], metric=metric)
        boot.append({"comparison": f"{b} - {a}", "metric": metric, "difference": d, "ci_low": lo, "ci_high": hi, "P(better)": share})
boot = pd.DataFrame(boot)
display(boot.round(3))
display(pd.DataFrame({k: [(v[y_ep == g] == g).mean() for g in S.GRADES] for k, v in pred.items()},
                     index=[SEVERITY_NAMES[g] for g in S.GRADES]).T.round(3))
"""),
    ("code", r"""
# Which episode features matter? (descriptive: fitted on all episodes)
imp = pd.Series(E.make_episode_rf(0).fit(ep[COLS["E0"]], y_ep).feature_importances_, index=COLS["E0"])
display(imp.sort_values(ascending=False).head(15).round(4))
res.to_csv(RESULTS_DIR / "severity_episode_features.csv")
boot.to_csv(RESULTS_DIR / "severity_episode_features_bootstrap.csv", index=False)
print("saved")
"""),
    ("md", "## Interpretation\n\nSee the summary cell below, written after running."),
])

# ---------------------------------------------------------------- 15
write("15_severity_personalization.ipynb", [
    ("md", r"""
# FoG-STAR: personalizing the severity model

Notebook 11 showed that severity is much easier once a person's other episodes are known. A DBS system is tuned per patient by a clinician anyway, so a realistic use is **calibration**: label a participant's first episode(s), then grade the later ones.

For each participant with more than *k* episodes, the first *k* episodes (in recording order) are calibration data and the rest are test data. Compared on identical test windows:
- **LOSO:** trained on the other participants only (weight 0 for own data)
- **Personalized:** other participants plus the participant's calibration windows, with sample weight 1 or 5
- **Calibration grade:** predict the most common grade of the calibration episode(s) for every test window (no model)

M0 random forest, three seeds averaged. *k* = 1 and *k* = 2 (different test sets, so compare within each *k*). Caveat: episode ids follow the recording order of the file, which is assumed to be chronological.
"""),
    ("code", SETUP + r"""
table, features, _ = full_table()
sev = table[(table["fog_share"] > 0.5) & (table["severity"] > 0)]
rows = sev.index.to_numpy()
"""),
    ("code", r"""
results, preds = [], {}
for k in [1, 2]:
    calib, test = E.calibration_split(sev, k=k)
    y_te = table.loc[test, "severity"].to_numpy()
    te_df = table.loc[test]
    print(f"k={k}: {te_df['subjectID'].nunique()} participants, {len(calib)} calibration and {len(test)} test windows")
    subj_te = te_df["subjectID"].to_numpy()
    cal_grade = table.loc[calib].groupby("subjectID")["severity"].agg(lambda g: g.mode().iloc[0])
    variants = {"calibration grade": cal_grade.reindex(subj_te).to_numpy()}
    for w in [0, 1, 5]:
        p = np.mean([E.personalized_predict(table, rows, calib, test, features, w, seed=s) for s in SEEDS], axis=0)
        name = "LOSO" if w == 0 else f"personalized w={w}"
        variants[name] = S.GRADES[p.argmax(1)]
        ep = S.episode_predictions(te_df, p)
        results.append({"k": k, "model": name, "level": "episode", **S.severity_metrics(ep["severity"], ep["pred"])})
    for name, pr in variants.items():
        results.append({"k": k, "model": name, "level": "window", **S.severity_metrics(y_te, pr)})
        preds[(k, name)] = (te_df, pr)
results = pd.DataFrame(results)
display(results.pivot_table(index=["k", "model"], columns="level", values=["macro_F1", "QWK"]).round(3))
"""),
    ("code", r"""
boot = []
for k in [1, 2]:
    te_df, base = preds[(k, "LOSO")]
    d0 = te_df.reset_index(drop=True)
    for name in ["personalized w=1", "personalized w=5", "calibration grade"]:
        for metric in ["macro_F1", "QWK"]:
            d, lo, hi, share = S.participant_bootstrap(d0, base, preds[(k, name)][1], metric=metric)
            boot.append({"k": k, "comparison": f"{name} - LOSO", "metric": metric, "difference": d,
                         "ci_low": lo, "ci_high": hi, "P(better)": share})
boot = pd.DataFrame(boot)
display(boot.round(3))

te_df, _ = preds[(1, "LOSO")]
d0 = te_df.reset_index(drop=True)
pp = pd.DataFrame({name: S.per_participant(d0, preds[(1, name)][1], metric="accuracy")
                   for name in ["LOSO", "personalized w=1", "personalized w=5", "calibration grade"]})
pp["test windows"] = d0.groupby("subjectID").size()
display(pp.round(3))
"""),
    ("code", r"""
results.to_csv(RESULTS_DIR / "severity_personalization.csv", index=False)
boot.to_csv(RESULTS_DIR / "severity_personalization_bootstrap.csv", index=False)
print("saved")
"""),
    ("md", "## Interpretation\n\nSee the summary cell below, written after running."),
])

# ---------------------------------------------------------------- 16
write("16_severity_window_length.ipynb", [
    ("md", r"""
# FoG-STAR: window length for severity estimation

The 2-s window was chosen for detection (notebook 02). Severity may need more context: a longer window contains more steps or tremor cycles, but fewer windows fit into short episodes. Windows of **1, 2 and 4 s** (0.5-s step) are rebuilt from the raw data with the same feature extraction and labels (a FoG window has more than half FoG samples; grade = majority grade). The 2-s rebuild reproduces the feature table of notebook 02.

M0 and M1 random forest, LOSO over the FoG participants, three seeds averaged. Window-level scores are not directly comparable between lengths (different windows); the **episode level on the episodes present at every length** is the fair comparison. With 4-s windows the frequency resolution is 0.25 Hz, with 1-s windows 1 Hz, which also changes the freeze-index features.
"""),
    ("code", SETUP + r"""
LENGTHS = [1.0, 2.0, 4.0]
tables = {}
for L in LENGTHS:
    t, feats = E.build_windows(L)
    tables[L] = (t, feats)
    s = t[(t["fog_share"] > 0.5) & (t["severity"] > 0)]
    print(f"{L:.0f} s: {len(t)} windows, {len(s)} FoG windows, {s['episode_id'].nunique()} episodes,",
          s["severity"].map(SEVERITY_NAMES).value_counts().to_dict())
"""),
    ("code", r"""
ep_pred, rows_out = {}, []
for L, (t, feats) in tables.items():
    s = t[(t["fog_share"] > 0.5) & (t["severity"] > 0)]
    r = s.index.to_numpy()
    for cond in ["M0", "M1"]:
        p = np.mean([S.loso_predict(t, r, r, feats, cond, S.make_rf, seed=sd) for sd in SEEDS], axis=0)
        rows_out.append({"window_s": L, "condition": cond, "level": "window",
                         **S.severity_metrics(s["severity"], S.GRADES[p.argmax(1)])})
        ep_pred[(L, cond)] = S.episode_predictions(s, p)
        print(L, cond, "done", flush=True)
common = sorted(set.intersection(*[set(ep_pred[(L, "M0")].index) for L in LENGTHS]))
print(len(common), "episodes present at every window length")
for (L, cond), e in ep_pred.items():
    rows_out.append({"window_s": L, "condition": cond, "level": "episode (all)", **S.severity_metrics(e["severity"], e["pred"])})
    ec = e.loc[common]
    rows_out.append({"window_s": L, "condition": cond, "level": "episode (common)", **S.severity_metrics(ec["severity"], ec["pred"])})
res = pd.DataFrame(rows_out)
display(res.pivot_table(index=["level", "window_s"], columns="condition", values=["macro_F1", "QWK"]).round(3))
"""),
    ("code", r"""
# Participant bootstrap on the common episodes: 4 s and 1 s vs 2 s
ep_df = ep_pred[(2.0, "M0")].loc[common].reset_index()[["subjectID", "severity"]]
boot = []
for cond in ["M0", "M1"]:
    base = ep_pred[(2.0, cond)].loc[common, "pred"].to_numpy()
    for L in [1.0, 4.0]:
        other = ep_pred[(L, cond)].loc[common, "pred"].to_numpy()
        for metric in ["macro_F1", "QWK"]:
            d, lo, hi, share = S.participant_bootstrap(ep_df, base, other, metric=metric)
            boot.append({"condition": cond, "comparison": f"{L:.0f} s - 2 s", "metric": metric, "difference": d,
                         "ci_low": lo, "ci_high": hi, "P(better)": share})
boot = pd.DataFrame(boot)
display(boot.round(3))
res.to_csv(RESULTS_DIR / "severity_window_length.csv", index=False)
boot.to_csv(RESULTS_DIR / "severity_window_length_bootstrap.csv", index=False)
print("saved")
"""),
    ("md", "## Interpretation\n\nSee the summary cell below, written after running."),
])
