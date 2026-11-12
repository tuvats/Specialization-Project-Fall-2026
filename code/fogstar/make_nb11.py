"""Generate notebooks/FoG-STAR/11_severity_within_participant.ipynb (run once; then edit the notebook)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# FoG-STAR: severity within vs between participants

**Question:** is severity estimation weak because the freeze grades are hard to tell apart in the signal, or because the model has to generalize to *new people*?

Notebook 07 uses leave-one-subject-out (LOSO): the model never sees any data of the person it grades. Here the same models are also evaluated **within participants**: folds are built over *episodes* (`StratifiedGroupKFold(5)`, grouped by episode), so each person's other episodes can be in the training data, but no episode is split between training and test. Overlapping windows of the same episode therefore never leak.

How to read the comparison:
- **Within ≫ LOSO:** the signal does carry grade information, but it is person-specific. The bottleneck is generalizing to new people (few participants, grades clustered per person).
- **Within ≈ LOSO:** the grades are hard to separate even for a known person (signal, features or labels are the limit).

A **participant-majority baseline** predicts each person's most common grade among their training episodes. It shows how much of any within-participant gain is just "knowing which grade this person usually has" rather than recognizing the grade from the movement.

Both settings use the random forest from notebook 07 with 3 seeds. For M2, the within setting uses activity predictions from a classifier that never saw the window's participant (`activity_oof.csv`), so activity inputs carry no participant-specific leakage either.
""")

code(r"""
import sys, warnings
sys.path.insert(0, "../../code/fogstar")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold

from data import full_table, SEVERITY_NAMES, RESULTS_DIR
import severity as S

table, features, _ = full_table()
sev = table[(table["fog_share"] > 0.5) & (table["severity"] > 0)]
sev_rows = sev.index.to_numpy()
y = sev["severity"].to_numpy()
act_probs = S.predicted_activity_by_subject(table, features, sev_rows)
oof = pd.read_csv(RESULTS_DIR / "activity_oof.csv")
assert (oof[["subjectID", "t_start"]].to_numpy() == table[["subjectID", "t_start"]].to_numpy()).all()
act_frame = oof.set_index(table.index)[[f"pact_{a}" for a in S.ACTIVITIES]]
SEEDS = [0, 1, 2]
CONDITIONS = ["M0", "M1", "M2"]
""")

md(r"""
## 1. How many participants can benefit at all?

A within-participant model can only learn something person-specific about *grades* if the person shows more than one grade. Participants with a single grade are trivially predictable once their other episodes are in training.
""")

code(r"""
per_person = sev.groupby("subjectID").agg(windows=("severity", "size"), episodes=("episode_id", "nunique"),
                                          grades=("severity", "nunique"))
per_person["grades present"] = sev.groupby("subjectID")["severity"].apply(
    lambda s: ", ".join(SEVERITY_NAMES[g] for g in sorted(s.unique())))
display(per_person)
print("Participants with more than one grade:", (per_person["grades"] > 1).sum(), "of", len(per_person))
""")

md(r"""
## 2. LOSO vs within-participant
""")

code(r"""
def participant_majority(fold_of):
    # Each person's most common grade in their own training episodes (global majority if none)
    pred = np.zeros(len(y), dtype=int)
    subj = sev["subjectID"].to_numpy()
    for k in np.unique(fold_of):
        tr, te = fold_of != k, fold_of == k
        global_major = pd.Series(y[tr]).mode().iloc[0]
        for s in np.unique(subj[te]):
            own = y[tr & (subj == s)]
            pred[te & (subj == s)] = pd.Series(own).mode().iloc[0] if len(own) else global_major
    return pred

rows, proba = [], {}
for seed in SEEDS:
    for cond in CONDITIONS:
        p_loso = S.loso_predict(table, sev_rows, sev_rows, features, cond, S.make_rf,
                                activity_probs=act_probs if cond == "M2" else None, seed=seed)
        p_within, fold_of = S.episode_cv_predict(table, sev_rows, features, cond, S.make_rf,
                                                 act_frame=act_frame if cond == "M2" else None, seed=seed)
        for setting, p in {"LOSO": p_loso, "within": p_within}.items():
            proba.setdefault((setting, cond), []).append(p)
            pred = S.GRADES[p.argmax(1)]
            ep = S.episode_predictions(sev, p)
            rows.append({"setting": setting, "condition": cond, "seed": seed, "level": "window",
                         **S.severity_metrics(y, pred)})
            rows.append({"setting": setting, "condition": cond, "seed": seed, "level": "episode",
                         **S.severity_metrics(ep["severity"], ep["pred"])})
    rows.append({"setting": "within", "condition": "participant majority", "seed": seed, "level": "window",
                 **S.severity_metrics(y, participant_majority(fold_of))})
    print("seed", seed, "done", flush=True)
runs = pd.DataFrame(rows)
display(runs.groupby(["level", "setting", "condition"])[["macro_F1", "QWK", "balanced_acc", "MAE"]]
        .agg(["mean", "std"]).round(3))
""")

md(r"""
## 3. Which grades become easier?

Recall per grade (share of windows of that grade predicted correctly), from the seed-averaged probabilities.
""")

code(r"""
mean_proba = {k: np.mean(v, axis=0) for k, v in proba.items()}
pred = {k: S.GRADES[p.argmax(1)] for k, p in mean_proba.items()}
recall = pd.DataFrame({f"{s} {c}": [(pred[(s, c)][y == g] == g).mean() for g in S.GRADES]
                       for s in ["LOSO", "within"] for c in CONDITIONS},
                      index=[SEVERITY_NAMES[g] for g in S.GRADES]).T
display(recall.round(3))

from sklearn.metrics import ConfusionMatrixDisplay
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, s in zip(axes, ["LOSO", "within"]):
    ConfusionMatrixDisplay.from_predictions(pd.Series(y).map(SEVERITY_NAMES), pd.Series(pred[(s, "M0")]).map(SEVERITY_NAMES),
                                            labels=list(SEVERITY_NAMES.values()), normalize="true",
                                            values_format=".2f", ax=ax, colorbar=False)
    ax.set_title(f"{s}, M0")
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. Per participant

Accuracy per person, LOSO vs within (M0). Participants with a single grade should become nearly perfect within; the informative group is the one with several grades.
""")

code(r"""
sev_df = sev.reset_index(drop=True)
pp = pd.DataFrame({s: S.per_participant(sev_df, pred[(s, "M0")], metric="accuracy") for s in ["LOSO", "within"]})
pp = pp.join(per_person[["windows", "grades"]])
pp["gain"] = pp["within"] - pp["LOSO"]
display(pp.round(3))
display(pp.groupby(pp["grades"] > 1)[["LOSO", "within", "gain"]].mean().rename(index={False: "one grade", True: "several grades"}).round(3))

# Macro-F1 restricted to participants with several grades
multi = sev["subjectID"].isin(per_person.index[per_person["grades"] > 1]).to_numpy()
for s in ["LOSO", "within"]:
    print(s, "M0, participants with several grades:",
          {k: round(v, 3) for k, v in S.severity_metrics(y[multi], pred[(s, "M0")][multi]).items() if k in ("macro_F1", "QWK")})
""")

code(r"""
runs.to_csv(RESULTS_DIR / "severity_within_vs_loso.csv", index=False)
print("saved")
""")

md(r"""
## 5. Interpretation

See the summary cell below, written after running.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "specialization-project-2026", "language": "python",
                   "name": "specialization-project-2026"}})
path = Path(__file__).resolve().parents[2] / "notebooks" / "FoG-STAR" / "11_severity_within_participant.ipynb"
nbf.write(nb, path)
print("wrote", path)
