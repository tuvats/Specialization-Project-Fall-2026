"""Generate notebooks 08 (CNN detection ablations) and 09 (augmentation for detection).

The heavy training runs in ``cnn_experiments.py``; these notebooks only read
the saved out-of-fold probabilities and report them.
"""
from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parents[2] / "notebooks" / "FoG-STAR"
META = {"kernelspec": {"display_name": "specialization-project-2026", "language": "python", "name": "specialization-project-2026"}}

SETUP = r"""
import sys, warnings
sys.path.insert(0, "../../code/fogstar")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from data import detection_dataset, RESULTS_DIR, SEVERITY_NAMES
from detection import detection_metrics, baseline_detection_oof
import cnn_experiments as E

data, features, _, splits = detection_dataset()
y = data["y"].to_numpy()
base = baseline_detection_oof()          # RF / SVM out-of-fold probabilities (notebook 06 setup)
fold_of = np.zeros(len(y), int)
for k, (_, test) in enumerate(splits, start=1):
    fold_of[test] = k

def sens_at_spec(truth, p, spec=0.90):
    fpr, tpr, _ = roc_curve(truth, p)
    return tpr[np.searchsorted(fpr, 1 - spec, side="right") - 1]

def row(name, p, seed=0):
    m = detection_metrics(y, p)
    folds = [roc_auc_score(y[fold_of == k], p[fold_of == k]) for k in range(1, 6)]
    return {"model": name, "seed": seed, "AUC": m["ROC_AUC"], "AP": m["average_precision"],
            "F1@0.5": m["F1"], "sens@0.5": m["sensitivity"], "spec@0.5": m["specificity"],
            "sens@spec0.90": sens_at_spec(y, p), "fold_mean_AUC": np.mean(folds), "fold_std_AUC": np.std(folds)}
"""


def build(cells):
    return nbf.v4.new_notebook(cells=cells, metadata=META)


md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

nb08 = build([
    md(r"""# FoG-STAR: improving the 1D CNN for FoG detection

In notebook 06, the RBF-SVM on hand-crafted features (pooled AUC 0.884) beat the 1D CNN on raw windows (AUC 0.741; 0.809 after Bayesian tuning). This notebook tests *why*, by changing one aspect of the CNN at a time on the **same windows, labels and five participant folds**:

| Stage | Variants | Question |
|---|---|---|
| A0 | Notebook 06 CNN | Reproduction |
| A1–A2 | Epochs = median over all 4 inner folds (A1) or ensemble of the 4 inner-fold models with best weights restored (A2); learning-rate halving on plateaus | Was the single inner split (1–17 epochs) the problem? |
| A3–A4 | Training-set channel standardization (A3) or per-window z-score + window mean/log-std channels (A4) | Per-window z-scoring removes amplitude, which separates akinesia/standing from walking |
| A5–A8 | 3-block CNN with BatchNorm and global average pooling (*deep*) or a lightweight 2-block CNN (*light*) | Capacity / regularization |
| B1–B4 | Best stage-1 variant + magnitude channels, ankles only, back only, or hybrid (CNN + 97 features) | Inputs |

The best variant, chosen by fold-mean AUC, is rerun with three seeds. **Caveat:** variants are compared and selected on the same outer folds, so the best variant's score is slightly optimistic. Treat stage comparisons as exploratory and confirm conclusions with the seed spread.

Training runs in the background: `python cnn_experiments.py stage1 stage2 seeds augment` from `code/fogstar`, about 3 h on CPU. This notebook only reads `results/fogstar/cnn/`."""),
    code(SETUP),
    md("## 1. All variants (pooled out-of-fold metrics)\n\n`sens@spec0.90` is a threshold-free operating point: sensitivity when 90% of non-FoG windows are rejected. It allows comparison without tuning a threshold on test participants."),
    code(r"""
rows = [row("RF (features)", base["p_rf"].to_numpy()), row("RBF-SVM (features)", base["p_svm"].to_numpy())]
results = {}
for path in sorted(E.OUT.glob("*__s*.csv")):
    if path.stem.endswith("_folds"):
        continue
    name, seed = path.stem.rsplit("__s", 1)
    r = pd.read_csv(path)
    assert (r["y"].to_numpy() == y).all()
    results[(name, int(seed))] = r["p"].to_numpy()
    rows.append(row(name, r["p"].to_numpy(), int(seed)))
table = pd.DataFrame(rows)
minutes = {}
for path in E.OUT.glob("*_folds.csv"):
    f = pd.read_csv(path); minutes[(f.variant[0], f.seed[0])] = f.seconds.sum() / 60
table["train_min"] = [minutes.get((m, s), np.nan) for m, s in zip(table.model, table.seed)]
display(table[table.seed == 0].sort_values("fold_mean_AUC", ascending=False).round(3))
"""),
    md("## 2. Seed variation for the best CNN\n\nNeural networks vary between random initializations. A difference smaller than the spread across seeds should not be interpreted."),
    code(r"""
multi = table[table.model.duplicated(keep=False) & ~table.model.str.startswith(("RF", "RBF"))]
agg = multi.groupby("model")[["AUC", "AP", "F1@0.5", "sens@spec0.90", "fold_mean_AUC"]].agg(["mean", "std", "count"])
display(agg.round(3))
best = (E.OUT / "best_cnn.txt").read_text().strip() if (E.OUT / "best_cnn.txt").exists() else None
print("Best CNN variant:", best)
"""),
    md("## 3. Per-fold AUC\n\nFolds differ a lot: fold 5 has only 52 FoG windows. A variant that wins on pooled AUC but loses in most folds is not robust."),
    code(r"""
show = ["A0_baseline_nb06"] + ([best] if best else [])
fold_auc = {"RBF-SVM": base["p_svm"].to_numpy(), "RF": base["p_rf"].to_numpy()}
fold_auc.update({n: results[(n, 0)] for n in show if (n, 0) in results})
display(pd.DataFrame({n: [roc_auc_score(y[fold_of == k], p[fold_of == k]) for k in range(1, 6)]
                      for n, p in fold_auc.items()}, index=pd.Index(range(1, 6), name="fold")).round(3))
"""),
    md("## 4. Best CNN versus SVM: activities, grades and a simple ensemble\n\nThe ensemble averages the SVM probability with the seed-averaged CNN probability. Neither model has seen the test participants, so averaging needs no extra fitting."),
    code(r"""
if best:
    p_cnn = np.mean([p for (n, s), p in results.items() if n == best], axis=0)
    p_ens = (p_cnn + base["p_svm"].to_numpy()) / 2
    display(pd.DataFrame([row("RBF-SVM", base["p_svm"].to_numpy()), row(f"{best} (seed mean)", p_cnn),
                          row("SVM + CNN average", p_ens)]).round(3))
    pd.DataFrame({"recording": data.recording, "subjectID": data.subjectID, "t_start": data.t_start,
                  "y": y, "p": p_cnn}).to_csv(RESULTS_DIR / "detection_oof_cnn_best.csv", index=False)
    rows = []
    for name, p in {"RBF-SVM": base["p_svm"].to_numpy(), "best CNN": p_cnn, "ensemble": p_ens}.items():
        d = data.assign(p=p, pred=(p >= 0.5).astype(int))
        for act, sub in d[d.purity >= 0.7].groupby("activity_name"):
            if sub.y.nunique() == 2:
                rows.append({"model": name, "group": f"AUC within {act}", "value": roc_auc_score(sub.y, sub.p)})
        for g, sub in d[d.y == 1].groupby("severity"):
            rows.append({"model": name, "group": f"sensitivity@0.5 {SEVERITY_NAMES[g]}", "value": sub.pred.mean()})
    display(pd.DataFrame(rows).pivot(index="group", columns="model", values="value").round(3))
"""),
    code(r"""
fig, ax = plt.subplots(figsize=(6, 5))
curves = {"RBF-SVM": base["p_svm"].to_numpy(), "CNN nb06 (A0)": results.get(("A0_baseline_nb06", 0))}
if best:
    curves[f"best CNN ({best})"] = p_cnn; curves["SVM + CNN"] = p_ens
for n, p in curves.items():
    if p is not None:
        fpr, tpr, _ = roc_curve(y, p); ax.plot(fpr, tpr, label=f"{n} ({roc_auc_score(y, p):.3f})")
ax.plot([0, 1], [0, 1], "k--", alpha=.4); ax.set(xlabel="False positive rate", ylabel="Sensitivity"); ax.legend()
plt.tight_layout(); plt.show()
"""),
    md("## 5. Interpretation\n\nSee the summary written after the run (bottom cell). Points to check: which single change gave the largest gain, whether that gain exceeds the seed spread, and whether the CNN adds information beyond the SVM (ensemble > SVM)."),
])

nb09 = build([
    md(r"""# FoG-STAR: data augmentation for FoG detection

Notebook 05 found no gain from augmentation for *activity* classification. This notebook tests the same and additional augmentations for **FoG detection**:
- rotation ±5° and ±15°
- jitter
- per-sensor scaling (σ = 0.1)
- magnitude warp
- mild time warp: σ = 0.05, so local speed stays within about ±10%. Stronger warps would shift the 3–8 Hz freeze band that the freeze index relies on.

**Design (no leakage):** augmented copies are created from *training* windows only, inside each outer participant fold, and their features are recomputed with `extract_features`. Test windows always keep their original features. Each augmentation is applied to:
- **FoG windows only** (a minority-class generator, about +2,100 windows), or
- **all windows** (doubles the training set)

Each run is repeated with three seeds.

**Resampling on features (SVM):** random oversampling and SMOTE inside an imblearn pipeline, against a **control** with the same imputation and scaling (class-weighted SVM). This answers the open caveat in notebook 05.

**CNN:** the best variant from notebook 08 is trained with random augmentation on every batch, applied with probability 0.5 per window and augmentation.

Training runs in `cnn_experiments.py` (`svm_augment` and `augment` stages). This notebook only reads `results/fogstar/augmentation/` and `results/fogstar/cnn/`."""),
    code(SETUP),
    md("## 1. Raw-signal augmentation for RF and SVM\n\nΔ is the change from the unaugmented model (seed 0 baseline; RF and SVM are deterministic given the data), averaged over three augmentation seeds."),
    code(r"""
AUG = RESULTS_DIR / "augmentation"
rows = []
for path in sorted(AUG.glob("*.csv")):
    model, aug, target, seed = path.stem.split("__")
    r = pd.read_csv(path); assert (r["y"].to_numpy() == y).all()
    rows.append({"model": model, "augmentation": aug, "target": target, **row(model, r.p.to_numpy(), int(seed[1:]))})
aug = pd.DataFrame(rows).drop(columns="seed")
metrics = ["AUC", "AP", "F1@0.5", "sens@spec0.90", "fold_mean_AUC"]
reference = aug[aug.augmentation == "none"].set_index("model")[metrics]
raw = aug[aug.target.isin(["fog", "all"])]
summary = raw.groupby(["model", "augmentation", "target"])[metrics].agg(["mean", "std"])
delta = raw.groupby(["model", "augmentation", "target"])[metrics].mean()
delta = delta - reference.loc[delta.index.get_level_values("model")].to_numpy()
display(reference.round(3))
display(delta.round(3).style.background_gradient(cmap="RdBu", vmin=-0.03, vmax=0.03, axis=None))
"""),
    md("### Consistency across folds\n\nA gain is only convincing if most folds improve. Fold 5 has only 52 FoG windows."),
    code(r"""
def fold_aucs(p):
    return [roc_auc_score(y[fold_of == k], p[fold_of == k]) for k in range(1, 6)]
ref_folds = {m: fold_aucs(pd.read_csv(AUG / f"{m}__none__none__s0.csv").p.to_numpy()) for m in ["svm", "rf"]}
rows = []
for (model, a, t), _ in delta.iterrows():
    ps = [pd.read_csv(p).p.to_numpy() for p in AUG.glob(f"{model}__{a}__{t}__s*.csv")]
    diff = np.array(fold_aucs(np.mean(ps, axis=0))) - np.array(ref_folds[model])
    rows.append({"model": model, "augmentation": a, "target": t, "folds_improved": int((diff > 0).sum()),
                 **{f"dAUC_fold{k}": d for k, d in enumerate(diff, start=1)}})
display(pd.DataFrame(rows).round(3))
"""),
    md("## 2. Feature-level resampling for the SVM\n\nThe control uses the same imputation and standardization with class weights and no resampling. ROS and SMOTE balance the classes instead of weighting them."),
    code(r"""
display(aug[aug.target == "resample"].groupby("augmentation")[metrics].agg(["mean", "std"]).round(3))
"""),
    md("## 3. Augmentation for the CNN\n\nCompared with the same CNN variant without augmentation, both with three seeds."),
    code(r"""
best = (E.OUT / "best_cnn.txt").read_text().strip() if (E.OUT / "best_cnn.txt").exists() else None
rows = []
for path in sorted(E.OUT.glob("*__s*.csv")):
    if path.stem.endswith("_folds"):
        continue
    name, seed = path.stem.rsplit("__s", 1)
    if best and (name == best or name.startswith(f"C_{best}_aug-")):
        label = "none" if name == best else name.split("_aug-")[1]
        rows.append({"augmentation": label, **row(name, pd.read_csv(path).p.to_numpy(), int(seed))})
if rows:
    cnn_aug = pd.DataFrame(rows)
    out = cnn_aug.groupby("augmentation")[metrics].agg(["mean", "std", "count"])
    display(out.round(3))
else:
    print("CNN augmentation runs not finished yet.")
"""),
    md("## 4. Interpretation\n\nSee the summary written after the run (bottom cell). Look for a consistent sign across seeds *and* folds, not just a higher pooled number. Also compare FoG-only with all-window augmentation: if only FoG-only helps, the gain probably comes from rebalancing rather than from new variation."),
])

for name, nb in {"08_cnn_detection.ipynb": nb08, "09_detection_augmentation.ipynb": nb09}.items():
    nbf.write(nb, NB_DIR / name)
    print("wrote", NB_DIR / name)
