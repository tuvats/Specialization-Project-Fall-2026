"""
Healthy-like score, P_H = P(healthy-like | x, a), from the WearGait-PD PKMAS walkway gait metrics
(one row per participant x walking task; a = SelfPace or HurriedPace).

For each task:
  X: PKMAS gait parameters - Mean, %CV (variability) and Mean - ASI (left/right asymmetry) of 31
     parameters, plus velocity, cadence and eGVI (94 features), or a small set of 10 key parameters
  y: control (healthy, 1) vs PD (0)
  Models: logistic regression (calibrated probabilities, interpretable) and Random Forest
  Evaluation: stratified 5-fold CV grouped by participant, repeated with 10 shuffles; the
     out-of-fold probability averaged over repeats is each participant's P_H

Healthy reference / confounders (controls at JHOC are ~13 years older than the patients):
  - "normative": each feature is expressed as a z-score relative to what a regression on the
    training-fold healthy controls predicts for a person of the same age, sex and site
    (normative modelling). The classifier then sees only deviations from age/sex/site-matched
    healthy gait.
  - "site": z-score relative to the training-fold controls of the same site (no age/sex).
  - age-matched subset: each PD patient paired 1:1 with the closest-in-age control of the same
    site (caliper 5 years); raw features.
  - baselines: gait + age + sex as features, and age + sex only.

Validation of P_H: AUC within each site; Spearman correlation with MDS-UPDRS III and Hoehn & Yahr
within PD; DBS vs no DBS. Site is inferred from the ID prefix (W* = Seattle VA, else JHOC).

The analysis with plots and discussion is in notebooks/weargait/01_healthy_like_score_pkmas.ipynb.

Usage:
    .venv\\Scripts\\python code\\weargait\\healthy_like_score.py
Outputs: results/healthy_like/pkmas_scores.csv, pkmas_metrics.csv; figures/healthy_like_pkmas.png
"""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_weargait import load_clinical, load_walkway_metrics  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT / "results" / "healthy_like"
FIG_PATH = PROJECT / "figures" / "healthy_like_pkmas.png"

TASKS = ["SelfPace", "HurriedPace"]
STATISTICS = ["Mean", "%CV", "Mean - ASI"]
SINGLE_VALUE_FEATURES = ["Velocity (cm./sec.)", "Cadence (steps/min.)", "Mean eGVI"]
KEY_FEATURES = [
    "Velocity (cm./sec.)", "Stride Length (cm.) | Mean", "Cadence (steps/min.)", "Stride Width (cm.) | Mean",
    "Total D. Support % | Mean", "Stride Time (sec.) | %CV", "Stride Length (cm.) | %CV",
    "Step Length (cm.) | Mean - ASI", "Stance Time (sec.) | Mean - ASI", "Mean eGVI",
]
GAIT_ITEMS = ["MDSUPDRS_3-10", "MDSUPDRS_3-11", "MDSUPDRS_3-12"]
MAX_MISSING = 0.3
N_REPEATS, N_FOLDS = 10, 5
MATCH_CALIPER_YEARS = 5

MODELS = {
    "logreg": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                    LogisticRegression(C=0.1, max_iter=5000)),
    "rf": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                RandomForestClassifier(n_estimators=500, min_samples_leaf=3, random_state=0, n_jobs=-1)),
}


def clinical_covariates() -> pd.DataFrame:
    c = load_clinical()
    age = pd.to_numeric(c["Age (years)"], errors="coerce").fillna(pd.to_numeric(c["Age"], errors="coerce"))
    part3 = c[[col for col in c.columns if re.match(r"MDSUPDRS_3", col)]].apply(pd.to_numeric, errors="coerce")
    return pd.DataFrame({
        "participant": c["participant"],
        "age": age,
        "male": (c["Sex"].str.strip() == "Male").astype(float),
        "updrs3": part3.sum(axis=1, min_count=part3.shape[1]),  # NaN unless all items are present
        # gait-related items: 3.10 gait, 3.11 freezing of gait, 3.12 postural stability (0-12)
        "updrs3_gait": part3[GAIT_ITEMS].sum(axis=1, min_count=len(GAIT_ITEMS)),
        "hoehn_yahr": pd.to_numeric(c["Modified Hoehn & Yahr Score"], errors="coerce"),
        "dbs": c["DBS?"].str.strip().map({"Yes": 1.0, "No": 0.0}),
    })


def site_of(participant: pd.Series) -> pd.Series:
    return pd.Series(np.where(participant.str.startswith("W"), "Seattle", "JHOC"), index=participant.index)


def build_dataset() -> tuple[pd.DataFrame, list[str]]:
    """PKMAS rows for the walking tasks with clinical covariates.

    IDs with a "_2" suffix (repeat recordings, e.g. NLS146_2) are merged into the base ID and only the
    first row per participant x task is kept; participants without age/sex in the clinical tables
    (4 in PKMAS) are dropped so that every variant is evaluated on the same people.
    """
    m = load_walkway_metrics()
    m = m[m["task"].isin(TASKS)].copy()
    m["participant"] = m["participant"].str.replace(r"_\d+$", "", regex=True)
    m = m.drop_duplicates(["participant", "task"], keep="first")
    m["healthy"] = (m["group"] == "Control").astype(int)
    m["site"] = site_of(m["participant"])
    gait = [c for c in m.columns if " | " in c and c.split(" | ")[1] in STATISTICS] + SINGLE_VALUE_FEATURES
    gait = [c for c in gait if m[c].isna().mean() <= MAX_MISSING]
    m = m.merge(clinical_covariates(), on="participant", how="left")
    return m.dropna(subset=["age", "male"]).reset_index(drop=True), gait


def covariates(df: pd.DataFrame) -> np.ndarray:
    """Design matrix of the normative model: intercept, age, sex, site."""
    return np.column_stack([np.ones(len(df)), df["age"], df["male"], (df["site"] == "Seattle").astype(float)])


def normative_z(X_train: np.ndarray, X_test: np.ndarray, C_train: np.ndarray, C_test: np.ndarray,
                healthy_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deviation of each feature from its age/sex/site-expected healthy value, in control-SD units.

    For every feature a linear regression feature ~ age + sex + site is fitted on the training
    healthy controls; z = (value - predicted) / residual SD of the controls.
    """
    Z_train, Z_test = np.full_like(X_train, np.nan), np.full_like(X_test, np.nan)
    controls = healthy_train == 1
    for j in range(X_train.shape[1]):
        ok = controls & ~np.isnan(X_train[:, j])
        beta, *_ = np.linalg.lstsq(C_train[ok], X_train[ok, j], rcond=None)
        resid = X_train[ok, j] - C_train[ok] @ beta
        sd = np.sqrt(resid @ resid / max(ok.sum() - C_train.shape[1], 1)) or 1.0
        Z_train[:, j] = (X_train[:, j] - C_train @ beta) / sd
        Z_test[:, j] = (X_test[:, j] - C_test @ beta) / sd
    return Z_train, Z_test


def normalize_to_site_controls(X_train: np.ndarray, X_test: np.ndarray, site_train: np.ndarray,
                               site_test: np.ndarray, healthy_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """z-score each feature against the training-fold healthy controls of the same site."""
    X_train, X_test = X_train.copy(), X_test.copy()
    for site in np.unique(site_train):
        ref = X_train[(site_train == site) & (healthy_train == 1)]
        mu, sd = np.nanmean(ref, axis=0), np.nanstd(ref, axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        X_train[site_train == site] = (X_train[site_train == site] - mu) / sd
        X_test[site_test == site] = (X_test[site_test == site] - mu) / sd
    return X_train, X_test


def transform(df_train: pd.DataFrame, df_test: pd.DataFrame, features: list[str],
              normalization: str | None) -> tuple[np.ndarray, np.ndarray]:
    X_train, X_test = df_train[features].to_numpy(float), df_test[features].to_numpy(float)
    y_train = df_train["healthy"].to_numpy()
    if normalization == "normative":
        return normative_z(X_train, X_test, covariates(df_train), covariates(df_test), y_train)
    if normalization == "site":
        return normalize_to_site_controls(X_train, X_test, df_train["site"].to_numpy(), df_test["site"].to_numpy(), y_train)
    return X_train, X_test


def cross_validated_scores(df: pd.DataFrame, features: list[str], model: str,
                           normalization: str | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """Out-of-fold P(healthy) averaged over repeats, plus per-repeat metrics."""
    y, groups = df["healthy"].to_numpy(), df["participant"].to_numpy()
    oof = np.zeros((N_REPEATS, len(df)))
    rows = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=rep)
        for train, test in cv.split(df, y, groups):
            X_train, X_test = transform(df.iloc[train], df.iloc[test], features, normalization)
            clf = MODELS[model]()
            clf.fit(X_train, y[train])
            oof[rep, test] = clf.predict_proba(X_test)[:, 1]
        rows.append({"auc": roc_auc_score(y, oof[rep]),
                     "balanced_acc": balanced_accuracy_score(y, oof[rep] > 0.5),
                     "brier": brier_score_loss(y, oof[rep])})
    return oof.mean(axis=0), pd.DataFrame(rows)


def age_matched_subset(df: pd.DataFrame, caliper: float = MATCH_CALIPER_YEARS) -> pd.DataFrame:
    """1:1 matching within site: each PD patient (oldest first) gets the unused control closest in age,
    if within the caliper. Returns all task rows of the matched participants."""
    people = df.drop_duplicates("participant")
    keep = []
    for _, site_people in people.groupby("site"):
        controls = site_people[site_people.healthy == 1].set_index("participant")["age"].to_dict()
        for pid, age in site_people[site_people.healthy == 0].sort_values("age", ascending=False)[["participant", "age"]].values:
            if not controls:
                break
            best = min(controls, key=lambda c: abs(controls[c] - age))
            if abs(controls[best] - age) <= caliper:
                keep += [pid, best]
                del controls[best]
    return df[df["participant"].isin(keep)].reset_index(drop=True)


def variants(gait: list[str]) -> dict[str, tuple[list[str], str | None, bool]]:
    """name -> (features, normalization, age-matched subset)"""
    return {
        "gait": (gait, None, False),
        "gait + age + sex": (gait + ["age", "male"], None, False),
        "age + sex only": (["age", "male"], None, False),
        "gait, site-normalized": (gait, "site", False),
        "gait, normative (age/sex/site)": (gait, "normative", False),
        "key gait": (KEY_FEATURES, None, False),
        "key gait, normative (age/sex/site)": (KEY_FEATURES, "normative", False),
        "gait, age-matched subset": (gait, None, True),
        "key gait, age-matched subset": (KEY_FEATURES, None, True),
    }


def run_all(df: pd.DataFrame, gait: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics for every task x variant x model, and out-of-fold P_H (logistic regression) per row."""
    keep = ["participant", "task", "group", "healthy", "site", "age", "male", "updrs3", "updrs3_gait", "hoehn_yahr", "dbs"]
    metric_rows, score_rows = [], []
    for task in TASKS:
        task_df = df[df.task == task].reset_index(drop=True)
        matched_df = age_matched_subset(task_df)
        for name, (features, normalization, matched) in variants(gait).items():
            d = matched_df if matched else task_df
            for model in MODELS:
                p_h, reps = cross_validated_scores(d, features, model, normalization)
                metric_rows.append({"task": task, "features": name, "model": model, "n": len(d),
                                    **{f"{k}_mean": v for k, v in reps.mean().items()},
                                    **{f"{k}_sd": v for k, v in reps.std().items()}})
                if model == "logreg":
                    score_rows.append(d[keep].assign(variant=name, P_H=p_h))
    return pd.DataFrame(metric_rows), pd.concat(score_rows, ignore_index=True)


def auc_by_site(scores: pd.DataFrame) -> pd.DataFrame:
    """AUC of P_H computed separately within each site (and task)."""
    rows = [{"task": task, "site": site, "n": len(d), "auc": roc_auc_score(d["healthy"], d["P_H"])}
            for (task, site), d in scores.groupby(["task", "site"]) if d["healthy"].nunique() == 2]
    return pd.DataFrame(rows)


def top_coefficients(df: pd.DataFrame, features: list[str], n: int = 10, normalization: str | None = None) -> pd.Series:
    X, _ = transform(df, df.iloc[:0], features, normalization)
    clf = MODELS["logreg"]().fit(X, df["healthy"].to_numpy())
    coef = pd.Series(clf[-1].coef_[0], index=features)
    return coef.reindex(coef.abs().sort_values(ascending=False).index)[:n]


def validate(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task, s in scores.groupby("task"):
        pd_rows = s[s.healthy == 0]
        for label, sub, col in [("UPDRS-III, all", s, "updrs3"), ("UPDRS-III, PD only", pd_rows, "updrs3"),
                                ("UPDRS-III gait items, PD only", pd_rows, "updrs3_gait"),
                                ("Hoehn & Yahr, PD", pd_rows, "hoehn_yahr")]:
            if col not in sub:
                continue
            ok = sub[[col, "P_H"]].dropna()
            rho, p = spearmanr(ok[col], ok["P_H"])
            rows.append({"task": task, "check": f"Spearman P_H vs {label}", "n": len(ok), "value": rho, "p": p})
        dbs, no_dbs = pd_rows.loc[pd_rows.dbs == 1, "P_H"], pd_rows.loc[pd_rows.dbs == 0, "P_H"]
        if len(dbs) and len(no_dbs):
            _, p = mannwhitneyu(dbs, no_dbs)
            rows.append({"task": task, "check": f"median P_H PD with DBS (n={len(dbs)}) minus without (n={len(no_dbs)})",
                         "n": len(dbs) + len(no_dbs), "value": dbs.median() - no_dbs.median(), "p": p})
    return pd.DataFrame(rows)


def plot(scores: pd.DataFrame, metrics: pd.DataFrame, coef: pd.Series, title: str) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    colors = {1: "#2ca02c", 0: "#d62728"}
    s = scores[scores.task == "SelfPace"]
    for h, name in [(1, "Control"), (0, "PD")]:
        ax[0, 0].hist(s.loc[s.healthy == h, "P_H"], bins=np.linspace(0, 1, 21), alpha=0.6, color=colors[h], label=name)
    ax[0, 0].set(title=f"P_H, SelfPace ({title})", xlabel="P_H = P(healthy-like | gait)", ylabel="participants")
    ax[0, 0].legend()
    for h, name in [(1, "Control"), (0, "PD")]:
        sub = s[s.healthy == h]
        ax[0, 1].scatter(sub["updrs3"], sub["P_H"], color=colors[h], alpha=0.7, label=name)
    ax[0, 1].set(title="P_H vs clinical severity, SelfPace", xlabel="MDS-UPDRS III total", ylabel="P_H")
    ax[0, 1].legend()
    metrics.pivot_table(index="features", columns=["task", "model"], values="auc_mean").plot.barh(ax=ax[1, 0])
    ax[1, 0].axvline(0.5, color="0.5", ls="--")
    ax[1, 0].set(title="ROC AUC (grouped 5-fold CV x 10)", xlabel="AUC", xlim=(0.4, 1))
    ax[1, 0].legend(fontsize=7)
    coef[::-1].plot.barh(ax=ax[1, 1], color=["#2ca02c" if v > 0 else "#d62728" for v in coef[::-1]])
    ax[1, 1].set(title=f"Logistic-regression coefficients, SelfPace ({title})\n(+ = more healthy-like)",
                 xlabel="standardized coefficient")
    fig.tight_layout()
    FIG_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(FIG_PATH, dpi=130)


def main() -> None:
    plt.switch_backend("Agg")  # script: save figures only (not at import, so notebooks keep inline plots)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, gait = build_dataset()
    print(f"{len(df)} rows ({df.participant.nunique()} participants), {len(gait)} gait features")
    metrics, scores = run_all(df, gait)
    metrics.to_csv(OUT_DIR / "pkmas_metrics.csv", index=False)
    scores.to_csv(OUT_DIR / "pkmas_scores.csv", index=False)

    print("\nClassification (mean +- sd over 10 repeats of grouped 5-fold CV):")
    for _, r in metrics.iterrows():
        print(f"  {r.task:12s} {r.features:36s} {r.model:7s} n={r.n:3d} AUC {r.auc_mean:.3f}+-{r.auc_sd:.3f}  "
              f"bal.acc {r.balanced_acc_mean:.3f}  Brier {r.brier_mean:.3f}")
    for name in ["gait", "gait, normative (age/sex/site)", "key gait, normative (age/sex/site)", "gait, age-matched subset"]:
        s = scores[scores.variant == name]
        print(f"\n[{name}] AUC within each site:\n{auc_by_site(s).round(3).to_string(index=False)}")
        print(f"[{name}] validation of P_H:\n{validate(s).round(3).to_string(index=False)}")
    main_variant = "key gait, normative (age/sex/site)"
    coef = top_coefficients(df[df.task == "SelfPace"], KEY_FEATURES, normalization="normative")
    plot(scores[scores.variant == main_variant], metrics, coef, main_variant)
    print(f"\nSaved {OUT_DIR.relative_to(PROJECT)} and {FIG_PATH.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
