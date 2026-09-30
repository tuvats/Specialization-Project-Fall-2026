"""
Activity-dependent healthy-like score, P_H(x, a) = P(healthy-like | x, a), from the IMU/insole
features of the raw WearGait-PD recordings (code/weargait/imu_features.py).

For each activity a (walking at comfortable and fast speed, turning, sit-to-stand, turn-to-sit),
and for all activities combined (features of every activity side by side), the same pipeline as
for the PKMAS walkway metrics (code/weargait/healthy_like_score.py):
  - raw features, or deviations from an age/sex/site-matched healthy reference ("normative")
  - logistic regression and Random Forest, 5-fold CV grouped by participant, repeated 10x
  - P_H = out-of-fold probability of being a control
  - AUC overall and within each site; Spearman correlation of P_H with Hoehn & Yahr, MDS-UPDRS III
    and its gait items (3.10-3.12) within PD

Per participant, an activity's features are the median over the tasks it occurs in (e.g. turns
in SelfPace, HurriedPace, SelfPace_matTURN and TUG).

Usage:
    .venv\\Scripts\\python code\\weargait\\healthy_like_imu.py
Outputs: results/healthy_like/imu_metrics.csv, imu_scores.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import healthy_like_score as hls  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
FEATURES_PATH = PROJECT / "results" / "weargait_imu_features.csv"
OUT_DIR = hls.OUT_DIR

# display name -> (activity label in the feature table, tasks it is taken from)
ACTIVITIES = {
    "Walk, comfortable": ("Walk", ["SelfPace"]),
    "Walk, fast": ("Walk", ["HurriedPace"]),
    "Turn": ("Turn", ["SelfPace", "HurriedPace", "SelfPace_matTURN", "TUG"]),
    "Sit-to-stand": ("SitToStand", ["TUG"]),
    "Turn-to-sit": ("TurnToSit", ["TUG"]),
}
COMBINED = "All activities combined"
# depend on how long a recording is rather than on how the person moves
NOT_FEATURES = {"participant", "group", "task", "activity", "error", "n_segments", "total_duration_s", "n_strides", "n_steps"}
MAX_MISSING = 0.3
VARIANTS = {"raw": None, "normative (age/sex/site)": "normative"}


def load_features() -> pd.DataFrame:
    f = pd.read_csv(FEATURES_PATH)
    return f[f["error"].isna()].drop(columns="error") if "error" in f else f


def activity_table(features: pd.DataFrame, name: str) -> tuple[pd.DataFrame, list[str]]:
    """One row per participant: median of the activity's features over its tasks."""
    label, tasks = ACTIVITIES[name]
    f = features[(features["activity"] == label) & features["task"].isin(tasks)]
    cols = [c for c in f.columns if c not in NOT_FEATURES and f[c].notna().mean() >= 1 - MAX_MISSING]
    table = f.groupby(["participant", "group"], as_index=False)[cols].median()
    return table, cols


def with_covariates(table: pd.DataFrame, name: str) -> pd.DataFrame:
    d = table.merge(hls.clinical_covariates(), on="participant", how="left")
    d["healthy"] = (d["group"] == "control").astype(int)
    d["site"] = hls.site_of(d["participant"])
    d["task"] = name  # the shared helpers group results by "task"
    return d.dropna(subset=["age", "male"]).reset_index(drop=True)


def build_datasets(features: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, list[str]]]:
    datasets, wide, all_cols = {}, None, []
    for name in ACTIVITIES:
        table, cols = activity_table(features, name)
        datasets[name] = (with_covariates(table, name), cols)
        prefixed = table.rename(columns={c: f"{name}: {c}" for c in cols})
        all_cols += [f"{name}: {c}" for c in cols]
        wide = prefixed if wide is None else wide.merge(prefixed, on=["participant", "group"], how="outer")
    datasets[COMBINED] = (with_covariates(wide, COMBINED), all_cols)
    return datasets


def run_all(datasets: dict[str, tuple[pd.DataFrame, list[str]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    keep = ["participant", "task", "group", "healthy", "site", "age", "male", "updrs3", "updrs3_gait", "hoehn_yahr", "dbs"]
    metric_rows, score_rows = [], []
    for name, (d, cols) in datasets.items():
        for variant, normalization in VARIANTS.items():
            for model in hls.MODELS:
                p_h, reps = hls.cross_validated_scores(d, cols, model, normalization)
                metric_rows.append({"activity": name, "variant": variant, "model": model, "n": len(d), "n_features": len(cols),
                                    **{f"{k}_mean": v for k, v in reps.mean().items()},
                                    **{f"{k}_sd": v for k, v in reps.std().items()}})
                if model == "logreg":
                    score_rows.append(d[keep].assign(activity=name, variant=variant, P_H=p_h))
            print(f"  {name:24s} {variant:26s} done", flush=True)
    return pd.DataFrame(metric_rows), pd.concat(score_rows, ignore_index=True)


def summary_table(metrics: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """One row per activity x variant: AUC (logreg, rf), AUC per site and severity correlations (logreg P_H)."""
    rows = []
    for (activity, variant), s in scores.groupby(["activity", "variant"], sort=False):
        m = metrics[(metrics.activity == activity) & (metrics.variant == variant)].set_index("model")
        site = hls.auc_by_site(s).set_index("site")["auc"]
        checks = hls.validate(s).set_index("check")
        row = {"activity": activity, "variant": variant, "n": int(m["n"].iloc[0]),
               "AUC logreg": m.loc["logreg", "auc_mean"], "AUC rf": m.loc["rf", "auc_mean"],
               "AUC JHOC": site.get("JHOC", np.nan), "AUC Seattle": site.get("Seattle", np.nan)}
        for label, key in [("rho H&Y", "Hoehn & Yahr, PD"), ("rho UPDRS-III", "UPDRS-III, PD only"),
                           ("rho gait items", "UPDRS-III gait items, PD only")]:
            hit = checks[checks.index.str.contains(key, regex=False)]
            row[label] = hit["value"].iloc[0] if len(hit) else np.nan
            row[f"p {label[4:]}"] = hit["p"].iloc[0] if len(hit) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = build_datasets(load_features())
    for name, (d, cols) in datasets.items():
        print(f"{name:24s} {len(d):3d} participants ({int(d.healthy.sum())} controls), {len(cols)} features")
    metrics, scores = run_all(datasets)
    metrics.to_csv(OUT_DIR / "imu_metrics.csv", index=False)
    scores.to_csv(OUT_DIR / "imu_scores.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n" + summary_table(metrics, scores).round(3).to_string(index=False))
    print(f"\nSaved {(OUT_DIR / 'imu_metrics.csv').relative_to(PROJECT)} and imu_scores.csv")


if __name__ == "__main__":
    main()
