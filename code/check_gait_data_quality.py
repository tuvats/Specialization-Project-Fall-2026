"""
Data-quality checks on the tidy gait-cycle table from load_gait_kinematics.py:
missing values, per-feature outliers, and class/participant balance - run
before any scaling or modeling decisions.
"""

import pandas as pd

from load_gait_kinematics import load_all_gait_cycles

META_COLUMNS = {
    "group", "participant", "side", "session", "cycle_index",
    "jour_enregistrement", "heure_enregistrement", "programm_DBS", "medication", "DBS_medication",
    "repetition", "timepoint",  # P4-only label columns
}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLUMNS]


def check_missing(df: pd.DataFrame, features: list[str]) -> None:
    n_missing_rows = df[features].isna().any(axis=1).sum()
    print(f"\nRows with >=1 missing feature: {n_missing_rows} / {len(df)}")
    per_feature = df[features].isna().sum()
    per_feature = per_feature[per_feature > 0]
    if len(per_feature):
        print("Features with missing values:")
        print(per_feature.sort_values(ascending=False))
    else:
        print("No missing values in any feature column.")


def check_outliers(df: pd.DataFrame, features: list[str], threshold: float = 4.0) -> None:
    # z-score computed per participant, matching the authors' own outlier removal (run per-patient dataset in visualization_PCA.py).
    z = df.groupby("participant")[features].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    is_outlier_row = (z.abs() > threshold).any(axis=1)
    print(f"\nRows with >=1 feature exceeding |z|>{threshold} (per participant): {is_outlier_row.sum()} / {len(df)}")
    print(df.loc[is_outlier_row].groupby(["group", "participant"]).size())


def check_class_balance(df: pd.DataFrame) -> None:
    print("\nCycles per group:")
    print(df.groupby("group").size())
    print("\nCycles per participant:")
    print(df.groupby(["group", "participant"]).size())
    print("\nCycles per participant/session (spread shows how many correlated cycles share one session - leakage risk for train/test splits):")
    print(df.groupby(["participant", "session"]).size().describe())


if __name__ == "__main__":
    df = load_all_gait_cycles()
    features = feature_columns(df)
    print(f"Loaded {len(df)} cycles, {len(features)} feature columns")

    check_missing(df, features)
    check_outliers(df, features)
    check_class_balance(df)
