"""
Explore how the 158 kinematic features differ between PD patients and
healthy controls: which features separate the groups, and whether that
separation holds at the participant level or is an artefact of pooling
many correlated cycles together (pseudo-replication).

Two views, on purpose:
  - per-cycle: descriptive, uses all 1574 cycles - larger N, but cycles
    from the same participant/session are correlated with each other.
  - per-participant mean: the statistically correct unit of comparison
    (4 PD participants vs 6 healthy controls) - much smaller N, but no
    pseudo-replication.
A feature that ranks highly per-cycle but not per-participant is likely
being driven by one dominant participant (P4, 76% of PD cycles) rather
than a real group difference.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_gait_kinematics import load_all_gait_cycles

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"

META_COLUMNS = {
    "group", "participant", "side", "session", "cycle_index",
    "jour_enregistrement", "heure_enregistrement", "programm_DBS", "medication", "DBS_medication",
    "repetition", "timepoint",
}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLUMNS]


def cohens_d(a: pd.Series, b: pd.Series) -> float:
    n_a, n_b = len(a), len(b)
    pooled_std = np.sqrt(((n_a - 1) * a.var(ddof=1) + (n_b - 1) * b.var(ddof=1)) / (n_a + n_b - 2))
    if pooled_std == 0:
        return 0.0
    return (a.mean() - b.mean()) / pooled_std


def per_cycle_effect_sizes(df: pd.DataFrame, features: list[str], exclude_participants: list[str] = ()) -> pd.Series:
    if exclude_participants:
        df = df[~df["participant"].isin(exclude_participants)]
    pd_cycles = df[df.group == "PD"]
    healthy_cycles = df[df.group == "Healthy"]
    return pd.Series({f: cohens_d(pd_cycles[f], healthy_cycles[f]) for f in features})


def per_participant_effect_sizes(df: pd.DataFrame, features: list[str], exclude_participants: list[str] = ()) -> pd.Series:
    participant_means = df.groupby(["group", "participant"])[features].mean()
    if exclude_participants:
        participant_means = participant_means[~participant_means.index.get_level_values("participant").isin(exclude_participants)]
    pd_means = participant_means.loc["PD"]
    healthy_means = participant_means.loc["Healthy"]
    return pd.Series({f: cohens_d(pd_means[f], healthy_means[f]) for f in features})


def participant_scale_outlier_zscores(df: pd.DataFrame, features: list[str], participant: str) -> pd.Series:
    '''
    Per feature, how many standard deviations `participant`'s own mean sits from
    the OTHER participants' means - a large value flags a likely per-participant
    calibration/scale artifact (e.g. a different mocap setup) rather than a real
    biological difference specific to that one person.
    '''
    participant_means = df.groupby("participant")[features].mean()
    target = participant_means.loc[participant]
    others = participant_means.drop(index=participant)
    return (target - others.mean()) / others.std(ddof=1)


def plot_top_features(df: pd.DataFrame, ranked: pd.DataFrame, n: int = 6) -> Path:
    top_features = ranked.head(n).index.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, feature in zip(axes.flat, top_features):
        # Use the same participant set the ranking for this feature was computed on.
        plot_df = df[~df["participant"].isin(["P4"])] if ranked.loc[feature, "p4_excluded"] else df
        plot_df.boxplot(column=feature, by="group", ax=ax)
        ax.set_title(feature + (" (P4 excluded)" if ranked.loc[feature, "p4_excluded"] else ""))
        ax.set_xlabel("")
    plt.suptitle("Top features separating PD vs Healthy (per-cycle, ranked by |Cohen's d|)")
    plt.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    out = FIGURES_DIR / "top_separating_features_boxplots.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    df = load_all_gait_cycles()
    features = feature_columns(df)

    # Step 1: which features have P4 sitting far outside the range of the other 9
    # participants (calibration artifact), rather than differing for a real reason.
    p4_z = participant_scale_outlier_zscores(df, features, participant="P4")
    flagged_features = p4_z[p4_z.abs() > 3.0].index.tolist()
    clean_features = [f for f in features if f not in flagged_features]

    print(f"{len(flagged_features)} / {len(features)} features: P4 sits >3 SD from the other 9 participants")
    print("(likely a per-participant calibration/scale artefact, not a real difference for P4):\n")
    print(p4_z.loc[flagged_features].sort_values(key=abs, ascending=False).round(1))

    # Step 2: recompute effect sizes - clean features use all 4 PD patients as before;
    # flagged features are recomputed with P4 excluded (P1-P3 vs Healthy only).
    per_cycle = pd.concat([
        per_cycle_effect_sizes(df, clean_features),
        per_cycle_effect_sizes(df, flagged_features, exclude_participants=["P4"]),
    ])
    per_participant = pd.concat([
        per_participant_effect_sizes(df, clean_features),
        per_participant_effect_sizes(df, flagged_features, exclude_participants=["P4"]),
    ])

    ranked = pd.DataFrame({
        "cohens_d_per_cycle": per_cycle,
        "cohens_d_per_participant": per_participant,
    })
    ranked["p4_excluded"] = ranked.index.isin(flagged_features)
    ranked["abs_per_cycle"] = ranked["cohens_d_per_cycle"].abs()
    ranked = ranked.sort_values("abs_per_cycle", ascending=False)

    print("\nTop 20 features by |Cohen's d| after the P4 correction (positive = higher in PD):\n")
    print(ranked.drop(columns="abs_per_cycle").head(20).round(2))

    print("\nBottom 10 (least separating):\n")
    print(ranked.drop(columns="abs_per_cycle").tail(10).round(2))

    # A feature could look like a huge effect per-cycle (n=1574, but really only 10
    # independent people) yet be driven mostly by one participant - flag that mismatch.
    disagreement = (ranked["cohens_d_per_cycle"].abs() > 0.8) & (ranked["cohens_d_per_participant"].abs() < 0.3)
    flagged = ranked[disagreement]
    if len(flagged):
        print(f"\n{len(flagged)} features still look strong per-cycle but weak per-participant (possible pseudo-replication artefact):")
        print(flagged.drop(columns="abs_per_cycle").round(2))
    else:
        print("\nNo features show a strong per-cycle vs per-participant disagreement.")

    out_path = plot_top_features(df, ranked)
    print(f"\nSaved: {out_path}")
