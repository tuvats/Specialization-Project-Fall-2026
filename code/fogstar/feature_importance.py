
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer



def grouped_feature_importance(model, X, y, splits, labels, n_repeats=5):
    """Measure the drop in macro-F1 when each feature is shuffled."""
    scorer = make_scorer(
        f1_score, labels=labels, average="macro", zero_division=0
    )
    fold_scores = []

    for fold, (train, test) in enumerate(splits):
        fitted = clone(model).fit(X.iloc[train], y.iloc[train])
        result = permutation_importance(
            fitted,
            X.iloc[test],
            y.iloc[test],
            scoring=scorer,
            n_repeats=n_repeats,
            random_state=fold,
        )
        fold_scores.append(result.importances_mean)

    scores = pd.DataFrame(fold_scores, columns=X.columns)
    return pd.DataFrame({
        "mean_importance": scores.mean(),
        "std_across_folds": scores.std(),
    }).sort_values("mean_importance", ascending=False)

def plot_feature_importance(
        importance, 
        model_name, 
        top_n=20, 
        figsize=(10, 8),
        xlabel="Feature importance"
):
    """Plot the top_n features with the highest mean importance."""

    top_features = importance.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=figsize)

    ax.barh(
        top_features.index, 
        top_features["mean_importance"],
        xerr=top_features["std_across_folds"], 
        capsize=3,
    )

    ax.set(
        title=f"Top {top_n} features for {model_name}",
        xlabel=xlabel,
        ylabel="Feature",
    )

    fig.tight_layout()
    plt.show()
    return fig, ax