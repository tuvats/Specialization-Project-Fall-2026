$p = Join-Path (Get-Location) 'notebooks/FoG-STAR/03_model_comparison.ipynb'
$raw = [IO.File]::ReadAllText($p)
$n = $raw | ConvertFrom-Json
$sources = @{}
for ($i=0; $i -lt $n.cells.Count; $i++) { $sources[$i] = $n.cells[$i].source -join '' }
$sources[1] = $sources[1].Replace('GroupKFold, cross_val_predict', 'GroupKFold, GridSearchCV, cross_val_predict').Replace('accuracy_score, f1_score,', 'accuracy_score, f1_score, make_scorer,')
$sources[5] += @'


# Preserve the fixed SVM and add a separately tuned model for a direct comparison.
# Pipeline prefixes ensure the grid changes the SVC after imputation and scaling.
SVC_PARAM_GRID = {
    "svc__C": [0.1, 1.0, 10.0, 100.0],
    "svc__gamma": ["scale", 0.001, 0.01, 0.1],
}
# Use the same activity labels and zero-division convention as outer evaluation.
svc_selection_score = make_scorer(
    f1_score, labels=order, average="macro", zero_division=0,
)
models["RBF-SVM (grid search)"] = GridSearchCV(
    clone(models["RBF-SVM"]), param_grid=SVC_PARAM_GRID,
    scoring=svc_selection_score, cv=GroupKFold(n_splits=4),
    refit=True, n_jobs=1, error_score="raise", return_train_score=False,
)
'@
$sources[6] += @'


### Training-only grid search for the RBF SVC

The fixed RBF-SVM remains the baseline. The new entry tests all 16 combinations of `C = [0.1, 1, 10, 100]` and `gamma = ["scale", 0.001, 0.01, 0.1]`. Larger C increases the penalty for training errors. Larger numerical gamma makes each training example's influence more local; `"scale"` derives gamma from the training features. These initial ranges cover different levels of regularization and kernel locality without claiming to contain the global optimum.

Each of the five outer training folds has its own four-fold participant-grouped search. Inner training and validation participants are separate, and outer-test participants never select parameters. Imputation and standardization stay inside the searched pipeline, so each candidate learns them using only its inner training rows. Mean inner **macro-F1** chooses the settings, with the same fixed activity list and zero-division convention used for outer scoring. A missing activity therefore contributes zero rather than silently disappearing from the average. Each inner fold has equal weight in selection.

GridSearchCV refits the winner on every outer-training row before predicting the outer test participants. There are 64 candidate fits plus one winning refit per outer fold: 325 pipeline fits in total. `n_jobs=1` limits concurrent memory use. Reported fit time includes the search and refit; prediction latency measures the selected pipeline through the search wrapper. Balanced class weighting remains enabled. No probability calibration is needed for this multiclass label-prediction experiment.

The selected parameters can differ between outer folds. The inner winning score is selection evidence, not independent test performance. Compare fixed and tuned SVC using pooled held-out macro-F1, individual outer-fold scores, per-activity F1 and runtime. If winning numerical settings lie at a grid boundary, a wider training-only search may be useful.
'@
$sources[7] = $sources[7].Replace('class_rows = []', "class_rows = []`nsvc_parameter_rows, svc_trial_rows = [], []")
$fit = @'
        if isinstance(fitted, GridSearchCV):
            # Pass only outer-training participant IDs to the inner grouped search.
            train_groups = np.asarray(groups)[train]
            if len(np.unique(train_groups)) < 4:
                raise ValueError("SVC grid search requires at least four training participants.")
            inner_splits = list(GroupKFold(n_splits=4).split(
                X.iloc[train], y.iloc[train], train_groups))
            for inner_train, inner_valid in inner_splits:
                assert not set(train_groups[inner_train]) & set(train_groups[inner_valid])
                if y.iloc[train].iloc[inner_train].nunique() < 2:
                    raise ValueError("An inner SVC training fold contains fewer than two classes.")
            fitted.set_params(cv=inner_splits)
            fitted.fit(X.iloc[train], y.iloc[train])
            # Retain all candidate scores and the winner separately for each outer fold.
            svc_parameter_rows.append({
                "fold": fold, "inner_macro_F1": fitted.best_score_, **fitted.best_params_,
            })
            svc_trial_rows.extend(pd.DataFrame(fitted.cv_results_).assign(
                fold=fold).to_dict("records"))
            print(f"  Fold {fold}: {fitted.best_params_}, inner macro-F1={fitted.best_score_:.3f}", flush=True)
        else:
            fitted.fit(X.iloc[train], y.iloc[train])
'@
$sources[7] = $sources[7].Replace('        fitted.fit(X.iloc[train], y.iloc[train])', $fit.TrimEnd())
$sources[7] += @'


# Inspect selection evidence without confusing it with the held-out scores above.
svc_hyperparameters = pd.DataFrame(svc_parameter_rows)
svc_tuning_results = pd.DataFrame(svc_trial_rows)
display(svc_hyperparameters)
display(svc_tuning_results[[
    "fold", "param_svc__C", "param_svc__gamma", "mean_test_score",
    "std_test_score", "rank_test_score", "mean_fit_time",
]].sort_values(["fold", "rank_test_score"]))

# Positive differences mean tuning improved held-out macro-F1 in that outer fold.
svc_fold_comparison = fold_scores.pivot(index="fold", columns="model", values="macro_F1")[[
    "RBF-SVM", "RBF-SVM (grid search)",
]]
svc_fold_comparison["tuned_minus_fixed"] = (
    svc_fold_comparison["RBF-SVM (grid search)"] - svc_fold_comparison["RBF-SVM"]
)
display(svc_fold_comparison.round(3))
'@
# Sensor ablation keeps its original fixed-model scope; nested tuning is evaluated above.
$sources[14] = $sources[14].Replace('for model_name, model in models.items():', "# Keep sensor ablation on fixed models; it does not reuse full-sensor selected settings.`nsensor_models = {name: model for name, model in models.items() if not isinstance(model, GridSearchCV)}`nfor model_name, model in sensor_models.items():")
# The second display loop must use the same registry as the sensor experiment.
$sources[14] = $sources[14].Replace('for model_name, model in models.items():', 'for model_name, model in sensor_models.items():')
$sources[15] = $sources[15].Replace('models.items()', 'sensor_models.items()')
$sources[12] += "`n`nFor the SVC, compare fixed and tuned macro-F1 in the main summary and the paired outer-fold table. Report the search space and four grouped inner folds. The candidate table shows inner score mean, standard deviation, rank and fit time; these are not independent test results. Sensor ablation below retains only the fixed models to keep that separate experiment's original scope."
# Replace source arrays in place, preserving existing JSON layout elsewhere.
$script:idx = -1
$raw = [regex]::Replace($raw, '"source"\s*:\s*\[(?:\s*"(?:\\.|[^"\\])*"\s*,?)*\s*\]', {
    param($m)
    $script:idx++
    $lines = @([regex]::Matches($sources[$script:idx], '[^\n]*\n|[^\n]+$') | ForEach-Object { $_.Value })
    '"source": ' + (ConvertTo-Json -InputObject $lines -Compress)
})
if ($script:idx -ne $n.cells.Count - 1) { throw 'Source count mismatch' }
$check = $raw | ConvertFrom-Json
if (($check.cells[7].source -join '') -notmatch 'if isinstance\(fitted, GridSearchCV\)') { throw 'Missing search branch' }
# Clear outputs for changed experiment and downstream reports to avoid presenting old scores.
for ($i=7; $i -lt $check.cells.Count; $i++) {
    if ($check.cells[$i].cell_type -eq 'code') { $check.cells[$i].execution_count = $null; $check.cells[$i].outputs = @() }
}
[IO.File]::WriteAllText($p, ($check | ConvertTo-Json -Depth 100), [Text.UTF8Encoding]::new($false))
Write-Output 'Added nested activity-classification SVC search and cleared downstream results.'
