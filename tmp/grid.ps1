$p = Join-Path (Get-Location) 'notebooks/FoG-STAR/06_model_comparison.ipynb'
$n = Get-Content -LiteralPath $p -Raw | ConvertFrom-Json
function Source($i) { $n.cells[$i].source -join '' }
function SetSource($i, $s) { $n.cells[$i].source = @([regex]::Matches($s, '[^\n]*\n|[^\n]+$') | ForEach-Object { $_.Value }) }
SetSource 1 ((Source 1).Replace('from sklearn.model_selection import GroupKFold', 'from sklearn.model_selection import GroupKFold, GridSearchCV'))
$grid = @'
# Keep the fixed SVM baseline so tuning benefits can be measured on identical test folds.
# Pipeline parameter names target the SVC after training-only imputation and scaling.
SVC_PARAM_GRID = {
    "svc__C": [0.1, 1.0, 10.0, 100.0],
    "svc__gamma": ["scale", 0.001, 0.01, 0.1],
}
models["RBF-SVM (grid search)"] = GridSearchCV(
    clone(models["RBF-SVM"]), param_grid=SVC_PARAM_GRID,
    scoring="average_precision", cv=GroupKFold(n_splits=4),
    refit=True, n_jobs=1, error_score="raise", return_train_score=False,
)

'@
SetSource 13 ((Source 13).Replace('models["1D CNN"] =', $grid + "`n" + 'models["1D CNN"] ='))
$branch = @'
        elif isinstance(fitted, GridSearchCV):
            # Inner indices refer only to outer-training rows: test participants stay unseen.
            inner_groups = groups[train]
            if len(np.unique(inner_groups)) < 4:
                raise ValueError("SVC search requires four outer-training participants.")
            inner_splits = list(GroupKFold(n_splits=4).split(X_train, y[train], inner_groups))
            for inner_train, inner_valid in inner_splits:
                assert not set(inner_groups[inner_train]) & set(inner_groups[inner_valid])
                # Both classes are needed for fitting and meaningful validation rankings.
                if any(len(np.unique(y[train][idx])) != 2 for idx in (inner_train, inner_valid)):
                    raise ValueError("SVC inner training and validation subsets need both classes.")
            fitted.set_params(cv=inner_splits)
            fitted.fit(X_train, y[train])
            # GridSearchCV refits the winner on all outer-training rows automatically.
            svc_parameter_rows.append({
                "model": name, "fold": fold, "inner_average_precision": fitted.best_score_,
                **fitted.best_params_,
            })
            svc_trial_rows.extend(pd.DataFrame(fitted.cv_results_).assign(
                model=name, fold=fold).to_dict("records"))
            print(f"  Fold {fold}: {fitted.best_params_}, inner AP={fitted.best_score_:.4f}", flush=True)
'@
$s = (Source 18).Replace('tuning_rows, hyperparameter_rows = [], []', "tuning_rows, hyperparameter_rows = [], []`nsvc_parameter_rows, svc_trial_rows = [], []")
$s = $s.Replace("        else:`n            fitted.fit(X_train, y[train])", $branch + "`n        else:`n            fitted.fit(X_train, y[train])")
$s += @'


# Inner selection evidence is separate from the outer-test performance summary.
svc_hyperparameters = pd.DataFrame(svc_parameter_rows)
svc_tuning_results = pd.DataFrame(svc_trial_rows)
if not svc_hyperparameters.empty:
    display(svc_hyperparameters)
    display(svc_tuning_results[[
        "model", "fold", "param_svc__C", "param_svc__gamma",
        "mean_test_score", "std_test_score", "rank_test_score", "mean_fit_time",
    ]].sort_values(["fold", "rank_test_score"]))
'@
if ($s -notmatch 'elif isinstance\(fitted, GridSearchCV\)') { throw 'Search branch missing' }
SetSource 18 $s
SetSource 0 ((Source 0).Replace('four entries: random forest, RBF-SVM, the fixed CNN and the Bayesian-tuned CNN', 'five entries: random forest, fixed RBF-SVM, grid-tuned RBF-SVM, the fixed CNN and the Bayesian-tuned CNN').Replace('globally selected architecture', 'globally selected configuration'))
$explanation = @'


### RBF-SVM grid search

The fixed SVM remains a baseline. The separate tuned entry evaluates all 16 combinations of `C = [0.1, 1, 10, 100]` and `gamma = ["scale", 0.001, 0.01, 0.1]`. Larger C penalizes training errors more strongly; larger numerical gamma makes the kernel more local. `"scale"` derives gamma from the features available during fitting. These logarithmic ranges are initial choices; they do not guarantee that the best setting lies inside the grid.

For each outer training fold, four inner participant-grouped folds select the highest mean **average precision**. This evaluates FoG ranking under class imbalance without selecting a threshold. Inner folds receive equal weight in the mean. The complete imputation/scaling/SVC pipeline is searched, so preprocessing is learned again on each inner training subset. No outer-test participant contributes to selection. The loop checks participant separation and requires both classes in each inner training and validation subset.

GridSearchCV automatically refits the winner on all outer-training rows before outer-test prediction. There are 64 candidate fits plus one winning refit per outer fold, or 325 pipeline fits across five outer folds. Probability estimation remains enabled for the shared probability-based evaluation; SVC additionally performs internal probability calibration, which is not participant-grouped. The outer tests remain participant-held-out, but this experiment does not establish calibration quality. Average precision uses SVC decision scores during selection. The shared evaluation threshold remains 0.5.

`n_jobs=1` limits simultaneous memory use. RBF SVC tuning can take substantial time; reported training time includes the entire search and winning refit. The CNN search continues to use its existing objective and budget, so the algorithms do not receive identical tuning budgets.
'@
SetSource 12 ((Source 12) + $explanation)
SetSource 17 ((Source 17) + "`n`nThe SVC tables record selected C/gamma and inner average precision (`svc_hyperparameters`), plus every candidate's mean score, score standard deviation, rank and fit time (`svc_tuning_results`). Selection scores describe inner validation; compare models using outer-test results. Different outer folds may select different settings.")
SetSource 23 ((Source 23) + "`n`nCompare the fixed and grid-tuned SVM across outer folds and report the search grid, four grouped inner folds, average-precision objective and total training cost. A winner at a numerical grid boundary may motivate a wider training-only search. Do not report the inner winning score as independent test performance.")
# Existing outputs would describe the previous experiment; require a fresh ordered run.
foreach ($c in $n.cells) { if ($c.cell_type -eq 'code') { $c.execution_count = $null; $c.outputs = @() } }
[IO.File]::WriteAllText($p, ($n | ConvertTo-Json -Depth 100), [Text.UTF8Encoding]::new($false))
Write-Output 'Updated notebook and cleared stale outputs.'
