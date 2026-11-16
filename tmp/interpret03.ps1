$p = Join-Path (Get-Location) 'notebooks/FoG-STAR/03_model_comparison.ipynb'
$n = Get-Content -LiteralPath $p -Raw | ConvertFrom-Json
function SetSource($i, $s) { $n.cells[$i].source = @([regex]::Matches($s, '[^\n]*\n|[^\n]+$') | ForEach-Object { $_.Value }) }
SetSource 8 @'
### What this run shows

**The SVC grid search did not improve classification of held-out participants.** Pooled macro-F1 fell from **0.596 to 0.557** (a decrease of 0.039), and accuracy fell from **72.4% to 70.1%**. These are outer-test results, not the scores used to choose hyperparameters.

| Outer fold | Fixed SVC macro-F1 | Tuned SVC macro-F1 | Tuned minus fixed |
|---|---:|---:|---:|
| 1 | 0.507 | 0.494 | -0.013 |
| 2 | 0.713 | 0.638 | -0.075 |
| 3 | 0.586 | 0.576 | -0.010 |
| 4 | 0.626 | 0.626 | 0.000 |
| 5 | 0.668 | 0.550 | -0.118 |

Tuning was worse in four folds and tied in one. Mean fold macro-F1 also fell, from 0.620 to 0.577. The tuned model's smaller fold standard deviation (0.059 versus 0.079) accompanies lower performance and is not evidence of improvement. Pooled macro-F1 and mean fold macro-F1 differ because F1 is nonlinear and the folds contain different mixtures of activities.

The largest per-activity losses were **sit-to-stand (0.329 to 0.238)** and **stand-to-sit (0.502 to 0.354)**. Standing also fell (0.626 to 0.591). Walking and right turning changed little; left turning and sitting improved only slightly. The small gains did not compensate for the transition losses when activities received equal weight in macro-F1.

The search took approximately **530 s**, versus **4.8 s** for the fixed SVC, about 111 times longer. Median single-window latency increased from **1.798 to 2.607 ms**, and the measured 95th percentile increased from 2.997 to 5.135 ms. On this run, tuning added computation without improving held-out performance.

**The two tree models remain strongest in the main comparison.** Histogram gradient boosting achieved macro-F1 0.674 and random forest 0.671; their small pooled difference does not establish a clear winner. Random forest had slightly higher accuracy (80.1% versus 79.6%) and higher mean fold macro-F1 (0.682 versus 0.668). Gradient boosting had lower measured median latency (8.166 versus 21.033 ms), whereas random forest trained faster (3.088 versus 60.046 s). These measurements describe this machine and run.
'@
SetSource 12 @'
## 5. Interpretation

The present experiment supports retaining **the fixed SVC as the SVC baseline**: the tested training-only grid search lowered both pooled macro-F1 and accuracy, and did not improve any outer fold. It does not show that all SVC tuning is ineffective; it evaluates this grid, this selection objective and these participant splits.

### Why can training-only tuning perform worse?

The inner validation participants provide an imperfect estimate of performance on new participants. Maximizing their average score can select settings that transfer less well to the outer-test participants. This is a possible explanation, not a demonstrated cause. Nested evaluation exposes that limitation without using the outer tests to choose settings. The baseline combination (`C=1`, `gamma="scale"`) was included in the grid, so searching a superset of settings does not guarantee improved independent test performance.

Selected settings varied across folds: fold 1 chose C=10/gamma=0.01, fold 3 chose C=0.1/gamma=0.001, folds 2 and 5 chose C=1/gamma=0.001, and fold 4 retained C=1/gamma="scale". The unchanged fold-4 result is consistent with selecting the baseline. Several choices reached the smallest numerical gamma tested, but `"scale"` is data-dependent and cannot be placed at a fixed position on that numerical grid. A broader search is a possible future experiment, not evidence that it will improve results. In fold 1, the top two inner scores were nearly tied (0.651294 versus 0.651140), illustrating that the winning rank need not represent a substantial advantage.

### Reporting the result

Report all 16 C/gamma combinations, four participant-grouped inner folds, macro-F1 selection with the fixed seven-activity label list, and five shared participant-grouped outer folds. Report the negative result alongside per-activity F1 and runtime. The candidate table's mean, standard deviation and rank describe inner validation only; the summary and paired-fold table describe outer evaluation.

The transition classes have relatively few windows (243 sit-to-stand and 178 stand-to-sit), and not every participant contributes every activity. This limits how precisely their generalization can be estimated. Overlapping windows are dependent; five outer-fold scores are not a basis for claiming statistical significance or clinical generalization. Any further settings chosen after viewing these outer results would require fresh independent evaluation for an unbiased final claim.

Sensor ablation below retains the fixed models and does not evaluate a tuned SVC separately for each sensor subset. The main tree-model results are promising for activity classification; usefulness for FoG severity estimation still requires evaluation of the combined pipeline.
'@
$s = $n.cells[10].source -join ''
$s = $s.Replace('fig, axes = plt.subplots(2, 2, figsize=(15, 13))', @'
# Allocate one panel per model so adding the tuned SVC cannot silently omit it.
n_columns = 2
n_rows = (len(models) + n_columns - 1) // n_columns
fig, axes = plt.subplots(n_rows, n_columns, figsize=(15, 6.5 * n_rows), squeeze=False)
# Hide unused panels when the model count is odd.
for unused_ax in axes.flat[len(models):]:
    unused_ax.set_visible(False)
'@)
SetSource 10 $s
# This plot's saved output predates the fifth panel; rerun it to generate the new layout.
$n.cells[10].outputs = @()
$n.cells[10].execution_count = $null
[IO.File]::WriteAllText($p, ($n | ConvertTo-Json -Depth 100), [Text.UTF8Encoding]::new($false))
Write-Output 'Added result interpretation and updated confusion-matrix layout; retained comparison outputs.'
