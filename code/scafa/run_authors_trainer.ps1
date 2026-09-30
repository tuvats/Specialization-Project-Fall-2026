<#
Run the authors' own decoder trainer (pycnbi/decoder/trainer.py) on P4 and
compare its output with the published cv_result.txt / good_features.txt.

Builds a config from 2_CODE/DECODER/src/python/config_trainer_gait.py with the
P4 settings (one hemisphere; 7-70 Hz for LEFT, 15-70 Hz for RIGHT), copies the
.fif files to results/authors_trainer/ so the dataset folder is left untouched,
and runs the trainer in the old NeuroPDdecoder env via with_neuropd_env.bat.

Usage (from the project root):
    .\code\scafa\run_authors_trainer.ps1 -Therapy OFF -Channel LEFT
#>
param(
    [ValidateSet("OFF", "ON")] [string]$Therapy = "OFF",
    [ValidateSet("LEFT", "RIGHT")] [string]$Channel = "LEFT"
)

$Project = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Decoder = Join-Path $Project "data\ActivityDependentDBS_DATA_CODE\2_CODE\DECODER"
$FifDir = Join-Path $Decoder "Data\P4\$Therapy\fif"
$WorkDir = Join-Path $Project "results\authors_trainer\P4_${Therapy}_$Channel"

# P4 settings, from the published classifier_{L,R}/cv_result.txt
$Excluded = if ($Channel -eq "LEFT") { "RIGHT" } else { "LEFT" }
$Fmin = if ($Channel -eq "LEFT") { 7 } else { 15 }
$Fmax = 70

New-Item -ItemType Directory -Force $WorkDir | Out-Null
Copy-Item (Join-Path $FifDir "*.fif") $WorkDir
Remove-Item -Recurse -Force (Join-Path $WorkDir "classifier") -ErrorAction SilentlyContinue

$cfg = Get-Content -Raw (Join-Path $Decoder "src\python\config_trainer_gait.py")
$cfg = $cfg -replace '(?m)^ROOT_PATH = .*$', "ROOT_PATH = r'$Decoder'"
$cfg = $cfg -replace '(?m)^DATA_PATH = .*$', "DATA_PATH = r'$WorkDir'"
$cfg = $cfg -replace '(?m)^EXCLUDED_CHANNELS = .*$', "EXCLUDED_CHANNELS = ['$Excluded']"
$cfg = $cfg -replace '(?m)^    fmin = 10[ \t\r]*$', "    fmin = $Fmin"
$cfg = $cfg -replace '(?m)^    fmax = 100[ \t\r]*$', "    fmax = $Fmax"
Set-Content -Path (Join-Path $WorkDir "config_run.py") -Value $cfg -Encoding ascii

# trainer.py imports the config by module name, so run from its folder and pass the name without .py
$env:PYTHONPATH = "$(Join-Path $Decoder 'src');$WorkDir"
Push-Location $WorkDir
cmd /c "`"$Project\code\scafa\with_neuropd_env.bat`" -W ignore `"$Decoder\src\pycnbi\decoder\trainer.py`" config_run > trainer.log 2>&1"
Pop-Location

$ours = Join-Path $WorkDir "classifier\cv_result.txt"
if (-not (Test-Path $ours)) {
    Write-Host "Trainer failed - see $WorkDir\trainer.log"
    exit 1
}
$published = Join-Path $FifDir "classifier_$($Channel[0])"
Get-Content $ours | Select-String "Average accuracy|Average F1"
# First line is the CV runtime, which always differs.
$same_cv = -not (Compare-Object (Get-Content $ours | Select-Object -Skip 1) (Get-Content "$published\cv_result.txt" | Select-Object -Skip 1))
$same_gf = -not (Compare-Object (Get-Content "$WorkDir\classifier\good_features.txt") (Get-Content "$published\good_features.txt"))
Write-Host "cv_result.txt identical to published:     $same_cv"
Write-Host "good_features.txt identical to published: $same_gf"
