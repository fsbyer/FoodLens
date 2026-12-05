param(
    [switch]$ConfirmTest
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $ProjectRoot
if (-not $ConfirmTest) { throw 'Scoring test labels requires -ConfirmTest after inference is complete.' }
$Python = Join-Path $ProjectRoot '.venv/Scripts/python.exe'
$Root = 'outputs/final_task2_test/predictions'
foreach ($Required in @(
  "$Root/B2-ZeroShot/test/predictions.jsonl",
  "$Root/B3-E4/test/predictions.jsonl",
  "$Root/B1-Free/test/predictions.jsonl",
  "$Root/B1-Numeric/test/predictions.jsonl",
  "$Root/B4-Base/test/predictions.jsonl",
  "$Root/B4-ClassWeighted/test/predictions.jsonl",
  "$Root/Train-Stats-Baseline/test/predictions.jsonl"
)) {
    if (-not (Test-Path -LiteralPath $Required)) { throw "Missing frozen prediction file: $Required" }
}

& $Python scripts/apply_b3_dish_calibration.py `
  --split test --confirm-test `
  --input-jsonl "$Root/B3-E4/test/predictions.jsonl" `
  --output-jsonl "$Root/B3-E4-Calibrated/test/predictions.jsonl" `
  --calibration-json outputs/task2_final_acceptance/b3_continuation_final/e4_calibration/b3_dish_numeric_calibration.json
if ($LASTEXITCODE -ne 0) { throw 'Frozen E4 calibration failed.' }

& $Python scripts/summarize_task2_frozen_test.py `
  --split test --confirm-test --expected-samples 506 `
  --annotations-dir ../annotations --predictions-root $Root `
  --output-dir outputs/final_task2_test/summary
if ($LASTEXITCODE -ne 0) { throw 'Unified test scoring failed.' }
