param(
    [switch]$ConfirmTest
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $ProjectRoot
if (-not $ConfirmTest) {
    throw 'Formal test inference is locked. Rerun with -ConfirmTest only after all candidates are frozen.'
}
$Python = Join-Path $ProjectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $Python)) { throw "Missing project interpreter: $Python" }

& $Python scripts/check_nutrition5k_assets.py `
  --annotations-dir ../annotations --image-root .. --expected-test-count 506 `
  --output outputs/final_task2_test/asset_check_test.json
if ($LASTEXITCODE -ne 0) { throw 'Test asset preflight failed.' }

& $Python scripts/infer_b1_frozen.py `
  --split test --confirm-test --output-dir outputs/final_task2_test/predictions
if ($LASTEXITCODE -ne 0) { throw 'Frozen B1 inference failed.' }

& $Python scripts/infer_b4_frozen.py `
  --split test --confirm-test --model-label all `
  --output-dir outputs/final_task2_test/predictions
if ($LASTEXITCODE -ne 0) { throw 'Frozen B4 inference failed.' }

& $Python scripts/infer_train_stats_baseline.py `
  --split test --confirm-test --annotations-dir ../annotations `
  --output-dir outputs/final_task2_test/predictions
if ($LASTEXITCODE -ne 0) { throw 'Train-only baseline generation failed.' }

Write-Host 'Local B1/B4 and train-only baseline predictions are ready.'
Write-Host 'Download B2/B3 prediction files before running scripts/finalize_task2_test.ps1.'
