# Run only after all three 666-row collection journals are copied locally.
# Every fitting input is from the training split; final test outcomes are absent.
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$python = 'C:\Users\28185\anaconda3\envs\exp\python.exe'
$old = Join-Path $project 'models/phase2/fengfei-dispatch-400-20261124-matched/training'
$trainDir = Join-Path $project 'models/phase2/fengfei-prior-1000-20261125'
$plan = Join-Path $trainDir 'plan.json'
$collection = Join-Path $trainDir 'collection'
$frozen = Join-Path $project 'models/phase2/fengfei-final-frozen-20261125'
$finalPlan = Join-Path $frozen 'plan.json'
$data = Join-Path $project 'models/phase2/workloads-expanded'
$prior = Join-Path $frozen 'shared-prior.json'
$shared = Join-Path $frozen 'shared-and-sota.json'
$direct = Join-Path $frozen 'direct.json'
$env:PYTHONPATH = $PSScriptRoot

function Run-Fit([string]$script, [string[]]$arguments) {
    & $python (Join-Path $PSScriptRoot $script) @arguments
    if ($LASTEXITCODE -ne 0) { throw "$script failed with exit code $LASTEXITCODE" }
}

foreach ($required in @($python, $plan, $collection, $finalPlan, (Join-Path $data 'pool.jsonl'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing $required" }
}

Run-Fit 'verify_prior_1000.py' @('--plan', $plan, '--old-measurements', $old,
    '--root', $collection, '--final-plan', $finalPlan,
    '--out', (Join-Path $trainDir 'verification.json'))
Run-Fit 'fit_prior_1000.py' @('--old-measurements', $old, '--new-plan', $plan,
    '--new-root', $collection, '--final-plan', $finalPlan,
    '--data', $data, '--out', $prior)
Run-Fit 'fit_sota_1000.py' @('--old-measurements', $old, '--new-plan', $plan,
    '--new-root', $collection, '--data', $data, '--prior', $prior, '--out', $shared)

$outputMode = (Get-Content -Raw -LiteralPath $shared | ConvertFrom-Json).output_prior_selection
if ($outputMode -notin @('class-median', 'ridge')) { throw 'Invalid shared output prior mode' }
Run-Fit 'tail_shape_development.py' @('--old-measurements', $old,
    '--new-plan', $plan, '--new-root', $collection, '--data', $data,
    '--partial-new', '666', '--candidates', '120', '--stable',
    '--train-requests', '400', '--eval-requests', '1000',
    '--output-mode', $outputMode,
    '--out', (Join-Path $trainDir 'full-1000-crossfold-development.json'))
Run-Fit 'fit_tail_shape_1000.py' @('--old-measurements', $old,
    '--new-plan', $plan, '--new-root', $collection, '--data', $data,
    '--prior-model', $shared, '--candidates', '120', '--out', $direct)
Run-Fit 'direct_data_scaling.py' @('--old-measurements', $old,
    '--new-plan', $plan, '--new-root', $collection, '--data', $data,
    '--output-mode', $outputMode, '--candidates', '120',
    '--out', (Join-Path $trainDir 'fixed-holdout-data-scaling.json'))

Get-FileHash -Algorithm SHA256 -LiteralPath $plan, $finalPlan, $shared, $direct |
    Select-Object Path, Hash
