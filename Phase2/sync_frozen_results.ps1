param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('main-baselines', 'main-capability', 'main-learned',
                 'prefix-sota', 'leave-c3-at501-rate10/baselines',
                 'leave-c3-at501-rate10/capability',
                 'join-c4-at501/baselines', 'join-c4-at501/capability',
                 'secondary-quantile/baseline',
                 'secondary-quantile/candidates',
                 'secondary-chat-quantile/baseline',
                 'secondary-chat-quantile/candidates')]
    [string]$Stage,
    [string]$RouterHost = '32.191.208.76'
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$root = Join-Path $project 'models/phase2/fengfei-final-eval-20261125'
$private = Join-Path $project 'models/phase2/fengfei-prior-1000-20261125/.private/router_key.pem'
$known = Join-Path $project 'models/phase2/fengfei-prior-1000-20261125/known_hosts'
if (-not (Test-Path -LiteralPath $private) -or -not (Test-Path -LiteralPath $known)) {
    throw 'The SSH key copy or pinned known_hosts file is missing.'
}

$policies = switch ($Stage) {
    'main-baselines' { @('ect', 'fifo', 'round-robin', 'goodserve-dispatch',
                         'goodserve-request-weakest') }
    'main-capability' { @('tail-capability-prior', 'tail-capability-online') }
    'main-learned' { @('tail-direct-prior', 'tail-direct-online') }
    'prefix-sota' { @('lodestar-ttft', 'freshness-risk', 'quartz-ttft') }
    'leave-c3-at501-rate10/baselines' { @('ect', 'fifo', 'round-robin',
                                          'goodserve-dispatch') }
    'leave-c3-at501-rate10/capability' { @('tail-capability-prior',
                                           'tail-capability-online') }
    'join-c4-at501/baselines' { @('ect', 'fifo', 'round-robin',
                                 'goodserve-dispatch') }
    'join-c4-at501/capability' { @('tail-capability-prior',
                                  'tail-capability-online') }
    'secondary-quantile/baseline' { @('ect') }
    'secondary-quantile/candidates' { @('tail-capability-prior',
                                       'quantile-ect',
                                       'quantile-capability-prior') }
    'secondary-chat-quantile/baseline' { @('ect') }
    'secondary-chat-quantile/candidates' { @('tail-capability-prior',
                                            'quantile-ect',
                                            'quantile-capability-prior') }
}
$stageLocal = Join-Path $root $Stage
New-Item -ItemType Directory -Path $stageLocal -Force | Out-Null
$remote = '/home/ubuntu/fengfei-prior-1000-7b06b518/models/phase2/fengfei-final-eval-20261125/' + $Stage
$address = 'ubuntu@' + $RouterHost
$options = @('-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
             '-o', 'IdentitiesOnly=yes', '-o', 'StrictHostKeyChecking=yes',
             '-o', "UserKnownHostsFile=$known", '-i', $private)
$expected = if ($Stage -eq 'prefix-sota') { 400 } else { 1000 }

function Test-LocalResult([string]$Path, [string]$Policy, [int]$Count) {
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $result = Get-Content -Raw -LiteralPath $Path | ConvertFrom-Json
    if ($result.policy -ne $Policy -or $result.overall.attempts -ne $Count) {
        throw "Invalid result metadata in $Path"
    }
    $requestsPath = Join-Path (Split-Path $Path) "$($result.attempt)/requests.json"
    if (-not (Test-Path -LiteralPath $requestsPath)) {
        throw "Missing raw requests in $requestsPath"
    }
    $records = (Get-Content -Raw -LiteralPath $requestsPath | ConvertFrom-Json).requests
    if ($records.Count -ne $Count -or $records[0].request_id -ne 0 -or
        $records[$Count - 1].request_id -ne ($Count - 1) -or
        @($records | Where-Object { $_.ok }).Count -ne $result.overall.successful) {
        throw "Incomplete or inconsistent raw requests in $requestsPath"
    }
    return $true
}

foreach ($policy in $policies) {
    $remoteResult = $remote + '/' + $policy + '/result.json'
    & ssh @options $address "test -r $remoteResult"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Pending: $Stage/$policy"
        continue
    }
    $localResult = Join-Path $stageLocal "$policy/result.json"
    if (Test-LocalResult $localResult $policy $expected) {
        Write-Host "Already local: $Stage/$policy"
        continue
    }
    & scp @options -r "${address}:$remote/$policy" $stageLocal
    if ($LASTEXITCODE -ne 0 -or
        -not (Test-LocalResult $localResult $policy $expected)) {
        throw "Failed to copy completed result $Stage/$policy"
    }
    Write-Host "Copied: $Stage/$policy"
}

foreach ($name in @('experiment.json', 'summary.json')) {
    & ssh @options $address "test -r $remote/$name"
    if ($LASTEXITCODE -eq 0) {
        & scp @options "${address}:$remote/$name" (Join-Path $stageLocal $name)
        if ($LASTEXITCODE -ne 0) { throw "Failed to copy $Stage/$name" }
    }
}
