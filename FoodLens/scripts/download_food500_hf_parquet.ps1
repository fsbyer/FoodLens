$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Destination = Join-Path $ProjectRoot 'data\external\food500_cap\mirror_parquet'
$LockPath = Join-Path $ProjectRoot 'configs\food500_cap_mirror_lock.json'
$Lock = Get-Content -LiteralPath $LockPath -Raw | ConvertFrom-Json
$BaseUrl = "https://hf-mirror.com/datasets/$($Lock.repository)/resolve/refs%2Fconvert%2Fparquet/default/$($Lock.split)"

New-Item -ItemType Directory -Force -Path $Destination | Out-Null
foreach ($Shard in $Lock.shards) {
    $Target = Join-Path $Destination $Shard.name
    $Url = "$BaseUrl/$($Shard.name)"
    if (Test-Path -LiteralPath $Target) {
        $CurrentLength = (Get-Item -LiteralPath $Target).Length
        if ($CurrentLength -eq $Shard.bytes -and
            (Get-FileHash -LiteralPath $Target -Algorithm SHA256).Hash.ToLowerInvariant() -eq $Shard.sha256) {
            Write-Host "Verified cached shard $($Shard.name)"
            continue
        }
        if ($CurrentLength -ge $Shard.bytes) {
            Remove-Item -LiteralPath $Target
        }
    }
    Write-Host "Fetching training shard $($Shard.name)"
    & curl.exe -L -sS --fail --retry 4 --retry-all-errors --continue-at - -o $Target $Url
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed for shard $($Shard.name) (curl exit code $LASTEXITCODE). Rerun to resume."
    }
    if ((Get-Item -LiteralPath $Target).Length -ne $Shard.bytes) {
        throw "Byte count mismatch for shard $($Shard.name)."
    }
    if ((Get-FileHash -LiteralPath $Target -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Shard.sha256) {
        throw "SHA256 mismatch for shard $($Shard.name)."
    }
}
Write-Host "Training shards saved to $Destination"
