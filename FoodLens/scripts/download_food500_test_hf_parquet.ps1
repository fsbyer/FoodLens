$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$LockPath = Join-Path $ProjectRoot 'configs\food500_cap_test_mirror_lock.json'
$Destination = Join-Path $ProjectRoot 'data\external\food500_cap\mirror_test_parquet'
$Lock = Get-Content -LiteralPath $LockPath -Raw | ConvertFrom-Json
$BaseUrl = "https://hf-mirror.com/datasets/$($Lock.repository)/resolve/$($Lock.repository_revision)/data"

New-Item -ItemType Directory -Force -Path $Destination | Out-Null
foreach ($Shard in $Lock.shards) {
    $Target = Join-Path $Destination $Shard.name
    if (Test-Path -LiteralPath $Target) {
        $CurrentLength = (Get-Item -LiteralPath $Target).Length
        if ($CurrentLength -eq $Shard.bytes -and
            (Get-FileHash -LiteralPath $Target -Algorithm SHA256).Hash.ToLowerInvariant() -eq $Shard.sha256) {
            Write-Host "Verified cached test shard $($Shard.name)"
            continue
        }
        if ($CurrentLength -ge $Shard.bytes) {
            Remove-Item -LiteralPath $Target
        }
    }
    Write-Host "Fetching test-only shard $($Shard.name)"
    & curl.exe -L -sS --fail --retry 4 --retry-all-errors --continue-at - -o $Target "$BaseUrl/$($Shard.name)"
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed for $($Shard.name) (curl exit code $LASTEXITCODE). Rerun to resume."
    }
    if ((Get-Item -LiteralPath $Target).Length -ne $Shard.bytes) {
        throw "Byte count mismatch for $($Shard.name)."
    }
    if ((Get-FileHash -LiteralPath $Target -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Shard.sha256) {
        throw "SHA256 mismatch for $($Shard.name)."
    }
}
Write-Host "Test-only Parquet shards saved to $Destination"
