$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$toolsRoot = Join-Path $projectRoot 'tools'
$archivePath = Join-Path $toolsRoot 'OpenJDK21-jre.zip'
$extractPath = Join-Path $toolsRoot 'jre-extract'
$targetPath = Join-Path $toolsRoot 'jre'
$toolsFull = [System.IO.Path]::GetFullPath($toolsRoot)
New-Item -ItemType Directory -Force -Path $toolsRoot | Out-Null

if (-not (Test-Path -LiteralPath (Join-Path $targetPath 'bin\java.exe'))) {
    Invoke-WebRequest -Uri 'https://api.adoptium.net/v3/binary/latest/21/ga/windows/x64/jre/hotspot/normal/eclipse' -OutFile $archivePath
    Expand-Archive -LiteralPath $archivePath -DestinationPath $extractPath -Force
    $javaPath = Get-ChildItem -LiteralPath $extractPath -Filter java.exe -Recurse -File | Select-Object -First 1
    if (-not $javaPath) { throw 'java.exe was not found in the downloaded Adoptium archive.' }
    $runtimeRoot = Split-Path (Split-Path $javaPath.FullName -Parent) -Parent
    $runtimeFull = [System.IO.Path]::GetFullPath($runtimeRoot)
    if (-not $runtimeFull.StartsWith($toolsFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Resolved JRE source escapes the project tools directory: $runtimeFull"
    }
    Move-Item -LiteralPath $runtimeRoot -Destination $targetPath
}

& (Join-Path $targetPath 'bin\java.exe') -version
