$ErrorActionPreference='Stop'
$go=if ($env:GO) { $env:GO } else { (Get-Command go).Source }
$dest=Join-Path $PSScriptRoot '../../../bin/speed_eliminate'
[void](New-Item -ItemType Directory -Force -Path $dest)
Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../referee/referee.go') -Destination $dest
foreach ($file in 'verify_test.go','table.csv') {Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $dest}
Push-Location $dest
try {
    & $go test -count=1 -v referee.go verify_test.go | Tee-Object -FilePath (Join-Path $PSScriptRoot go.txt)
    if ($LASTEXITCODE -ne 0) { throw 'Go check failed' }
} finally { Pop-Location }
