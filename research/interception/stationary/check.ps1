$ErrorActionPreference = 'Stop'
$go = if ($env:GO) { $env:GO } else { (Get-Command go).Source }
$destination = Join-Path $PSScriptRoot '../../../bin/intercept_math'
[void](New-Item -ItemType Directory -Force -Path $destination)
Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../referee/referee.go') -Destination $destination
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'intercept_test.go') -Destination $destination
Push-Location -LiteralPath $destination
try {
    & $go test -v -count=1 -bench=Strip -benchtime=400ms referee.go intercept_test.go
    if ($LASTEXITCODE -ne 0) { throw 'Go validation failed' }
} finally { Pop-Location }
