$ErrorActionPreference='Stop'
$go=if ($env:GO) { $env:GO } else { (Get-Command go).Source }
$dest=Join-Path $PSScriptRoot '../../../bin/reverse_interception'
[void](New-Item -ItemType Directory -Force -Path $dest)
& python (Join-Path $PSScriptRoot reverse.py) | Tee-Object -FilePath (Join-Path $PSScriptRoot proof.txt)
if ($LASTEXITCODE -ne 0) { throw 'certificate failed' }
Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../referee/referee.go') -Destination $dest
foreach ($file in 'witness_test.go','plans.json') {Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $dest}
Push-Location $dest
try {
    & $go test -count=1 -v referee.go witness_test.go | Tee-Object -FilePath (Join-Path $PSScriptRoot go.txt)
    if ($LASTEXITCODE -ne 0) { throw 'Go check failed' }
} finally { Pop-Location }
