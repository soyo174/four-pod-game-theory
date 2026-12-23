$ErrorActionPreference='Stop'
$go=if ($env:GO) { $env:GO } else { (Get-Command go).Source }
$dest=Join-Path $PSScriptRoot '../../../bin/joint_contact'
[void](New-Item -ItemType Directory -Force -Path $dest)
Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../referee/referee.go') -Destination $dest
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'geometry_test.go') -Destination $dest
Push-Location $dest
try {
    & $go test -count=1 -v referee.go geometry_test.go | Tee-Object -FilePath (Join-Path $PSScriptRoot go.txt)
    if ($LASTEXITCODE -ne 0) { throw 'Go check failed' }
} finally { Pop-Location }

& python (Join-Path $PSScriptRoot certificate.py) | Tee-Object -FilePath (Join-Path $PSScriptRoot proof.txt)
if ($LASTEXITCODE -ne 0) { throw 'Bound verification failed' }
& python (Join-Path $PSScriptRoot refine.py) | Tee-Object -FilePath (Join-Path $PSScriptRoot refinement.txt)
if ($LASTEXITCODE -ne 0) { throw 'Refinement failed' }