$ErrorActionPreference = 'Stop'
$workspace = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$output = Join-Path $workspace 'tmp/averimatec-semantic-full'
$organizer = Join-Path $workspace 'tmp/averimatec_shared_task_audit'
$pilotManifest = Join-Path $workspace 'tmp/averimatec-semantic-pilot/manifest.json'
$snapshot = Join-Path $workspace 'tmp/gemma-hub/models--google--gemma-3-27b-it/snapshots/005ad3404e59d6023443cb575daa05336842228a'
$python = Join-Path $workspace 'experiments/.venv-workstation/Scripts/python.exe'
$mutex = [Threading.Mutex]::new($false, 'Global\TPGFactAVerImaTeCFullSemantic')
$ownsMutex = $false
try {
    try { $ownsMutex = $mutex.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (!$ownsMutex) { throw 'The full semantic run already has an active launcher.' }

    New-Item -ItemType Directory -Path $output -Force | Out-Null
    $attempt = Get-Date -Format 'yyyyMMdd-HHmmss'
    Write-Output "Full run attempt $attempt. Checkpoints and logs are in $output."
    $env:HF_HUB_OFFLINE = '1'
    $env:TRANSFORMERS_OFFLINE = '1'
    $env:PYTHONUNBUFFERED = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    if (!(Test-Path -LiteralPath (Join-Path $output 'summary.json'))) {
        $inference = Start-Process -FilePath $python -ArgumentList @(
            '-X', 'utf8', ('"{0}"' -f (Join-Path $PSScriptRoot 'run_averimatec_semantic_dev.py')),
            '--mode', 'full', '--organizer', ('"{0}"' -f $organizer),
            '--model-dir', ('"{0}"' -f $snapshot),
            '--verified-checkpoint', ('"{0}"' -f $pilotManifest), '--output', ('"{0}"' -f $output),
            '--gpu-gib', '19', '--cpu-gib', '37'
        ) -WorkingDirectory $workspace -WindowStyle Hidden -PassThru -Wait `
            -RedirectStandardOutput (Join-Path $output "inference-$attempt.stdout.log") `
            -RedirectStandardError (Join-Path $output "inference-$attempt.stderr.log")
        if ($inference.ExitCode -ne 0) {
            throw "Semantic inference exited with code $($inference.ExitCode)."
        }
    }
    & $python -X utf8 (Join-Path $PSScriptRoot 'build_averimatec_semantic_report.py') --run $output
    if ($LASTEXITCODE -ne 0) { throw "Semantic reporting exited with code $LASTEXITCODE." }
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
