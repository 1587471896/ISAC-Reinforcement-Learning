param(
    [string]$ProjectRoot = $PSScriptRoot,
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [int]$Scenes = 1,
    [string]$OutputDir = "",
    [switch]$Resume,
    [switch]$SmokeTest
)
$ErrorActionPreference = "Stop"
$ProjectRoot = [IO.Path]::GetFullPath($ProjectRoot)
$entry = Join-Path $ProjectRoot 'scripts\train_document_search_dcg.py'
if (-not (Test-Path -LiteralPath $PythonExe)) { throw 'Python executable missing' }
if (-not (Test-Path -LiteralPath $entry)) { throw 'DCG entry missing' }
$env:PYTHONUTF8 = '1'
if ($SmokeTest) {
    & $PythonExe -u $entry --feedback-mode smoke --device cpu --smoke-test
} else {
    if ([string]::IsNullOrWhiteSpace($OutputDir)) { throw 'Specify an explicit OutputDir for training' }
    $arguments = @('--scenes', $Scenes, '--seed', 20260904,
        '--scenario-profile', 'random-1095-train', '--moving-targets',
        '--bandwidth-hz', 400000000, '--inter-cycle-tracking-interval-s', '0.02',
        '--feedback-mode', 'physical', '--device', 'cuda', '--physics-device', 'cuda',
        '--physical-profile', (Join-Path $ProjectRoot 'configs\document_search\reference_400mhz_v18_static_1095_full_multipath_1000w_v3.json'),
        '--output-dir', $OutputDir)
    if ($Resume) { $arguments += '--resume' }
    & $PythonExe -u $entry @arguments
}
if ($LASTEXITCODE -ne 0) { throw "DCG exited with code $LASTEXITCODE" }
