param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [string]$ProjectRoot = $PSScriptRoot,
    [string]$PythonExe = (Join-Path (Split-Path -Parent $PSScriptRoot) "Miniconda3\envs\isac\python.exe"),
    [string]$CudaDevice = "0",
    [string]$Output = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
$EvaluationScript = Join-Path $ProjectRoot "scripts\evaluate_document_search_multiseed.py"
$PhysicalProfile = Join-Path $ProjectRoot "configs\document_search\reference_400mhz_v18_static_1095_full_multipath_1000w_v3.json"
if ([string]::IsNullOrWhiteSpace($Output)) {
    $Output = Join-Path (Split-Path -Parent $Checkpoint) "true_subslot_v9_10seed_three_policy.json"
}
foreach ($RequiredFile in @($PythonExe, $EvaluationScript, $PhysicalProfile, $Checkpoint)) {
    if (-not (Test-Path -LiteralPath $RequiredFile -PathType Leaf)) {
        throw "Required file was not found: $RequiredFile"
    }
}

$env:CUDA_VISIBLE_DEVICES = $CudaDevice
Push-Location $ProjectRoot
try {
    & $PythonExe $EvaluationScript `
        --checkpoint $Checkpoint `
        --physical-profile $PhysicalProfile `
        --seeds "20360808,20360809,20360810,20360811,20360812,20360813,20360814,20360815,20360816,20360817" `
        --policies "mappo,sequential,random_without_replacement" `
        --evaluation-cycles 8 `
        --require-true-subslot-v9 `
        --device cuda `
        --physics-device cuda `
        --deterministic `
        --output $Output
    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
Write-Host "Evaluation completed. Output: $Output"
