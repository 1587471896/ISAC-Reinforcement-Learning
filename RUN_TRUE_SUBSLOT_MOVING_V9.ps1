param(
    [string]$ProjectRoot = $PSScriptRoot,
    [string]$PythonExe = (Join-Path (Split-Path -Parent $PSScriptRoot) "Miniconda3\envs\isac\python.exe"),
    [int]$Scenes = 10,
    [double]$TargetWeight = 0.05,
    [string]$CudaDevice = "0",
    [string]$RunName = "range1000_moving_true_subslot_v9_lambda005_01"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
$TrainScript = Join-Path $ProjectRoot "scripts\train_document_search_mappo.py"
$PhysicalProfile = Join-Path $ProjectRoot "configs\document_search\reference_400mhz_v18_static_1095_full_multipath_1000w_v3.json"
$OutputDirectory = Join-Path $ProjectRoot "outputs\document_search\$RunName"
$WeightText = $TargetWeight.ToString("G", [System.Globalization.CultureInfo]::InvariantCulture)
foreach ($RequiredFile in @($PythonExe, $TrainScript, $PhysicalProfile)) {
    if (-not (Test-Path -LiteralPath $RequiredFile -PathType Leaf)) {
        throw "Required file was not found: $RequiredFile"
    }
}
if (Test-Path -LiteralPath $OutputDirectory) {
    throw "Output directory already exists: $OutputDirectory"
}

$env:CUDA_VISIBLE_DEVICES = $CudaDevice
Push-Location $ProjectRoot
try {
    & $PythonExe $TrainScript --moving-targets `
        --scenes $Scenes `
        --scenario-profile random-1095-train `
        --bandwidth-hz 400000000 `
        --inter-cycle-tracking-interval-s 0.020 `
        --feedback-mode physical `
        --physical-profile $PhysicalProfile `
        --detection-mode multi-station-fusion `
        --device cuda `
        --physics-device cuda `
        --subslot-context `
        --subslot-critic `
        --subslot-credit-weight 0.0 `
        --intent-sharing `
        --intent-sharing-version 2 `
        --intent-consistency-coefficient 0.05 `
        --intent-risk-log-gain 1000 `
        --interference-penalty-weight $WeightText `
        --other-target-interference-penalty-weight 0.0 `
        --smooth-interference-penalty `
        --shared-subslot-interference-penalty `
        --shared-subslot-team-weight 0.5 `
        --inter-bs-smooth-penalty-scale-db 0.35 `
        --interference-penalty-warmup-updates 16 `
        --interference-penalty-ramp-updates 24 `
        --interference-tail-fraction 0.05 `
        --inter-bs-interference-loss-scale-db 1.0 `
        --other-target-interference-loss-scale-db 0.02 `
        --validation-every 2 `
        --validation-cycles 8 `
        --validation-seeds "20360818,20360819,20360820,20360821,20360822" `
        --validation-stability-coefficient 0.5 `
        --validation-min-eligible-seeds 4 `
        --validation-min-conditional-auc 0.8823 `
        --output-dir $OutputDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "Training failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
Write-Host "V9 true-subslot training completed. Output: $OutputDirectory"
