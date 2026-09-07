param(
    [string]$ProjectRoot = $PSScriptRoot,
    [string]$PythonExe = (Join-Path (Split-Path -Parent $PSScriptRoot) "Miniconda3\envs\isac\python.exe")
)

$ErrorActionPreference = "Stop"
$RequiredFiles = @(
    $PythonExe,
    (Join-Path $ProjectRoot "scripts\train_document_search_mappo.py"),
    (Join-Path $ProjectRoot "scripts\evaluate_document_search_multiseed.py"),
    (Join-Path $ProjectRoot "configs\document_search\reference_400mhz_v18_static_1095_full_multipath_1000w_v3.json"),
    (Join-Path $ProjectRoot "Main_20260727_range_only_20MHz_reference_package\codebook_generation\单天线方向图原始数据.xlsx")
)
foreach ($RequiredFile in $RequiredFiles) {
    if (-not (Test-Path -LiteralPath $RequiredFile -PathType Leaf)) {
        throw "Required file was not found: $RequiredFile"
    }
}

Push-Location $ProjectRoot
try {
    & $PythonExe -c "import torch,numpy,scipy,matplotlib,openpyxl; print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
    if ($LASTEXITCODE -ne 0) { throw "Python dependency import failed" }
    & $PythonExe -m unittest `
        tests.test_document_search_baselines `
        tests.test_document_search_environment `
        tests.test_document_search_evaluation `
        tests.test_document_search_mappo `
        tests.test_document_search_multiseed_evaluation `
        tests.test_multiseed_checkpoint_selection `
        tests.test_shared_interference_evaluator_config
    if ($LASTEXITCODE -ne 0) { throw "V9 verification tests failed" }
}
finally {
    Pop-Location
}
Write-Host "V9 project verification passed."
