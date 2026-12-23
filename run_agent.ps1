param(
    [ValidateSet('dev', 'test')][string]$Split = 'test',
    [string]$Output = ''
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not $Output) { $Output = "output/${Split}_agent_final" }
$py = if ($env:PYTHON) { $env:PYTHON } else { 'python' }
$model = if ($env:IR_AGENT_MODEL) { $env:IR_AGENT_MODEL } else { 'Qwen/Qwen3-30B-A3B-Instruct-2507-FP8' }
$baseUrl = if ($env:IR_AGENT_BASE_URL) { $env:IR_AGENT_BASE_URL } else { 'http://127.0.0.1:8130/v1' }

Write-Host '[1/4] Build retrieval indexes if needed'
if (-not (Test-Path 'index/fts5_norm.db')) {
    & $py scripts/build_index.py --corpus corpus --output index/fts5_norm.db --normalize
}
if (-not (Test-Path 'index/fts5_content.db')) {
    & $py scripts/build_index.py --corpus corpus --output index/fts5_content.db --normalize --drop-stopwords
}

Write-Host "[2/4] Run agent on all $Split questions (model=$model, baseUrl=$baseUrl)"
if ((Test-Path $Output) -and (Get-ChildItem $Output -Force -ErrorAction SilentlyContinue)) {
    throw "Output directory is not empty: $Output. Choose a fresh directory."
}
& $py run.py --split $Split --agent agent.agent_solution --method-type agent `
    --method-label qwen3-30b-agent-v1 --model-label $model --output $Output

Write-Host '[3/4] Validate results, traces, citations and budgets'
& $py check_results.py --split $Split --run-dir $Output --submission
if ($Split -ne 'test') {
    Write-Host '[4/4] Evaluate with labels'
    & $py evaluate.py --split $Split --run-dir $Output
}
Write-Host "Done. Results: $Output"
