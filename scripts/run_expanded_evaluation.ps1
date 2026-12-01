$ErrorActionPreference = "Stop"

$env:GROQ_CHAT_MODEL = "qwen/qwen3.8-27b"
$env:LOG_LEVEL = "WARNING"

$python = Join-Path $PSScriptRoot "..\venv\Scripts\python.exe"
$runner = Join-Path $PSScriptRoot "evaluate_expanded.py"

& $python $runner --system baseline --baseline-delay 18 --multi-delay 35
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

& $python $runner --system multi --baseline-delay 18 --multi-delay 35
exit $LASTEXITCODE
