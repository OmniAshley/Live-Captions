# Run from PowerShell. No downloads, builds, or background process creation.
[CmdletBinding()]
param(
    [string]$ServerPath,
    [string]$ModelPath,
    [string]$Language = "hi",
    [ValidateRange(1, 65535)][int]$Port = 8080,
    [ValidateRange(1, 256)][int]$Threads = 4,
    [switch]$NoGpu
)
$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$engineRoot = Join-Path $projectRoot "engine\whisper.cpp"
if (-not $ServerPath) {
    $candidates = @(
        (Join-Path $engineRoot "build\bin\Release\whisper-server.exe"),
        (Join-Path $engineRoot "build\bin\whisper-server.exe"),
        (Join-Path $engineRoot "whisper-server.exe")
    )
    $ServerPath = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}
if (-not $ServerPath -or -not (Test-Path -LiteralPath $ServerPath -PathType Leaf)) {
    throw "whisper-server.exe was not found. Build it as described in README.md, or pass -ServerPath 'C:\path\whisper-server.exe'."
}
if (-not $ModelPath) { $ModelPath = Join-Path $engineRoot "models\ggml-small.bin" }
if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
    throw "Model does not exist: $ModelPath. Pass -ModelPath with an existing multilingual GGML model."
}
if ($Language -ne "en" -and (Split-Path -Leaf $ModelPath) -match '\.en(?:-|\.)') {
    throw "An English-only .en model cannot transcribe Hindi. Select a multilingual model."
}
$resolvedServer = (Resolve-Path -LiteralPath $ServerPath).Path
$resolvedModel = (Resolve-Path -LiteralPath $ModelPath).Path
$serverArgs = @("--model", $resolvedModel, "--language", $Language,
                "--host", "127.0.0.1", "--port", "$Port", "--threads", "$Threads",
                "--max-context", "0", "--suppress-nst")
if ($NoGpu) { $serverArgs += "--no-gpu" }
Write-Host "Server: $resolvedServer"
Write-Host "Model: $resolvedModel | Language: $Language | Port: $Port"
Write-Host "Keep this terminal open. Run python main.py --doctor in another terminal."
& $resolvedServer @serverArgs
if ($LASTEXITCODE -ne 0) { throw "Whisper server exited with code $LASTEXITCODE" }
