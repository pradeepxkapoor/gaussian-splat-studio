# Optional Windows x64 CPU models for the OpenCode evaluation. No global install.
$ErrorActionPreference = 'Stop'
$base = if ($env:STUDIO_LOCAL_MODELS) { $env:STUDIO_LOCAL_MODELS } else { Join-Path $PSScriptRoot 'local' }
New-Item -ItemType Directory -Path $base -Force | Out-Null
function Get-CheckedStudioAsset([string]$name,[string]$url,[string]$digest) {
    $target = Join-Path $base $name
    if (Test-Path -LiteralPath $target) {
        if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $digest) { throw "Existing file has a different hash: $name" }
        Write-Output "Already verified $name"
        return
    }
    $part = "$target.part"
    & curl.exe --fail --location --silent --show-error --proto '=https' --proto-redir '=https' --connect-timeout 30 --max-time 1200 --retry 2 --output $part $url
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $name" }
    if ((Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -ne $digest) { throw "Bad digest for $name" }
    Rename-Item -LiteralPath $part -NewName $name
    Write-Output "Verified $name"
}
Get-CheckedStudioAsset 'cpu.zip' 'https://github.com/ggml-org/llama.cpp/releases/download/b13331/llama-b13331-bin-win-cpu-x64.zip' '0bd6766ed70482cdc66a5cf51353df63129fdf85d85e963289ad05fcf413ff2f'
if (-not (Test-Path -LiteralPath (Join-Path $base 'cpu/llama-server.exe'))) {
    Expand-Archive -LiteralPath (Join-Path $base 'cpu.zip') -DestinationPath (Join-Path $base 'cpu')
}
Get-CheckedStudioAsset 'small.gguf' 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf' '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'
Get-CheckedStudioAsset 'medium.gguf' 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf' '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'
