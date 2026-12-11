# One-click launcher: local LFM3-1.7B Orchestrator (daily driver).
# Empirically verified fastest backend on Ryzen 5 5600 + RX 7600:
# CPU AVX2 (-ngl 0 -t 8) runs ~20-38 tok/s with 0 MiB VRAM used (leaves 100% of RX 7600 8 GB free!).
param(
    [string]$Model = "$PSScriptRoot\outputs\export_champion\champion_q8_0.gguf",
    [int]$Port = 8181,
    [int]$Threads = 8,
    [int]$Ctx = 4096,
    [int]$Ngl = 0
)

$ErrorActionPreference = 'Stop'

$Server = Join-Path $PSScriptRoot '.tools\llama-vulkan-b12939\llama-server.exe'
if (-not (Test-Path $Server)) {
    $LlamaDir = $env:LFM3_LLAMA_DIR
    if (-not $LlamaDir) { $LlamaDir = Join-Path $env:USERPROFILE 'AppData\Local\llama-cpp-rocm' }
    $Server = Join-Path $LlamaDir 'llama-server.exe'
    $Hip = Join-Path $LlamaDir 'hip-runtime'
    if (Test-Path $Hip) { $env:PATH = "$Hip;$(Split-Path $Server);$env:PATH" }
    if (-not (Test-Path $Server)) {
        throw "llama-server.exe nao encontrado em $Server nem em .tools\llama-vulkan-b12939\ - defina `$env:LFM3_LLAMA_DIR ou instale em .tools\llama-vulkan-b12939\"
    }
}
if (-not (Test-Path $Model)) {
    throw "GGUF nao encontrado: $Model"
}

$HostAddr = '127.0.0.1'
$LogFile  = Join-Path $PSScriptRoot 'logs\lfm3-orchestrator-server.log'
New-Item -ItemType Directory -Force -Path (Split-Path $LogFile) | Out-Null

$ServerArgs = @(
    '-m', $Model,
    '-ngl', "$Ngl",
    '-t', "$Threads",
    '-c', "$Ctx",
    '-np', '1',
    '-fa', 'on',
    '--host', $HostAddr,
    '--port', "$Port",
    '--no-warmup'
)

Write-Host "Starting LFM3-1.7B Orchestrator on http://${HostAddr}:${Port} (ngl=$Ngl, t=$Threads) ..."
$Proc = Start-Process -FilePath $Server -ArgumentList $ServerArgs `
    -WorkingDirectory (Split-Path $Server) `
    -RedirectStandardOutput "$LogFile.out" -RedirectStandardError $LogFile `
    -WindowStyle Hidden -PassThru
Write-Host "llama-server PID: $($Proc.Id)"

$Ready = $false
for ($i = 0; $i -lt 60; $i++) {
    if ($Proc.HasExited) { break }
    try {
        $Resp = Invoke-WebRequest -Uri "http://${HostAddr}:${Port}/health" -UseBasicParsing -TimeoutSec 2
        if ($Resp.StatusCode -eq 200) { $Ready = $true; break }
    } catch { }
    Start-Sleep -Milliseconds 500
}

if (-not $Ready) {
    Write-Warning "Servidor ainda nao respondeu /health; confira $LogFile"
} else {
    Write-Host "READY: http://${HostAddr}:${Port} (0 MiB VRAM usada quando ngl=0)"
    Write-Host ""
    Write-Host "Teste rapido:"
    Write-Host "  .\.venv-rocm\Scripts\python.exe scripts\orch.py `"acha todos os callers de parse_config em src/ e adiciona teste`""
    Write-Host "Modo interativo:"
    Write-Host "  .\.venv-rocm\Scripts\python.exe scripts\orch.py --interactive"
    Write-Host "Encerrar servidor:"
    Write-Host "  Stop-Process -Id $($Proc.Id)"
}
