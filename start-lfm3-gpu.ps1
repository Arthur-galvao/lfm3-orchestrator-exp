# Quick GPU launcher for LiquidAI/LFM3-1.7B on AMD Radeon RX 7600 (8 GB VRAM).
# Empirically verified fastest backend on RX 7600 (2026-12-04):
#   Vulkan b12939 (-ngl 99 -fa on, KV f16/f16):
#     Q8_0 -> ~89-105 tok/s decode, 2,586-3,439 tok/s prefill (79 tok/s @ 16K ctx)
#
# Models exposed for side-by-side comparison:
#   - lfm3-v6-gen5  (EGGROLL v6 Elitista Gen 5, Q8_0)
#   - lfm3-soup-a25 (Champion soup_a25, Q8_0)
#   - lfm3-base     (LiquidAI/LFM3-1.7B Vanilla Base, Q8_0)
#
# Usage:
#   .\start-lfm3-gpu.cmd                       # Router mode (all 3 models on demand, max 1 in VRAM)
#   .\start-lfm3-gpu.cmd -Preset v6-gen5       # Single model: EGGROLL v6 Gen 5
#   .\start-lfm3-gpu.cmd -Preset soup-a25      # Single model: soup_a25 champion
#   .\start-lfm3-gpu.cmd -Preset base          # Single model: Vanilla Base
#   .\start-lfm3-gpu.cmd -Model path\to.gguf   # Single custom GGUF
param(
    [ValidateSet('router', 'v6-gen5', 'soup-a25', 'base')]
    [string]$Preset = 'router',
    [string]$Model = '',
    [int]$Port = 8181,
    [int]$Ctx = 262144,
    [int]$Threads = 8,
    [switch]$Foreground
)

$ErrorActionPreference = 'Stop'

$Server = Join-Path $PSScriptRoot '.tools\llama-vulkan-b12939\llama-server.exe'
if (-not (Test-Path $Server)) {
    throw "Vulkan llama-server b12939 nao encontrado em: $Server"
}

$PresetMap = @{
    'v6-gen5'  = Join-Path $PSScriptRoot 'outputs\export_eggroll_v6\eggroll_v6_gen5_q8_0.gguf'
    'soup-a25' = Join-Path $PSScriptRoot 'outputs\export_champion\champion_q8_0.gguf'
    'base'     = Join-Path $PSScriptRoot 'outputs\export_base\lfm3_base_q8_0.gguf'
}

$HostAddr = '127.0.0.1'
$LogFile  = Join-Path $PSScriptRoot 'logs\lfm3-gpu-server.log'
New-Item -ItemType Directory -Force -Path (Split-Path $LogFile) | Out-Null

# Kill any existing llama-server listening on the same port to avoid bind failures.
$Existing = Get-NetTCPConnection -LocalAddress $HostAddr -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($Existing) {
    foreach ($Conn in $Existing) {
        $P = Get-Process -Id $Conn.OwningProcess -ErrorAction SilentlyContinue
        if ($P -and $P.ProcessName -eq 'llama-server') {
            Write-Host "Encerrando llama-server anterior na porta $Port (PID $($P.Id))..."
            Stop-Process -Id $P.Id -Force
            Start-Sleep -Milliseconds 400
        }
    }
}

if ($Model -ne '') {
    if (-not (Test-Path $Model)) { throw "GGUF nao encontrado: $Model" }
    $ModeLabel = "Single GGUF ($Model)"
    $ServerArgs = @(
        '-m', $Model,
        '-ngl', '99', '-fa', 'on', '-c', "$Ctx", '-np', '1',
        '-b', '2048', '-ub', '512', '-t', "$Threads",
        '--jinja', '--no-reasoning-preserve',
        '--temp', '0.1', '--top-k', '50', '--repeat-penalty', '1.1',
        '--host', $HostAddr, '--port', "$Port"
    )
} elseif ($Preset -eq 'router') {
    $PresetIni = Join-Path $PSScriptRoot 'lfm3-gpu-presets.ini'
    if (-not (Test-Path $PresetIni)) { throw "Preset INI nao encontrado: $PresetIni. Copie lfm3-gpu-presets.example.ini para esse nome e ajuste os caminhos dos GGUF." }
    $ModeLabel = "Router GPU (3 modelos sob demanda: lfm3-v6-gen5, lfm3-soup-a25, lfm3-base; max 1 na VRAM)"
    $ServerArgs = @(
        '--models-preset', $PresetIni,
        '--models-max', '1',
        '--models-autoload',
        '--host', $HostAddr, '--port', "$Port"
    )
} else {
    $TargetGguf = $PresetMap[$Preset]
    if (-not (Test-Path $TargetGguf)) { throw "GGUF do preset '$Preset' nao encontrado: $TargetGguf" }
    $ModeLabel = "Preset '$Preset' ($(Split-Path $TargetGguf -Leaf))"
    $ServerArgs = @(
        '-m', $TargetGguf,
        '-ngl', '99', '-fa', 'on', '-c', "$Ctx", '-np', '1',
        '-b', '2048', '-ub', '512', '-t', "$Threads",
        '--jinja', '--no-reasoning-preserve',
        '--temp', '0.1', '--top-k', '50', '--repeat-penalty', '1.1',
        '--host', $HostAddr, '--port', "$Port"
    )
}

Write-Host "Iniciando LFM3-1.7B GPU (Vulkan b12939, RX 7600) em http://${HostAddr}:${Port}/v1"
Write-Host "Modo: $ModeLabel"

if ($Foreground) {
    Push-Location (Split-Path $Server)
    try { & $Server @ServerArgs } finally { Pop-Location }
    exit $LASTEXITCODE
}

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
    Start-Sleep -Milliseconds 300
}

if (-not $Ready) {
    Write-Warning "Servidor nao respondeu /health; confira $LogFile"
    if (Test-Path $LogFile) { Get-Content $LogFile -Tail 20 }
    exit 1
}

Write-Host "READY: http://${HostAddr}:${Port}/v1 (RX 7600 Vulkan ~90-105 tok/s)"
Write-Host ""
Write-Host "Modelos no OpenCode (Desktop ou opencode-cli.exe v2.2.7):"
Write-Host '  local-lfm3/lfm3-v6-gen5   (EGGROLL v6 Gen 5)'
Write-Host '  local-lfm3/lfm3-soup-a25  (Campeao soup_a25)'
Write-Host '  local-lfm3/lfm3-base      (Base Vanilla)'
Write-Host ""
Write-Host "Comparar os 3 lado a lado no mesmo prompt:"
Write-Host '  .\compare3.cmd "seu prompt aqui"'
Write-Host ""
Write-Host "Encerrar servidor: Stop-Process -Id $($Proc.Id)"
