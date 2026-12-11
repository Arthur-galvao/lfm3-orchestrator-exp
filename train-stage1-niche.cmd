@echo off
setlocal
cd /d "%~dp0"

set "RESUME_FLAG="
if exist "outputs\eggroll_v7_stage1_niche\state.json" (
    set "RESUME_FLAG=--resume"
    echo Retomando Etapa 1 Top-3 Niche EGGROLL de outputs\eggroll_v7_stage1_niche ...
) else (
    echo Iniciando Etapa 1 Top-3 Niche EGGROLL a partir de outputs\eggroll_v6_elitist\best ...
)

.\.venv-rocm\Scripts\python.exe scripts\train_eggroll_niche.py ^
    --base-gguf outputs\export_base\lfm3_base_q8_0.gguf ^
    --init-adapter outputs\eggroll_v6_elitist\best ^
    --output-dir outputs\eggroll_v7_stage1_niche ^
    %RESUME_FLAG% ^
    --generations 20 ^
    --pairs-per-parent 1 ^
    --crossovers 2 ^
    --batch-prompts 4 ^
    --rank 4 ^
    --sigma-init 0.045 ^
    --sigma-min 0.008 ^
    --sigma-max 0.095 ^
    --min-margin 0.002 ^
    --niche-floor 0.08 ^
    --max-new-tokens 384 ^
    --use-inkling-judge ^
    --judge-topk 4 ^
    --det-weight 0.30 ^
    --judge-weight 0.70 ^
    --val-every 4 ^
    --lfm-threads 6 ^
    --lfm-ngl 99 ^
    --lfm-port 8190 ^
    --judge-port 8179 ^
    --judge-ctx 4096 ^
    --judge-threads 6 ^
    %*
