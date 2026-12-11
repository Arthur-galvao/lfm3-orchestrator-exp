#!/usr/bin/env bash
source "$(dirname "$0")/qenv.sh"
stress sft_seed outputs/sft_seed_20261202/final results_l4_extra.tsv || echo FAIL_stress_seed
stress sft_v2 outputs/sft_v2_partial/final results_l4_extra.tsv || echo FAIL_stress_v2
$PY scripts/evaluate_l4_extra.py --model-id "$M" --run-id base_fair_1024 --splits ood --seed 42 --max-new-tokens 1024 --disable-cache || echo FAIL_base_ood
echo DONE_L4_EVALS
