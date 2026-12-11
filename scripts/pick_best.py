import csv, sys
C = {'sft_seed_full': 'outputs/sft_seed_20261202/final',
     'sft_v2_partial_630': 'outputs/sft_v2_partial/final',
     'soup_a25': 'outputs/soup_a25', 'soup_a50': 'outputs/soup_a50', 'soup_a75': 'outputs/soup_a75',
     'grpo_a100': 'outputs/grpo_a100/final', 'eggroll_a100': 'outputs/eggroll_a100/best'}
r = {}
for row in csv.DictReader(open('results.tsv'), delimiter='\t'):
    if row['run_id'] in C and row['split'] in ('id', 'ood') and row['n'] == '90':
        r.setdefault(row['run_id'], {})[row['split']] = (float(row['composite']), float(row['over_asking_rate']))
scored = []
for k, v in r.items():
    if len(v) == 2:
        comp = (v['id'][0] + v['ood'][0]) / 2
        ask = (v['id'][1] + v['ood'][1]) / 2
        print('CANDIDATE', k, round(comp, 4), round(ask, 4), file=sys.stderr)
        if ask <= 0.10:
            scored.append((comp, k))
print(C[max(scored)[1]] if scored else C['sft_v2_partial_630'])
