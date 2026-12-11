import csv, json, random, shutil, sys
from pathlib import Path
SEED = 'outputs/sft_seed_20261202/final'
V2 = 'outputs/sft_v2_partial/final'
V3 = 'outputs/sft_v3_balanced/final'
C = {'sft_seed_full': SEED, 'sft_v2_partial_630': V2, 'sft_v3_balanced': V3}
for n in ('soup_a25', 'soup_a50', 'soup_a75', 'soup_a35', 'soup_a60', 'soup3_a', 'soup3_b', 'soup3_c'):
    C[n] = 'outputs/' + n
ALIAS = {'sft_seed': 'sft_seed_full', 'sft_v2': 'sft_v2_partial_630'}

def data():
    seed = [l for l in open('data/train_seed.jsonl') if l.strip()]
    by = {'clarify': [], 'dispatch': []}
    for l in open('data/train_expanded_v2.jsonl'):
        if l.strip():
            by[json.loads(l)['gold']['expected_mode']].append(l)
    n = min(len(by['clarify']), len(by['dispatch']), 360)
    rng = random.Random(42)
    out = seed * 3 + rng.sample(by['clarify'], n) + rng.sample(by['dispatch'], n)
    rng.shuffle(out)
    open('data/train_v3_balanced.jsonl', 'w').write(''.join(l.rstrip() + '\n' for l in out))
    print('DATA_V3 seed', len(seed), 'per_mode', n, 'total', len(out))

def soup():
    from safetensors.torch import load_file, save_file
    W = {'soup3_a': (0.125, 0.375, 0.5), 'soup3_b': (0.0, 0.3, 0.7), 'soup3_c': (0.15, 0.55, 0.3)}
    src = [Path(SEED), Path(V2), Path(V3)]
    cfg = [json.loads((p / 'adapter_config.json').read_text()) for p in src]
    for k in ('r', 'lora_alpha', 'use_rslora', 'use_dora'):
        assert len({c.get(k) for c in cfg}) == 1, k
    assert len({tuple(sorted(c['target_modules'])) for c in cfg}) == 1
    t = [load_file(p / 'adapter_model.safetensors') for p in src]
    assert all(x.keys() == t[0].keys() for x in t)
    for name, w in W.items():
        out = Path(C[name])
        shutil.copytree(V2, out, dirs_exist_ok=True)
        mix = {k: sum(a * x[k].float() for a, x in zip(w, t)).to(t[0][k].dtype) for k in t[0]}
        save_file(mix, out / 'adapter_model.safetensors', metadata={'format': 'pt'})
        print('SOUP3_OK', name, w)

def table():
    r = {}
    for f in ('results.tsv', 'results_l4_extra.tsv'):
        for x in csv.DictReader(open(f), delimiter='\t'):
            k = ALIAS.get(x['run_id'], x['run_id'])
            if k in C and x['n'] == '90':
                r.setdefault(k, {})[x['split']] = tuple(float(x[c] or 0) for c in ('composite', 'over_asking_rate', 'premature_dispatch_rate'))
    return r

def top2():
    s = [(max(0, v['stress'][1] - 0.10) + max(0, v['stress'][2] - 0.15), -v['stress'][0], k) for k, v in table().items() if k.startswith(('soup3', 'soup_a35', 'soup_a60')) and 'stress' in v]
    print(' '.join(k for _, _, k in sorted(s)[:2]))

def champion():
    s = []
    for k, v in table().items():
        if {'id', 'ood', 'stress'} <= v.keys():
            m = [sum(v[p][i] for p in ('id', 'ood', 'stress')) / 3 for i in range(3)]
            bad = max(0, m[1] - 0.10) + max(0, m[2] - 0.15)
            s.append((bad, -m[0], k))
            print('CANDIDATE', k, 'comp', round(m[0], 4), 'ask', round(m[1], 4), 'prem', round(m[2], 4), file=sys.stderr)
    best = sorted(s)[0]
    if best[0] > 0:
        print('WARN_NO_CANDIDATE_MEETS_CONSTRAINTS', file=sys.stderr)
    print(C[best[2]])

{'data': data, 'soup': soup, 'top2': top2, 'champion': champion}[sys.argv[1]]()
