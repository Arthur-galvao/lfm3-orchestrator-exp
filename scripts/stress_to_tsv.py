import csv, datetime, json, os, sys
scores, tsv, run_id, adapter = sys.argv[1:5]
rows = [json.loads(l) for l in open(scores, encoding='utf-8')]
n = len(rows)
d = sum(r['expected_mode'] == 'dispatch' for r in rows)
c = sum(r['expected_mode'] == 'clarify' for r in rows)
def m(k, den=n):
    return round(sum(r[k] for r in rows) / den, 4) if den else 0.0
header = open('results.tsv').readline().rstrip('\r\n').split('\t')
row = dict(timestamp_utc=datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'),
    run_id=run_id, split='stress', n=n, composite=m('composite'), format_valid=m('format_valid'),
    mode_acc=m('mode_correct'), over_asking_rate=m('over_asking', d),
    premature_dispatch_rate=m('premature_dispatch', c), adapter=adapter, few_shot=False)
new = not os.path.exists(tsv)
with open(tsv, 'a', newline='') as f:
    w = csv.DictWriter(f, header, delimiter='\t', restval='', extrasaction='ignore', lineterminator='\n')
    if new:
        w.writeheader()
    w.writerow(row)
print(row)
