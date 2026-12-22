"""Blind judging sheet: verbatim reuse vs template reuse with an ORACLE recommender (gold movie fills the slot).
    python scripts/reuse_judge.py make OUT KGSF_DIR N   |   python scripts/reuse_judge.py score OUT LABELS(01 string)"""
import collections, json, random, re, sys
import numpy as np
mode, out = sys.argv[1:3]
tr, te = (json.load(open(f'{out}/{s}.json')) for s in ('train', 'test'))
P = np.load(f'{out}/pick.npz')
if mode == 'make':
    title = {}
    for s in ('train', 'test'):
        for l in open(f'{sys.argv[3]}/data/{s}_data.jsonl'):
            for k, v in (json.loads(l)['movieMentions'] or {}).items():
                if v: title[k] = re.sub(r'\s*\(\d{4}\)\s*$', '', v).strip()
    pop = [m for m, _ in collections.Counter(m for r in tr for m in r['movies']).most_common(50)]
    rnd = random.Random(7)
    items = []
    for t in rnd.sample(range(len(te)), int(sys.argv[4])):
        r = te[t]
        fill = list(dict.fromkeys(r['movies'])) + [m for m in pop if m not in r['ctx_movies'] and m not in r['movies']]
        it = iter(fill)
        a, b = int(P['hist_raw_idx'][t]), int(P['hist_tpl_idx'][t])
        items.append((t, 'verbatim', tr[a]['r_raw'], float(P['hist_raw_sim'][t])))
        items.append((t, 'template', re.sub('MOVIESLOT', lambda _: title.get(next(it), 'a movie'), tr[b]['r_tpl']), float(P['hist_tpl_sim'][t])))
    rnd.shuffle(items)
    json.dump(items, open(f'{out}/key.json', 'w'))
    for i, (t, _, rep, _) in enumerate(items):
        print(f"{i}. H: {te[t]['h_raw'][-170:]}\n   U: {te[t]['q_raw'][-190:]}\n   => {rep[:200]}")
else:
    lab = sys.argv[3]; items = json.load(open(f'{out}/key.json')); assert len(lab) == len(items), (len(lab), len(items))
    ok = {(t, a): int(c) for (t, a, _, _), c in zip(items, lab)}
    ts = sorted({t for t, *_ in items}); sim = {(t, a): s for t, a, _, s in items}
    rs = np.random.RandomState(0)
    ci = lambda x: np.percentile([np.mean(rs.choice(x, len(x))) for _ in range(5000)], [2.5, 97.5]).round(3)
    for a in ('verbatim', 'template'):
        v = np.array([ok[t, a] for t in ts]); s = np.array([sim[t, a] for t in ts])
        mv = np.array([bool(te[t]['movies']) for t in ts])
        print(a, f'acceptable {v.mean():.1%} CI {ci(v)}; gold names movie {v[mv].mean():.1%} (n={mv.sum()}), else {v[~mv].mean():.1%} (n={(~mv).sum()})')
        for th in (.7, .8, .9):
            h = s >= th
            if h.any(): print(f'   thr {th}: hit {h.mean():.1%} (n={h.sum()}), acceptable among hits {v[h].mean():.1%}, safe reuse of all turns {(v*h).mean():.1%}')
    d = np.array([ok[t, 'template'] - ok[t, 'verbatim'] for t in ts])
    print('paired diff', d.mean().round(3), 'CI', ci(d), 'only-template', (d == 1).sum(), 'only-verbatim', (d == -1).sum())
