"""Admission filter: only cache replies whose wording is not tied to one specific movie.

Arms   V  = verbatim, everything cached      VS = verbatim, only "safe" replies cached
       TS = safe replies, movie slots refilled by a co-mention recommender (never sees the gold reply)
    python scripts/safe_template.py make OUT KGSF_DIR N | score OUT LABELS
"""
import collections, json, math, random, re, sys
import numpy as np

GENRE = ('action comedy comedies horror scary thriller thrillers romance romantic drama dramas animated animation cartoon '
         'family kids kid children superhero superheroes marvel dc disney pixar sci-fi scifi fantasy western war musical '
         'documentary mystery crime suspense adventure funny hilarious sad heartwarming gory gore violent creepy '
         'classic old older new newer recent latest foreign holiday christmas zombie zombies vampire sports magic').split()
BOUND = re.compile(
    r"\b(about|star|stars|starring|starred|actor|actress|actors|cast|director|directed|plays|played|role|character|story|plot|"
    r"based|book|sequel|prequel|original|remake|reboot|version|franchise|series|trilogy|part|first one|second one|"
    r"he|she|him|her|his|they|them|their|\d0s|\d{4}|theat\w+|released?|coming out|comes out|ending|scenes?|soundtrack|"
    r"man|woman|guy|girl|boy|named?|" + '|'.join(map(re.escape, GENRE)) + r")\b", re.I)
# capitalised word that does not open a sentence and is not I/I'm/Hi... => probably a person or title in plain text
NAME = re.compile(r"(?<=[a-z,] )(?!I\b|I'|MOVIESLOT|OK\b|Ok\b|Hi\b|Hello\b|Yes\b|No\b|Have\b|Good\b|Great\b|What\b|You\b|Thank)[A-Z][a-z]+")


def safe(row, extra_entities):
    t = row['r_tpl']
    return not (BOUND.search(t) or NAME.search(t) or extra_entities)


class Recommender:
    """PMI-style co-mention scores between context (movies, genre words) and movies the recommender side names."""

    def __init__(self, rows):
        self.n = collections.Counter(); self.c = collections.Counter(); self.pair = collections.defaultdict(collections.Counter)
        for r in rows:
            for m in set(r['movies']):
                self.n[m] += 1
                for f in self.feats(r):
                    self.pair[f][m] += 1
            if r['movies']:
                self.c.update(self.feats(r))
        self.N = sum(1 for r in rows if r['movies'])
        self.pop = [m for m, _ in self.n.most_common(300)]

    @staticmethod
    def feats(r):
        words = set(re.findall(r'[a-z\-]+', (r['h_tpl'] + ' ' + r['q_tpl']).lower()))
        return ['m' + m for m in set(r['ctx_movies'])] + ['g' + g for g in GENRE if g in words]

    def top(self, r, k):
        s = collections.Counter({m: 1e-6 * self.n[m] for m in self.pop})
        for f in self.feats(r):
            for m, c in self.pair[f].items():
                if c >= 2:
                    s[m] += math.sqrt(c) * max(0, math.log(c * self.N / (self.n[m] * self.c[f])))
        return [m for m, _ in s.most_common(k + len(r['ctx_movies']) + 5) if m not in r['ctx_movies']][:k]


def main():
    mode, out = sys.argv[1:3]
    tr, te = (json.load(open(f'{out}/{s}.json')) for s in ('train', 'test'))
    ARMS = ('V', 'VS', 'TS')
    if mode == 'score':
        d = json.load(open(f'{out}/safe_key.json')); lab = sys.argv[3]
        assert len(lab) == len(d['items']), (len(lab), len(d['items']))
        ok = {(t, a): int(c) for (t, arms, _), c in zip(d['items'], lab) for a in arms}
        full = np.load(f'{out}/safe_full.npz'); words = np.array([len(r['q_raw'].split()) for r in te])
        rs = np.random.RandomState(0)
        for scope, sel in (('all turns', lambda t: True), ('requests >4 words', lambda t: words[t] > 4)):
            print('==', scope); pop = words > (4 if '>' in scope else -1)
            for th in (.7, .75, .8, .85):
                line = f' thr {th}'
                for a in ARMS:
                    v = np.array([ok[t, a] for t in d['turns'] if sel(t) and full[a][t] >= th])
                    h = (full[a][pop] >= th).mean()
                    lo, hi = np.percentile([rs.choice(v, len(v)).mean() for _ in range(3000)], [2.5, 97.5])
                    line += f' | {a}: hit {h:.1%} ok {v.mean():.1%} [{lo:.0%},{hi:.0%}] n={len(v)} safe-reuse {h*v.mean():.1%} bad {h*(1-v.mean()):.1%}'
                print(line)
        for a, b in (('V', 'VS'), ('VS', 'TS'), ('V', 'TS')):
            x = [(ok[t, b] - ok[t, a]) for t in d['turns'] if full[a][t] >= .7 and full[b][t] >= .7]
            print(f'paired {b}-{a} both hit@.7 n={len(x)}: {np.mean(x):+.3f}, better {x.count(1)}, worse {x.count(-1)}')
        for a in ARMS:
            g = collections.defaultdict(list)
            for t in d['turns']:
                if full[a][t] >= .7: g['reply names movie' if d['movie'][a][str(t)] else 'no movie'].append(ok[t, a])
            print(a, {k: f'{sum(v)}/{len(v)}' for k, v in g.items()})
        return
    src, n = sys.argv[3], int(sys.argv[4])
    exec(compile("class U(__import__('pickle').Unpickler):\n def find_class(s,m,n): raise ValueError(m+n)", 'u', 'exec'), globals())
    text_dict = U(open(f'{src}/data/text_dict.pkl', 'rb')).load()
    title = {}; linked = collections.defaultdict(set)
    for s in ('train', 'test'):
        for l in open(f'{src}/data/{s}_data.jsonl'):
            c = json.loads(l)
            for k, v in (c['movieMentions'] or {}).items():
                if v: title[k] = re.sub(r'\s*\(\d{4}\)\s*$', '', v).strip()
            if s == 'train':
                for m in c['messages']:
                    if m['senderWorkerId'] == c['respondentWorkerId']:
                        linked[c['conversationId']].add((re.sub(r'@(\d+)', 'MOVIESLOT', m['text']).strip(), bool(text_dict.get(m['text']))))
    ok = np.array([safe(r, any(e and x and x in r['r_tpl'] for x, e in linked[r['conv']])) for r in tr])
    has = np.array([bool(r['movies']) for r in tr])
    print(f'admitted {ok.mean():.1%} of replies; with movie {ok[has].mean():.1%}, without {ok[~has].mean():.1%}')
    E = lambda s, k: np.load(f'{out}/{s}_{k}.npy')
    J = lambda s, a: np.hstack([np.sqrt(.7) * E(s, 'q_' + a), np.sqrt(.3) * E(s, 'h_' + a)])
    def nn(q, c, keep):
        w = np.where(keep)[0]; c = c[w]; i, v = [], []
        for b in range(0, len(q), 1000):
            s = q[b:b + 1000] @ c.T; j = s.argmax(1); i.append(w[j]); v.append(s[np.arange(len(j)), j])
        return np.concatenate(i), np.concatenate(v)
    qr, cr, qt, ct = J('test', 'raw'), J('train', 'raw'), J('test', 'tpl'), J('train', 'tpl')
    pick = dict(V=nn(qr, cr, ok | True), VS=nn(qr, cr, ok), TS=nn(qt, ct, ok))
    np.savez(f'{out}/safe_full.npz', **{a: p[1] for a, p in pick.items()})
    rec = Recommender(tr)
    hit = [np.mean([bool(set(rec.top(r, k)) & set(r['movies'])) for r in random.Random(1).sample([r for r in te if r['movies']], 600)]) for k in (1, 10, 50)]
    print('slot recommender recall@1/10/50 vs gold:', np.round(hit, 3))
    old = {t for t, *_ in json.load(open(f'{out}/key.json'))}
    elig = [t for t in range(len(te)) if t not in old and max(p[1][t] for p in pick.values()) >= .7]
    rnd = random.Random(11); turns = rnd.sample(elig, n); items = []; movie = {a: {} for a in ARMS}
    for t in turns:
        reps = collections.defaultdict(list)
        for a in ARMS:
            r = tr[int(pick[a][0][t])]; movie[a][t] = bool(r['movies'])
            txt = r['r_raw']
            if a == 'TS':
                k = r['r_tpl'].count('MOVIESLOT'); it = iter(rec.top(te[t], k)); txt = re.sub('MOVIESLOT', lambda _: title.get(next(it, ''), 'a movie'), r['r_tpl'])
            if pick[a][1][t] >= .7: reps[txt].append(a)
        o = list(reps.items()); rnd.shuffle(o); items += [(t, arms, txt) for txt, arms in o]
    json.dump(dict(items=items, turns=turns, movie=movie), open(f'{out}/safe_key.json', 'w'))
    # score() indexes ok for every arm that hits
    last = None
    for i, (t, _, txt) in enumerate(items):
        if t != last: print(f"\nH: {te[t]['h_raw'][-150:]}\nU: {te[t]['q_raw'][-170:]}")
        last = t; print(f'  {i}=> {txt[:170]}')


main()
