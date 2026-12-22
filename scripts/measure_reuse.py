"""How much of ReDial can be answered from *another* conversation's cached reply?

Compares verbatim replies with replies whose movie mentions are masked ("[MOVIE]" templates).
Cache = train dialogs, queries = test dialogs. No CRS model is involved.

    python scripts/measure_reuse.py prep  KGSF_DIR OUT      # build turns
    python scripts/measure_reuse.py embed OUT MODEL_DIR KEY # KEY: q_raw q_tpl h_raw h_tpl r_raw r_tpl
    python scripts/measure_reuse.py report OUT
"""
import collections
import json
import os
import re
import sys

import numpy as np

MENTION = re.compile(r'@(\d+)')
MASK = 'MOVIESLOT'


def norm(s):
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', s.lower()).split())


def prep(src, out):
    for split in ('train', 'test'):
        rows = []
        for line in open(f'{src}/data/{split}_data.jsonl', encoding='utf-8'):
            c = json.loads(line)
            title = {k: re.sub(r'\s*\(\d{4}\)\s*$', '', (v or 'a movie')).strip()
                     for k, v in (c['movieMentions'] or {}).items()}
            utts = []
            for m in c['messages']:
                rec = m['senderWorkerId'] == c['respondentWorkerId']
                if utts and utts[-1][0] == rec:
                    utts[-1][1] += ' ' + m['text']
                else:
                    utts.append([rec, m['text']])
            raw = lambda t: MENTION.sub(lambda x: title.get(x[1], 'a movie'), t).strip()
            tpl = lambda t: MENTION.sub(MASK, t).strip()
            for i, (rec, text) in enumerate(utts):
                if not rec or i == 0 or not text.strip():
                    continue
                hist = [t for _, t in utts[max(0, i - 3):i - 1]]
                rows.append(dict(
                    conv=c['conversationId'], turn=i, last=i >= len(utts) - 2,
                    q_raw=raw(utts[i - 1][1]), q_tpl=tpl(utts[i - 1][1]),
                    h_raw=raw(' | '.join(hist)), h_tpl=tpl(' | '.join(hist)),
                    r_raw=raw(text), r_tpl=tpl(text),
                    movies=MENTION.findall(text),
                    ctx_movies=[x for _, t in utts[:i] for x in MENTION.findall(t)]))
        json.dump(rows, open(f'{out}/{split}.json', 'w'))
        print(split, len(rows), 'recommender turns;',
              f"{np.mean([bool(r['movies']) for r in rows]):.1%} mention a movie")


def embed(out, model_dir, key):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f'{model_dir}/tokenizer.json')
    tok.enable_truncation(128)
    tok.enable_padding()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(f'{model_dir}/model.onnx', so, providers=['CPUExecutionProvider'])
    for split in ('test', 'train'):
        texts = [r[key].replace(MASK, 'the movie') for r in json.load(open(f'{out}/{split}.json'))]
        uniq = sorted(set(texts), key=len)
        vec = {}
        for i in range(0, len(uniq), 64):
            enc = tok.encode_batch(uniq[i:i + 64])
            ids = np.array([e.ids for e in enc], np.int64)
            mask = np.array([e.attention_mask for e in enc], np.int64)
            h = sess.run(None, dict(input_ids=ids, attention_mask=mask, token_type_ids=ids * 0))[0]
            v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
            vec.update(zip(uniq[i:i + 64], v.astype(np.float32)))
        np.save(f'{out}/{split}_{key}.npy', np.stack([vec[t] for t in texts]))
        print(key, split, len(texts), 'rows', len(uniq), 'unique', flush=True)


def nearest(q, c, k=1):
    idx, sim = [], []
    for i in range(0, len(q), 1000):
        s = q[i:i + 1000] @ c.T
        j = s.argmax(1)
        idx.append(j)
        sim.append(s[np.arange(len(j)), j])
    return np.concatenate(idx), np.concatenate(sim)


def report(out):
    tr, te = (json.load(open(f'{out}/{s}.json')) for s in ('train', 'test'))
    E = lambda s, k: np.load(f'{out}/{s}_{k}.npy')
    has = np.array([bool(r['movies']) for r in te])
    print(f'cache {len(tr)} turns, queries {len(te)} turns, {has.mean():.1%} of replies name a movie')

    print('\n[1] ceiling: does ANY cached reply equal the gold reply (normalised exact match)?')
    for frac in (.125, .25, .5, 1):
        convs = sorted({r['conv'] for r in tr})
        keep = set(np.random.RandomState(0).permutation(convs)[:int(len(convs) * frac)])
        line = f'  cache={len(keep):5d} dialogs'
        for k in ('r_raw', 'r_tpl'):
            pool = {norm(r[k]) for r in tr if r['conv'] in keep}
            m = np.array([norm(r[k]) in pool for r in te])
            line += f' | {k}: all {m.mean():.1%}, movie {m[has].mean():.1%}, no-movie {m[~has].mean():.1%}'
        print(line)

    print('\n[2] ceiling: best embedding similarity of any cached reply to the gold reply')
    for k in ('r_raw', 'r_tpl'):
        _, s = nearest(E('test', k), E('train', k))
        print(f'  {k}: ' + ', '.join(f'>={t}: all {np.mean(s >= t):.1%} movie {np.mean(s[has] >= t):.1%}'
                                    for t in (.8, .9, .95)))

    print('\n[3] real lookup: nearest cached request, reply taken from there')
    pick = {}
    w = .7
    joint = lambda s, a, b: np.hstack([np.sqrt(w) * E(s, a), np.sqrt(1 - w) * E(s, b)])
    for name, f in dict(last_utt_raw=lambda s: E(s, 'q_raw'), last_utt_tpl=lambda s: E(s, 'q_tpl'),
                        hist_raw=lambda s: joint(s, 'q_raw', 'h_raw'),
                        hist_tpl=lambda s: joint(s, 'q_tpl', 'h_tpl')).items():
        idx, sim = nearest(f('test'), f('train'))
        pick[name] = (idx, sim)
        cached_movie = np.array([bool(tr[i]['movies']) for i in idx])
        wrong = np.array([bool(tr[i]['movies']) and not set(tr[i]['movies']) & set(r['movies'])
                          for i, r in zip(idx, te)])
        already = np.array([bool(set(tr[i]['movies']) & set(r['ctx_movies'])) for i, r in zip(idx, te)])
        for t in (0, .7, .8, .9, .95):
            h = sim >= t
            print(f'  {name:13s} thr={t:<4} hit {h.mean():6.1%} | cached reply names a movie {cached_movie[h].mean():.1%}'
                  f' | names only non-gold movies {wrong[h].mean():.1%} | movie already discussed {already[h].mean():.1%}')
    np.savez(f'{out}/pick.npz', **{f'{k}_{n}': v for k, p in pick.items() for n, v in zip(('idx', 'sim'), p)})


if __name__ == '__main__':
    {'prep': prep, 'embed': embed, 'report': report}[sys.argv[1]](*sys.argv[2:])
