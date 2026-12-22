"""Build the CRSLab-format ReDial (nltk) data from the public KGSF author repo.

CRSLab normally downloads redial_nltk.zip / kgsf_redial.zip from SharePoint.  When that host is
unreachable the same content can be rebuilt from https://github.com/Lancelot39/KGSF, which ships the
ReDial dialogs, the DBpedia sub-graph, the ConceptNet edges, the vocabulary and the copy masks.

    python scripts/prepare_redial.py /path/to/KGSF

NOTE: this is a reconstruction.  Split sizes equal the official ReDial/KGSF ones, but the files are not
byte-identical to CRSLab's archive, so expect small numeric differences to published CRSLab numbers.
"""
import collections
import json
import os
import pickle
import re
import sys

import numpy as np
from nltk.tokenize import NLTKWordTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_tok = NLTKWordTokenizer()


class SafeUnpickler(pickle.Unpickler):
    """Only plain containers: a pickle from the internet must not be able to run code."""

    def find_class(self, module, name):
        if (module, name) == ('collections', 'defaultdict'):
            return collections.defaultdict
        if module in ('builtins', '__builtin__') and name == 'list':
            return list
        raise pickle.UnpicklingError(f'blocked {module}.{name}')


def load_pickle(path):
    with open(path, 'rb') as f:
        return SafeUnpickler(f).load()


def tokenize(text):
    """nltk word tokenisation with '@123' movie mentions kept as one token (as in KGSF)."""
    toks = [t for s in re.split(r'(?<=[.!?])\s+', text) for t in _tok.tokenize(s)]
    out, i = [], 0
    while i < len(toks):
        if toks[i] == '@' and i + 1 < len(toks):
            out.append('@' + toks[i + 1])
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return out


def main(src):
    p = lambda *a: os.path.join(src, *a)
    entity2id = load_pickle(p('data', 'entity2entityId.pkl'))
    id2entity = load_pickle(p('data', 'id2entity.pkl'))
    movie_ids = load_pickle(p('data', 'movie_ids.pkl'))
    subkg = load_pickle(p('data', 'subkg.pkl'))
    text_dict = load_pickle(p('data', 'text_dict.pkl'))
    word2id = json.load(open(p('key2index_3rd.json'), encoding='utf-8'))
    tok2ind = {'__pad__': 0, '__start__': 1, '__end__': 2, '__unk__': 3}
    tok2ind.update(json.load(open(p('word2index_redial.json'), encoding='utf-8')))
    assert sorted(tok2ind.values()) == list(range(len(tok2ind)))

    out = os.path.join(ROOT, 'data', 'dataset', 'redial', 'nltk')
    os.makedirs(out, exist_ok=True)

    def dump(name, obj):
        with open(os.path.join(out, name), 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False)

    n_tok = n_unk = 0
    for split in ('train', 'valid', 'test'):
        convs = []
        for line in open(p('data', f'{split}_data.jsonl'), encoding='utf-8'):
            raw = json.loads(line)
            mentions = raw['movieMentions'] or {}
            dialog = []
            for i, m in enumerate(raw['messages']):
                text = tokenize(m['text'])
                n_tok += len(text)
                n_unk += sum(t not in tok2ind for t in text)
                movies = [id2entity.get(int(t[1:])) for t in text if t[0] == '@' and t[1:] in mentions]
                dialog.append({
                    'utt_id': i,
                    'role': 'Recommender' if m['senderWorkerId'] == raw['respondentWorkerId'] else 'Seeker',
                    'text': text,
                    'movies': [e for e in movies if e in entity2id],
                    'entity': [e for e in text_dict.get(m['text'], []) if e in entity2id],
                    'word': [t.lower() for t in text if t.lower() in word2id],
                })
            convs.append({'conv_id': raw['conversationId'], 'dialog': dialog})
        dump(f'{split}_data.json', convs)
        print(split, len(convs), 'dialogs')
    print(f'unk rate {n_unk / n_tok:.4%} of {n_tok} tokens')

    dump('token2id.json', tok2ind)
    dump('entity2id.json', entity2id)
    dump('concept2id.json', word2id)
    dump('dbpedia_subkg.json', {str(k): v for k, v in subkg.items()})
    dump('movie_ids.json', movie_ids)
    with open(p('conceptnet_edges2nd.txt'), encoding='utf-8') as f, \
            open(os.path.join(out, 'conceptnet_subkg.txt'), 'w', encoding='utf-8') as g:
        g.write(f.read())

    mask = np.load(p('mask4key.npy'), allow_pickle=False) + np.load(p('mask4movie.npy'), allow_pickle=False)
    assert len(mask) == len(tok2ind)
    model_dir = os.path.join(ROOT, 'data', 'model', 'kgsf', 'ReDial')
    os.makedirs(model_dir, exist_ok=True)
    np.save(os.path.join(model_dir, 'copy_mask.npy'), mask > 0)

    # mark as built so CRSLab does not try to download
    for d, v in ((out, '0.31'), (model_dir, '0.2')):
        with open(os.path.join(d, '.built'), 'w') as f:
            f.write(f'rebuilt from Lancelot39/KGSF\n{v}')


if __name__ == '__main__':
    main(sys.argv[1])
