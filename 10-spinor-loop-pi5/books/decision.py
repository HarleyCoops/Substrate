"""Three-action probe on frozen HVAC patch states and word features."""
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from guide import normalize

ACTIONS = ('ANSWER', 'LOOKUP', 'CLARIFY')
DATA = Path(__file__).with_name('routing')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def terms(text):
    words = normalize(text).split()
    return set(words) | {a+' '+b for a, b in zip(words, words[1:])}


def lexical(text, vocab):
    keys = terms(text)
    words = torch.tensor([float(k in keys) for k in vocab])
    return F.normalize(words, dim=0)


def features(net, text, vocab):
    query = normalize(text) or '?'
    ids = torch.tensor([list(query.encode())])
    states, _ = net.encode(ids, loops=3)
    return states[0].mean(0), lexical(query, vocab)


def combine(states, words, center):
    return torch.cat([F.normalize(states-center, dim=-1), words], dim=-1)


class Decision:
    def __init__(self, checkpoint):
        data = json.loads((DATA/'head.json').read_text())
        if data['checkpoint'] != digest(checkpoint) or data['actions'] != list(ACTIONS):
            raise ValueError('Incompatible HVAC routing head')
        self.vocab = data['vocab']
        self.center = torch.tensor(data['center'])
        self.weights = torch.tensor(data['weights'])
        self.word_weights = torch.tensor(data['word_weights'])

    def words_only(self, question):
        scores = lexical(question, self.vocab) @ self.word_weights
        if scores.abs().max() == 0:
            return 'CLARIFY'
        return ACTIONS[int(scores.argmax())]

    @torch.inference_mode()
    def propose(self, net, question):
        state, words = features(net, question, self.vocab)
        scores = combine(state, words, self.center) @ self.weights
        return ACTIONS[int(scores.argmax())]
