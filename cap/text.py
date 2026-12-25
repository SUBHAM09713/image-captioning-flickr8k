"""Tokenising, the vocabulary, and caption metrics (BLEU-1..4 and CIDEr-D from the COCO caption toolkit)."""
from __future__ import annotations

import contextlib
import io
import re
from collections import Counter

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"


def tokenise(s: str) -> list[str]:
    return re.findall(r"[a-z]+", s.lower())


class Vocab:
    def __init__(self, captions: list[str], min_count: int = 5):
        c = Counter(w for s in captions for w in tokenise(s))
        self.itos = [PAD, BOS, EOS, UNK] + sorted(w for w, n in c.items() if n >= min_count)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, s: str, max_len: int = 30) -> list[int]:
        ids = [self.stoi.get(w, 3) for w in tokenise(s)][: max_len - 2]
        return [1] + ids + [2]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == 2:
                break
            if i > 2:
                out.append(self.itos[i])
        return " ".join(out)


def scores(refs: dict[int, list[str]], hyps: dict[int, str]) -> dict:
    """Corpus BLEU-1..4 and CIDEr-D, on lower-cased word tokens (PTB tokeniser replaced by a regex, so no Java)."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    gts = {k: [" ".join(tokenise(r)) for r in v] for k, v in refs.items()}
    res = {k: [" ".join(tokenise(hyps[k])) or "a"] for k in refs}
    with contextlib.redirect_stdout(io.StringIO()):           # the BLEU scorer prints debug lines
        b, _ = Bleu(4).compute_score(gts, res)
    c, _ = Cider().compute_score(gts, res)
    return {"BLEU-1": round(100 * b[0], 1), "BLEU-4": round(100 * b[3], 1), "CIDEr": round(100 * c, 1)}


def diversity(hyps: dict[int, str], train_captions: list[str]) -> dict:
    """How generic are the captions? Distinct captions, words used, and copies of a training caption."""
    seen = {" ".join(tokenise(s)) for s in train_captions}
    h = [" ".join(tokenise(s)) for s in hyps.values()]
    return {"distinct_captions_%": round(100 * len(set(h)) / len(h), 1),
            "words_used": len({w for s in h for w in s.split()}),
            "copied_from_training_%": round(100 * sum(s in seen for s in h) / len(h), 1),
            "mean_length": round(sum(len(s.split()) for s in h) / len(h), 1)}
