"""Image features from a frozen ResNet-50 and a small transformer decoder that writes the caption."""
from __future__ import annotations

import torch
import torch.nn as nn


class Captioner(nn.Module):
    """Transformer decoder over image features.

    grid=True: the decoder attends over the 7x7 = 49 regions of the ResNet feature map
               (it can look at different parts of the image for different words).
    grid=False: it only gets one vector, the average of the 49 (a "show and tell"-style bottleneck).
    """

    def __init__(self, vocab: int, d: int = 512, layers: int = 3, heads: int = 8, feat: int = 2048,
                 max_len: int = 30, dropout: float = 0.3, grid: bool = True):
        super().__init__()
        self.grid = grid
        self.proj = nn.Sequential(nn.Linear(feat, d), nn.LayerNorm(d), nn.Dropout(dropout))
        self.region_pos = nn.Parameter(torch.zeros(1, 49, d))
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.out = nn.Linear(d, vocab)
        self.out.weight = self.emb.weight                     # tie input and output word embeddings
        nn.init.normal_(self.pos, std=0.02); nn.init.normal_(self.region_pos, std=0.02)
        # tied embeddings need small weights (std d^-1/2, as in the Transformer paper); PyTorch's default N(0, 1)
        # makes the initial logits huge
        nn.init.normal_(self.emb.weight, std=d ** -0.5)
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def memory(self, feats):                                  # feats: B × 49 × 2048
        if self.grid:
            return self.proj(feats) + self.region_pos
        return self.proj(feats.mean(1, keepdim=True))

    def forward(self, feats, tokens, memory=None):
        m = self.memory(feats) if memory is None else memory
        L = tokens.shape[1]
        x = self.emb(tokens) * (self.emb.embedding_dim ** 0.5) + self.pos[:, :L]
        mask = torch.triu(torch.full((L, L), float("-inf"), device=tokens.device), 1)
        h = self.dec(x, m, tgt_mask=mask, tgt_key_padding_mask=tokens == 0)
        return self.out(h)


@torch.no_grad()
def greedy(model, feats, max_len=25):
    model.eval()
    m = model.memory(feats)
    seq = torch.ones(len(feats), 1, dtype=torch.long, device=feats.device)
    done = torch.zeros(len(feats), dtype=torch.bool, device=feats.device)
    for _ in range(max_len):
        nxt = model(feats, seq, m)[:, -1].argmax(-1)
        nxt = torch.where(done, torch.zeros_like(nxt), nxt)
        seq = torch.cat([seq, nxt[:, None]], 1)
        done |= nxt == 2
        if done.all():
            break
    return seq[:, 1:]


@torch.no_grad()
def beam(model, feat, k=3, max_len=25, alpha=0.7):
    """Beam search for one image; scores are length-normalised (sum log-prob / length^alpha)."""
    model.eval()
    m = model.memory(feat[None]).expand(k, -1, -1)
    beams = [([1], 0.0)]
    finished = []
    for _ in range(max_len):
        seqs = torch.tensor([b[0] for b in beams], device=feat.device)
        logp = model(feat[None].expand(len(beams), -1, -1), seqs, m[: len(beams)])[:, -1].log_softmax(-1)
        cand = []
        for (s, sc), lp in zip(beams, logp):
            top = lp.topk(k)
            for v, i in zip(top.values.tolist(), top.indices.tolist()):
                cand.append((s + [i], sc + v))
        cand.sort(key=lambda c: c[1], reverse=True)
        beams = []
        for s, sc in cand:
            if s[-1] == 2:
                finished.append((s, sc / (len(s) - 1) ** alpha))
            else:
                beams.append((s, sc))
            if len(beams) == k:
                break
        if not beams or len(finished) >= k:
            break
    finished += [(s, sc / (len(s) - 1) ** alpha) for s, sc in beams]
    return max(finished, key=lambda f: f[1])[0][1:]


def resnet50_grid(device):
    """ResNet-50 (ImageNet) without its last pooling and classifier: 224x224 image → 7x7x2048 grid."""
    from torchvision import models
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    return nn.Sequential(*list(m.children())[:-2]).to(device).eval()
