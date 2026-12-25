"""Flickr8k captioning experiments.

  python -m cap.run            # ~30 min on an RTX 3050
  SMOKE=1 python -m cap.run    # small subset
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import Captioner, beam, greedy, resnet50_grid
from .text import Vocab, diversity, scores, tokenise

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / "data", ROOT / "results"
SMOKE = os.environ.get("SMOKE") == "1"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N = {"train": 300, "validation": 60, "test": 60} if SMOKE else {}


def load_split(name):
    from datasets import load_dataset
    ds = load_dataset("jxie/flickr8k", split=name)
    if name in N:
        ds = ds.select(range(N[name]))
    return ds


@torch.no_grad()
def features(name, ds):
    f = DATA / f"feat_{name}{'_smoke' if SMOKE else ''}.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    enc = resnet50_grid(DEV)
    out = np.zeros((len(ds), 49, 2048), np.float16)
    for s in range(0, len(ds), 64):
        x = torch.stack([tf(im.convert("RGB")) for im in ds[s:s + 64]["image"]]).to(DEV)
        with torch.autocast("cuda", enabled=DEV == "cuda"):
            g = enc(x)                                          # B × 2048 × 7 × 7
        out[s:s + len(x)] = g.flatten(2).transpose(1, 2).float().cpu().numpy()
    DATA.mkdir(exist_ok=True)
    np.save(f, out)
    return out


def captions(ds):
    return [[ds[i][f"caption_{j}"] for j in range(5)] for i in range(len(ds))]


def train(vocab, Ftr, Ctr, Fva, Cva, grid, epochs=None, log=print):
    epochs = epochs or (3 if SMOKE else 20)
    torch.manual_seed(0)
    model = Captioner(len(vocab), grid=grid).to(DEV)
    pairs = [(i, vocab.encode(c)) for i, cs in enumerate(Ctr) for c in cs]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    steps = epochs * ((len(pairs) + 63) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)
    Ft = torch.tensor(np.asarray(Ftr))                          # 6,000 × 49 × 2048 fp16 ≈ 1.2 GB in RAM
    best, best_state, curve = -1, None, []
    for ep in range(epochs):
        model.train()
        order = np.random.default_rng(ep).permutation(len(pairs))
        for s in range(0, len(order), 64):
            b = [pairs[j] for j in order[s:s + 64]]
            L = max(len(t) for _, t in b)
            tok = torch.tensor([t + [0] * (L - len(t)) for _, t in b], device=DEV)
            feats = Ft[[i for i, _ in b]].to(DEV).float()
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                logits = model(feats, tok[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tok[:, 1:].reshape(-1),
                                       ignore_index=0, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        cider = evaluate(model, vocab, Fva, Cva)["CIDEr"]
        curve.append((ep + 1, round(loss.item(), 3), cider))
        log(f"  {'grid' if grid else 'global'} epoch {ep + 1}: loss {loss.item():.3f}  val CIDEr {cider}")
        if cider > best:
            best, best_state = cider, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, curve


def generate(model, vocab, Fe, mode="greedy", k=3):
    hyps = {}
    Fe = torch.tensor(np.asarray(Fe))
    if mode == "greedy":
        for s in range(0, len(Fe), 128):
            for j, seq in enumerate(greedy(model, Fe[s:s + 128].to(DEV).float())):
                hyps[s + j] = vocab.decode(seq.tolist())
    else:
        for i in range(len(Fe)):
            hyps[i] = vocab.decode(beam(model, Fe[i].to(DEV).float(), k=k))
    return hyps


def evaluate(model, vocab, Fe, C, mode="greedy"):
    return scores({i: c for i, c in enumerate(C)}, generate(model, vocab, Fe, mode))


def nearest_caption(Ftr, Ctr, Fte):
    """Retrieval baseline: copy a caption from the most similar training image (cosine on pooled features).
    Of that image's 5 captions, take the one that agrees most with the other 4 (its consensus caption)."""
    a = np.asarray(Ftr, np.float32).mean(1); b = np.asarray(Fte, np.float32).mean(1)
    a /= np.linalg.norm(a, axis=1, keepdims=True); b /= np.linalg.norm(b, axis=1, keepdims=True)
    nn_idx = (b @ a.T).argmax(1)
    out = {}
    for i, j in enumerate(nn_idx):
        cs = Ctr[j]
        overlap = [sum(len(set(tokenise(c)) & set(tokenise(o))) for o in cs if o is not c) for c in cs]
        out[i] = cs[int(np.argmax(overlap))]
    return out


@torch.no_grad()
def blip(ds):
    """Reference: BLIP-base, pretrained on 129 M image-text pairs and fine-tuned on COCO captions, used as is."""
    from transformers import BlipForConditionalGeneration, BlipProcessor
    name = "Salesforce/blip-image-captioning-base"
    proc = BlipProcessor.from_pretrained(name)
    model = BlipForConditionalGeneration.from_pretrained(name, dtype=torch.float16 if DEV == "cuda" else torch.float32).to(DEV).eval()
    hyps = {}
    for s in range(0, len(ds), 32):
        ims = [im.convert("RGB") for im in ds[s:s + 32]["image"]]
        x = proc(images=ims, return_tensors="pt").to(DEV)
        x["pixel_values"] = x["pixel_values"].to(model.dtype)
        out = model.generate(**x, num_beams=3, max_new_tokens=30)
        for j, o in enumerate(proc.batch_decode(out, skip_special_tokens=True)):
            hyps[s + j] = o
    return hyps


def main():
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    tr, va, te = load_split("train"), load_split("validation"), load_split("test")
    Ftr, Fva, Fte = features("train", tr), features("validation", va), features("test", te)
    Ctr, Cva, Cte = captions(tr), captions(va), captions(te)
    flat_train = [c for cs in Ctr for c in cs]
    vocab = Vocab(flat_train)
    refs = {i: c for i, c in enumerate(Cte)}
    out = {"vocab": len(vocab), "train_images": len(Ctr), "test_images": len(Cte), "systems": {}, "curves": {}}
    samples = {}

    def record(name, hyps):
        out["systems"][name] = {**scores(refs, hyps), **diversity(hyps, flat_train)}
        samples[name] = hyps
        print(name, out["systems"][name], flush=True)

    # a human caption scored against the other 4 (leave-one-out): roughly how well people agree
    human = {i: c[0] for i, c in enumerate(Cte)}
    out["systems"]["Human (caption 1 vs the other four)"] = {
        **scores({i: c[1:] for i, c in enumerate(Cte)}, human), **diversity(human, flat_train)}
    print("human", out["systems"]["Human (caption 1 vs the other four)"], flush=True)
    record("Nearest training image's caption", nearest_caption(Ftr, Ctr, Fte))
    for grid in (False, True):
        model, curve = train(vocab, Ftr, Ctr, Fva, Cva, grid)
        torch.save(model.state_dict(), RES / f"captioner_{'grid' if grid else 'global'}.pt")
        tag = "attention over 7x7 regions" if grid else "one pooled image vector"
        out["curves"][tag] = curve
        record(f"Transformer, {tag}, greedy", generate(model, vocab, Fte, "greedy"))
        record(f"Transformer, {tag}, beam 3", generate(model, vocab, Fte, "beam", 3))
    record("BLIP-base (pretrained reference, not trained here)", blip(te))
    out["examples"] = [{"index": i, **{k: samples[k][i] for k in samples}, "references": Cte[i]}
                       for i in range(0, len(Cte), max(1, len(Cte) // 12))]
    out["minutes"] = round((time.time() - t0) / 60, 1)
    (RES / ("metrics_smoke.json" if SMOKE else "metrics.json")).write_text(json.dumps(out, indent=1))
    from .plots import make_all
    make_all(out, te, ROOT / "assets")
    print("done in", out["minutes"], "min")


if __name__ == "__main__":
    main()
