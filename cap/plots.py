from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bars(out, path):
    names = list(out["systems"])
    v = [out["systems"][n]["CIDEr"] for n in names]
    colors = ["#999999" if n.startswith(("Human", "BLIP")) else ("#e0832f" if n.startswith("Nearest") else "#2f6fdd") for n in names]
    fig, ax = plt.subplots(figsize=(8, 0.6 + 0.45 * len(names)))
    ax.barh(range(len(names)), v, color=colors)
    for i, x in enumerate(v):
        ax.text(x + 1, i, f"{x:.1f}", va="center", fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("CIDEr-D on the 1,000 Flickr8k test images (higher is better)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def examples(out, test_ds, path, keys=None, n=6):
    keys = keys or [k for k in out["systems"] if "regions, beam" in k or k.startswith(("Nearest", "BLIP"))]
    ex = out["examples"][:n]
    fig, axes = plt.subplots(2, 3, figsize=(12, 9))
    for ax, e in zip(axes.ravel(), ex):
        ax.imshow(test_ds[e["index"]]["image"].convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
        lines = [f"Human: {e['references'][0]}"] + [f"{k.split(',')[0].split(' (')[0]}: {e[k]}" for k in keys]
        ax.set_xlabel("\n".join(textwrap.fill(l, 52) for l in lines), fontsize=7.5, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def make_all(out, test_ds, outdir: Path):
    outdir.mkdir(exist_ok=True)
    bars(out, outdir / "cider.png")
    examples(out, test_ds, outdir / "examples.jpg")
