import torch

from cap.model import Captioner, beam, greedy
from cap.text import Vocab, diversity, scores, tokenise


def test_vocab_roundtrip_and_unknowns():
    v = Vocab(["A dog runs.", "a dog sits", "a cat"] * 5, min_count=5)
    ids = v.encode("A dog flies")
    assert ids[0] == 1 and ids[-1] == 2 and 3 in ids          # 'flies' is unknown
    assert v.decode(v.encode("a dog runs")) == "a dog runs"


def test_scores_perfect_and_bad():
    refs = {0: ["a dog runs on grass", "a dog running"], 1: ["a man rides a bike", "a person cycling"]}
    good = scores(refs, {0: "a dog runs on grass", 1: "a man rides a bike"})
    bad = scores(refs, {0: "the sky", 1: "blue water"})
    assert good["BLEU-1"] > 90 and good["CIDEr"] > bad["CIDEr"]


def test_diversity_counts_copies():
    d = diversity({0: "a dog runs", 1: "a dog runs", 2: "a red bird"}, ["A dog runs."])
    assert d["copied_from_training_%"] == round(200 / 3, 1) and d["distinct_captions_%"] == round(200 / 3, 1)


def test_model_shapes_grid_and_global():
    for grid in (True, False):
        m = Captioner(50, d=32, layers=1, heads=4, grid=grid).eval()
        f = torch.randn(2, 49, 2048)
        assert m(f, torch.ones(2, 5, dtype=torch.long)).shape == (2, 5, 50)
        assert greedy(m, f, max_len=6).shape[0] == 2
        assert len(beam(m, f[0], k=2, max_len=6)) <= 7


def test_causal_mask_blocks_future():
    torch.manual_seed(0)
    m = Captioner(20, d=32, layers=1, heads=4, dropout=0.0).eval()
    f = torch.randn(1, 49, 2048)
    a = m(f, torch.tensor([[1, 5, 6, 7]]))
    b = m(f, torch.tensor([[1, 5, 9, 9]]))
    assert torch.allclose(a[0, :2], b[0, :2], atol=1e-5)    # early positions can't see later tokens


def test_tokenise():
    assert tokenise("A dog, running!") == ["a", "dog", "running"]
