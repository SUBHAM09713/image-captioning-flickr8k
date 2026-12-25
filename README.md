# Image captioning on Flickr8k: ResNet-50 features + transformer decoder

![tests](https://github.com/SUBHAM09713/image-captioning-flickr8k/actions/workflows/tests.yml/badge.svg)

A captioning model built and trained from scratch (apart from the frozen image encoder): **ResNet-50 features → a 3-layer transformer decoder** that writes the sentence word by word. It's compared against three reference points:
- a **retrieval baseline** that copies the caption of the most similar training photo;
- **BLIP**, a large pretrained captioner, used as is;
- **humans**: one person's caption scored against the other four.

All are scored with the standard **BLEU and CIDEr** metrics, plus a look at how *generic* the captions are.

![examples](assets/examples.jpg)

*Six test photos the model never saw. Each shows one of the 5 human captions, the retrieval baseline, our transformer (regions, beam 3) and BLIP.*

## Results

Flickr8k standard split: 6,000 training photos, 1,000 validation, 1,000 test, 5 human captions each. 27 minutes on an RTX 3050, BLIP included.

![CIDEr](assets/cider.png)

| System | BLEU-1 | BLEU-4 | CIDEr | Distinct captions | Different words used | Copied word-for-word from training |
|---|---|---|---|---|---|---|
| Human (caption 1 vs the other 4)* | 63.7 | 21.0 | 79.3 | 100% | 1,501 | 1% |
| Nearest training photo's caption | 45.1 | 8.8 | 28.8 | 86% | 1,334 | 100% |
| Transformer, one pooled image vector, greedy | 60.1 | 18.6 | 51.4 | 96% | 519 | 7% |
| Transformer, one pooled image vector, beam 3 | 62.2 | 21.0 | 57.4 | 95% | 532 | 8% |
| Transformer, attention over 7×7 regions, greedy | 60.3 | 18.8 | 51.6 | 95% | 433 | 5% |
| **Transformer, attention over 7×7 regions, beam 3** | **64.1** | **22.3** | **58.7** | 93% | 434 | 7% |
| BLIP-base (pretrained on 129 M image-text pairs, not trained here) | 64.0 | 26.6 | 67.1 | 80% | 492 | 7% |

\*Scored against 4 references instead of 5, which lowers the scores somewhat, so the human row is a rough guide, not an exact ceiling.

What the numbers say:

- **Our model beats copying, by a lot.** The retrieval baseline gets CIDEr 28.8; the transformer gets 58.7. Finding a similar photo isn't enough: its caption describes *that* photo's details, not this one's.
- **Beam search helps more than the architecture change.** Beam search (keeping the 3 best partial sentences instead of always taking the single most likely next word) adds 6–7 CIDEr points to both models. Letting the decoder look at 49 image regions instead of one averaged vector adds only about 1 point with beam search, and nothing with greedy decoding. With frozen ImageNet features and only 6,000 training photos, the decoder doesn't learn to make much use of *where* things are.
- **Within reach of a much larger model.** BLIP, pretrained on 129 million image-text pairs (about 4,000× our 30,000 caption pairs), scores 67 vs our 59. Its captions are much shorter (6.8 words vs 10.3) and less varied (80% distinct).
- **The vocabulary shrinks.** Human captions on the test set use 1,501 different words; our models use 430–530. The models learn the frequent, safe descriptions ("a brown dog is running through the grass") and rarely venture into specific words. That's the usual criticism of models trained to maximise likelihood.
- **It overfits quickly.** On the validation set, CIDEr peaked around epoch 6 for the regions model and then drifted down while the training loss kept falling. The code keeps the best epoch.

### Where it goes wrong

The examples above show the typical failure: **plausible details that aren't there**. "A black dog runs through the water *with a stick in his mouth*" (no stick); "a girl in a pink shirt is *skateboarding* on a wooden structure" (she's jumping, and BLIP makes the same mistake). Both come from patterns that are common in the training captions (dogs fetching sticks, kids jumping on skateboards). BLEU and CIDEr barely punish this, because most of the words still match.

## How it works

- `cap/model.py`: a frozen ResNet-50 (ImageNet) gives a 7×7×2048 feature grid per photo, computed once and cached. The decoder is a 3-layer pre-norm transformer (d=512, 8 heads, tied word embeddings) over either the 49 regions or their average. It decodes greedily or with length-normalised beam search.
- `cap/text.py`: vocabulary (2,533 words appearing ≥5 times), BLEU-1..4 and CIDEr-D via the COCO caption toolkit (`pycocoevalcap`), with a regex tokeniser instead of the Java one, and the diversity statistics.
- `cap/run.py`: features, the retrieval baseline, training (AdamW, one-cycle schedule, label smoothing, 20 epochs, best epoch by validation CIDEr), and BLIP.
- One bug found in testing: with tied embeddings, PyTorch's default embedding initialisation made the starting loss about 5,000 instead of about 8. The embeddings now use the Transformer paper's scale. A test checks that a word can't see the words after it.

## Run it

```bash
pip install -r requirements.txt
python -m cap.run          # downloads Flickr8k (1.1 GB) from the Hugging Face Hub; SMOKE=1 for a quick check
pytest -q
```

## Limitations

- Frozen encoder; fine-tuning it, or using CLIP features, would likely help more than any decoder change here.
- One training run per model: the ~1-point difference between regions and pooled is within what a different seed could change.
- BLEU and CIDEr reward word overlap, not correctness. A hallucinated "stick" costs little, so no automatic metric here measures whether a caption is *true*.
- Flickr8k photos are mostly people and dogs outdoors; the model knows little outside that.
