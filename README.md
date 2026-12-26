# VisionScribe AI

[![tests](https://github.com/khush-ahuja/VisionScribe-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/khush-ahuja/VisionScribe-AI/actions/workflows/tests.yml) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khush-ahuja/VisionScribe-AI/blob/main/colab_train.ipynb)

Image captioning in PyTorch on Flickr8k: **what does attention add over a single image vector, and how far is a small model trained on 6,000 images from a pretrained one?** Two encoders, two decoders and a pretrained BLIP model are scored on the same 1,000 test images, with confidence intervals and paired differences.

## Results

1,000 held-out images, beam size 3, trained for up to 12 epochs on one T4 GPU (26 Dec 2026):

| Pooled decoder with | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
|---|---|---|---|---|
| **ResNet-50** | **0.609** | **0.432** | **0.298** | **0.206** |
| DenseNet-121 | 0.583 | 0.402 | 0.273 | 0.186 |

These two come from the version before the attention decoder, when batch norm in the "frozen" CNN was still updating during training. Both are being retrained on the current code, together with the attention model and the BLIP comparison, and this table will be replaced by that run.

## How it works

```
                                                    ┌─ pooled: one 256-d vector, fed once as the first word
image ─► ResNet-50 / DenseNet-121 (frozen) ─────────┤
         ImageNet-pretrained                        └─ attention: 7x7 grid, re-weighted before every word
                                                                      │
              <start> a dog runs ... ─► word embeddings ─► LSTM (512) ┴─► next-word softmax ─► beam search
```

| Part | What it does | Why |
|---|---|---|
| **Encoder** | ImageNet-pretrained CNN, frozen | 6,000 images are too few to retrain a CNN. Frozen means frozen: batch norm stays in eval mode too, because turning off gradients does not stop its running statistics from drifting |
| **Pooled decoder** | Show and Tell: the image is the LSTM's first input | The baseline. The whole image has to survive in one vector |
| **Attention decoder** | Show, Attend and Tell: additive attention over 49 regions, with a gate that lets function words ignore the image | Each word can look at a different place |
| **Decoding** | Greedy or beam search (default 3) behind one `start` / `step` interface | A test checks that decoding word by word gives the same probabilities as the training pass, the usual place for a silent captioning bug |
| **Training** | Teacher forcing, AdamW, gradient clipping, LR halved when validation BLEU-4 stalls, early stopping | |

## How it is measured

- **Split by image:** 6,091 train, 1,000 validation, 1,000 test. No image appears in two splits. It is a seeded split, not the original Flickr8k files, so compare systems within the table, not with papers.
- **BLEU-1 to BLEU-4** against all 5 human captions per image, over the whole corpus.
- **Intervals:** corpus BLEU is a ratio of sums, not an average of per-image scores. So [`metrics.py`](visionscribe/metrics.py) resamples each image's n-gram counts and recomputes the ratio, 1,000 times. Differences between two systems use the same resampled images for both.
- **CLIPScore** (Hessel et al., 2021) needs no reference captions. BLEU rewards sounding like Flickr8k's annotators, which favours models trained on them. CLIPScore asks only whether the caption fits the image.

## Quick start

```bash
pip install -r requirements.txt
```

**1. Get the data.** Download [Flickr8k from Kaggle](https://www.kaggle.com/datasets/adityajn105/flickr8k) and unzip it so that you have:

```
data/Flickr8k/Images/*.jpg
data/Flickr8k/captions.txt
```

**2. Train.** A GPU is recommended. The easiest route is the Colab notebook above: it downloads the data, trains all three models and scores them.

```bash
python train.py --data data/Flickr8k --decoder attention    --out runs/resnet50-attention --cache
python train.py --data data/Flickr8k                        --out runs/resnet50 --cache
python train.py --data data/Flickr8k --backbone densenet121 --out runs/densenet121 --cache
```

`--cache` keeps the resized training images in memory (about 1.2 GB) instead of decoding them every epoch.

**3. Evaluate on the test split**

```bash
pip install transformers   # only for BLIP and CLIPScore
python evaluate.py --data data/Flickr8k --runs runs/resnet50-attention runs/resnet50 runs/densenet121 \
  --pretrained Salesforce/blip-image-captioning-base --clipscore
```

**4. Caption your own images**

```bash
python caption.py --run runs/resnet50-attention my_photo.jpg
streamlit run app.py
```

## Project structure

```
visionscribe/
  model.py       CNN encoder, pooled and attention decoders, greedy and beam search
  data.py        Flickr8k loading, seeded split by image, transforms
  vocab.py       tokenizer and vocabulary
  metrics.py     corpus BLEU-1..4 and bootstrap intervals over images
  pretrained.py  BLIP captions and CLIPScore, as reference points
train.py       training loop with validation BLEU and early stopping
evaluate.py    test-set scores, intervals and paired comparisons
caption.py     command-line captioning
app.py         Streamlit demo with optional text-to-speech
tests/         34 CPU tests
```

Run the tests with `pip install pytest && pytest` (no GPU or dataset needed; encoders are randomly initialised).

## Limitations

- **One training seed per model.** The intervals cover which test images were drawn, not how lucky the training run was. Treat small gaps between two trained models with care.
- **Small vocabulary:** words seen fewer than 5 times in training become `<unk>`, so rare objects can't be named.
- **BLIP saw far more data,** including web images and human-written COCO captions, and is a reference point, not a fair fight.
- Captions can be confidently wrong. For accessibility use, a person should be able to report and correct them.

## License

MIT
