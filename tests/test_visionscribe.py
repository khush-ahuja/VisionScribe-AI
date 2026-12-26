"""Fast CPU tests: vocabulary, data split, BLEU, model shapes and decoding.

Encoders are randomly initialised (pretrained=False), so nothing is downloaded.
"""
import pytest
import torch
from PIL import Image

from caption import caption_image
from evaluate import load_run, score
from visionscribe.data import (CaptionTrainSet, collate_train, eval_transform, load_captions, split_images,
                               train_transform)
from visionscribe.metrics import bleu4_from, bleu_scores, bootstrap_bleu4, image_stats
from visionscribe.model import CaptionModel, Encoder
from visionscribe.vocab import END, PAD, START, UNK, Vocabulary, tokenize

CAPS = ["A dog runs on the grass.", "A dog jumps!", "Two dogs run on grass", "A cat sleeps"]


def small_vocab(min_freq=2):
    return Vocabulary(min_freq).build(CAPS)


# --- vocabulary -------------------------------------------------------------

def test_tokenize_lowercases_and_drops_punctuation_and_digits():
    assert tokenize("A Dog, 2 cats & ONE bird!") == ["a", "dog", "cats", "one", "bird"]


def test_vocab_keeps_special_tokens_first_and_applies_min_freq():
    v = small_vocab()
    assert v.itos[:4] == [PAD, START, END, UNK]
    assert {"a", "dog", "on", "grass"} <= set(v.stoi)
    assert "cat" not in v.stoi  # seen once, below min_freq=2


def test_encode_wraps_with_start_end_and_maps_unknown_words():
    v = small_vocab()
    ids = v.encode("a zebra")
    assert ids[0] == v.stoi[START] and ids[-1] == v.stoi[END]
    assert ids[2] == v.stoi[UNK]


def test_decode_skips_pad_and_start_and_stops_at_end():
    v = small_vocab()
    ids = [v.stoi[START], v.stoi["a"], v.stoi["dog"], v.stoi[END], v.stoi["grass"], v.stoi[PAD]]
    assert v.decode(ids) == "a dog"


def test_vocab_save_load_roundtrip(tmp_path):
    v = small_vocab()
    v.save(tmp_path / "vocab.json")
    w = Vocabulary.load(tmp_path / "vocab.json")
    assert w.itos == v.itos and w.stoi == v.stoi and w.min_freq == v.min_freq


# --- data -------------------------------------------------------------------

def test_split_is_deterministic_disjoint_and_sized_by_image():
    images = [f"{i}.jpg" for i in range(8000)]
    train, val, test = split_images(images)
    assert (len(train), len(val), len(test)) == (6000, 1000, 1000)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    assert split_images(reversed(images)) == (train, val, test)  # input order doesn't matter


def test_load_captions_groups_by_image(tmp_path):
    f = tmp_path / "captions.txt"
    f.write_text("image,caption\na.jpg, A dog runs \na.jpg,A dog jumps\nb.jpg,A cat\n", encoding="utf-8")
    assert load_captions(f) == {"a.jpg": ["A dog runs", "A dog jumps"], "b.jpg": ["A cat"]}


def test_train_set_and_collate_pad_captions(tmp_path):
    for name in ("a.jpg", "b.jpg"):
        Image.new("RGB", (40, 30), "white").save(tmp_path / name)
    caps = {"a.jpg": ["a dog runs on the grass"], "b.jpg": ["a dog"]}
    ds = CaptionTrainSet(tmp_path, caps, ["a.jpg", "b.jpg"], small_vocab(1), eval_transform(32))
    assert len(ds) == 2
    images, padded = collate_train([ds[0], ds[1]])
    assert images.shape == (2, 3, 32, 32)
    assert padded.shape == (2, 8)  # <start> + 6 words + <end>
    assert padded[1, 4:].eq(0).all()  # shorter caption is padded with <pad>=0


def test_cached_images_give_the_same_crops_as_reading_from_disk(tmp_path):
    torch.manual_seed(0)
    pixels = torch.randint(0, 255, (300, 410, 3), dtype=torch.uint8).numpy()
    Image.fromarray(pixels).save(tmp_path / "a.jpg")
    caps, items = {"a.jpg": ["a dog"]}, []
    for cache in (None, 256):
        ds = CaptionTrainSet(tmp_path, caps, ["a.jpg"], small_vocab(1), train_transform(), cache_size=cache)
        torch.manual_seed(1)
        items.append(ds[0][0])
    assert torch.equal(*items)


# --- metrics ----------------------------------------------------------------

def test_bleu_is_one_for_exact_match_and_lower_otherwise():
    refs = [["a dog runs on the grass", "a brown dog running"]]
    assert bleu_scores(refs, ["A dog runs on the grass."])["bleu4"] == 1.0
    worse = bleu_scores(refs, ["a cat sleeps on a sofa"])
    assert 0 <= worse["bleu4"] < worse["bleu1"] < 1.0


REFS = [["a dog runs on the green grass", "a brown dog running outside"], ["two men play football in a park"],
        ["a girl in a red dress jumps into the water", "a child jumps"]]
GOOD = ["a dog runs on the grass", "two men play football in a field", "a girl jumps into the water"]
BAD = ["a man sits on the grass in a park", "two men play football", "a dog in a red dress jumps into it"]


def test_resampled_counts_give_the_same_bleu4_as_nltk():
    for hyps in (GOOD, GOOD[:1] * 3):
        stats = [image_stats(r, h) for r, h in zip(REFS, hyps)]
        assert round(bleu4_from(stats), 4) == bleu_scores(REFS, hyps)["bleu4"]


def test_bootstrap_interval_holds_the_score_and_pairs_the_images():
    refs, good, bad = REFS * 40, GOOD * 40, BAD * 40
    a, b = ([image_stats(r, h) for r, h in zip(refs, hyps)] for hyps in (good, bad))
    lo, hi = bootstrap_bleu4(a, n=200)
    assert lo <= bleu4_from(a) <= hi
    assert bootstrap_bleu4(a, b, n=200)[0] > 0  # clearly better on the same images
    assert bootstrap_bleu4(a, a, n=50) == [0.0, 0.0]


def test_score_compares_the_first_system_with_the_others():
    results, comparisons = score({"new": GOOD, "old": BAD}, REFS, clip=lambda caps: [0.5] * len(caps))
    assert results["new"]["clipscore"] == 0.5 and len(results["old"]["bleu4_ci95"]) == 2
    diff = comparisons["new vs old"]["bleu4_diff"]
    assert diff == round(results["new"]["bleu4"] - results["old"]["bleu4"], 4) > 0


# --- model ------------------------------------------------------------------

@pytest.mark.parametrize("decoder", ["pooled", "attention"])
@pytest.mark.parametrize("backbone", ["resnet50", "densenet121"])
def test_forward_shape_and_frozen_encoder(backbone, decoder):
    torch.manual_seed(0)
    model = CaptionModel(vocab_size=30, backbone=backbone, pretrained=False, decoder=decoder)
    images, caps = torch.randn(2, 3, 64, 64), torch.randint(0, 30, (2, 7))
    assert model(images, caps).shape == (2, 7, 30)  # image step + 6 word steps
    assert not any(p.requires_grad for p in model.encoder.cnn.parameters())


def test_frozen_cnn_does_not_change_during_training():
    model = CaptionModel(12, embed_dim=16, hidden_dim=32, pretrained=False).train()
    before = {k: v.clone() for k, v in model.encoder.cnn.state_dict().items()}
    model(torch.randn(4, 3, 64, 64), torch.randint(1, 12, (4, 5)))
    assert all(torch.equal(v, before[k]) for k, v in model.encoder.cnn.state_dict().items())
    assert model.decoder.training and model.encoder.proj.training
    tuned = CaptionModel(12, embed_dim=16, hidden_dim=32, pretrained=False, fine_tune=True).train()
    assert tuned.encoder.cnn.training


def test_default_backbone_is_resnet50():
    assert isinstance(Encoder(pretrained=False).cnn[0], torch.nn.Conv2d)
    assert CaptionModel(10, pretrained=False).encoder.proj[0].in_features == 2048


def test_unknown_backbone_raises():
    with pytest.raises(ValueError):
        Encoder(backbone="vgg", pretrained=False)


def _tiny_model(vocab_size=12, decoder="pooled"):
    torch.manual_seed(0)
    return CaptionModel(vocab_size, embed_dim=16, hidden_dim=32, pretrained=False, decoder=decoder).eval()


def test_unknown_decoder_raises():
    with pytest.raises(ValueError):
        CaptionModel(10, pretrained=False, decoder="transformer")


@pytest.mark.parametrize("decoder", ["pooled", "attention"])
def test_decoding_step_by_step_matches_the_training_pass(decoder):
    """Training predicts all words at once and generation one at a time; both must agree on every word."""
    model = _tiny_model(decoder=decoder)
    images, caps = torch.randn(2, 3, 64, 64), torch.randint(1, 12, (2, 6))
    with torch.no_grad():
        logp = model(images, caps).log_softmax(-1)
        feats = model.encoder(images)
        state = model.decoder.start(feats)
        for t in range(5):
            step, state = model.decoder.step(caps[:, t], state, feats)
            assert torch.allclose(step, logp[:, t + 1], atol=1e-5)


def test_attention_weights_sum_to_one_and_depend_on_the_state():
    model = _tiny_model(decoder="attention")
    with torch.no_grad():
        regions = model.encoder(torch.randn(1, 3, 224, 224))
        assert regions.shape == (1, 49, 16)
        words, state = model.decoder.embed(torch.tensor([3])), model.decoder.start(regions)
        _, state, w1 = model.decoder._advance(words, state, regions)
        _, _, w2 = model.decoder._advance(words, state, regions)
    assert torch.allclose(w1.sum(-1), torch.ones(1)) and not torch.allclose(w1, w2)


def test_attention_model_can_learn_a_caption():
    model = _tiny_model(decoder="attention").train()
    model.encoder.cnn.eval()
    images, caps = torch.randn(1, 3, 64, 64), torch.tensor([[1, 5, 6, 7, 2]])
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.02)
    for _ in range(60):
        loss = torch.nn.functional.cross_entropy(model(images, caps)[0, 1:], caps[0, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    assert model.generate(images, 1, 2, beam_size=1) == model.generate(images, 1, 2, beam_size=3) == [[5, 6, 7]]


@pytest.mark.parametrize("config", [{"decoder": "attention"}, {}])
def test_checkpoints_load_with_their_decoder_and_old_ones_default_to_pooled(tmp_path, config):
    vocab = small_vocab(1)
    model = _tiny_model(len(vocab), **config)
    vocab.save(tmp_path / "vocab.json")
    cfg = {"vocab_size": len(vocab), "embed_dim": 16, "hidden_dim": 32, "backbone": "resnet50", **config}
    torch.save({"model": model.state_dict(), "config": cfg}, tmp_path / "best.pt")
    loaded, _ = load_run(tmp_path, "cpu")
    assert type(loaded.decoder) is type(model.decoder)


@pytest.mark.parametrize("decoder", ["pooled", "attention"])
@pytest.mark.parametrize("beam", [1, 3])
def test_generate_respects_max_len_and_strips_end_token(beam, decoder):
    model = _tiny_model(decoder=decoder)
    out = model.generate(torch.randn(2, 3, 64, 64), start_idx=1, end_idx=2, max_len=5, beam_size=beam)
    assert len(out) == 2
    assert all(len(s) <= 5 and 2 not in s for s in out)


@pytest.mark.parametrize("beam", [1, 3])
def test_generate_stops_when_end_token_dominates(beam):
    model = _tiny_model()
    with torch.no_grad():
        model.decoder.out.bias.fill_(-10.0)
        model.decoder.out.bias[2] = 10.0  # <end> always wins
    out = model.generate(torch.randn(1, 3, 64, 64), start_idx=1, end_idx=2, max_len=10, beam_size=beam)
    assert out == [[]]


def test_caption_image_returns_vocabulary_words():
    vocab = small_vocab(1)
    model = _tiny_model(len(vocab))
    text = caption_image(model, vocab, Image.new("RGB", (50, 40), "gray"), beam=2)
    assert isinstance(text, str)
    assert all(w in vocab.stoi for w in text.split())
