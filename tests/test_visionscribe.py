"""Fast CPU tests: vocabulary, data split, BLEU, model shapes and decoding.

Encoders are randomly initialised (pretrained=False), so nothing is downloaded.
"""
import pytest
import torch
from PIL import Image

from caption import caption_image
from visionscribe.data import CaptionTrainSet, collate_train, eval_transform, load_captions, split_images
from visionscribe.metrics import bleu_scores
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


# --- metrics ----------------------------------------------------------------

def test_bleu_is_one_for_exact_match_and_lower_otherwise():
    refs = [["a dog runs on the grass", "a brown dog running"]]
    assert bleu_scores(refs, ["A dog runs on the grass."])["bleu4"] == 1.0
    worse = bleu_scores(refs, ["a cat sleeps on a sofa"])
    assert 0 <= worse["bleu4"] < worse["bleu1"] < 1.0


# --- model ------------------------------------------------------------------

@pytest.mark.parametrize("backbone", ["resnet50", "densenet121"])
def test_forward_shape_and_frozen_encoder(backbone):
    torch.manual_seed(0)
    model = CaptionModel(vocab_size=30, backbone=backbone, pretrained=False)
    images, caps = torch.randn(2, 3, 64, 64), torch.randint(0, 30, (2, 7))
    assert model(images, caps).shape == (2, 7, 30)  # image step + 6 word steps
    assert not any(p.requires_grad for p in model.encoder.cnn.parameters())


def test_default_backbone_is_resnet50():
    assert isinstance(Encoder(pretrained=False).cnn[0], torch.nn.Conv2d)
    assert CaptionModel(10, pretrained=False).encoder.proj[0].in_features == 2048


def test_unknown_backbone_raises():
    with pytest.raises(ValueError):
        Encoder(backbone="vgg", pretrained=False)


def _tiny_model(vocab_size=12):
    torch.manual_seed(0)
    return CaptionModel(vocab_size, embed_dim=16, hidden_dim=32, pretrained=False).eval()


@pytest.mark.parametrize("beam", [1, 3])
def test_generate_respects_max_len_and_strips_end_token(beam):
    model = _tiny_model()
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
