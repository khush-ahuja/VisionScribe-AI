"""Score captioners on the held-out Flickr8k test split.

Examples:
    python evaluate.py --data data/Flickr8k --runs runs/resnet50 runs/densenet121 --beam 3
    python evaluate.py --data data/Flickr8k --runs runs/resnet50-attention runs/resnet50 \\
        --pretrained Salesforce/blip-image-captioning-base --clipscore

The first system is compared with each of the others on the same images. Writes results/test_bleu.json
(scores with 95% bootstrap intervals over images) and results/test_captions.jsonl (every caption).
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from visionscribe.data import CaptionEvalSet, collate_eval, eval_transform, load_captions, split_images
from visionscribe.metrics import bleu_scores, bootstrap_bleu4, image_stats
from visionscribe.model import CaptionModel
from visionscribe.vocab import END, START, Vocabulary


def load_run(run_dir, device):
    run_dir = Path(run_dir)
    vocab = Vocabulary.load(run_dir / "vocab.json")
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    c = ckpt["config"]
    model = CaptionModel(c["vocab_size"], c["embed_dim"], c["hidden_dim"], backbone=c["backbone"],
                         pretrained=False, decoder=c.get("decoder", "pooled"))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), vocab


@torch.no_grad()
def run_captions(model, vocab, loader, device, beam):
    out = []
    for images, _ in loader:
        ids = model.generate(images.to(device), vocab.stoi[START], vocab.stoi[END], beam_size=beam)
        out += [vocab.decode(s) for s in ids]
    return out


def score(captions_by_system, references, clip=None):
    """Scores every system and compares the first one with each of the others, image by image."""
    names = list(captions_by_system)
    stats = {k: [image_stats(r, h) for r, h in zip(references, hyps)] for k, hyps in captions_by_system.items()}
    results = {}
    for k in names:
        results[k] = {**bleu_scores(references, captions_by_system[k]), "bleu4_ci95": bootstrap_bleu4(stats[k])}
        if clip:
            s = clip(captions_by_system[k])
            results[k]["clipscore"] = round(sum(s) / len(s), 4)
    comparisons = {
        f"{names[0]} vs {k}": {
            "bleu4_diff": round(results[names[0]]["bleu4"] - results[k]["bleu4"], 4),
            "ci95": bootstrap_bleu4(stats[names[0]], stats[k]),
        } for k in names[1:]}
    return results, comparisons


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/Flickr8k")
    p.add_argument("--runs", nargs="+", default=["runs/resnet50"])
    p.add_argument("--pretrained", nargs="*", default=[], help="Hugging Face BLIP captioners to score as well")
    p.add_argument("--clipscore", action="store_true", help="add CLIPScore, which needs no reference captions")
    p.add_argument("--beam", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Path(args.data)
    captions = load_captions(data / "captions.txt")
    _, _, test_imgs = split_images(captions.keys())
    test_dl = DataLoader(CaptionEvalSet(data / "Images", captions, test_imgs, eval_transform()),
                         batch_size=args.batch_size, collate_fn=collate_eval)

    systems = {}
    for run in args.runs:
        model, vocab = load_run(run, device)
        systems[Path(run).name] = run_captions(model, vocab, test_dl, device, args.beam)
        del model
    if args.pretrained or args.clipscore:
        from visionscribe.pretrained import ClipScorer, blip_captions

        for name in args.pretrained:
            systems[name] = blip_captions(name, data / "Images", test_imgs, device, args.beam)
    clip = ClipScorer(data / "Images", test_imgs, device) if args.clipscore else None

    references = [captions[n] for n in test_imgs]
    results, comparisons = score(systems, references, clip)

    print(f"\nTest split: {len(test_imgs)} images, beam={args.beam}")
    cols = ["bleu1", "bleu2", "bleu3", "bleu4"] + (["clipscore"] if clip else [])
    print(f"{'system':<42}" + "".join(f"{k:>11}" for k in cols) + "   BLEU-4 95% CI")
    for name, s in results.items():
        print(f"{name:<42}" + "".join(f"{s[k]:>11.4f}" for k in cols) + f"   {s['bleu4_ci95']}")
    for name, c in comparisons.items():
        print(f"{name}: BLEU-4 {c['bleu4_diff']:+.4f}, 95% CI {c['ci95']}")

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "test_bleu.json").write_text(json.dumps(
        {"images": len(test_imgs), "beam": args.beam, "results": results, "comparisons": comparisons}, indent=2))
    with open(out / "test_captions.jsonl", "w", encoding="utf-8") as f:
        for i, name in enumerate(test_imgs):
            f.write(json.dumps({"image": name, **{k: v[i] for k, v in systems.items()}}) + "\n")


if __name__ == "__main__":
    main()
