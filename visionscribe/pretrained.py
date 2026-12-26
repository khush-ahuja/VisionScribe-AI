"""Pretrained reference points (needs `pip install transformers`): a BLIP captioner and CLIPScore."""
from pathlib import Path

import torch
from PIL import Image


def _open(image_dir, names):
    return [Image.open(Path(image_dir) / n).convert("RGB") for n in names]


@torch.no_grad()
def blip_captions(model_name, image_dir, names, device, beam=3, batch=32):
    from transformers import BlipForConditionalGeneration, BlipProcessor

    proc = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name).to(device).eval()
    out = []
    for i in range(0, len(names), batch):
        inputs = proc(images=_open(image_dir, names[i:i + batch]), return_tensors="pt").to(device)
        ids = model.generate(**inputs, num_beams=beam, max_new_tokens=30)
        out += [c.strip() for c in proc.batch_decode(ids, skip_special_tokens=True)]
    return out


class ClipScorer:
    """CLIPScore (Hessel et al., 2021): 2.5 * max(cos(image, caption), 0). It uses no reference captions, so it
    does not punish a correct caption for being worded unlike Flickr8k."""

    def __init__(self, image_dir, names, device, model_name="openai/clip-vit-base-patch32", batch=64):
        from transformers import CLIPModel, CLIPProcessor

        self.device, self.batch = device, batch
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name)
        self.images = torch.cat([
            self._embed(images=_open(image_dir, names[i:i + batch])) for i in range(0, len(names), batch)])

    @torch.no_grad()
    def _embed(self, images=None, text=None):
        if images is not None:
            pixels = self.proc(images=images, return_tensors="pt")["pixel_values"].to(self.device)
            v = self.model.visual_projection(self.model.vision_model(pixel_values=pixels).pooler_output)
        else:
            t = self.proc(text=text, return_tensors="pt", padding=True, truncation=True).to(self.device)
            v = self.model.text_projection(self.model.text_model(
                input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output)
        return torch.nn.functional.normalize(v, dim=-1)

    def __call__(self, captions):
        text = torch.cat([self._embed(text=[f"A photo depicts {c}" for c in captions[i:i + self.batch]])
                          for i in range(0, len(captions), self.batch)])
        return (2.5 * (self.images * text).sum(-1).clamp(min=0)).tolist()
