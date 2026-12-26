"""CNN encoder + LSTM decoder for image captioning.

Two decoders share one interface (start, step), so greedy and beam search work for both:
- Decoder           one pooled image vector, fed as the first timestep (Show and Tell)
- AttentionDecoder  looks at the 7x7 feature grid again for every word (Show, Attend and Tell)
"""
import torch
import torch.nn as nn
from torchvision import models


class Encoder(nn.Module):
    """Pretrained CNN -> one image embedding (B, E), or with spatial=True a grid of region embeddings (B, R, E).

    backbone: "resnet50" (default) or "densenet121".
    """

    def __init__(self, embed_dim=256, backbone="resnet50", pretrained=True, fine_tune=False, spatial=False):
        super().__init__()
        self.spatial, self.fine_tune = spatial, fine_tune
        if backbone == "densenet121":
            net = models.densenet121(weights="DEFAULT" if pretrained else None)
            feat_dim = net.classifier.in_features
            self.cnn = nn.Sequential(net.features, nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1))
        elif backbone == "resnet50":
            net = models.resnet50(weights="DEFAULT" if pretrained else None)
            feat_dim = net.fc.in_features
            self.cnn = nn.Sequential(*list(net.children())[:-1])
        else:
            raise ValueError(f"unknown backbone: {backbone}")
        if spatial:
            self.cnn = self.cnn[:-1]  # drop the global average pool, keep the grid
        for p in self.cnn.parameters():
            p.requires_grad = fine_tune
        norm = nn.LayerNorm(embed_dim) if spatial else nn.BatchNorm1d(embed_dim)
        self.proj = nn.Sequential(nn.Linear(feat_dim, embed_dim), norm)

    def train(self, mode=True):
        """Keeps a frozen CNN in eval mode. Turning off gradients does not stop batch norm from updating its
        running statistics, so without this the "frozen" features drift during training."""
        super().train(mode)
        if not self.fine_tune:
            self.cnn.eval()
        return self

    def forward(self, images):
        feats = self.cnn(images).flatten(2).transpose(1, 2)  # (B, regions, D); one region when pooled
        return self.proj(feats) if self.spatial else self.proj(feats.squeeze(1))


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, num_layers=1, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, features, captions):
        # Image embedding is fed as the first timestep; teacher forcing on the rest.
        emb = self.dropout(self.embed(captions[:, :-1]))
        inputs = torch.cat([features.unsqueeze(1), emb], dim=1)
        hidden, _ = self.lstm(inputs)
        return self.out(self.dropout(hidden))

    def start(self, features):
        return self.lstm(features.unsqueeze(1))[1]

    def step(self, tokens, state, features):
        out, state = self.lstm(self.embed(tokens).unsqueeze(1), state)
        return self.out(out.squeeze(1)).log_softmax(-1), state


class AttentionDecoder(nn.Module):
    """LSTM that attends over image regions with additive attention before predicting each word."""

    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, attn_dim=256, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.init_h, self.init_c = nn.Linear(embed_dim, hidden_dim), nn.Linear(embed_dim, hidden_dim)
        self.attn_region, self.attn_hidden = nn.Linear(embed_dim, attn_dim), nn.Linear(hidden_dim, attn_dim)
        self.attn_score = nn.Linear(attn_dim, 1)
        self.gate = nn.Linear(hidden_dim, embed_dim)  # how much the image matters for this word
        self.cell = nn.LSTMCell(embed_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim + embed_dim, vocab_size)

    def start(self, regions):
        mean = regions.mean(1)
        return torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

    def _advance(self, words, state, regions):
        h, c = state
        score = self.attn_score(torch.tanh(self.attn_region(regions) + self.attn_hidden(h).unsqueeze(1)))
        weights = score.softmax(1)  # (B, R, 1)
        context = (weights * regions).sum(1) * torch.sigmoid(self.gate(h))
        h, c = self.cell(torch.cat([words, context], -1), (h, c))
        return self.out(self.dropout(torch.cat([h, context], -1))), (h, c), weights.squeeze(-1)

    def forward(self, regions, captions):
        """Logits with the same shape as Decoder: step 0 is a placeholder, step t predicts captions[:, t]."""
        words, state = self.dropout(self.embed(captions[:, :-1])), self.start(regions)
        logits = []
        for t in range(words.size(1)):
            step, state, _ = self._advance(words[:, t], state, regions)
            logits.append(step)
        logits = torch.stack(logits, 1)
        return torch.cat([torch.zeros_like(logits[:, :1]), logits], 1)

    def step(self, tokens, state, regions):
        logits, state, _ = self._advance(self.embed(tokens), state, regions)
        return logits.log_softmax(-1), state


class CaptionModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, num_layers=1, backbone="resnet50",
                 pretrained=True, fine_tune=False, dropout=0.3, decoder="pooled"):
        super().__init__()
        if decoder not in ("pooled", "attention"):
            raise ValueError(f"unknown decoder: {decoder}")
        attention = decoder == "attention"
        self.encoder = Encoder(embed_dim, backbone, pretrained, fine_tune, spatial=attention)
        self.decoder = AttentionDecoder(vocab_size, embed_dim, hidden_dim, dropout=dropout) if attention else \
            Decoder(vocab_size, embed_dim, hidden_dim, num_layers, dropout)

    def forward(self, images, captions):
        return self.decoder(self.encoder(images), captions)

    @torch.no_grad()
    def generate(self, images, start_idx, end_idx, max_len=30, beam_size=3):
        """Returns a list of token-id lists, one per image."""
        feats = self.encoder(images)
        if beam_size <= 1:
            return self._greedy(feats, start_idx, end_idx, max_len)
        return [self._beam(f.unsqueeze(0), start_idx, end_idx, max_len, beam_size) for f in feats]

    def _greedy(self, feats, start_idx, end_idx, max_len):
        state = self.decoder.start(feats)
        tok = torch.full((feats.size(0),), start_idx, device=feats.device)
        seqs = []
        for _ in range(max_len):
            logp, state = self.decoder.step(tok, state, feats)
            tok = logp.argmax(-1)
            seqs.append(tok)
        seqs = torch.stack(seqs, 1).tolist()
        return [s[: s.index(end_idx)] if end_idx in s else s for s in seqs]

    def _beam(self, feat, start_idx, end_idx, max_len, k):
        beams = [([start_idx], 0.0, self.decoder.start(feat))]
        done = []
        for _ in range(max_len):
            cand = []
            for seq, score, st in beams:
                logp, new_st = self.decoder.step(torch.tensor([seq[-1]], device=feat.device), st, feat)
                top = logp[0].topk(k)
                for lp, idx in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((seq + [idx], score + lp, new_st))
            cand.sort(key=lambda c: c[1] / len(c[0]), reverse=True)
            beams = []
            for c in cand:
                (done if c[0][-1] == end_idx else beams).append(c)
                if len(beams) == k:
                    break
            if len(done) >= k or not beams:
                break
        best = max(done or beams, key=lambda c: c[1] / len(c[0]))[0]
        return [t for t in best[1:] if t != end_idx]
