"""Decoder-only GPT with tied token embeddings and learned absolute positions."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .transformer import Block


@dataclass
class Config:
    vocab: int = 8192
    context: int = 256
    width: int = 384
    heads: int = 6
    layers: int = 8
    ffn: int = 1536


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.final = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab, bias=False)
        self.apply(self._init)
        self.head.weight = self.token.weight

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids, valid=None):
        t = ids.size(1)
        if t > self.cfg.context:
            raise ValueError("Input exceeds context")
        pos = torch.arange(t, device=ids.device)
        mask = None
        if valid is not None:
            pos = (valid.long().cumsum(-1) - 1).clamp_min(0)
            causal = torch.ones(t, t, device=ids.device, dtype=torch.bool).tril()
            mask = causal & valid[:, None, None, :].bool()
        x = self.token(ids) + self.position(pos)
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.final(x))


def sample(logits, temperature=1.0, k=0, p=1.0, generator=None):
    if temperature < 0 or not 0 < p <= 1 or k < 0:
        raise ValueError("Invalid sampling parameters")
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    scores = logits.float() / temperature
    if k:
        bound = scores.topk(min(k, scores.size(-1))).values[:, -1:]
        scores = scores.masked_fill(scores < bound, -torch.inf)
    if p < 1:
        ordered, indices = scores.sort(descending=True)
        probs = ordered.softmax(-1)
        ignore = probs.cumsum(-1) - probs >= p
        scores = scores.scatter(1, indices, ordered.masked_fill(ignore, -torch.inf))
    return torch.multinomial(scores.softmax(-1), 1, generator=generator)


@torch.inference_mode()
def generate(model, prefix, maximum=64, eos=2, temperature=0., k=0, p=1., generator=None):
    """Generate one sequence. Context slides once absolute positions are exhausted."""
    x = torch.as_tensor(prefix, device=model.token.weight.device).reshape(1, -1)
    if not x.numel() or maximum < 0:
        raise ValueError("Invalid prefix or length")
    training = model.training
    model.eval()
    out = []
    try:
        for _ in range(maximum):
            scores = model(x[:, -model.cfg.context:])[:, -1].float()
            scores[:, [0, 1, 3]] = -torch.inf  # PAD, BOS, UNK
            nxt = sample(scores, temperature, k, p, generator)
            token = nxt.item()
            if token == eos:
                break
            out.append(token)
            x = torch.cat((x, nxt), dim=1)
    finally:
        model.train(training)
    return out
