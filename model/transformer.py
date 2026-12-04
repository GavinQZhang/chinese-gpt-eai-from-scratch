from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.width % cfg.heads:
            raise ValueError("Head dimension must divide model width")
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.width, cfg.width * 3)
        self.proj = nn.Linear(cfg.width, cfg.width)

    def forward(self, x, mask):
        b, t, d = x.shape
        packed = self.qkv(x).view(b, t, 3, self.heads, d // self.heads)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        values = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                is_causal=mask is None, dropout_p=0.)
        return self.proj(values.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.width)
        self.attention = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.width)
        self.ffn = nn.Sequential(nn.Linear(cfg.width, cfg.ffn), nn.GELU(),
                                 nn.Linear(cfg.ffn, cfg.width))

    def forward(self, x, mask=None):
        x = x + self.attention(self.ln1(x), mask)
        return x + self.ffn(self.ln2(x))
