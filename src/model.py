import torch
import torch.nn as nn
import torch.nn.functional as F


def ste(w, q):
    """Straight-through estimator: forward uses q, backward passes the gradient to the latent weight w."""
    return w + (q - w).detach()


def quant_absmean(w):
    """BitNet b1.58 absmean quantization: scale = mean|w| (per matrix), weights rounded to {-1, 0, +1} * scale."""
    g = w.abs().mean().clamp_min(1e-5)
    return g * torch.clamp(torch.round(w / g), -1, 1)


def tq(w, on):
    return ste(w, quant_absmean(w.float()).to(w.dtype)) if on else w


class QLinear(nn.Linear):
    """Linear layer without bias; ternary=True: the forward pass uses the absmean-ternarised weight (latent weight kept in fp32)."""

    def __init__(self, d_in, d_out, ternary=False):
        super().__init__(d_in, d_out, bias=False)
        self.ternary = ternary

    def forward(self, x):
        w = tq(self.weight, self.ternary)
        return F.linear(x, w.to(x.dtype) if x.dtype != w.dtype else w)


class QEmbedding(nn.Embedding):
    """Token embedding; ternary=True: the table is absmean-ternarised (one scale per matrix) in the forward pass."""

    def __init__(self, n, d, ternary=False):
        super().__init__(n, d)
        self.ternary = ternary

    def forward(self, idx):
        return F.embedding(idx, tq(self.weight, self.ternary))


class Block(nn.Module):
    def __init__(self, d, heads, drop, t_attn=False, t_mlp=False):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = QLinear(d, 3 * d, t_attn)
        self.proj = QLinear(d, d, t_attn)
        self.fc = QLinear(d, 4 * d, t_mlp)
        self.out = QLinear(4 * d, d, t_mlp)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(a))
        return x + self.drop(self.out(F.gelu(self.fc(self.ln2(x)))))


class GPT(nn.Module):
    """4 layers, d = 128, 4 heads, context 128, character vocabulary (untied token embedding and output head).
    t_attn: qkv and proj of every block ternary; t_mlp: fc and out of every block ternary; t_emb: the token embedding and the output head ternary.
    Position embedding and LayerNorms always stay in full precision."""

    def __init__(self, vocab, d=128, layers=4, heads=4, ctx=128, drop=0.1, t_attn=False, t_mlp=False, t_emb=False):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = QEmbedding(vocab, d, t_emb), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads, drop, t_attn, t_mlp) for _ in range(layers))
        self.lnf = nn.LayerNorm(d)
        self.head = QLinear(d, vocab, t_emb)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))

    def bits(self, ternary_bits=1.58, fp_bits=16):
        """Storage in kilobits: ternary tensors at 1.58 bits per weight plus a 16-bit scale, other tensors at 16 bits."""
        tot = 0.0
        for n, p in self.named_parameters():
            tern = (n.startswith("blocks.") and p.dim() == 2 and ((("qkv" in n or "proj" in n) and self.blocks[0].qkv.ternary) or (("fc" in n or "out" in n) and self.blocks[0].fc.ternary))) \
                   or (n in ("tok.weight", "head.weight") and self.head.ternary)
            tot += p.numel() * ternary_bits + fp_bits if tern else p.numel() * fp_bits
        return tot / 1000
