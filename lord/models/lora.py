"""LoRA on a DINOv2 backbone's attention, the recipe drivoR uses for its image encoder.

Same construction as drivor/navsim/agents/drivoR/drivor_model.py::_apply_backbone_lora (rank
32 on q and v in the paper, "a DINOv2 ViT-S encoder, LoRA finetuned (rank 32)"): every block's
``attn.qkv`` Linear is frozen and wrapped with low-rank updates, A Kaiming-initialised and B
zero-initialised, so training starts exactly at the frozen backbone. No alpha/rank scaling,
as there. Kept here rather than imported from drivor, which is an optional extra.
"""

import math

import torch
import torch.nn as nn

# Every adapter parameter's name contains this, which is how optimizers tell adapters from the
# frozen backbone weights they sit inside (BEVSeg.configure_optimizers).
LORA_PREFIX = "lora_"


class LoRAQKV(nn.Module):
    """A frozen ``qkv`` Linear plus low-rank updates on q and v (and k with ``use_k``)."""

    def __init__(self, qkv: nn.Linear, rank: int, use_k: bool = False):
        super().__init__()
        self.qkv = qkv
        self.dim = qkv.in_features
        names = ["q", "v"] + (["k"] if use_k else [])
        for n in names:
            a = nn.Linear(self.dim, rank, bias=False)
            b = nn.Linear(rank, self.dim, bias=False)
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
            nn.init.zeros_(b.weight)
            setattr(self, f"{LORA_PREFIX}a_{n}", a)
            setattr(self, f"{LORA_PREFIX}b_{n}", b)
        self.use_k = use_k

    def _delta(self, x, n):
        return getattr(self, f"{LORA_PREFIX}b_{n}")(getattr(self, f"{LORA_PREFIX}a_{n}")(x))

    def forward(self, x):
        q, k, v = self.qkv(x).split(self.dim, dim=-1)
        q = q + self._delta(x, "q")
        v = v + self._delta(x, "v")
        if self.use_k:
            k = k + self._delta(x, "k")
        return torch.cat((q, k, v), dim=-1)


class LoRALinear(nn.Module):
    """A frozen Linear plus a low-rank update, same init as LoRAQKV (B zero: starts at the base)."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        a = nn.Linear(base.in_features, rank, bias=False)
        b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        nn.init.zeros_(b.weight)
        setattr(self, f"{LORA_PREFIX}a", a)
        setattr(self, f"{LORA_PREFIX}b", b)

    def forward(self, x):
        return self.base(x) + getattr(self, f"{LORA_PREFIX}b")(getattr(self, f"{LORA_PREFIX}a")(x))


def apply_lora_attention(module: nn.Module, rank: int, use_k: bool = False, exclude: nn.Module = None) -> int:
    """Freeze ``module`` and wrap the q and v projections (and k with ``use_k``) of every
    ``lord.models.modules.Attention`` inside it with LoRA -- the tokenizer's and the BEV decoder's
    cross-attentions, where image tokens are routed to scene tokens and scene tokens to BEV cells.
    ``exclude`` (the ViT, adapted separately by apply_lora) is skipped. Returns the adapter count."""
    from lord.models.modules import Attention
    skip = set() if exclude is None else {id(m) for m in exclude.modules()}
    for p in module.parameters():
        if exclude is None or not any(p is q for q in exclude.parameters()):
            p.requires_grad = False
    names = ["to_q", "to_v"] + (["to_k"] if use_k else [])
    n = 0
    for m in module.modules():
        if isinstance(m, Attention) and id(m) not in skip:
            for name in names:
                setattr(m, name, LoRALinear(getattr(m, name), rank))
            n += 1
    assert n > 0, f"no Attention module found in {type(module).__name__}"
    return sum(p.numel() for name, p in module.named_parameters()
               if LORA_PREFIX in name and not any(p is q for q in (exclude.parameters() if exclude is not None else [])))


def apply_lora(vit: nn.Module, rank: int, use_k: bool = False) -> int:
    """Freeze ``vit`` and wrap every block's ``attn.qkv`` with LoRA. Returns the adapter count."""
    for p in vit.parameters():
        p.requires_grad = False
    blocks = getattr(vit, "blocks", None)
    if blocks is None:
        raise AttributeError(f"{type(vit).__name__} has no .blocks; cannot apply LoRA")
    # The hub ViT-L nests its blocks in BlockChunks; flatten so every real block is reached.
    flat = [b for b in blocks if hasattr(b, "attn")] or [
        b for chunk in blocks for b in chunk if hasattr(b, "attn")
    ]
    for blk in flat:
        blk.attn.qkv = LoRAQKV(blk.attn.qkv, rank, use_k)
    return sum(p.numel() for n, p in vit.named_parameters() if LORA_PREFIX in n)


@torch.no_grad()
def merge_lora(vit: nn.Module) -> int:
    """Fold every LoRAQKV of ``vit`` back into its ``qkv`` Linear (W_q += B_q A_q, same for v and
    k) and put the plain Linear back, all parameters trainable again: the inverse of apply_lora,
    up to float rounding. Downstream then sees an ordinary ViT whatever adapted it, so any
    finetune mode (full, LoRA of its own, frozen) applies unchanged. Returns the blocks merged."""
    n = 0
    for blk in [m for m in vit.modules() if isinstance(getattr(m, "qkv", None), LoRAQKV)]:
        lora = blk.qkv
        w = lora.qkv.weight
        for i, name in enumerate(["q", "k", "v"]):
            if name == "k" and not lora.use_k:
                continue
            a = getattr(lora, f"{LORA_PREFIX}a_{name}").weight
            b = getattr(lora, f"{LORA_PREFIX}b_{name}").weight
            w[i * lora.dim:(i + 1) * lora.dim] += (b.float() @ a.float()).to(w.dtype)
        blk.qkv = lora.qkv
        n += 1
    for p in vit.parameters():
        p.requires_grad = True
    return n
