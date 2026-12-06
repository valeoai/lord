"""LoRD as the image encoder of a planner: virtual cameras + rays -> scene tokens."""

import torch
import torch.nn as nn

from lord.models.lora import apply_lora_attention
from lord.models.tokenizer import Tokenizer, build_image_backbone


class LoRAQKV(nn.Module):
    """DrivoR's ``_LoRA_qkv_timm``: a ViT block's ``qkv`` Linear with low-rank updates on q and v."""

    def __init__(self, qkv: nn.Linear, rank: int):
        super().__init__()
        self.qkv = qkv
        self.dim = qkv.in_features
        self.linear_a_q = nn.Linear(self.dim, rank, bias=False)
        self.linear_b_q = nn.Linear(rank, self.dim, bias=False)
        self.linear_a_v = nn.Linear(self.dim, rank, bias=False)
        self.linear_b_v = nn.Linear(rank, self.dim, bias=False)

    def forward(self, x):
        qkv = self.qkv(x)
        qkv[:, :, : self.dim] += self.linear_b_q(self.linear_a_q(x))
        qkv[:, :, -self.dim :] += self.linear_b_v(self.linear_a_v(x))
        return qkv


class LoRDEncoder(nn.Module):
    """DINOv2 ViT + LoRD tokenizer, adapted as in the NAVSIM training: LoRA of rank
    ``tokenizer_lora_rank`` on the q and v of every ViT block and of the tokenizer's cross-attention.

    The module and parameter names are those of the training checkpoints (``DrivoRModel`` in
    planning/navsim/lord.patch), which are loaded strictly: do not rename them.
    """

    def __init__(self, config, out_dim: int):
        super().__init__()
        self.hist_image_model, vit_dim = build_image_backbone(config.tokenizer_image_backbone)
        self.hist_tokenizer = Tokenizer(vit_dim=vit_dim, **config.tokenizer)
        rank = int(config.tokenizer_lora_rank)
        # The checkpoint holds every adapter twice, in its block and in these two lists.
        self.lora_w_as, self.lora_w_bs = nn.ModuleList(), nn.ModuleList()
        for block in self.hist_image_model.blocks:
            lora = block.attn.qkv = LoRAQKV(block.attn.qkv, rank)
            self.lora_w_as.extend([lora.linear_a_q, lora.linear_a_v])
            self.lora_w_bs.extend([lora.linear_b_q, lora.linear_b_v])
        apply_lora_attention(self.hist_tokenizer, rank)
        self.token_proj = nn.Linear(self.hist_tokenizer.token_dim, out_dim)
        self.num_tokens = self.hist_tokenizer.num_tokens

    def encode(self, image: torch.Tensor, cam_emb: torch.Tensor) -> torch.Tensor:
        """``image`` (B, N, 3, H, W), ``cam_emb`` (B, N, 6, H / 14, W / 14) -> (B, num_tokens, out_dim):
        the N virtual cameras of a sample are tokenized one by one and pooled into one token set."""
        num_views = image.shape[1]
        features = self.hist_image_model.forward_features(image.flatten(0, 1))["x_norm_patchtokens"]
        tokens = self.hist_tokenizer(features, cam_emb.flatten(0, 1), merge_views=num_views)
        return self.token_proj(tokens)
