"""drivoR's LoRD tokenizer branch as a standalone encoder, for planners other than drivoR (GTRS, ReCogDrive).

(B, N, 3, H, W) tiles + (B, N, 6, h, w) rays -> (B, num_tokens, out_dim): the N views of a sample are merged into
one set of scene tokens. The build, LoRA and checkpoint-loading code is DrivoRModel's own (same parameter names, so
the same keys as a drivoR checkpoint), so the adaptation recipe is exactly the one of the DrivoR + ours rows.
"""

import torch
import torch.nn as nn
from einops import rearrange

from navsim.agents.drivoR.drivor_model import DrivoRModel, checkpoint_vit_blocks  # noqa: F401 (latent_wam imports it from here)
from navsim.agents.drivoR.layers.image_encoder.grid_mask import GridMask


class TokenizerEncoder(nn.Module):
    _build_lord_tokenizer = DrivoRModel._build_lord_tokenizer
    _adapt_backbone = DrivoRModel._adapt_backbone
    _apply_backbone_lora = DrivoRModel._apply_backbone_lora
    _compute_hist_image_features = DrivoRModel._compute_hist_image_features

    def __init__(self, tok_config, out_dim: int):
        super().__init__()
        self.tokenizer_mode = tok_config.tokenizer_mode
        self.embed_dims = out_dim  # read by _build_lord_tokenizer for token_proj (Identity if equal to token_dim)
        self._build_lord_tokenizer(tok_config)
        self.hist_grid_mask = (GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
                               if tok_config.get("tokenizer_grid_mask", False) else None)
        self.num_tokens = self.hist_tokenizer.num_tokens
        self.token_dim = self.hist_tokenizer.token_dim

    def forward(self, img: torch.Tensor, cam_emb: torch.Tensor) -> torch.Tensor:
        B, N = img.shape[:2]
        images_flat = rearrange(img, "b n c h w -> (b n) c h w")
        cam_emb_flat = rearrange(cam_emb, "b n c h w -> (b n) c h w")
        if self.hist_grid_mask is not None:
            images_flat = self.hist_grid_mask(images_flat)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.tokenizer_mode != "frozen"):
            im_feat = self._compute_hist_image_features(images_flat)
            tokens = self.hist_tokenizer(im_feat, cam_emb_flat, merge_views=N)
        return self.token_proj(tokens)
