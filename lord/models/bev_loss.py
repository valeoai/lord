import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from lord.models.modules import Attention, MLP


class BevLossDecoder(nn.Module):
    def __init__(
            self,
            teacher,
            query_generator,
            token_dim=512,
            num_heads=1,
            bev_size=(256, 256),
            bev_fov=None,
            mlp_ratio=1,
            vit_dim=384,
            num_tokens=1024,
    ):
        """Decodes scene tokens to BEV features and holds the frozen teacher of the loss.

        Args:
            teacher: frozen image model whose patch features, lifted to BEV through the LiDAR
                points, are the regression target.
            query_generator: partial building the BEV query generator.
            bev_size, bev_fov: BEV grid; ``bev_fov`` None keeps the query generator's own.
            vit_dim: feature dimension of the teacher (the output dimension).
            num_tokens, token_dim: shape of the scene token set.
        """
        super().__init__()
        self.teacher = teacher

        # Freeze image model parameters
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()

        # Marks the teacher's parameters as excluded from checkpoints; see
        # SceneTokenizer.on_save_checkpoint, which is what actually drops them.
        self._teacher_state_prefix = "decoder.teacher."
        
        self.bev_grid_shape = bev_size
        # One-shot guard in build_bev_features_from_image; plain attribute, not a buffer, so
        # it is re-armed on every load rather than restored from a checkpoint.
        self._bev_proj_checked = False
        self.vit_dim = vit_dim
        # bev_fov is bound on the query_generator partial; only override it when an explicit
        # downstream FOV is supplied (functools.partial keywords are overridable at call time).
        qg_kwargs = dict(bev_size=bev_size, embed_dim=token_dim)
        if bev_fov is not None:
            qg_kwargs['bev_fov'] = bev_fov
        self.query_generator = query_generator(**qg_kwargs)

        # Geometrical routing: the BEV queries attend to one learned position embedding per
        # scene token (the keys), and read the tokens themselves (the values).
        self.token_pos = nn.Parameter(torch.zeros(1, num_tokens, token_dim))
        nn.init.trunc_normal_(self.token_pos, std=0.02)

        self.token_dim = token_dim
        self.cross_attention = Attention(dim=token_dim, num_heads=num_heads)
        self.mlp = MLP(token_dim, mlp_ratio=mlp_ratio)
        self.adapt = nn.Linear(token_dim, self.vit_dim, bias=True)

    def train(self, mode: bool = True):
        """Keep the frozen teacher in eval mode through every parent ``.train()``.

        ``nn.Module.train`` recurses, so a ``model.train()`` anywhere above here would undo the
        ``eval()`` set in ``__init__``.
        """
        super().train(mode)
        if hasattr(self, "teacher"):
            self.teacher.eval()
        return self

    def forward(self, tokens, current_ego_pose, mask=None, return_compact=False):
        """
        Decode tokens to BEV features.

        Args:
            tokens: (B, num_tokens, token_dim) - Scene tokens
            current_ego_pose: (B, 4, 4) or (1, 4, 4) - Ego pose transformation. A single
                  pose (e.g. identity during pretraining) is generated once and broadcast
                  across the batch instead of being recomputed B times.
            mask: (B, H, W) or (B, H*W) - Optional binary mask for occupied cells.
                  If provided, only union of occupied cells across batch is decoded in parallel.
            return_compact: with mask, skip the scatter back to the dense grid and return
                  the compact union output together with the union mask (loss path).

        Returns:
            output: (B, H*W, token_dim) - Decoded BEV features; or, with
                  return_compact=True, ((B, N_union, token_dim), (H*W,) bool union mask).
        """
        queries = self.query_generator(current_ego_pose)  # (B_pose, H*W, token_dim)
        if queries.shape[0] == 1 and tokens.shape[0] > 1:
            queries = queries.expand(tokens.shape[0], -1, -1)
        B, HW, C = queries.shape

        token_pos = self.token_pos.expand(B, -1, -1)

        if mask is not None:
            # Flatten mask if needed: (B, H, W) -> (B, H*W)
            if mask.ndim == 3:
                mask_flat = mask.flatten(1).bool()  # (B, H*W)
            else:
                mask_flat = mask.bool()  # Already (B, H*W)
            
            # Find union of occupied positions across batch
            union_mask = mask_flat.any(dim=0)  # (H*W,) - True where any batch sample has occupied cell
            queries = queries[:, union_mask, :]  # (B, N_union, token_dim)
        
        output = queries + self.cross_attention(queries, token_pos, tokens)
        output = output + self.mlp(output)
        output = self.adapt(output)
        
        if mask is None:
            return output

        if return_compact:
            return output, union_mask

        # Scatter results back to full spatial grid
        output_dense = torch.zeros(B, HW, output.shape[-1], device=output.device, dtype=output.dtype)
        output_dense[:, union_mask, :] = output

        return output_dense


    def reshape_bev(self, bev_feat):
        return rearrange(
            bev_feat,
            'b (h w) c -> b c h w',
            h=self.bev_grid_shape[0],
            w=self.bev_grid_shape[1]
        )
        
    def compute_image_features(self, images):
        """
        Patch features of the frozen teacher.

        Args:
            images: (B, 3, H, W) - Raw input images (uint8 [0, 255] or float [0, 1])

        Returns:
            im_feat: (B, N, vit_dim) - Teacher patch features
        """
        # Images travel to the GPU as uint8 (4x less H2D bandwidth); normalize here.
        if images.dtype == torch.uint8:
            images = images.float().div_(255.0)
        return self.teacher.forward_features(images)["x_norm_patchtokens"]
    
    def build_bev_features_from_image(self, im_feat, pairing_images, bev_proj, image_shape, patch_size):
        """
        Build the BEV target: each LiDAR point takes the feature of the patch it projects to,
        and the points of a BEV cell are averaged.

        Args:
            im_feat: (B, N_patches, C) - Image features
            pairing_images: torch tensor (N_points_total, 3) - Contains (batch_idx, h_coord, w_coord) for all points across batch
            bev_proj: torch tensor (N_points_total,) - BEV cell indices for each point
            image_shape: shape of the images, (..., H, W) in pixels
            patch_size: pixels per patch
        Returns:
            bev_feat: (B, C, H_bev, W_bev) - L2-normalised BEV feature map
            occupancy_mask: (B, H_bev, W_bev) bool - cells that received at least one point
        """

        B, N_patches, C = im_feat.shape
        W_patch = image_shape[-1] // patch_size

        
        pairing_images_device = pairing_images.to(im_feat.device, non_blocking=True)
        bev_proj_device = bev_proj.to(im_feat.device, non_blocking=True)
        
        # Handle batched data: pairing_images is (N_points_total, 3) with batch_idx in first column
        batch_indices = pairing_images_device[:, 0]  # (N_points_total,)
        h_coords = pairing_images_device[:, 1]  # (N_points_total,)
        w_coords = pairing_images_device[:, 2]  # (N_points_total,)
                
        # Convert 2D coordinates to flat patch indices
        flat_indices = (h_coords // patch_size) * W_patch + (w_coords // patch_size)
        flat_indices = torch.clamp(flat_indices, 0, N_patches - 1)
        gather_indices = batch_indices * N_patches + flat_indices  # (N_points_total,)

        im_feat_flat = rearrange(im_feat, 'b n c -> (b n) c')
        feat_point = im_feat_flat[gather_indices]  # (N_points_total, C)
        del im_feat_flat
        
        feat_point = F.normalize(feat_point, p=2, dim=1)
        
        # Initialize BEV feature grid
        HW = self.bev_grid_shape[0] * self.bev_grid_shape[1]
        
        # `bev_proj` is a flat cell index the *dataset* built from its own bev_grid_shape and
        # fov_xyz; `HW` comes from the *decoder's* bev_size. Nothing couples the two configs,
        # so check that they agree. Once, not every step: the comparison needs a device sync.
        if not self._bev_proj_checked and bev_proj_device.numel():
            self._bev_proj_checked = True
            out_of_range = int(((bev_proj_device < 0) | (bev_proj_device >= HW)).sum())
            assert not out_of_range, (
                f"{out_of_range} of {bev_proj_device.numel()} bev_proj indices fall outside the "
                f"decoder grid {tuple(self.bev_grid_shape)} (HW={HW}); the dataset's "
                f"bev_grid_shape must match the decoder's bev_size, and its fov_xyz x/y range "
                f"must match the query generator's bev_fov")
        # Compute flat BEV indices: batch_idx * HW + bev_cell_idx
        bev_flat_indices = batch_indices * HW + bev_proj_device
        
        # Free memory after computing indices
        del pairing_images_device, batch_indices, h_coords, w_coords, flat_indices, gather_indices, bev_proj_device
        
        # Mean of the point features of each cell
        bev_feat_flat = torch.zeros((B * HW, C), device=im_feat.device, dtype=im_feat.dtype)
        bev_feat_flat.index_add_(0, bev_flat_indices, feat_point)
        counts = torch.bincount(bev_flat_indices, minlength=B * HW).float()
        valid_mask = counts > 0
        bev_feat_flat[valid_mask] = bev_feat_flat[valid_mask] / counts[valid_mask, None]
        occupied = valid_mask
        del counts

        del feat_point, bev_flat_indices
        
        # Normalize only non-zero features to avoid wasting computation
        feat_norm = bev_feat_flat.norm(dim=1, keepdim=True).clamp(min=1e-12)
        bev_feat_flat = bev_feat_flat / feat_norm
        del feat_norm
        
        bev_feat_spatial = rearrange(
            bev_feat_flat,
            '(b h w) c -> b c h w', 
            b=B,
            h=self.bev_grid_shape[0],
            w=self.bev_grid_shape[1]
        )
        
        # Return occupancy mask computed before normalization
        occupancy_mask = rearrange(
            occupied,
            '(b h w) -> b h w',
            b=B,
            h=self.bev_grid_shape[0],
            w=self.bev_grid_shape[1]
        )

        return bev_feat_spatial, occupancy_mask


    def _pointwise_stats(self, reconstructed, bev_gt):
        """Per-cell squared L2 distance and cosine similarity between decode and teacher."""
        reconstructed = F.normalize(reconstructed, p=2, dim=-1)
        dists = torch.sum((reconstructed - bev_gt) ** 2, dim=-1)
        cos_sim = (reconstructed * bev_gt).sum(dim=-1)
        return dists, cos_sim

    def get_losses(self, images, pairing_images, bev_proj, tokens, image_shape, patch_size):
        """Distillation loss of a batch, shared by the training and validation steps.

        Args:
            images: the teacher images the BEV target is built from.
            pairing_images, bev_proj: LiDAR point to pixel and to BEV cell pairings, see
                ``build_bev_features_from_image``.
            tokens: (B, num_tokens, token_dim) scene tokens to decode.
            image_shape, patch_size: of the teacher images.
        """
        with torch.no_grad():
            im_feat = self.compute_image_features(images)
            bev_gt, occupancy_mask = self.build_bev_features_from_image(im_feat, pairing_images, bev_proj, image_shape, patch_size)

        # Single identity pose: the decoder generates the BEV queries once and
        # broadcasts them across the batch.
        ego_pose = torch.eye(4, device=bev_gt.device).unsqueeze(0)
        # Compact decode: only the union of occupied cells is produced, so the loss
        # (and its autograd graph) never touches the empty part of the dense grid.
        reconstructed, union_mask = self(tokens, ego_pose, mask=occupancy_mask,
                                         return_compact=True)  # (B, N_union, vit_dim)

        # Gather ground truth and occupancy at the same union positions
        bev_gt_flat = rearrange(bev_gt, 'b c h w -> b (h w) c')[:, union_mask]  # (B, N_union, vit_dim)
        occupancy_mask_flat = occupancy_mask.flatten(1).bool()[:, union_mask]  # (B, N_union)

        dists, cos_sim = self._pointwise_stats(reconstructed, bev_gt_flat)  # (B, N_union)
        mask_f = occupancy_mask_flat.float()
        num_occupied = occupancy_mask_flat.sum(dim=1).float().clamp(min=1)  # (B,)
        mean_dist_per_sample = (dists * mask_f).sum(dim=1) / num_occupied  # (B,)
        mean_cos_per_sample = (cos_sim * mask_f).sum(dim=1) / num_occupied

        loss = mean_dist_per_sample.mean()
        alignment = mean_cos_per_sample.mean()

        return {'loss': loss,
                'alignment': alignment}
