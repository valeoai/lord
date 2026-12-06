import os
import copy
from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule

from .modules import Attention, MLP


def _hub_dinov2(model_name):
    """``torch.hub.load`` for DINOv2, falling back to the cached repo when the network fails.

    ``torch.hub.load('facebookresearch/dinov2', ...)`` reaches GitHub even when the repo and the
    weights are already cached, so a network failure on a compute node would stop a job at model
    construction. The cached checkout is the same code, so ``source='local'`` is not a degraded
    mode.

    Weights still have to be in ``~/.cache/torch/hub/checkpoints``. Pre-warm them on a login node
    (``torch.hub.load(...)`` once per variant) rather than relying on compute-node connectivity.
    """
    try:
        return torch.hub.load('facebookresearch/dinov2', model_name, skip_validation=True)
    except Exception as exc:  # noqa: BLE001 -- any network/HTTP failure should fall back
        local = os.path.join(torch.hub.get_dir(), 'facebookresearch_dinov2_main')
        if not os.path.isdir(local):
            raise RuntimeError(
                f"could not fetch DINOv2 ({exc}) and no cached checkout at {local}; "
                "run torch.hub.load('facebookresearch/dinov2', '<variant>') on a networked node "
                "once to populate the cache"
            ) from exc
        print(f"torch.hub fetch failed ({type(exc).__name__}: {exc}); using cached {local}")
        return torch.hub.load(local, model_name, source='local', skip_validation=True)


def load_dinov2_model(model_name):
    """
    Load DINOv2 model with distributed-friendly caching.
    Rank 0 downloads, other ranks wait and load from cache.
    """
    is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0

    if rank == 0:
        model = _hub_dinov2(model_name)
        if is_distributed:
            torch.distributed.barrier()
        return model
    else:
        torch.distributed.barrier()
        return _hub_dinov2(model_name)


def build_image_backbone(backbone_name):
    """DINOv2 ViT/14 from torch.hub and its feature dimension."""
    vit_dims = {"dinov2_vits14": 384, "dinov2_vitb14": 768, "dinov2_vitl14": 1024}
    if backbone_name not in vit_dims:
        raise NotImplementedError(f"Backbone {backbone_name}")
    return load_dinov2_model(backbone_name), vit_dims[backbone_name]


class Tokenizer(nn.Module):
    """Compresses the patch features of one view into ``num_tokens`` scene tokens.

    Learned scene queries cross-attend once to the patch features, to which an embedding of
    each patch's Plucker ray is added, then go through an MLP. The views of a sample are
    tokenized independently and their token sets reduced elementwise (``pooling_method``), so
    the number of views is free.
    """
    def __init__(
        self,
        num_tokens,
        token_dim=512,
        num_heads=8,
        mlp_ratio=1,
        vit_dim=384,
        cam_emb_dim=6,
        pooling_method='mean',
        ):
        super(Tokenizer, self).__init__()
        assert pooling_method in ('mean', 'max'), f"Unknown pooling_method {pooling_method!r}"
        self.token_dim = token_dim
        self.num_tokens = num_tokens
        self.num_heads = num_heads

        # Camera embedding
        self.cam_emb = nn.Sequential(
            nn.Conv2d(cam_emb_dim, mlp_ratio * token_dim, kernel_size=1, stride=1),
            nn.GELU(),
            nn.Conv2d(mlp_ratio * token_dim, token_dim, kernel_size=1, stride=1),
        )

        self.scenes_queries = nn.Parameter(torch.zeros(1, num_tokens, token_dim))
        nn.init.normal_(self.scenes_queries, std=0.02)
        if vit_dim != token_dim:
            self.adapt = nn.Linear(vit_dim, token_dim, bias=True)
        else:
            self.adapt = nn.Identity()
        self.cross_attention = Attention(dim=token_dim, num_heads=num_heads)
        self.mlp = MLP(token_dim, mlp_ratio=mlp_ratio)

        self.pooling_method = pooling_method

    def pool_views(self, tokens, merge_views):
        """Reduce the token sets of the ``merge_views`` consecutive views of each sample.

        (B * merge_views, num_tokens, token_dim) -> (B, num_tokens, token_dim).
        """
        tokens = rearrange(tokens, '(b n) t d -> b n t d', n=merge_views)
        if self.pooling_method == 'mean':
            return tokens.mean(dim=1)
        return tokens.max(dim=1)[0]

    def forward(self, image_feat, image_pos_emb, merge_views=-1):
        """
        Args:
            image_feat: (B, N, C) patch features.
            image_pos_emb: (B, cam_emb_dim, h, w) Plucker rays of the patches.
            merge_views: number of consecutive views forming one sample; <= 1 disables merging.

        Returns:
            (B, num_tokens, token_dim), or (B / merge_views, num_tokens, token_dim).
        """
        pos = self.cam_emb(image_pos_emb).flatten(2).transpose(1, 2)  # (B, h*w, token_dim)
        keys = self.adapt(image_feat) + pos

        tokens = self.scenes_queries.expand(keys.size(0), -1, -1)
        tokens = tokens + self.cross_attention(tokens, keys, keys)
        tokens = tokens + self.mlp(tokens)

        if merge_views > 1:
            tokens = self.pool_views(tokens, merge_views)
        return tokens


class SceneTokenizer(LightningModule):
    """LoRD pretraining: image backbone + tokenizer, distilled from a frozen teacher in BEV.

    The student ViT and the tokenizer turn the views of a scene into scene tokens; the decoder
    reads BEV features back from them, regressed onto the teacher's image features lifted to
    BEV through the LiDAR points. Images are fed to both ViTs in [0, 1], without ImageNet
    normalisation.
    """
    # Weights that only a trained checkpoint of this stage has (see lord.train).
    TRAINED_WEIGHTS_PREFIX = "tokenizer."

    def __init__(
            self,
            tokenizer,
            decoder,
            optimizer,
            image_backbone="dinov2_vits14",
            teacher_image_backbone=None,
            mix_tokens=-1,
            log_on_step=False,
            bev_size=None,
            bev_fov=None,
            ovie_ckpt=None,
            ovie_compile=False,
            **kwargs,
        ):
        """
        Args:
            tokenizer, decoder: partials building the ``Tokenizer`` and the ``BevLossDecoder``.
            optimizer: partial building the optimizer from parameter groups.
            image_backbone: the student, a DINOv2 ViT/14.
            teacher_image_backbone: the frozen teacher; None = a copy of the student.
            mix_tokens: probability of the token-mixing augmentation of a training batch.
            bev_size, bev_fov: override the decoder's BEV grid (downstream tasks).
            ovie_ckpt, ovie_compile: the OVIE novel-view model that renders the vertically
                moved views a training batch carries, and whether to ``torch.compile`` it.
            kwargs: ``scheduler``, ``image_model_lr``, ``image_model_weight_decay``, read from
                ``hparams`` in ``configure_optimizers``.
        """
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.log_on_step = log_on_step

        # OVIE is held in a plain list so that it stays OUT of the module tree: its frozen
        # parameters must not land in checkpoints or in the optimizer. Loaded on first use, so
        # a downstream load of this checkpoint never fetches it.
        self.ovie_ckpt = ovie_ckpt
        self.ovie_compile = ovie_compile
        self._ovie = []

        # Patch size of the DINOv2 ViT/14 backbones. The patch features are used at that
        # resolution: `pixelshuffle` stays None and is only read by the driving planner.
        self.patch_size = 14
        self.pixelshuffle = None
        self.mix_tokens = mix_tokens

        # Image model
        self.which_backbone = image_backbone
        self.image_model, self.vit_dim = build_image_backbone(image_backbone)

        # Frozen teacher
        self.which_teacher_backbone = teacher_image_backbone or image_backbone
        if self.which_teacher_backbone == image_backbone:
            teacher_model = copy.deepcopy(self.image_model)
            teacher_vit_dim = self.vit_dim
        else:
            teacher_model, teacher_vit_dim = build_image_backbone(self.which_teacher_backbone)

        self.tokenizer = self.hparams.tokenizer(vit_dim=self.vit_dim)
        # bev_size/bev_fov default to whatever the decoder/query_generator partials bind in the
        # config (the pretraining grid). When loading a checkpoint for a downstream task at a
        # different grid, pass them via load_from_checkpoint(..., bev_size=, bev_fov=): they
        # override the bound partial keywords so the decoder is built at the downstream grid.
        grid_overrides = {}
        if bev_size is not None:
            grid_overrides['bev_size'] = bev_size
        if bev_fov is not None:
            grid_overrides['bev_fov'] = bev_fov
        self.decoder = self.hparams.decoder(
            teacher=teacher_model,
            token_dim=self.tokenizer.token_dim,
            num_tokens=self.tokenizer.num_tokens,
            num_heads=self.tokenizer.num_heads,
            vit_dim=teacher_vit_dim,
            **grid_overrides,
        )

    def compute_image_features(self, images):
        """
        Patch features of the student backbone.

        Args:
            images: (B, 3, H, W) - Raw input images (uint8 [0, 255] or float [0, 1])

        Returns:
            im_feat: (B, N, vit_dim) - Patch features, row-major
        """
        # Images travel to the GPU as uint8 (4x less H2D bandwidth); normalize here.
        if images.dtype == torch.uint8:
            images = images.float().div_(255.0)
        return self.image_model.forward_features(images)["x_norm_patchtokens"]

    def on_save_checkpoint(self, checkpoint):
        """Drop the frozen teacher's weights from the checkpoint.

        The teacher is a registered submodule, so it lands in ``state_dict`` like anything else
        and would be the bulk of the file. It is never trained and is rebuilt from
        ``build_image_backbone`` (or deep-copied from the student) on load.
        """
        prefix = getattr(getattr(self, "decoder", None), "_teacher_state_prefix", None)
        if prefix:
            state = checkpoint.get("state_dict", {})
            for key in [k for k in state if k.startswith(prefix)]:
                del state[key]
        return checkpoint

    def on_load_checkpoint(self, checkpoint):
        """Put the teacher's keys back, so that the strict load of a resumed run succeeds.

        The counterpart to ``on_save_checkpoint``. The teacher is frozen and rebuilt
        deterministically at construction, so the live values are exactly the ones that were
        dropped, and strictness is preserved for every other key.
        """
        prefix = getattr(getattr(self, "decoder", None), "_teacher_state_prefix", None)
        state = checkpoint.get("state_dict")
        if not prefix or state is None:
            return checkpoint
        live = self.state_dict()
        for key, value in live.items():
            if key.startswith(prefix) and key not in state:
                state[key] = value
        return checkpoint

    def encode_view_groups(self, image_groups, posemb_groups, group_slots):
        """Per-view token sets for views batched by pixel shape, returned in flat view order.

        Virtual cameras can have several pixel sizes within one rig, and a ViT batch has to be
        one shape. Rather than pad to a common size, each shape is its own call. Whatever the
        shape, cross-attention emits ``(M_g, num_tokens, token_dim)`` -- the token axis is set
        by the scene queries, not by the patch count -- so the groups become commensurable
        here, and the caller can pool across views as usual.

        The views are deliberately NOT pooled per group: a sample's views can land in
        different groups, so the pooling has to happen after the scatter.

        Args:
            image_groups: list of (M_g, 3, H_g, W_g) uint8 or float images.
            posemb_groups: list of (M_g, 6, h_g, w_g) Plucker maps.
            group_slots: list of (M_g,) indices into the flat view ordering.

        Returns:
            (total_views, num_tokens, token_dim), ordered sample-major then camera-major.
        """
        assert len(image_groups) == len(posemb_groups) == len(group_slots)
        per_group = [
            self.tokenizer(self.compute_image_features(images), pos)
            for images, pos in zip(image_groups, posemb_groups)
        ]
        if len(per_group) == 1:
            return per_group[0]
        slots = torch.cat([s.to(per_group[0].device) for s in group_slots])
        tokens = torch.cat(per_group, dim=0)
        # index_copy rather than tokens[slots] = ...: the destination is a fresh tensor and
        # the slots are a permutation, so this is a scatter, and writing it as one keeps
        # autograd out of an in-place-on-a-view path.
        return torch.empty_like(tokens).index_copy_(0, slots, tokens)

    def forward_groups(self, image_groups, posemb_groups, group_slots, merge_views, mask=None):
        """``forward`` for shape-grouped views: tokens + reconstructed BEV."""
        tokens = self.encode_view_groups(image_groups, posemb_groups, group_slots)
        if merge_views > 1:
            tokens = self.tokenizer.pool_views(tokens, merge_views)
        ego_pose = torch.eye(4, device=self.device).unsqueeze(0)
        bev = self.decoder(tokens, ego_pose, mask=mask)
        return tokens, bev

    def forward(self, images, cam_emb, merge_views=-1, mask=None):
        """
        Full forward pass: compute image features, tokenize, and decode to BEV.

        Args:
            images: (B, 3, H, W) raw images.
            cam_emb: (B, 6, h, w) Plucker embeddings.
            merge_views: number of consecutive views forming one sample.
            mask: (B, H, W) or (B, H*W) - Optional mask of cells to decode.
                  Unmasked positions are filled with zeros in the output.

        Returns:
            tokens: (B, num_tokens, token_dim) - Scene tokens
            reconstructed: (B, H_bev*W_bev, C) - Reconstructed BEV features
        """
        # No internal autocast: callers control precision (e.g. via Lightning's
        # trainer.precision or an explicit torch.autocast wrapper).
        im_feat = self.compute_image_features(images)
        tokens = self.tokenizer(im_feat, cam_emb, merge_views=merge_views)
        # Single identity pose: the decoder generates BEV queries once and broadcasts.
        ego_pose = torch.eye(4, device=self.device).unsqueeze(0)
        reconstructed = self.decoder(tokens, ego_pose, mask=mask)
        return tokens, reconstructed

    def _get_ovie(self):
        if not self._ovie:
            from lord.nvs.ovie import load_ovie
            model = load_ovie(self.ovie_ckpt, device=self.device)
            for p in model.parameters():
                p.requires_grad_(False)
            model.eval()
            if self.ovie_compile:
                # Static shapes, one graph per OVIE row count (at most `chunk` of them, see
                # apply_ovie). dynamic=True is much slower here.
                import torch._dynamo
                torch._dynamo.config.cache_size_limit = max(
                    torch._dynamo.config.cache_size_limit, 32)
                model = torch.compile(model, dynamic=False)
            self._ovie.append(model)
        return self._ovie[0]

    @torch.no_grad()
    def apply_ovie(self, batch, images, teacher_images=None, chunk=16, scale=1):
        """Replace the OVIE rows of the student and teacher views by OVIE's render.

        OVIE moves its square ``ovie_input`` by ``ovie_pose``; ``ovie_warp`` maps each pixel of
        the teacher view into that output (a crop offset for a virtual camera inside the input,
        a rotation homography where the dataset clamped the input inside the source frustum),
        and the k x k area average of the warped view is the moved student view (the student
        view is the teacher's at 1/k the focal, centred on the same principal point). With no
        separate teacher image (``teacher_images`` None or ``images``) k is ``scale``: the warp
        renders the view at k x its size and the student gets its average (finetuning). OVIE
        runs ``chunk`` rows at a time, so a large batch does not scale its activation memory.
        Returns float [0, 1] tensors.
        """
        assert self.ovie_ckpt is not None, "the batch carries OVIE rows but model.ovie_ckpt is null"
        from lord.nvs.ovie import synthesize

        ovie = self._get_ovie()
        has_teacher = teacher_images is not None and teacher_images is not images
        to_float = lambda x: x.float() / 255.0 if x.dtype == torch.uint8 else x.clone()
        images = to_float(images)
        if has_teacher:
            teacher_images = to_float(teacher_images)
            th, tw = teacher_images.shape[-2:]
            k = th // images.shape[-2]
            assert th == k * images.shape[-2] and tw == k * images.shape[-1]
        else:
            teacher_images = images
            k = int(scale)
            th, tw = k * images.shape[-2], k * images.shape[-1]

        # Pixel centres of the teacher view, homogeneous: (th*tw, 3).
        v, u = torch.meshgrid(torch.arange(th, device=images.device) + 0.5,
                              torch.arange(tw, device=images.device) + 0.5, indexing="ij")
        pix = torch.stack([u, v, torch.ones_like(u)], -1).reshape(-1, 3).float()
        idx_all = batch["ovie_index"]
        for c in range(0, len(idx_all), chunk):
            sl = slice(c, c + chunk)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = synthesize(ovie, batch["ovie_input"][sl].float() / 255.0,
                                 batch["ovie_pose"][sl])
            out = out.float()
            S = out.shape[-1]
            p = pix @ batch["ovie_warp"][sl].float().transpose(1, 2)        # (n, th*tw, 3)
            grid = (p[..., :2] / p[..., 2:3] / S * 2 - 1).reshape(-1, th, tw, 2)
            # Bicubic: at the exact pixel centres of an unclamped (crop) warp it reproduces the
            # crop to float precision; elsewhere it is the sharper of the resamplers.
            tile = F.grid_sample(out, grid, mode="bicubic", padding_mode="border",
                                 align_corners=False).clamp_(0, 1)
            idx = idx_all[sl]
            images[idx] = F.avg_pool2d(tile, k) if k > 1 else tile
            if has_teacher:
                teacher_images[idx] = tile
        return images, teacher_images

    def _shared_step(self, batch, stage):

        images = batch["images"]
        pairing_images = batch["pairing_images"]
        im_pos_emb = batch["im_pos_emb"]
        bev_proj = batch["bev_proj"]
        bs = bev_proj.shape[0]

        # The teacher may read its own, higher-resolution render of the same views.
        teacher_images = batch.get("teacher_image", images)
        # Vertical camera move: the dataset moved the geometry (pairings, Plucker rays) and left
        # the unmoved views as placeholders; OVIE makes the moved pixels here, on the GPU.
        n_ovie = 0
        if stage == "train" and "ovie_input" in batch:
            images, teacher_images = self.apply_ovie(batch, images, teacher_images)
            n_ovie = int(batch["ovie_index"].numel())

        # Precision/autocast is handled by Lightning via trainer.precision.
        im_feat = self.compute_image_features(images)
        tokens = self.tokenizer(im_feat, im_pos_emb)

        # Token mixing mirrors the merge of views the downstream tasks perform: the token sets
        # of the two scenes of a pair are reduced elementwise, exactly as Tokenizer.pool_views
        # does, and the result must still decode the first scene. Only the EVEN slots are
        # replaced and their target stays the even sample's own BEV. `self.training`: this is
        # an augmentation and must not touch validation.
        if self.training and self.mix_tokens > 0 and torch.rand(1)[0] < self.mix_tokens:
            assert len(tokens) > 1, "Mix token can only be used with a batch size (per gpu) bigger than 1"
            last = (len(tokens) // 2) * 2
            pool_tokens = tokens.clone()
            if self.tokenizer.pooling_method == 'mean':
                pool_tokens[:last:2] = (tokens[:last:2] + tokens[1:last:2]) / 2.
            elif self.tokenizer.pooling_method == 'max':
                pool_tokens[:last:2] = torch.maximum(tokens[:last:2], tokens[1:last:2])
            tokens = pool_tokens

        losses = self.decoder.get_losses(
            teacher_images, pairing_images, bev_proj, tokens,
            teacher_images.shape, self.patch_size,
        )

        for key, value in losses.items():
            self.log(f'{stage}/{key}', value, prog_bar=(key=='loss'), on_step=(stage == 'train' and self.log_on_step), on_epoch=True, sync_dist=True, batch_size=bs)

        # Fraction of the views OVIE re-rendered. Logged on every train step of an OVIE run
        # (zeros included, so the epoch mean is the realized rate); never on val, where the
        # key would carry weight 0 and average to NaN. sync_dist=False: a per-rank diagnostic.
        if stage == "train" and self.ovie_ckpt is not None:
            n_views = images.shape[0]
            self.log(f'{stage}/ovie_frac', n_ovie / n_views, on_step=self.log_on_step,
                     on_epoch=True, sync_dist=False, batch_size=n_views)

        return losses

    def training_step(self, batch, batch_idx):
        losses = self._shared_step(batch, 'train')

        # Log per-group learning rates. The last group is always tokenizer + decoder;
        # the image-backbone group only exists when the backbone is trained (lr != 0).
        opt = self.optimizers()
        if len(opt.param_groups) > 1:
            self.log('train/lr_image_model', opt.param_groups[0]['lr'], on_step=self.log_on_step, on_epoch=True, prog_bar=False, sync_dist=False)
        self.log('train/lr', opt.param_groups[-1]['lr'], on_step=self.log_on_step, on_epoch=True, prog_bar=False, sync_dist=False)

        return losses['loss']

    def validation_step(self, batch, batch_idx):
        losses = self._shared_step(batch, 'val')
        return losses



    def configure_optimizers(self):
        # Single optimizer. The image backbone gets its own param group (overriding
        # lr/weight_decay) unless image_model_lr == 0: then it is truly frozen
        # (requires_grad=False), which skips the whole backbone backward pass and
        # avoids allocating optimizer state for parameters that would never move.
        param_groups = []
        if self.hparams.image_model_lr == 0:
            for p in self.image_model.parameters():
                p.requires_grad = False
        else:
            param_groups.append({
                "params": list(self.image_model.parameters()),
                "lr": self.hparams.image_model_lr,
                "weight_decay": self.hparams.image_model_weight_decay,
            })
        param_groups.append({
            "params": list(self.tokenizer.parameters()) + list(self.decoder.parameters()),
        })
        optimizer = self.hparams.optimizer(param_groups)

        max_it = self.trainer.estimated_stepping_batches
        steps_per_epoch = self.trainer.num_training_batches // self.trainer.accumulate_grad_batches

        # A single lambda is broadcast to all param groups, so each group's base lr is
        # scaled by the same warmup/cosine factor.
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            self.hparams.scheduler(max_it=max_it, steps_per_epoch=steps_per_epoch)
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }



def load_pretrained_tokenizer(checkpoint_path, bev_grid_shape=None, bev_fov=None):
    """Load a pretrained SceneTokenizer, optionally re-gridded to a downstream BEV grid.

    Shared by every downstream task (BEV segmentation, 3D detection). The grid
    buffers are non-persistent, so the decoder is rebuilt at ``bev_grid_shape`` /
    ``bev_fov`` and the checkpoint never overwrites them. ``strict=False`` is required
    for that rebuild, so this asserts that nothing learned is silently dropped.
    """
    load_kwargs = dict(weights_only=False, strict=False)
    if bev_grid_shape is not None:
        load_kwargs["bev_size"] = tuple(bev_grid_shape)
        load_kwargs["bev_fov"] = tuple(tuple(f) for f in bev_fov)
    tokenizer = SceneTokenizer.load_from_checkpoint(checkpoint_path, **load_kwargs)

    ckpt_sd = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
    model_keys = set(tokenizer.state_dict().keys())
    unexpected = set(ckpt_sd.keys()) - model_keys
    missing = model_keys - set(ckpt_sd.keys())
    is_grid_buffer = lambda k: k.endswith("local_grid_homo")
    # The frozen teacher is deliberately absent from checkpoints (SceneTokenizer.on_save_checkpoint
    # drops it) and is rebuilt at construction: it is expected to be missing.
    is_teacher = lambda k: k.startswith("decoder.teacher.")
    stray = {k for k in unexpected if not is_grid_buffer(k) and not is_teacher(k)}
    absent = {k for k in missing if not is_teacher(k)}
    assert not stray, f"Unexpected non-grid keys loading {checkpoint_path}: {sorted(stray)}"
    assert not absent, f"Missing (unloaded) keys loading {checkpoint_path}: {sorted(absent)}"
    if unexpected:
        print(f"Skipped stale grid buffers (rebuilt at downstream grid): {sorted(unexpected)}")
    return tokenizer
