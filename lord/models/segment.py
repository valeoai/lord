import copy

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from lightning import LightningModule
import torchmetrics

from lord.models.tokenizer import load_pretrained_tokenizer
from lord.models.lss_bev import BevEncode


class BEVSeg(LightningModule):
    """BEV vehicle segmentation: a pretrained SceneTokenizer finetuned with a BEV head.

    The tokenizer's decoder is re-gridded to the task's BEV grid and its features (before the
    projection to the teacher's dimension) go through a ResNet-18 BEV encoder that predicts one
    vehicle / background logit per cell, trained with BCE + Dice.
    """
    # Weights that only a trained checkpoint of this task has (see lord.train).
    TRAINED_WEIGHTS_PREFIX = "classifier."

    def __init__(
        self,
        checkpoint_path: str,
        ignore_index: int = 255,
        log_on_step: bool = False,
        bev_grid_shape = None,
        bev_fov = None,
        dice_weight: float = 0.0,
        pos_weight: float = 2.13,
        ovie_ckpt: str = None,
        ovie_compile: bool = False,
        ovie_scale: int = 2,
        freeze_query_norm: bool = False,
        **kwargs
    ):
        """
        Args:
            checkpoint_path: Path to the pretrained SceneTokenizer checkpoint.
            ignore_index: Label of the cells left out of the loss and the metrics.
            bev_grid_shape, bev_fov: optional downstream BEV grid/FOV. When set, the decoder's
                BEV query generator is re-gridded to this resolution (pretrained weights kept).
            dice_weight: weight of the Dice loss.
            pos_weight: positive-class weight of the BCE.
            ovie_ckpt, ovie_compile, ovie_scale: render the OVIE-moved views a training
                batch carries (the dataset's ovie_prob > 0) through the tokenizer's apply_ovie,
                at ``ovie_scale`` x the view size (must match the dataset's ovie_scale).
                ovie_ckpt overrides whatever the pretrained tokenizer was saved with.
            freeze_query_norm: keep the BEV query generator's input BatchNorm in eval mode, on
                its pretraining running statistics. Its inputs are metric cell coordinates
                (x, y, x^2, y^2, atan2), so in train mode it renormalises them with the
                DOWNSTREAM grid's statistics: on a +-50 m grid after +-64 m pretraining, the
                query of (x, y) becomes the one pretrained for ~(1.29 x, 1.29 y).
            kwargs: ``optimizer`` and ``scheduler`` partials, and the learning rates read from
                ``hparams`` in ``configure_optimizers``:
                tokenizer_lr: LR of the tokenizer (ViT included unless ``image_model_lr`` is
                    set); the head uses the optimizer's base LR.
                image_model_lr: LR of the ViT student (``tokenizer.image_model``). Splits
                    the ViT out of the tokenizer group; the tokenizer + decoder then use
                    ``tokenizer_lr`` if set, else the base LR.
        """
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.ignore_index = ignore_index
        self.log_on_step = log_on_step
        self.dice_weight = dice_weight

        print(f"Loading pretrained SceneTokenizer from: {checkpoint_path}")
        # Build the tokenizer at the *downstream* grid by overriding bev_size/bev_fov on
        # the (partial) decoder + query_generator. The grid buffers are non-persistent, so
        # the checkpoint never overwrites them: the grid is rebuilt at construction.
        self.tokenizer = load_pretrained_tokenizer(
            checkpoint_path, bev_grid_shape=bev_grid_shape, bev_fov=bev_fov
        )

        # The head reads the decoder's features before their projection to the teacher's.
        feature_dim = self.tokenizer.decoder.token_dim
        self.tokenizer.decoder.adapt = nn.Identity()

        # OVIE lives outside the module tree (tokenizer._ovie), so no checkpoint carries it.
        self.tokenizer.ovie_ckpt = ovie_ckpt
        self.tokenizer.ovie_compile = ovie_compile
        # The frozen teacher only exists to build pretraining targets.
        del self.tokenizer.decoder.teacher

        self.classifier = nn.Sequential(
            nn.BatchNorm2d(feature_dim),
            BevEncode(feature_dim, 1),
        )

        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))

        # Metrics (scored as 2 classes: background / vehicle)
        self.train_acc = torchmetrics.Accuracy(
            task='multiclass',
            num_classes=2,
            ignore_index=ignore_index,
            average='micro'
        )
        self.val_acc = torchmetrics.Accuracy(
            task='multiclass',
            num_classes=2,
            ignore_index=ignore_index,
            average='micro'
        )
        self.register_buffer(
            'val_confusion_matrix',
            torch.zeros(2, 2, dtype=torch.long)
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.hparams.get("freeze_query_norm") and hasattr(self, "tokenizer"):
            self.tokenizer.decoder.query_generator.input_bn.eval()
        return self

    def forward(self, batch):
        labels = batch["labels"]
        label_mask = (labels != self.ignore_index)  # (B, H, W) bool
        if "image_groups" in batch:
            # Views of several shapes, batched by shape.
            _, bev_features = self.tokenizer.forward_groups(
                batch["image_groups"], batch["posemb_groups"], batch["group_slots"],
                merge_views=batch["num_views"], mask=label_mask,
            )
        else:
            images = batch["images"]
            _, bev_features = self.tokenizer(
                images, batch["im_pos_emb"], merge_views=len(images) // len(labels),
                mask=label_mask,
            )

        # Reshape from sequence to spatial: (B, H*W, C) -> (B, C, H, W)
        bev_features = rearrange(
            bev_features,
            'b (h w) c -> b c h w',
            h=labels.shape[1],
            w=labels.shape[2]
        )

        return self.classifier(bev_features)  # (B, 1, H, W)

    def _predict(self, logits):
        """Hard predictions from logits: threshold at 0."""
        return (logits.squeeze(1) > 0).long()

    @staticmethod
    def _dice_loss(logits, target):
        """Soft Dice loss on flattened binary logits."""
        pred = torch.sigmoid(logits)
        intersection = (pred * target).sum()
        denominator = pred.sum() + target.sum()
        return 1.0 - (2.0 * intersection + 1) / (denominator + 1)

    def criterion(self, logits, labels):
        # logits: (B, 1, H, W) -> (B, H, W); keep only non-ignored cells
        logits = logits.squeeze(1)
        where = labels != self.ignore_index
        logits, target = logits[where], labels[where].float()
        total_loss = self.bce(logits, target)
        if self.dice_weight > 0:
            total_loss = total_loss + self.dice_weight * self._dice_loss(logits, target)
        return total_loss

    def training_step(self, batch, batch_idx):
        labels = batch["labels"]
        if "ovie_input" in batch:
            # Vertical rig move: the dataset moved the rays and left the unmoved views as
            # placeholders; OVIE renders the moved pixels (float [0, 1], like the uint8 path).
            assert "image_groups" not in batch, "OVIE rows need one view shape per batch"
            batch = dict(batch)
            batch["images"], _ = self.tokenizer.apply_ovie(
                batch, batch["images"], None, scale=self.hparams.ovie_scale)
        if self.hparams.get("ovie_ckpt"):
            n_views = batch["images"].shape[0]
            self.log('train/ovie_frac', batch["ovie_index"].numel() / n_views if "ovie_input" in batch else 0.0,
                     on_step=self.log_on_step, on_epoch=True, sync_dist=False, batch_size=n_views)

        logits = self(batch)

        loss = self.criterion(logits, labels)

        with torch.no_grad():
            preds = self._predict(logits.detach())
            acc = self.train_acc(preds, labels)

        # Log metrics
        self.log('train/loss', loss, on_step=self.log_on_step, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=preds.shape[0])
        self.log('train/acc', acc, on_step=self.log_on_step, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=preds.shape[0])
        self.log('train/lr', self.optimizers().param_groups[0]['lr'], on_step=self.log_on_step, on_epoch=True, prog_bar=False, sync_dist=False, batch_size=preds.shape[0])

        return loss

    def validation_step(self, batch, batch_idx):
        labels = batch["labels"]

        logits = self(batch)

        loss = self.criterion(logits, labels)

        with torch.no_grad():
            preds = self._predict(logits.detach())
            acc = self.val_acc(preds, labels)
            valid = (labels != self.hparams.ignore_index).reshape(-1)
            valid_preds = preds.reshape(-1)[valid]
            valid_labels = labels.reshape(-1)[valid]
            hist = torch.bincount(
                2 * valid_labels + valid_preds, minlength=4
            ).reshape(2, 2)
            self.val_confusion_matrix += hist

        # Log metrics
        self.log('val/loss', loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=preds.shape[0])
        self.log('val/acc', acc, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=preds.shape[0])

        return loss

    def configure_optimizers(self):
        """The head uses the optimizer's base LR; the tokenizer trains at ``tokenizer_lr`` as
        a single group. ``image_model_lr`` additionally splits the ViT student out at its own
        LR (same semantics as in pretraining), leaving the tokenizer + decoder at
        ``tokenizer_lr`` (or the base LR).
        """
        tokenizer_params = [p for p in self.tokenizer.parameters() if p.requires_grad]
        param_groups = [{"params": self.classifier.parameters()}]
        tokenizer_lr = self.hparams.get("tokenizer_lr", None)
        image_model_lr = self.hparams.get("image_model_lr", None)
        if image_model_lr is not None:
            vit_ids = {id(p) for p in self.tokenizer.image_model.parameters()}
            vit_params = [p for p in tokenizer_params if id(p) in vit_ids]
            rest = [p for p in tokenizer_params if id(p) not in vit_ids]
            if rest:
                group = {"params": rest}
                if tokenizer_lr is not None:
                    group["lr"] = tokenizer_lr
                param_groups.append(group)
            if vit_params:
                param_groups.append({"params": vit_params, "lr": image_model_lr})
        elif tokenizer_params:
            group = {"params": tokenizer_params}
            if tokenizer_lr is not None:
                group["lr"] = tokenizer_lr
            param_groups.append(group)
        optimizer = self.hparams.optimizer(param_groups)

        max_it = self.trainer.estimated_stepping_batches
        steps_per_epoch = self.trainer.num_training_batches // self.trainer.accumulate_grad_batches

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            self.hparams.scheduler(max_it=max_it, steps_per_epoch=steps_per_epoch)
        )
        # A copy: LambdaLR.load_state_dict updates the lambda objects in place on resume.
        self._fresh_lr_lambdas = copy.deepcopy(scheduler.lr_lambdas)

        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def on_train_start(self):
        # LambdaLR's state_dict carries a callable-object lambda's __dict__ (max_it,
        # cooldown_start, ...), so resuming restores the OLD run's length. Put back the
        # lambdas built for this run: resuming a pre-cooldown checkpoint with a larger
        # max_epochs then continues the decay and cools down at the new end. A same-length
        # resume builds identical lambdas, so it is unaffected.
        if getattr(self, "_fresh_lr_lambdas", None) is None:
            return
        for config in self.trainer.lr_scheduler_configs:
            sched = config.scheduler
            if isinstance(sched, torch.optim.lr_scheduler.LambdaLR):
                sched.lr_lambdas = copy.deepcopy(self._fresh_lr_lambdas)
                # re-derive the current LR from the new lambdas
                for group, base_lr, lmbda in zip(sched.optimizer.param_groups, sched.base_lrs,
                                                 sched.lr_lambdas):
                    group["lr"] = base_lr * lmbda(sched.last_epoch)

    def on_train_epoch_end(self):
        """Reset training metrics at epoch end."""
        self.train_acc.reset()

    def on_validation_epoch_end(self):
        """Compute the IoUs from the confusion matrix.

        The confusion matrix is summed across ranks BEFORE the ratios are taken. IoU is a ratio
        of sums, not a sum of ratios, so the two do not commute: averaging per-rank IoUs (which
        is all ``sync_dist`` can do to an already-reduced scalar) weights each rank equally
        regardless of how many cells of a class it happened to see.
        """
        hist = self.val_confusion_matrix
        if self.trainer is not None and self.trainer.world_size > 1:
            hist = self.all_gather(hist).sum(dim=0)
        hist = hist.cpu().numpy().astype(float)
        with np.errstate(divide='ignore', invalid='ignore'):
            per_class_iou = np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist))
        miou = float(np.nanmean(per_class_iou))
        # sync_dist=False: the matrix is already global, so every rank computes the same value
        # and a second reduction would be a no-op that only obscures where the sync happens.
        self.log('val/iou', miou, prog_bar=True, sync_dist=False)
        # Vehicle IoU is the metric of interest
        self.log('val/iou_vehicle', float(per_class_iou[1]), prog_bar=True, sync_dist=False)
        self.val_confusion_matrix.zero_()
        self.val_acc.reset()
