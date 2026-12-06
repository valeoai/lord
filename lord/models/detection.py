"""3D object detection on top of the scene tokenizer.

Sibling of :class:`lord.models.segment.BEVSeg`: a pretrained ``SceneTokenizer`` producing
BEV features, finetuned with a small neck and a CenterPoint-style head. Validation runs the
full nuScenes-devkit PCCR protocol so that ``val/mAP`` and ``val/NDS`` are logged: the loss
alone is a misleading selection signal for center-heatmap heads (confidence growth raises
the background focal loss while detection actually improves).
"""

import os

import torch
import torch.distributed as dist
import torch.nn as nn
from lightning import LightningModule

from lord.datasets.pccr_dataset import PCCR_CLASSES
from lord.datasets.pccr_eval import evaluate_single, format_results_to_nusc_json
from lord.models.centerpoint_head import CenterHeadLite
from lord.models.tokenizer import load_pretrained_tokenizer

METRIC_PREFIX = "pts_bbox_NuScenes"


class BEVDetection(LightningModule):
    # Weights that only a trained checkpoint of this task has (see lord.train).
    TRAINED_WEIGHTS_PREFIX = "head."

    def __init__(
        self,
        checkpoint_path: str,
        optimizer=None,
        scheduler=None,
        class_names=PCCR_CLASSES,
        bev_grid_shape=(128, 128),
        bev_fov=((-51.2, 51.2), (-51.2, 51.2)),
        neck_channels: int = 128,
        bbox_weight: float = 0.25,
        tokenizer_lr: float = 2e-5,
        image_model_lr: float = 2e-5,
        score_thr: float = 0.05,
        eval_map: bool = True,
        log_on_step: bool = False,
        **kwargs,
    ):
        """
        Args:
            checkpoint_path: pretrained SceneTokenizer checkpoint.
            bev_grid_shape, bev_fov: downstream BEV grid, 128x128 over +/-51.2 m
                (0.8 m/cell). Keep the FOV square: ``make_local_bev_grid`` applies the
                x extent to both axes.
            neck_channels: width of the conv neck between the BEV features and the head.
            bbox_weight: regression loss weight.
            tokenizer_lr / image_model_lr: LRs of the tokenizer (encoder+decoder)
                and of the ViT student; the neck + head use the optimizer base LR.
            score_thr: minimum score of a decoded detection.
            eval_map: run the nuScenes-devkit eval at each validation epoch.
        """
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.log_on_step = log_on_step
        self.class_names = tuple(class_names)

        print(f"Loading pretrained SceneTokenizer from: {checkpoint_path}")
        self.tokenizer = load_pretrained_tokenizer(
            checkpoint_path, bev_grid_shape=bev_grid_shape, bev_fov=bev_fov)
        # The neck reads the decoder's features before their projection to the teacher's.
        feature_dim = self.tokenizer.decoder.token_dim
        self.tokenizer.decoder.adapt = nn.Identity()
        # The frozen DINOv2 teacher only exists to build pretraining targets.
        del self.tokenizer.decoder.teacher

        # Pin the query generator's input BatchNorm to its pretraining statistics.
        #
        # That BN normalizes the BEV coordinate features [x, y, x^2, y^2, atan2(x, y)] across
        # the *set of BEV cells*, so its statistics are a property of the grid, not of a point.
        # Letting them move re-scales the encoding of every physical coordinate, and the
        # queries then no longer line up with the `decoder.token_pos` keys the pretraining
        # aligned them to. Frozen at the pretraining stats, a given (x, y) in metres keeps its
        # pretrained encoding at any grid size or FOV, which is what makes re-gridding to the
        # detection grid (128x128 / +-51.2 m from 256x256 / +-64 m) meaning-preserving.
        # Held in eval, not merely `track_running_stats=False`: a BatchNorm in train mode
        # normalizes with *batch* statistics whatever that flag says. `train()` below re-applies
        # this after every mode switch. `weight`/`bias` stay trainable.
        self._eval_only_modules = [self.tokenizer.decoder.query_generator.input_bn]

        self.neck = nn.Sequential(
            nn.BatchNorm2d(feature_dim),
            nn.Conv2d(feature_dim, neck_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(neck_channels),
            nn.ReLU(inplace=True),
        )
        self.head = CenterHeadLite(
            neck_channels,
            class_names=self.class_names,
            bev_size=tuple(bev_grid_shape),
            bev_fov=tuple(tuple(f) for f in bev_fov),
            bbox_weight=bbox_weight,
        )

        self._val_dets = []

        # Stored in every finetuned checkpoint, which already carries all the tokenizer
        # weights: the tokenizer can then be rebuilt without the pretraining checkpoint.
        self._tokenizer_hparams = dict(self.tokenizer.hparams)

    def on_save_checkpoint(self, checkpoint):
        """Persist the tokenizer's hparams alongside the finetuned weights (see __init__)."""
        checkpoint["tokenizer_hparams"] = getattr(self, "_tokenizer_hparams", None)
        return checkpoint

    def train(self, mode: bool = True):
        super().train(mode)
        # The BEV query encoding must keep the pretraining statistics (see __init__).
        for module in self._eval_only_modules:
            module.eval()
        return self

    def forward(self, batch):
        # Views arrive grouped by pixel shape (CollatePCCRDet). Views of one sample are merged
        # into a single token set; deriving the count from the batch (instead of an hparam)
        # makes cross-rig evaluation automatic, since rigs differ in cameras and views.
        _, bev = self.tokenizer.forward_groups(
            batch["image_groups"], batch["posemb_groups"], batch["group_slots"],
            merge_views=batch["num_views"])
        bev = self.tokenizer.decoder.reshape_bev(bev)  # (B, C, H, W)
        return self.head(self.neck(bev))

    def _step(self, batch, stage):
        if "ovie_input" in batch:
            # Vertical camera move (the dataset's ovie_prob): the dataset moved the rays and
            # left the unmoved views as placeholders; OVIE renders the moved pixels (float
            # [0, 1], which the tokenizer reads like the uint8 path). One shape group only.
            assert len(batch["image_groups"]) == 1, "OVIE rows need one view shape per batch"
            batch = dict(batch)
            images, _ = self.tokenizer.apply_ovie(batch, batch["image_groups"][0], None, scale=1)
            batch["image_groups"] = [images]
        if stage == "train" and self.tokenizer.ovie_ckpt:
            n_views = sum(g.shape[0] for g in batch["image_groups"])
            self.log("train/ovie_frac",
                     batch["ovie_index"].numel() / n_views if "ovie_input" in batch else 0.0,
                     on_step=self.log_on_step, on_epoch=True, sync_dist=False,
                     batch_size=n_views)
        preds = self(batch)
        losses = self.head.loss(preds, batch["gt_boxes"], batch["gt_labels"])
        bs = len(batch["gt_boxes"])
        on_step = stage == "train" and self.log_on_step
        for key, value in losses.items():
            self.log(f"{stage}/{key}", value, prog_bar=(key == "loss"),
                     on_step=on_step, on_epoch=True, sync_dist=True, batch_size=bs)
        return preds, losses

    def training_step(self, batch, batch_idx):
        _, losses = self._step(batch, "train")
        self.log("train/lr", self.optimizers().param_groups[0]["lr"],
                 on_step=self.log_on_step, on_epoch=True, sync_dist=False)
        return losses["loss"]

    def validation_step(self, batch, batch_idx):
        preds, losses = self._step(batch, "val")
        if self.hparams.eval_map:
            results = self.head.decode(preds, score_thr=self.hparams.score_thr)
            for res, token in zip(results, batch["token"]):
                res["token"] = token
            self._val_dets.extend(results)
        return losses["loss"]

    # ------------------------------------------------------------------ eval --

    def _gather_detections(self):
        """All-gather the ragged per-rank detection lists (object gather, not tensor)."""
        if not (dist.is_available() and dist.is_initialized()):
            return list(self._val_dets)
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, self._val_dets)
        return [det for rank_dets in gathered for det in rank_dets]

    def _broadcast(self, obj):
        """Broadcast rank-0's metrics so every rank logs the same value.

        Required for ModelCheckpoint / EarlyStopping to monitor ``val/mAP`` under DDP.
        """
        if not (dist.is_available() and dist.is_initialized()):
            return obj
        holder = [obj if self.trainer.is_global_zero else None]
        dist.broadcast_object_list(holder, src=0)
        return holder[0]

    def on_validation_epoch_end(self):
        if not self.hparams.eval_map:
            return
        if self.trainer.sanity_checking:
            # A 2-batch eval is meaningless and would pay the devkit table load.
            self._val_dets = []
            return

        dets = self._gather_detections()
        self._val_dets = []

        detail = {}
        if self.trainer.is_global_zero:
            try:
                detail = self._run_pccr_eval(dets)
            except Exception as exc:  # a devkit failure must not kill a training run
                print(f"[BEVDetection] PCCR evaluation failed: {exc!r}")
                detail = {}
        detail = self._broadcast(detail)

        # Log zeros on failure so the monitored metric always exists.
        self.log("val/mAP", float(detail.get(f"{METRIC_PREFIX}/mAP", 0.0)),
                 prog_bar=True, sync_dist=False, rank_zero_only=False)
        self.log("val/NDS", float(detail.get(f"{METRIC_PREFIX}/NDS", 0.0)),
                 prog_bar=True, sync_dist=False, rank_zero_only=False)
        for err in ("mATE", "mASE", "mAOE", "mAAE"):
            if f"{METRIC_PREFIX}/{err}" in detail:
                self.log(f"val/{err}", float(detail[f"{METRIC_PREFIX}/{err}"]),
                         sync_dist=False)
        for name in self.class_names:
            key = f"{METRIC_PREFIX}/{name}_AP"
            if key in detail:
                self.log(f"val/AP_{name}", float(detail[key]), sync_dist=False)

    def _run_pccr_eval(self, dets):
        """Write results_nusc.json and run the patched nuScenes eval (rank 0 only)."""
        dataset = self._eval_dataset()
        out_dir = os.path.join(
            self.trainer.default_root_dir, "val_eval", f"epoch_{self.current_epoch:03d}")
        result_path = format_results_to_nusc_json(
            dets, dataset.infos, out_dir, classes=self.class_names)
        return evaluate_single(
            result_path, dataset.data_root, dataset.ann_file, classes=self.class_names)

    def _eval_dataset(self):
        """The PCCRDetDataset behind the current validation dataloader."""
        datamodule = getattr(self.trainer, "datamodule", None)
        dataset = getattr(datamodule, "data_val", None)
        if dataset is None:
            loaders = self.trainer.val_dataloaders
            loader = loaders[0] if isinstance(loaders, (list, tuple)) else loaders
            dataset = loader.dataset
        return dataset

    # ------------------------------------------------------------- optimizer --

    def configure_optimizers(self):
        """Neck + head at the base LR; tokenizer at ``tokenizer_lr``; ViT at ``image_model_lr``.

        Same param-group structure as :meth:`lord.models.segment.BEVSeg.configure_optimizers`.
        """
        param_groups = [{"params": list(self.neck.parameters()) + list(self.head.parameters())}]
        tokenizer_params = [p for p in self.tokenizer.parameters() if p.requires_grad]
        tokenizer_lr = self.hparams.tokenizer_lr
        image_model_lr = self.hparams.image_model_lr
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
            self.hparams.scheduler(max_it=max_it, steps_per_epoch=steps_per_epoch),
        )
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
