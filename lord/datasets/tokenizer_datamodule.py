import functools
import gc
from typing import Any, Dict, Optional
from lightning import LightningDataModule
from torch.utils.data import DataLoader


def _patch_mp4_reader_cache(worker_id: int) -> None:
    """worker_init_fn of the py123d dataloaders.

    py123d caches its cv2.VideoCapture readers with lru_cache(maxsize=64), ~80 MB each. With a
    shuffled dataset consecutive samples rarely share a (log, camera) pair, so the cache almost
    never hits while it can hold 5 GB per worker. The cache is disabled here: a reader is
    opened, used, then released.
    """
    # Decode single-threaded per worker: with many dataloader workers on a shared
    # node, cv2/ffmpeg internal threads oversubscribe the CPUs and slow every worker.
    try:
        import cv2
        cv2.setNumThreads(0)
    except ImportError:
        pass
    try:
        import py123d.common.io.camera.mp4_camera_io as mp4_mod
        orig_fn = mp4_mod.get_mp4_reader_from_path.__wrapped__
        cached = functools.lru_cache(maxsize=0)(orig_fn)
        mp4_mod.get_mp4_reader_from_path = cached
        try:
            import py123d.api.scene.arrow.modalities.arrow_camera as cam_mod
            cam_mod.get_mp4_reader_from_path = cached
        except (ImportError, AttributeError):
            pass
    except (ImportError, AttributeError):
        pass
    gc.collect()


class TokenizerDataModule(LightningDataModule):
    """LightningDataModule of every stage: builds the train / val datasets and their loaders.

    Args:
        dataset_class: The dataset class to instantiate (e.g., Py123dDistill)
        train_dataset_config: Configuration dict for training dataset
        val_dataset_config: Configuration dict for validation dataset
        batch_size: Number of samples per batch
        shuffle: Whether to shuffle the training set
        num_workers: Number of workers for data loading
        pin_memory: Whether to pin memory in DataLoader
        prefetch_factor, persistent_workers: DataLoader arguments (with workers only)
        drop_last: Whether to drop the last incomplete batch
        collate_fn: Collate function of the dataset
        train_batch_sampler: Partial taking the dataset; when set it replaces
            batch_size/shuffle/drop_last on the train loader. PCCR multi-rig training uses it
            to keep each batch inside one rig (see pccr_dataset.RigBatchSampler).
    """

    def __init__(
        self,
        dataset_class: type,
        train_dataset_config: Dict[str, Any],
        val_dataset_config: Optional[Dict[str, Any]] = None,
        batch_size: int = 4,
        shuffle: bool = True,
        num_workers: int = 4,
        pin_memory: bool = True,
        prefetch_factor: int = 2,
        persistent_workers: bool = True,
        drop_last: bool = False,
        collate_fn: Optional[Any] = None,
        train_batch_sampler: Optional[Any] = None,
    ):
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(
            logger=True,
            ignore=["dataset_class", "collate_fn", "train_batch_sampler"])

        self.dataset_class = dataset_class
        self.train_dataset_config = train_dataset_config
        self.val_dataset_config = val_dataset_config
        self.collate_fn = collate_fn
        self.train_batch_sampler_fn = train_batch_sampler
        self._train_batch_sampler = None

        self.data_train: Optional[Any] = None
        self.data_val: Optional[Any] = None

    def setup(self, stage: Optional[str] = None):
        """Load data. Set variables: `self.data_train`, `self.data_val`.

        Lightning calls this with both `trainer.fit()` and `trainer.validate()`.
        """
        # Load datasets only if not loaded already
        if not self.data_train and not self.data_val:
            # Training dataset
            if stage == "fit" or stage is None:
                self.data_train = self.dataset_class(**self.train_dataset_config, phase="train")

            # Validation dataset (needed for both fit and standalone validate)
            if stage in ("fit", "validate") or stage is None:
                if self.val_dataset_config is not None:
                    self.data_val = self.dataset_class(**self.val_dataset_config, phase="val")

    @property
    def _uses_py123d(self) -> bool:
        """Whether the configured dataset comes from the py123d pipeline."""
        return "py123d" in getattr(self.dataset_class, "__module__", "")

    def _make_dataloader(self, dataset: Any, *, shuffle: bool, drop_last: bool,
                         batch_sampler: Optional[Any] = None) -> DataLoader:
        kwargs: Dict[str, Any] = dict(
            dataset=dataset,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            collate_fn=self.collate_fn,
        )
        # A batch_sampler already decides size, order and remainder, and DataLoader
        # rejects it alongside any of the three.
        if batch_sampler is not None:
            kwargs["batch_sampler"] = batch_sampler
        else:
            kwargs.update(
                batch_size=self.hparams.batch_size,
                shuffle=shuffle,
                drop_last=drop_last,
            )
        # prefetch_factor, persistent_workers and worker_init_fn are only valid with worker
        # processes; passing them with num_workers=0 raises.
        if self.hparams.num_workers > 0:
            kwargs.update(
                prefetch_factor=self.hparams.prefetch_factor,
                persistent_workers=self.hparams.persistent_workers,
            )
            if self._uses_py123d:
                kwargs["worker_init_fn"] = _patch_mp4_reader_cache
        return DataLoader(**kwargs)

    def train_dataloader(self):
        batch_sampler = None
        if self.train_batch_sampler_fn is not None:
            if self._train_batch_sampler is None:
                self._train_batch_sampler = self.train_batch_sampler_fn(
                    self.data_train,
                    batch_size=self.hparams.batch_size,
                    num_replicas=self.trainer.world_size,
                    rank=self.trainer.global_rank,
                    shuffle=self.hparams.shuffle,
                    drop_last=self.hparams.drop_last,
                )
            batch_sampler = self._train_batch_sampler
            # Reshuffling per epoch is Lightning's job from here (it calls `set_epoch` at
            # the start of each one); this loader is built once.
            batch_sampler.set_epoch(self.trainer.current_epoch)
        return self._make_dataloader(
            self.data_train, shuffle=self.hparams.shuffle,
            drop_last=self.hparams.drop_last, batch_sampler=batch_sampler
        )

    def val_dataloader(self):
        if self.data_val is None:
            return None
        return self._make_dataloader(self.data_val, shuffle=False, drop_last=self.hparams.drop_last)
