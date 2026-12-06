#!/usr/bin/env bash
# Table 3 / "LoRD-S" (DrivoR decoder): navtest PDMS 94.1; the checkpoint of the nav123d and AlpaSim rows.
#
#   bash planning/navsim/rows/drivor_lord_s.sh train     # 25 epochs on navtrain, 8 GPUs x batch 8
#   bash planning/navsim/rows/drivor_lord_s.sh eval      # navtest PDMS of the last checkpoint
#
# Perception = the tokenizer of configs/planning/lord_s/pretrain.yaml (nuPlan, 256 scene tokens),
# adapted with rank-16 LoRA on the ViT and on the tokenizer's attention. Decoder, losses and
# optimiser are DrivoR's published recipe. Training draws 20 virtual cameras over 4 cameras
# (front, left, right, back); evaluation reads the full grid of those cameras.
# Launch the 8 processes the way your cluster wants (Lightning DDP: one task per GPU with srun,
# or a plain 8-GPU node).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source planning/navsim/env.sh
NAME=drivor_lord_s
GPUS=${GPUS:-8}; BATCH=8                      # global batch 64 = DrivoR's; the lr scaling reads it
TOKENIZER_CKPT=${TOKENIZER_CKPT:-${LORD_RUNS:-runs}/planning_lord_s_pretrain/checkpoints/last.ckpt}

AGENT=(
    agent.config.tokenizer_mode=lora
    agent.config.tokenizer_checkpoint=$TOKENIZER_CKPT
    agent.config.tokenizer_lora_rank=16
    agent.config.tokenizer_lora_attention=true
    agent.config.tokenizer_grid_mask=true
    agent.config.tiling=true
    "agent.config.image_size=[448,224]"
    agent.config.tiling_focal=900
    agent.config.tiling_source_distortion=true
    agent.config.train_cameras=4
    agent.config.train_tiles=20
    agent.config.train_focal_jitter=0.0
    # DrivoR's published model settings
    agent.config.refiner_ls_values=0.0
    agent.config.one_token_per_traj=true
    agent.config.refiner_num_heads=1
    agent.config.tf_d_model=256
    agent.config.tf_d_ffn=1024
    agent.config.area_pred=false
    agent.config.agent_pred=false
    agent.config.ref_num=4
    agent.config.long_trajectory_additional_poses=2
)
case ${1:?train or eval} in
train)
    export DRIVOR_SCORER=$([[ $GPUS -gt 1 ]] && echo pool || echo ray) DRIVOR_SCORER_WORKERS=12
    python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training_full.py \
        experiment_name=$NAME "${AGENT[@]}" \
        train_test_split=navtrain train_on_val_logs=true seed=2 \
        trainer.params.max_epochs=25 trainer.params.check_val_every_n_epoch=25 \
        trainer.params.precision=16-mixed trainer.params.gradient_clip_val=0.0 \
        trainer.params.accumulate_grad_batches=1 +trainer.params.devices=$GPUS \
        agent.lr_args.name=AdamW agent.lr_args.base_lr=0.0002 agent.lr_args.base_batch_size=64 \
        agent.lr_args.weight_decay=0.01 agent.loss.prev_weight=0.0 agent.num_gpus=$GPUS \
        dataloader.params.batch_size=$BATCH dataloader.params.num_workers=8 dataloader.params.prefetch_factor=1 \
        cache_path=null use_cache_without_dataset=false agent.progress_bar=false \
        run.study=planning run.variant=$NAME run.model=tokenizer_history run.lora_rank=16 "${@:2}"
    ;;
eval)
    CKPT=${CKPT:-$(ls -t $NAVSIM_EXP_ROOT/ke/$NAME/*/lightning_logs/*/checkpoints/last.ckpt | head -1)}
    python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_multi_gpu.py \
        train_test_split=navtest agent=drivoR agent.checkpoint_path=$CKPT experiment_name=navtest_$NAME \
        "${AGENT[@]}" "${@:2}"
    ;;
esac
