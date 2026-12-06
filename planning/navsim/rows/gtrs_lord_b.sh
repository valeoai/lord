#!/usr/bin/env bash
# Table 3 / "LoRD-B (GTRS-D dec.)": navtest PDMS 89.7; the checkpoint of the nav123d and AlpaSim rows.
#
#   bash planning/navsim/rows/gtrs_lord_b.sh train     # 20 epochs on navtrain, global batch 528
#   bash planning/navsim/rows/gtrs_lord_b.sh eval
#
# GTRS-Dense (NVlabs/GTRS 92a740d, vendored unmodified in overlay/navsim/agents/gtrs_dense) scoring its
# 16384-trajectory vocabulary on LoRD-B scene tokens instead of its V2-99 image features.
# Perception = the tokenizer of configs/planning/lord_b/pretrain.yaml, LoRA rank 16, all 8 nuPlan
# cameras, 20 virtual cameras per training sample. Recipe = GTRS's: Adam 2e-4, batch 528, fp32, 20 epochs.
# Needs GTRS's released PDM scores converted once:
#   python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/convert_gtrs_scores.py   (see its docstring)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source planning/navsim/env.sh
NAME=gtrs_lord_b
GPUS=${GPUS:-8}; BATCH=11; ACCUM=$((528 / (GPUS * BATCH)))   # 8 x 11 x 6 = 528
(( GPUS * BATCH * ACCUM == 528 )) || { echo "global batch $GPUS x $BATCH x $ACCUM is not 528" >&2; exit 1; }
TOKENIZER_CKPT=${TOKENIZER_CKPT:-${LORD_RUNS:-runs}/planning_lord_b_pretrain/checkpoints/last.ckpt}

AGENT=(
    agent=gtrs_dense_tok
    "agent.cameras=[cam_f0,cam_l0,cam_l1,cam_l2,cam_r0,cam_r1,cam_r2,cam_b0]"
    agent.tok_config.tokenizer_checkpoint=$TOKENIZER_CKPT
    agent.tok_config.train_cameras=8
    agent.tok_config.tokenizer_grad_checkpointing=true   # fp32 at 11 x 20 virtual cameras per GPU does not fit an A100-40GB otherwise
    agent.pdm_gt_path=$GTRS_DATA_ROOT/score_store/navtrain_16384
    agent.config.vocab_path=$GTRS_DATA_ROOT/models/gtrs_vocab_16384.npy
)
case ${1:?train or eval} in
train)
    export DRIVOR_SCORER=$([[ $GPUS -gt 1 ]] && echo pool || echo ray) DRIVOR_SCORER_WORKERS=12
    python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training_full.py \
        experiment_name=$NAME "${AGENT[@]}" \
        train_test_split=navtrain train_on_val_logs=true seed=0 \
        trainer.params.max_epochs=20 trainer.params.check_val_every_n_epoch=20 \
        trainer.params.precision=32 trainer.params.gradient_clip_val=0.0 \
        trainer.params.accumulate_grad_batches=$ACCUM +trainer.params.devices=$GPUS \
        agent.num_gpus=$((GPUS * ACCUM)) \
        dataloader.params.batch_size=$BATCH dataloader.params.num_workers=8 dataloader.params.prefetch_factor=1 \
        cache_path=null use_cache_without_dataset=false agent.progress_bar=false \
        run.study=planning run.variant=$NAME run.model=tokenizer_history run.lora_rank=16 \
        run.tokenizer_mode=lora run.backbone_lr_mult=1.0 run.base_lr=0.0002 "${@:2}"
    ;;
eval)
    CKPT=${CKPT:-$(ls -t $NAVSIM_EXP_ROOT/ke/$NAME/*/lightning_logs/*/checkpoints/last.ckpt | head -1)}
    python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_multi_gpu.py \
        train_test_split=navtest experiment_name=navtest_$NAME agent.checkpoint_path=$CKPT \
        "${AGENT[@]}" dataloader.params.batch_size=8 "${@:2}"
    ;;
esac
