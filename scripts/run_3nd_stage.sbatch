#!/bin/bash
#SBATCH --account=sunganboost
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:4
#SBATCH --partition=booster
#SBATCH -o ./slurm_output/%j.out  # %j will be replaced by the job ID


# [ -d ./slurm_output ] || mkdir ./slurm_output


# Without this, srun does not inherit cpus-per-task from sbatch.
echo "----------------------------------"
export SRUN_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
# so processes know who to talk to
echo "SLURM_JOB_NODELIST: $SLURM_JOB_NODELIST"
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
# Allow communication over InfiniBand cells.
MASTER_ADDR="${MASTER_ADDR}i"
# Get IP for hostname.
export MASTER_ADDR="$(nslookup "$MASTER_ADDR" | grep -oP '(?<=Address: ).*')"
export MASTER_PORT=7010
export GPUS_PER_NODE=4

echo "MASTER_ADDR:MASTER_PORT=""$MASTER_ADDR":"$MASTER_PORT"
echo "----------------------------------"


export CUDA_VISIBLE_DEVICES=0,1,2,3
# export HTTPS_PROXY="socks5://134.94.199.178:7000"
# export WANDB_API_KEY="ef4731c1f1b7e9f7d9ecc0cf9b39621a2cc445c3"
echo "Job id: $SLURM_JOB_ID"
source ./ldm_env/activate.sh 




configs_fodler=./configs/ldm/
DATAOPT="data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_train.txt "
EXTRA_OPT=""




DATAOPT=" train.dataset_str=SolarCond data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_335A_train.txt  "

# configs=kl_ldm/cond_1024_kl_f32.yaml; output_dir=./logs_c_ldm_stage/LDM_1024_kl_f32;
# EXTRA_OPT="optim.epochs=400 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth"
# EXTRA_OPT="${EXTRA_OPT} cond_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth"

# configs=kl_ldm/cond_1024_vq_f32.yaml; output_dir=./logs_c_ldm_stage/c_LDM_1024_vq_f32;
# EXTRA_OPT="optim.epochs=400 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth"
# EXTRA_OPT="${EXTRA_OPT} cond_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth"


# # cond is kl-f32
# configs=kl_ldm/cond_1024_kl_f32.yaml; output_dir=./logs_c_ldm_stage/c_LDM_1024_kl_f32_crossattn;
# EXTRA_OPT="optim.epochs=100 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth "
# EXTRA_OPT="${EXTRA_OPT} cond_stage_config.model.params.ckpt_path=logs_first_stage_DINO/335_1024_kl_f32_dino/eval/last/checkpoint.pth"
# EXTRA_OPT="${EXTRA_OPT} model.params.unet_config.conditioning_key=crossattn model.params.unet_config.in_channels=64 "


# configs=kl_ldm/cond_1024_kl_f32.yaml; output_dir=./logs_c_ldm_stage/c_LDM_1024_kl_f32_concat_euclidean;
# EXTRA_OPT="optim.epochs=100 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth "
# EXTRA_OPT="${EXTRA_OPT} cond_stage_config.model.params.ckpt_path=logs_first_stage_DINO/335_1024_kl_f32_dino/eval/last/checkpoint.pth"
# EXTRA_OPT="${EXTRA_OPT} model.params.unet_config.conditioning_key=concat model.params.unet_config.in_channels=128 "



# =========

# configs=vq_ldm/cond_1024_vq_f32.yaml; output_dir=./logs_c_ldm_stage/c_LDM_1024_vq_f32_concat;
# EXTRA_OPT="optim.epochs=400 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_vq_f32_dino/eval/last/checkpoint.pth "
# EXTRA_OPT="${EXTRA_OPT} cond_stage_config.model.params.ckpt_path=logs_first_stage_DINO/335_1024_vq_f32_dino/eval/last/checkpoint.pth "
# EXTRA_OPT="${EXTRA_OPT} model.params.unet_config.conditioning_key=concat model.params.unet_config.in_channels=128 "


# configs=vq_ldm/cond_1024_vq_f32.yaml; output_dir=./logs_c_ldm_stage/c_LDM_1024_vq_f32_concat_euclidean;
# EXTRA_OPT="optim.epochs=400 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_vq_f32_dino/eval/last/checkpoint.pth "
# EXTRA_OPT="${EXTRA_OPT} cond_stage_config.model.params.ckpt_path=logs_first_stage_DINO/335_1024_vq_f32_dino/eval/last/checkpoint.pth "
# EXTRA_OPT="${EXTRA_OPT} model.params.unet_config.conditioning_key=concat model.params.unet_config.in_channels=128 "



configs=cond_1024_vq_f32.yaml; output_dir=./logs_c_ldm_stage/c_LDM_1024_vq_f32_concat_euclidean;
EXTRA_OPT="optim.epochs=400 first_stage_config.model.params.ckpt_path=logs_archive/stage_1/logs_first_stage_DINO/1024_vq_f32_dino/eval/last/checkpoint.pth "
EXTRA_OPT="${EXTRA_OPT} cond_stage_config.model.params.ckpt_path=logs_archive/stage_1/logs_first_stage_DINO/335_1024_vq_f32_dino/eval/last/checkpoint.pth "
EXTRA_OPT="${EXTRA_OPT} model.params.unet_config.conditioning_key=concat model.params.unet_config.in_channels=128 train.batch_size_per_gpu=4 "



# configs_fodler='./configs/cond_ldm/'
# configs=kl_ldm/time_cond_1024_f32.yaml; output_dir=./logs_c_ldm_stage/time_cond_kl;
# EXTRA_OPT="optim.epochs=100 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth "
# DATAOPT=" train.params.dataset_root=./sungan_data/ train.params.dataset_split=./sungan_data/splits/40k_193A_train.txt train.params.timestamps=./sungan_data/files_a193.txt "




srun --cpu_bind=none bash -c "torchrun \
--nnodes=$SLURM_NNODES \
--rdzv_backend c10d --nproc_per_node=4 --rdzv_id $RANDOM --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT --rdzv_conf=is_host=\$(if ((SLURM_NODEID)); then echo 0; else echo 1; fi) \
./good_diffusion/train_ldm/train.py \
--config-file=$configs_fodler$configs --output_dir=$output_dir \
opts $DATAOPT $EXTRA_OPT "


