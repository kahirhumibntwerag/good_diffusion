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


# configs=vq_ldm/512_vq_f32.yaml; output_dir=./logs_ldm_stage/LDM_512_vq_f32;
# EXTRA_OPT="optim.epochs=100 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/512_vq_f32_dino_w-p/eval/last/checkpoint.pth train.batch_size_per_gpu=15"




# configs=kl_ldm/512_kl_f32.yaml; output_dir=./logs_ldm_stage/LDM_512_kl_f32;
# EXTRA_OPT="optim.epochs=100 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/512_kl_f32_dino_no_p/eval/last/checkpoint.pth "




# configs=kl_ldm/1024_kl_f32.yaml; output_dir=./logs_ldm_stage/LDM_1024_kl_f32;
# EXTRA_OPT="optim.epochs=100 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth"



# configs=kl_ldm/1024_kl_f32.yaml; output_dir=./logs_ldm_stage/LDM_1024_kl_f32x16;
# EXTRA_OPT="optim.epochs=100 model.params.unet_config.in_channels=16 model.params.unet_config.out_channels=16 first_stage_config.model.params.autoencoder_config.latent_channels=16"
# EXTRA_OPT="${EXTRA_OPT}  first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32x16_dino/eval/last/checkpoint.pth 




configs=1024_vq_f32.yaml; output_dir=./logs_ldm_stage/LDM_1024_vq_f32;
EXTRA_OPT="optim.epochs=100 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_vq_f32_dino/eval/last/checkpoint.pth train.batch_size_per_gpu=8"
EXTRA_OPT="${EXTRA_OPT}  first_stage_config.model.params.ckpt_path=logs_archive/stage_1/logs_first_stage_DINO/1024_vq_f32_dino/eval/last/checkpoint.pth"
EXTRA_OPT="${EXTRA_OPT}  MODEL.WEIGHTS=logs_first_stage_DINO/1024_kl_f32_dino/checkpoints/model_0001199 "


# configs=vq_ldm/1024_vq_f32.yaml; output_dir=./logs_ldm_stage/LDM_1024_vq_f32x16;
# EXTRA_OPT="optim.epochs=100 first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_vq_f32x16_dino/eval/last/checkpoint.pth model.params.unet_config.in_channels=16 model.params.unet_config.out_channels=16 first_stage_config.model.params.autoencoder_config.latent_channels=16"



srun --cpu_bind=none bash -c "torchrun \
--nnodes=$SLURM_NNODES \
--rdzv_backend c10d --nproc_per_node=4 --rdzv_id $RANDOM --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT --rdzv_conf=is_host=\$(if ((SLURM_NODEID)); then echo 0; else echo 1; fi) \
./good_diffusion/train_ldm/train.py \
--config-file=$configs_fodler$configs --output_dir=$output_dir \
opts $DATAOPT $EXTRA_OPT "


# srun --cpu_bind=none torchrun_jsc \
# --nnodes=$SLURM_NNODES --nproc_per_node=4 ./good_diffusion/train_ldm/train.py \
# --config-file=$configs_fodler$configs --output_dir=$output_dir \
# opts train.params.dataset_root=./sungan_data/ train.params.dataset_split=./sungan_data/splits/40k_193A_train.txt $EXTRA_OPT 

