#!/bin/bash
#SBATCH --account=sunganboost
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --time=6:00:00
#SBATCH --gres=gpu:4
#SBATCH --partition=booster
#SBATCH -o ./slurm_output/%j.out  # %j will be replaced by the job ID


[ -d ./slurm_output ] || mkdir ./slurm_output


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


configs_fodler=./configs/autoencoder/
DATAOPT="data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_train.txt "
EXTRA_OPT=""

# configs=kl/512_kl_f32.yaml; output_dir=./logs_first_stage/TEST;


# configs=kl/256_kl_f8.yaml; output_dir=./logs_first_stage/256_kl_f8; 
# configs=vq/256_vq_f8.yaml; output_dir=./logs_first_stage/256_vq_f8; 


# configs=vq/256_vq_f8.yaml; output_dir=./logs_first_stage/256_vq_f8_large_codebook;  
# EXTRA_OPT="model.params.autoencoder_type=vq model.params.autoencoder_config.coodbook_size=8192 "

# ========================================  512  ========================================
# configs=kl/512_kl_f8.yaml; output_dir=./logs_first_stage/512_kl_f8; 
# configs=vq/512_vq_f8.yaml; output_dir=./logs_first_stage/512_vq_f8; 


# configs=kl/512_kl_f32.yaml; output_dir=./logs_first_stage/512_kl_f32; 
# configs=vq/512_vq_f32.yaml; output_dir=./logs_first_stage/512_vq_f32; 




# configs=vq-proj/512_vq_f32_dino.yaml; output_dir=./logs_first_stage_DINO/512_vq_f32_dino; 
# EXTRA_OPT="loss_config.params.perceptual_weight=1 optim.epochs=100 "


# configs=vq-proj/512_vq_f32_dino.yaml; output_dir=./logs_first_stage_DINO/512_vq_f32_dino; 
# EXTRA_OPT="loss_config.params.perceptual_weight=1 optim.epochs=100 optim.opt_ae.adamw_beta1=0 optim.opt_ae.adamw_beta2=0.99 optim.opt_disc.adamw_beta1=0 optim.opt_disc.adamw_beta2=0.99 "


# ========================================  1024  ========================================
# 8 nodes, 12 hours

# configs=kl/1024_kl_f32.yaml; output_dir=./logs_first_stage/1024_kl_f32; 
# configs=vq/1024_vq_f32.yaml; output_dir=./logs_first_stage/1024_vq_f32; 

# configs=vq-proj/1024_vq_f32_dino.yaml; output_dir=./logs_first_stage_DINO/1024_vq_f32_dino; 
# EXTRA_OPT="optim.epochs=150"


configs=1024_vq_f32.yaml; output_dir=./logs_first_stage_DINO/1024_vq_f32_dino; 
EXTRA_OPT="optim.epochs=100 model.params.autoencoder_type=vq "




# configs=1024_vq_f32.yaml; output_dir=./logs_first_stage_DINO/1024_kl_f32_dino; 
# EXTRA_OPT="optim.epochs=100 model.params.autoencoder_type=vae "


# configs=vq-proj/1024_vq_f32_dino.yaml; output_dir=./logs_first_stage_DINO/1024_vq_f32x16_dino; 
# EXTRA_OPT="optim.epochs=150 model.params.autoencoder_config.latent_channels=16"

# configs=kl-proj/1024_kl_f32_dino.yaml; output_dir=./logs_first_stage_DINO/1024_kl_f32x16_dino;
# EXTRA_OPT="optim.epochs=150 model.params.autoencoder_config.latent_channels=16"


# FOR 335A, 1024 training
# configs=kl-proj/1024_kl_f32_dino.yaml; output_dir=./logs_first_stage_DINO/335_1024_kl_f32_dino;
# DATAOPT="train.params.dataset_root=./sungan_data/ train.params.dataset_split=./sungan_data/splits/40k_335A_train.txt "
# COLOR_FOR_335="logger.colorizer.image=sdoaia335 logger.colorizer.samples=sdoaia335 logger.colorizer.reconstructions=sdoaia335 logger.colorizer.samples_x0_quantized=sdoaia335 logger.colorizer.generated=sdoaia335 logger.colorizer.samples_vae=sdoaia335 logger.colorizer.recon_image=sdoaia335 logger.colorizer.samples_quantized=sdoaia335"
# EXTRA_OPT="optim.epochs=150 "$COLOR_FOR_335;


# configs=kl-proj/1024_kl_f32_dino.yaml; output_dir=./logs_first_stage_DINO/335_1024_kl_f32x16_dino;
# DATAOPT="train.params.dataset_root=./sungan_data/ train.params.dataset_split=./sungan_data/splits/40k_335A_train.txt "
# COLOR_FOR_335="logger.colorizer.image=sdoaia335 logger.colorizer.samples=sdoaia335 logger.colorizer.reconstructions=sdoaia335 logger.colorizer.samples_x0_quantized=sdoaia335 logger.colorizer.generated=sdoaia335 logger.colorizer.samples_vae=sdoaia335 logger.colorizer.recon_image=sdoaia335 logger.colorizer.samples_quantized=sdoaia335"
# EXTRA_OPT="optim.epochs=150 model.params.autoencoder_config.latent_channels=16 "$COLOR_FOR_335;


# configs=vq-proj/1024_vq_f32_dino.yaml; output_dir=./logs_first_stage_DINO/335_1024_vq_f32x16_dino;
# DATAOPT="train.params.dataset_root=./sungan_data/ train.params.dataset_split=./sungan_data/splits/40k_335A_train.txt "
# COLOR_FOR_335="logger.colorizer.image=sdoaia335 logger.colorizer.samples=sdoaia335 logger.colorizer.reconstructions=sdoaia335 logger.colorizer.samples_x0_quantized=sdoaia335 logger.colorizer.generated=sdoaia335 logger.colorizer.samples_vae=sdoaia335 logger.colorizer.recon_image=sdoaia335 logger.colorizer.samples_quantized=sdoaia335"
# EXTRA_OPT="optim.epochs=150 model.params.autoencoder_config.latent_channels=16 "$COLOR_FOR_335;



# configs=vq-proj/1024_vq_f32_dino.yaml; output_dir=./logs_first_stage_DINO/335_1024_vq_f32_dino;
# DATAOPT="train.params.dataset_root=./sungan_data/ train.params.dataset_split=./sungan_data/splits/40k_335A_train.txt "
# COLOR_FOR_335="logger.colorizer.image=sdoaia335 logger.colorizer.samples=sdoaia335 logger.colorizer.reconstructions=sdoaia335 logger.colorizer.samples_x0_quantized=sdoaia335 logger.colorizer.generated=sdoaia335 logger.colorizer.samples_vae=sdoaia335 logger.colorizer.recon_image=sdoaia335 logger.colorizer.samples_quantized=sdoaia335"
# EXTRA_OPT="optim.epochs=150 ${COLOR_FOR_335}";


# ========================================  Fine tune 512  ========================================

# configs=vq/512_vq_f32.yaml; output_dir=./logs_first_stage_finetune/512_vq_f32_fintune; EXTRA_OPT="model.params.ckpt_path=logs_first_stage/256_vq_f32/eval/last/checkpoint.pth"
# configs=vq/512_vq_f32.yaml; output_dir=./logs_first_stage_finetune/512_vq_f32_fintune; EXTRA_OPT="MODEL.WEIGHTS=logs_first_stage/256_vq_f32/checkpoints/model_last/"
# configs=kl/512_kl_f32.yaml; output_dir=./logs_first_stage_finetune/512_kl_f32_fintune; EXTRA_OPT="model.params.ckpt_path=logs_first_stage/256_kl_f32/eval/last/checkpoint.pth"


# ========================================  Fine tune 1024  ========================================

# 8 nodes, 12 hours
# configs=vq/1024_vq_f32.yaml; output_dir=./logs_first_stage_finetune/1024_vq_f32_fintune; EXTRA_OPT="MODEL.WEIGHTS=logs_first_stage_finetune/512_vq_f32_fintune/checkpoints/model_last"
# configs=kl/1024_kl_f32.yaml; output_dir=./logs_first_stage_finetune/1024_kl_f32_fintune; EXTRA_OPT="MODEL.WEIGHTS=logs_first_stage_finetune/512_kl_f32_fintune/checkpoints/model_last"


srun --cpu_bind=none bash -c "torchrun \
--nnodes=$SLURM_NNODES \
--rdzv_backend c10d --nproc_per_node=4 --rdzv_id $RANDOM --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT --rdzv_conf=is_host=\$(if ((SLURM_NODEID)); then echo 0; else echo 1; fi) \
./good_diffusion/train_autoencoder/train.py \
--config-file=$configs_fodler$configs --output_dir=$output_dir \
opts $DATAOPT $EXTRA_OPT "



# srun --cpu_bind=none torchrun_jsc \
# --nnodes=$SLURM_NNODES --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=$configs_fodler$configs \
# --output_dir=$output_dir \
# opts DATAOPT $EXTRA_OPT 

