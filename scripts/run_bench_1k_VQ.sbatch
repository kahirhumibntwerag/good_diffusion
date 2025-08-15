#!/bin/bash
#SBATCH --account=atmlaml
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --time=00:5:00
#SBATCH --gres=gpu:4
#SBATCH --partition=booster

# 1， 2， 4，  8，  16， 32，  64，  128， 256
# 4， 8， 16， 32， 64， 128， 256， 512， 1024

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
echo "Job id: $SLURM_JOB_ID"
source ./ldm_env/activate.sh 


configs_fodler=./configs/autoencoder/
EXTRA_OPT=""





# For 1024x1024x10, with DINO
configs=benchmark.yaml;
output_dir=./logs_bench/random_1024_"$SLURM_NNODES"; 
EXTRA_OPT="train.batch_size_per_gpu=10 optim.epochs=2 model.params.autoencoder_type=vq"





# For 1024x1024x3
# configs=benchmarks/randomDataset-1k.yaml output_dir=./logs_bench_x3/random_1024_"$SLURM_NNODES"; 
# EXTRA_OPT="train.batch_size_per_gpu=6 optim.epochs=2 loss_config.params.perceptual_weight=0 train.OFFICIAL_EPOCH_LENGTH=30 model.params.autoencoder_config.input_channels=3 model.params.autoencoder_config.output_channels=3 loss_config.params.disc_in_channels=3 "




srun --cpu_bind=none bash -c "torchrun \
--nnodes=$SLURM_NNODES \
--rdzv_backend c10d --nproc_per_node=4 --rdzv_id $RANDOM --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT --rdzv_conf=is_host=\$(if ((SLURM_NODEID)); then echo 0; else echo 1; fi) \
./good_diffusion/train_autoencoder/train.py \
--config-file=$configs_fodler$configs --output_dir=$output_dir \
opts train.params.dataset_root=./sungan_data/ train.params.dataset_split=./sungan_data/splits/40k_193A_train.txt $EXTRA_OPT "


