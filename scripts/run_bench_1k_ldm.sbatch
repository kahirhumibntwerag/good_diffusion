#!/bin/bash
#SBATCH --account=atmlaml
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:4
#SBATCH --partition=booster
#SBATCH -o ./slurm_bench_3_ldm/%j.out  # %j will be replaced by the job ID

# [ -d ./slurm_bench_3_ldm ] || mkdir ./slurm_bench_3_ldm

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
# export WANDB_API_KEY="YOURKEY"
echo "Job id: $SLURM_JOB_ID"
source ./ldm_env/activate.sh 


configs_fodler=./configs/autoencoder/

EXTRA_OPT=""



# For 1024x1024x3
configs=benchmarks/randomDataset-1k.yaml;
output_dir=./logs_bench_x3_ldm/random_1024_"$SLURM_NNODES"; 
EXTRA_OPT="train.batch_size_per_gpu=24 optim.epochs=2 train.OFFICIAL_EPOCH_LENGTH=50 "





srun --cpu_bind=none bash -c "torchrun \
--nnodes=$SLURM_NNODES \
--rdzv_backend c10d --nproc_per_node=4 --rdzv_id $RANDOM --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT --rdzv_conf=is_host=\$(if ((SLURM_NODEID)); then echo 0; else echo 1; fi) \
./good_diffusion/train_ldm/train.py \
--config-file=$configs_fodler$configs --output_dir=$output_dir \
opts $EXTRA_OPT "


