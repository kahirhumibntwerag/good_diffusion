# TEST NO SHARD
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32_no_shard.yaml --output_dir=logs_profiler/vanilla_x4_no_shard opts model.params.ddconfig.attn_type=vanilla optim.epochs=10
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32_no_shard.yaml --output_dir=logs_profiler/xformer_x4_no_shard opts model.params.ddconfig.attn_type=efficient_xformer optim.epochs=10
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32_no_shard.yaml --output_dir=logs_profiler/flash_x4_no_shard opts model.params.ddconfig.attn_type=efficient_flash optim.epochs=10

# TEST SHARD
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32.yaml --output_dir=logs_profiler/vanilla_x4 opts model.params.ddconfig.attn_type=vanilla optim.epochs=10  
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32.yaml --output_dir=logs_profiler/xformer_x4 opts model.params.ddconfig.attn_type=efficient_xformer optim.epochs=10    
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32.yaml --output_dir=logs_profiler/flash_x4 opts model.params.ddconfig.attn_type=efficient_flash optim.epochs=10    

# TEST SHARD + GRADIENT CHECKPOINTING
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32.yaml --output_dir=logs_profiler/vanilla_x4_grad_ckpt opts model.params.ddconfig.attn_type=vanilla optim.epochs=10 optim.use_gradient_checkpointing=1  
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32.yaml --output_dir=logs_profiler/xformer_x4_grad_ckpt opts model.params.ddconfig.attn_type=efficient_xformer optim.epochs=10 optim.use_gradient_checkpointing=1
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32.yaml --output_dir=logs_profiler/flash_x4_grad_ckpt opts model.params.ddconfig.attn_type=efficient_flash optim.epochs=10 optim.use_gradient_checkpointing=1

# Test No Shard + Gradient Checkpointing
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32_no_shard.yaml --output_dir=logs_profiler/vanilla_x4_no_shard_grad_ckpt opts model.params.ddconfig.attn_type=vanilla optim.epochs=10 optim.use_gradient_checkpointing=1  
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32_no_shard.yaml --output_dir=logs_profiler/xformer_x4_no_shard_grad_ckpt opts model.params.ddconfig.attn_type=efficient_xformer optim.epochs=10 optim.use_gradient_checkpointing=1  
torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32_no_shard.yaml --output_dir=logs_profiler/flash_x4_no_shard_grad_ckpt opts model.params.ddconfig.attn_type=efficient_flash optim.epochs=10 optim.use_gradient_checkpointing=1  

# TEST MODEL.WEIGHT FOR RESUME
# torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32.yaml --output_dir=logs/base opts model.params.ddconfig.attn_type=efficient_xformer optim.epochs=10 optim.use_gradient_checkpointing=1
# torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32.yaml --output_dir=logs/restore opts model.params.ddconfig.attn_type=efficient_xformer optim.epochs=10 optim.use_gradient_checkpointing=1 MODEL.WEIGHTS="./logs/base/checkpoints/model_final"
# torchrun --nnodes=1 --nproc_per_node=4 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_kl_f32.yaml --output_dir=logs/restore opts model.params.ddconfig.attn_type=efficient_xformer optim.epochs=10 optim.use_gradient_checkpointing=1 model.params.ckpt_path='./logs/base/eval/last/checkpoint.pth'



srun --time=02:00:00 --cpu_bind=none --nodes=1 --ntasks=1 --partition=develbooster --gres=gpu:4 -A sunganboost --pty /bin/bash;

python ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/vq/512_vq_f32.yaml --output_dir=logs_test/test opts optim.epochs=5

torchrun --nnodes=1 --nproc_per_node=1 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/vq-proj/512_vq_f32_dino.yaml --output_dir=logs/test_wand opts model.params.ckpt_path=logs_test/test/eval/training_9/checkpoint.rank_0.pth



python ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/others/randomDataset.yaml --output_dir=logs_profiler/xformer_x4 opts optim.epochs=5 loss_config.params.perceptual_weight=0
# torchrun --nnodes=1 --nproc_per_node=1 ./good_diffusion/train_ldm/train.py --config-file=./configs/ldm/vq_ldm/512_vq_f32.yaml --output_dir=logs/test_wand opts first_stage_config.model.params.ckpt_path=logs_test/test/eval/training_9/checkpoint.rank_0.pth

torchrun --nnodes=1 --nproc_per_node=1 ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/vq-proj/512_vq_f32_dino.yaml --output_dir=logs_test/test opts data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_train.txt 

python ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_vq_f32.yaml --output_dir=logs_test/test opts optim.epochs=5 \
model.params.autoencoder_type=vq data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_train.txt



# torchrun --nnodes=1 --nproc_per_node=1 ./good_diffusion/train_ldm/train.py --config-file=./configs/ldm/kl_ldm/1024_kl_f32.yaml \
# --output_dir=logs_test/test opts first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth \
# data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_train.txt optim.optim.base_lr=1e-6



python ./good_diffusion/train_ldm/train.py --config-file=./configs/ldm/1024_vq_f32.yaml \
--output_dir=logs_test/test opts data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_train.txt



torchrun --nnodes=1 --nproc_per_node=1 ./good_diffusion/train_ldm/train.py --config-file=./configs/ldm/vq_ldm/1024_vq_f32.yaml \
--output_dir=logs_test/test opts first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_vq_f32_dino/eval/last/checkpoint.pth \
data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_train.txt optim.optim.base_lr=1e-6



torchrun --nnodes=1 --nproc_per_node=1 ./good_diffusion/train_ldm/train.py --config-file=./configs/ldm/kl_ldm/cond_1024_kl_f32.yaml \
--output_dir=logs_test/test \
opts --first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth \
--cond_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth \
train.dataset_str=SolarCond \
data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_335A_train.txt



torchrun --nnodes=1 --nproc_per_node=1 ./good_diffusion/train_ldm/train.py --config-file=./configs/ldm/kl_ldm/cond_1024_kl_f32.yaml \
--output_dir=logs_test/test \
opts --first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth \
--cond_stage_config.model.params.ckpt_path=logs_first_stage_DINO/335_1024_kl_f32_dino/eval/last/checkpoint.pth \
train.dataset_str=SolarCond \
data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_335A_train.txt \
model.params.unet_config.conditioning_key=concat model.params.unet_config.in_channels=128




# torchrun --nnodes=1 --nproc_per_node=1 ./good_diffusion/train_ldm/train.py --config-file=./configs/ldm/vq_ldm/cond_1024_vq_f32.yaml \
# --output_dir=logs_test/test \
# opts --first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_vq_f32_dino/eval/last/checkpoint.pth \
# --cond_stage_config.model.params.ckpt_path=logs_first_stage_DINO/335_1024_vq_f32x16_dino/eval/last/checkpoint.pth \
# train.dataset_str=SolarCond \
# cond_stage_config.model.params.autoencoder_config.latent_channels=16 \
# data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_335A_train.txt \
# model.params.unet_config.conditioning_key=crossattn model.params.unet_config.in_channels=64 
# model.params.unet_config.conditioning_key=concat model.params.unet_config.in_channels=128




torchrun --nnodes=1 --nproc_per_node=1 ./good_diffusion/train_ldm/train.py --config-file=./configs/cond_ldm/kl_ldm/test.yaml \
--output_dir=logs_test/test \
opts --first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_kl_f32_dino/eval/last/checkpoint.pth \
data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_train.txt train.params.timestamps=./sungan_data/files_a193.txt \
optim.optim.base_lr=1e-6 \




torchrun --nnodes=1 --nproc_per_node=1 ./good_diffusion/train_ldm/train.py --config-file=./configs/ldm/cond_1024_vq_f32.yaml \
--output_dir=logs_test/test \
opts --first_stage_config.model.params.ckpt_path=logs_first_stage_DINO/1024_vq_f32_dino/eval/last/checkpoint.pth \
--cond_stage_config.model.params.ckpt_path=logs_first_stage_DINO/335_1024_vq_f32_dino/eval/last/checkpoint.pth \
train.dataset_str=SolarCond \
data.train_dataset.params.dataset_root=./sungan_data/ data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_335A_train.txt \
model.params.unet_config.conditioning_key=concat model.params.unet_config.in_channels=128 \
cond_stage_config.cond_stage_trainable=true train.batch_size_per_gpu=2

