# TODO
- [ ] Do we nned EMA to stabilize the training?
# good_diffusion
# this is just a clone of good_diffusion repo just to connect it to google_colab



# UPDATE On 7 April
Considering the current status of the project, I will focus on the following tasks:
- [ ] Support for multi-channel/modality data
- [ ] Better Dataset loader and logger for multi-channel/modality data
- [ ] Options for differnt network backbones
- [ ] Video LDM training
- [ ] Spatial Transformer for the LDM
- [ ] Implement the EMA for the training
- [ ] Code review, again and simply the code 
- [ ] Adding the test code



Download the Pretrain-ed
```bash
    import torch
    
```



# Install & Requiremetns & Example
- You need to install packages in requirements.txt.  No need for flash-att if you don't use it.


- Run a test on benchmark on 1024x1024x10 images
    
    ```sbatch scripts/run_bench_1k_VQ.sbatch ```

- To Sync Wandb Logs to the cloud

    ```wandb sync ./logs_first_stage/*/wandb/wandb/latest-run```



# Very important notes for Custom Dataset
- For custom dataset, you have to make sure the data is converted to fsdp_config.inputs_dtype via data_transform




# updates history
Update on 19 Feb:  Added the Dinov2 Discriminator

Update on 12 Feb:  256/512/1k Training works well on my datasets (30k images)

Update on 11 Feb:  256/512 Training works well on my datasets (30k images)


# TODO for code review
- [x] I need to ensure LDM training works smoothly.
- [x] Crete a stable branch for Embed2Scale
- [x] Decouple AutoEncoder as a single class
- [x] Decouple the FSDP and Gradient Checkpoint as parameters
- [x] Rework for loss
- [x] Rework Checkpoint to save only one mod el for DDP
- [x] Rework for the config_check
- [ ] Try to review diffusion parts
- [ ] Try to add a example datasets
- [ ] Maybe a simple document
- [ ] Try torch.compiler for diffusion speed up
- [ ] Maybe add example configs w.r.t the original paper
- [x] Constant LR Schuduler


----------
----------
----------

# For Embed2Scale
### TODO Lists
- [x] Rewrite the configs load w/o default configs
- [x] A randomdataset,  but not tested yet
- [x] remove the unnecessary files
- [x] Checking the loss impl




# FOR AutoEncoder Training
### TODO Lists
- [x] FSDP Luncher
- [x] KL-VAE and VQ-GAN works on FSDP  <!-- We can train it w/ FSDP now -->
- [x] Manage up the FSDP Strategy for Encoder/Decoder/Loss
- [x] Also gradient ccheckpoint etc.
- [x] Code Revdiew for Loss <!--I doubt origin Impl is wrong -->

### Extra functions
- [x] Better Logger and Profiler (with WanDB)
- [x] Sperate LR and moment schuduler for G/D optimizers
- [x] Replacing the Attention Impl to the efficient versoin [xformers & FlashAttention]
- [x] Add extra Discriminar from StyleGAN-T, w/ DINOv2  ```torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg")```
- [ ] Maybe EMA scope

# FOR LDM Training 
### TODO Lists
- [x] LDM(DDPM) works on FSDP
