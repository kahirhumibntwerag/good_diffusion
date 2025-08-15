# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from functools import partial
import logging

import torch
from torch import nn
import good_diffusion.distributed as distributed

from good_diffusion.utils.utils import has_batchnorms
from good_diffusion.utils.param_groups import get_params_groups, fuse_params_groups
from good_diffusion.fsdp import (
    get_fsdp_wrapper,
    ShardedGradScaler,
    get_activation_checkpointing_wrapper,
    DTYPE_DICT
)
from good_diffusion.layers.distributions.distributions import (
    DiagonalGaussianDistribution,
)

from good_diffusion.models.DiffusionWrapper import DiffusionWrapper
from good_diffusion.models import get_module_cls_by_names

from good_diffusion.layers.utils import weights_init

from good_diffusion.schedulers import build_scheduler

from good_diffusion.train_autoencoder import build_train_arch_from_cfg

logger = logging.getLogger("good_diffusion")


class LDMArch(nn.Module):
    def __init__(
        self,
        cfg,
        first_stage_config,
        loss_config,
        cond_stage_config=None,
        ckpt_path=None,
        ignore_keys=[],
        input_keys=["image"],
        cond_stage_keys=None,
        use_ema=False,
        prediction_type="epsilon",
        scale_factor=1.0,
        seq_len=1,
        **kwargs,
    ):
        super().__init__()
        self.cfg = cfg

        if hasattr(cfg, "fsdp_config") and hasattr(cfg.fsdp_config, "grad_scaler"):
            self.fp16_scaler = ShardedGradScaler()
            self.inputs_dtype = DTYPE_DICT[cfg.fsdp_config.inputs_dtype]
            self.is_shard = cfg.fsdp_config.unet.sharding_strategy != "NO_SHARD"
        else:
            self.fp16_scaler = None
            self.inputs_dtype = torch.bfloat16
            self.is_shard = False

        self.seq_len = seq_len

        self.register_buffer('scale_factor', torch.tensor(scale_factor))
        input_key = input_keys[0] if not isinstance(
            input_keys, str) else input_keys
        self.input_keys = input_key

        if cond_stage_keys is None:
            self.cond_key = None
            self.cond_stage_trainable = False
            self.cond_encoder = None
        else:
            self.cond_key = cond_stage_keys[0] if not isinstance(
                cond_stage_keys, str) else cond_stage_keys
            self.cond_stage_trainable = cond_stage_config.cond_stage_trainable
            self.cond_encoder = build_train_arch_from_cfg(
                cond_stage_config).eval()
            if hasattr(self.cond_encoder, "autoencoder"):
                self.cond_encoder = self.cond_encoder.autoencoder.eval()

        unet = DiffusionWrapper(cfg.model.params.unet_config)
        self.autoencoder = build_train_arch_from_cfg(
            first_stage_config).autoencoder.eval()

        self.noise_scheduler = build_scheduler(cfg.model.train_scheduler)
        inference_noise_scheduler = build_scheduler(
            cfg.model.inference_scheduler, return_cls=True)
        self.inference_scheduler = inference_noise_scheduler(num_train_timesteps=self.noise_scheduler.config.num_train_timesteps,
                                                             beta_start=self.noise_scheduler.config.beta_start,
                                                             beta_end=self.noise_scheduler.config.beta_end,
                                                             beta_schedule=self.noise_scheduler.config.beta_schedule,
                                                             trained_betas=self.noise_scheduler.config.trained_betas,
                                                             clip_sample=self.noise_scheduler.config.clip_sample,
                                                             # set_alpha_to_one=self.noise_scheduler.config.set_alpha_to_one,
                                                             set_alpha_to_one=False,
                                                             prediction_type=prediction_type)
        self.num_inference_steps = cfg.model.inference_scheduler.params.num_inference_steps
        # for stable-diffuion, set_alpha_to_one is False
        for param in self.autoencoder.parameters():
            param.requires_grad = False
        if self.cond_encoder is not None:
            for param in self.cond_encoder.parameters():
                param.requires_grad = self.cond_stage_trainable

        """
            ! TODO
            Some thing how to correct
        """
        self.offset_noise = None

        self.prediction_type = prediction_type.lower()
        assert self.prediction_type in ["sample", "epsilon", "v_prediction"]

        logger.info(
            f"OPTIONS -- LDM-Unet Architecture - {cfg.model.params.unet_config}"
        )

        # self.loss = nn.MSELoss()
        self.loss = nn.MSELoss(reduce='none')

        # self.unet = unet.apply(weights_init)
        self.unet = unet

        if ckpt_path is not None:
            logger.info(f"OPTIONS -- loading from {ckpt_path}")
            try:
                chkpt = torch.load(ckpt_path)
            except:
                chkpt = None
                logger.warning(
                    "OPTIONS -- loading from a checkpoint failed - {ckpt_path} does not exists")

            if chkpt is not None:
                try:
                    if 'model' in chkpt:
                        chkpt = chkpt['model']
                    self.load_state_dict(chkpt, strict=False)
                except:
                    logger.warning(
                        "OPTIONS -- loading from a checkpoint failed")

    def forward(self):
        raise NotImplementedError

    def forward_ldm(self, batch):
        # latents, conditioning, conditioning_2, pooled_conditioning = (
        #     None,
        #     None,
        #     None,
        #     None,
        # )
        # Use latents if specified and available. When specified, they might not exist during eval
        # inputs, conditioning = batch[self.input_keys], batch[self.text_key]
        self.unet.train()
        if self.cond_key is not None and self.cond_stage_trainable:
            self.cond_encoder.train()

        # GET EMBEDDING

        def _get_latent(seq_idx=0):
            inputs = self.get_input(batch, self.input_keys, seq_idx)
            latents = self.get_first_stage_encoding(
                type='input', inputs=inputs)
            return latents.unsqueeze(2)

        latents = torch.cat([_get_latent(i)
                            for i in range(self.seq_len)], dim=2)

        if self.cond_key is not None:
            conditioning = self.get_input(batch, self.cond_key, 0)
            conditioning = self.get_first_stage_encoding(
                type='conditioning', conditioning=conditioning).unsqueeze(2)
        else:
            conditioning = None

        # Sample the diffusion timesteps
        timesteps = torch.randint(
            0, len(self.noise_scheduler), (latents.shape[0],), device=latents.device
        )
        # Add noise to the inputs (forward diffusion)
        noise = torch.randn_like(latents)

        if self.offset_noise is not None:
            b, c, t, h, w = latents.shape
            offset_noise = torch.randn(
                b, c, t, 1, 1, device=noise.device
            )
            noise += self.offset_noise * offset_noise

        noised_latents = self.noise_scheduler.add_noise(
            latents, noise, timesteps)

        # Generate the targets
        if self.prediction_type == "epsilon":
            targets = noise
        elif self.prediction_type == "sample":
            targets = latents
        elif self.prediction_type == "v_prediction":
            targets = self.noise_scheduler.get_velocity(
                latents, noise, timesteps)
        else:
            raise ValueError(
                f"prediction type must be one of sample, epsilon, or v_prediction. Got {self.prediction_type}"
            )
        # Forward through the model
        with torch.autocast(device_type=latents.device.type, dtype=targets.dtype):
            outputs = self.unet(
                noised_latents,
                timesteps,
                conditioning,
            )

        return {
            "predictions": outputs,
            "targets": targets,
            "timesteps": timesteps,
        }

    def backward_ldm(self, outputs):
        # loss = self.loss(outputs['predictions'], outputs['targets'])
        loss = torch.sqrt(
            self.loss(outputs['predictions'], outputs['targets']))

        log_predix = 'train'
        log = {
            "{}/total_loss".format(log_predix): loss.clone().detach().mean(),
            '{}/predictions-mean'.format(log_predix): outputs['predictions'].detach().mean(),
            "{}/predictions-std".format(log_predix): outputs['predictions'].detach().std(),
            "{}/predictions-min".format(log_predix): outputs['predictions'].detach().min(),
            "{}/predictions-max".format(log_predix): outputs['predictions'].detach().max(),
            '{}/targets-mean'.format(log_predix): outputs['targets'].detach().mean(),
            "{}/targets-std".format(log_predix): outputs['targets'].detach().std(),
            "{}/targets-min".format(log_predix): outputs['targets'].detach().min(),
            "{}/targets-max".format(log_predix): outputs['targets'].detach().max(),
            # '{}/timesteps-mean'.format(log_predix): torch.mean(outputs['timesteps'].detach()*1.0),

            # "{}/timesteps-std".format(log_predix): torch.std(outputs['timesteps'].detach()*1.0),
        }
        self.backprop_loss(loss)
        return log

    def backprop_loss(self, loss):
        if self.fp16_scaler is not None:
            self.fp16_scaler.scale(loss).backward()
        else:
            loss.backward()

    def get_first_stage_encoding(self, type='input', inputs=None, conditioning=None):
        def _warp_vq_encoder(encoded_features):
            if not isinstance(encoded_features, dict):
                return encoded_features
            if 'latents_quant' in encoded_features:
                return encoded_features['latents_quant']
            return encoded_features['latents']

        if type == 'input':
            with torch.no_grad():
                encoded = self.autoencoder.encode(inputs)
                z = _warp_vq_encoder(encoded)
            return z * self.scale_factor

        elif type == 'conditioning':
            if self.cond_stage_trainable:
                conditioning = self.cond_encoder(conditioning)
                conditioning = _warp_vq_encoder(conditioning)
            else:
                with torch.no_grad():
                    conditioning = self.cond_encoder(conditioning)
                    conditioning = _warp_vq_encoder(conditioning)
            return conditioning

    def get_input(self, batch, k, seq_idx=0):
        x = batch[k][:][seq_idx]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.to(memory_format=torch.contiguous_format).cuda(non_blocking=True)
        return x

    def inference(self, random_latent=None, conditioning=None, device_type='cuda', dtype=torch.bfloat16):
        for t in self.inference_scheduler.timesteps:
            # if do_classifier_free_guidance:
            #     latent_model_input = torch.cat([latents] * 2)
            # else:
            #     latent_model_input = latents

            latent_model_input = random_latent

            latent_model_input = self.inference_scheduler.scale_model_input(
                latent_model_input, t)
            # Model prediction

            with torch.autocast(device_type=device_type, dtype=dtype):
                pred = self.unet(latent_model_input, t, conditioning)
            # compute the previous noisy sample x_t -> x_t-1
            random_latent = self.inference_scheduler.step(
                pred, t, random_latent)['prev_sample']
        return random_latent

    @ staticmethod
    def warp_image_seq(images_seq_tensor):
        # images_seq_tensor: B, C, T, H, W
        # return: B, C, H, T*W
        B, C, T, H, W = images_seq_tensor.shape
        return images_seq_tensor.permute(0, 1, 3, 2, 4).reshape(B, C, H, T * W)

    def log_images(self, batch, only_inputs=False, max_samples=2, **kwargs):
        max_samples = max(max_samples, 1)
        log = dict()
        # self.get_input(batch, self.input_keys)[:max_samples]

        if only_inputs:
            inputs = torch.cat([self.get_input(batch, self.input_keys, i)[
                :max_samples].unsqueeze(2).cpu() for i in range(self.seq_len)], dim=2)
            log[f"{self.input_keys}"] = self.warp_image_seq(inputs)
            return log

        self.autoencoder.eval()
        self.unet.eval()

        def _get_latent_in_eval(seq_idx=0):
            inputs = self.get_input(batch, self.input_keys, seq_idx)[
                :max_samples]
            latents = self.get_first_stage_encoding(
                type='input', inputs=inputs)
            return inputs.unsqueeze(2), latents.unsqueeze(2)

        inputs, latents = [], []
        for i in range(self.seq_len):
            inp, l = _get_latent_in_eval(i)
            inputs.append(inp.cpu())
            latents.append(l)

        inputs = torch.cat(inputs, dim=2)
        latents = torch.cat(latents, dim=2)

        if self.cond_key is not None:
            self.cond_encoder.eval()
            conditioning_img = self.get_input(
                batch, self.cond_key, 0).unsqueeze(2)[:max_samples]
            conditioning = self.get_first_stage_encoding(
                type='conditioning', conditioning=conditioning_img[:, :, 0, :, :]).unsqueeze(2)

        else:
            conditioning_img = None
            conditioning = None

        # conditioning = torch.cat(conditioning, dim=2)
        # conditioning_img = torch.cat(conditioning_img, dim=2)

        self.inference_scheduler.set_timesteps(self.num_inference_steps)
        random_latent = torch.randn_like(
            latents) * self.inference_scheduler.init_noise_sigma

        random_latent = self.inference(
            random_latent, conditioning, latents.device.type, latents.dtype)

        # THIS PART IS FOR TESTING TIMESTAMP CONDTION GENERATION ONLY
        if self.cond_key is not None and self.cond_key == 'timestamp':
            # /p/project/sunganboost/data/Raw/SDO/AIA/335/2019/12/aia_lev1_335a_2019_12_26t00_00_00_63z_image_lev1.fits
            extra_test_conditioning = torch.tensor(
                [2019, 12, 25, 00, 00]
            ).reshape(1, 5)
            # repeat it to match the batch of latents
            extra_test_conditioning = extra_test_conditioning.repeat(
                latents.shape[0], 1).type_as(latents)

            with torch.no_grad():
                extra_test_conditioning = self.cond_encoder(
                    extra_test_conditioning)

            extra_random_latent = self.inference(
                random_latent, extra_test_conditioning, inputs.device.type, inputs.dtype)

            ex_gen_image = self.autoencoder.decode(extra_random_latent)[
                'x_recon'].detach()
            log[f"ex_generated"] = ex_gen_image.cpu()

        latents = 1 / self.scale_factor * latents

        def decode_sequence_latent_and_warp(latent_features, quant=None):
            # latent_features: B, C, T, H, W
            if quant is not None:
                rec_img = [self.autoencoder.decode(quant(latent_features[:, :, i, :, :])[0])[
                    'x_recon'].cpu() for i in range(latent_features.shape[2])]
            else:
                rec_img = [self.autoencoder.decode(latent_features[:, :, i, :, :])[
                    'x_recon'].cpu() for i in range(latent_features.shape[2])]
            rec_img = self.warp_image_seq(torch.concat(
                [_.unsqueeze(2) for _ in rec_img], dim=2))
            return rec_img

        log[f"{self.input_keys}"] = self.warp_image_seq(inputs.cpu())
        # train ldm on latents
        # log[f"reconstructions"] = self.warp_image_seq(
        #     self.autoencoder.decode(latents)['x_recon'].cpu())
        # gen_image = self.autoencoder.decode(
        #     random_latent)['x_recon'].detach().cpu()
        log[f'reconstructions'] = decode_sequence_latent_and_warp(latents)
        log[f"generated"] = decode_sequence_latent_and_warp(random_latent)

        if self.cond_key is not None and len(conditioning_img.shape) == 5:
            log[f"{self.cond_key}"] = self.warp_image_seq(
                conditioning_img.cpu())

        if hasattr(self.autoencoder, "quantize"):
            # log["generated_quantized"] = self.warp_image_seq(self.autoencoder.decode(
            #     self.autoencoder.quantize(random_latent)[0]
            # )["x_recon"].cpu())
            log["generated_quantized"] = decode_sequence_latent_and_warp(
                random_latent, self.autoencoder.quantize)

        self.unet.train()
        if self.cond_key is not None and self.cond_stage_trainable:
            self.cond_encoder.train()
        return log

    def get_maybe_fused_params_for_submodel(self, m):
        params_groups = get_params_groups(
            model=m,
        )

        fused_params_groups = fuse_params_groups(params_groups)
        return fused_params_groups

    def get_params_groups(self):
        # TODO
        # Try to fix this
        all_params_groups_dict = dict()
        all_params_groups_dict["optim"] = []
        all_params_groups_dict["optim"] += self.get_maybe_fused_params_for_submodel(
            self.unet
        )

        if self.cond_encoder is not None and self.cond_stage_trainable and hasattr(self.cond_encoder, "encoder"):
            all_params_groups_dict["optim"] += self.get_maybe_fused_params_for_submodel(
                self.cond_encoder.encoder)

        return all_params_groups_dict

    def prepare_for_distributed_training(self):
        logger.info(
            "DISTRIBUTED FSDP -- preparing model for distributed training")

        # DEFINE FSDP PARTS
        module_for_wrap = get_module_cls_by_names(
            self.cfg.fsdp_config.unet.fsdp_modules
        )
        logger.info(
            f"DISTRIBUTED FSDP -- module for fsdp wrap: {module_for_wrap}")

        module_for_activation_ckpt = get_module_cls_by_names(
            self.cfg.fsdp_config.unet.activation_ckpt_modules
        )

        logger.info(
            f"DISTRIBUTED FSDP -- Unet -module for gradient checkpoint : {module_for_activation_ckpt} "
        )

        fsdp_wrapper = get_fsdp_wrapper(
            self.cfg.fsdp_config.unet,
            modules_to_wrap=module_for_wrap,
        )

        unet_gradient_warpper = get_activation_checkpointing_wrapper(
            module_for_activation_ckpt
        )

        if hasattr(self.unet, "apply_fsdp_and_gradient_ckpt"):
            self.unet.apply_fsdp_and_gradient_ckpt(
                fsdp_wrapper,  # unet_gradient_warpper
            )
            # self.unet.cuda()  # THis is very very important
        else:
            logger.warning(
                "DISTRIBUTED FSDP -- unet does not have apply_fsdp_and_gradient_ckpt method"
            )
            self.unet = fsdp_wrapper(self.unet)
            # unet_gradient_warpper(self.unet)

        logger.warning("By defaut, the autoencoder has same attr as unet")
        # self.autoencoder = fsdp_wrapper(self.autoencoder)
        if hasattr(self.autoencoder, "apply_fsdp_and_gradient_ckpt"):
            self.autoencoder.apply_fsdp_and_gradient_ckpt(fsdp_wrapper)
        else:
            logger.warning(
                "DISTRIBUTED FSDP -- autoencoder does not have apply_fsdp_and_gradient_ckpt method"
            )
            self.autoencoder = fsdp_wrapper(self.autoencoder)
        self.autoencoder.eval()

        if self.cond_encoder is not None:
            if hasattr(self.cond_encoder, "apply_fsdp_and_gradient_ckpt"):
                self.cond_encoder.apply_fsdp_and_gradient_ckpt(fsdp_wrapper)
            else:
                logger.warning(
                    "DISTRIBUTED FSDP -- cond_encoder does not have apply_fsdp_and_gradient_ckpt method"
                )
                self.cond_encoder = fsdp_wrapper(self.cond_encoder)

            if self.cond_stage_trainable:
                self.cond_encoder.train()
            else:
                self.cond_encoder.eval()

        # print name of fsdp modules
        logger.info("Model Architecture             Unet -----------------")
        logger.info(f"U-Net fsdp modules: {self.unet}")

        logger.info("-" * 20 + "PARAMETERS" + "-" * 20)
        # print sum number of parameters in each param group by milions
        logger.info(
            f"|  UNet params {sum(p.numel() for p in self.unet.parameters()) / 1e6} M"
        )
        if self.cond_encoder is not None:
            logger.info(
                f"|  Cond params {sum(p.numel() for p in self.cond_encoder.parameters()) / 1e6} M"
            )

        logger.info("-" * 50)

        logger.info(
            f"| Learable UNet params {sum(p.numel() for p in self.unet.parameters() if p.requires_grad ) / 1e6} M"
        )

        if self.cond_encoder is not None:
            logger.info(
                f"| Learable Cond params {sum(p.numel() for p in self.cond_encoder.parameters() if p.requires_grad ) / 1e6} M"
            )

        logger.info("-" * 50)

    # def to_rgb(self, x):
    #     # colorize with random projection
    #     # TODO
    #     # Add random projection
    #     logger.warning("    !!!!! TODO: This is not implemented yet")
    #     return x[
    #         :,
    #         0:1,
    #         :,
    #         :,
    #     ]
