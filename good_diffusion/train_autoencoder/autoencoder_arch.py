# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from functools import partial
import logging

import torch
from torch import nn

from good_diffusion.utils.param_groups import get_params_groups, fuse_params_groups
from good_diffusion.fsdp import (
    get_fsdp_wrapper,
    ShardedGradScaler,
    get_activation_checkpointing_wrapper,
    DTYPE_DICT
)
from good_diffusion.models import get_module_cls_by_names
from good_diffusion.models.AutoEncoderWrapper import AutoEncoder
from good_diffusion.loss import build_loss_from_config


logger = logging.getLogger("good_diffusion")


class AutoEncoderArch(nn.Module):
    def __init__(
        self,
        cfg,
        autoencoder_type,
        autoencoder_config,
        loss_config,
        ckpt_path=None,
        input_keys=["image"],
        cond_stage_keys=None,
        use_ema=False,
        **kwargs,
    ):
        super().__init__()
        self.cfg = cfg
        # self.fp16_scaler = (
        #     ShardedGradScaler(
        #         init_scale=2**12,
        #         growth_factor=1.5) if cfg.fsdp_config.grad_scaler else None
        # )
        if hasattr(cfg, "fsdp_config") and hasattr(cfg.fsdp_config, "grad_scaler"):
            self.fp16_scaler = ShardedGradScaler()
            self.inputs_dtype = DTYPE_DICT[cfg.fsdp_config.inputs_dtype]
            self.is_shard = cfg.fsdp_config.autoencoder.sharding_strategy != "NO_SHARD"
        else:
            self.fp16_scaler = None
            self.inputs_dtype = torch.bfloat16
            self.is_shard = False

        # TODO
        # Extend this to multiple image keys

        input_keys = input_keys[0] if not isinstance(
            input_keys, str) else input_keys
        self.input_keys = input_keys

        if cond_stage_keys is not None:
            self.cond_key = cond_stage_keys[0] if not isinstance(
                cond_stage_keys, str) else cond_stage_keys
        else:
            self.cond_key = None

        self.autoencoder_type = autoencoder_type.lower()
        self.autoencoder = AutoEncoder(
            autoencoder_type=self.autoencoder_type, **autoencoder_config
        )
        logger.info(
            f"OPTIONS -- Autoencoder Architecture - {autoencoder_type}")
        # logger.info(f"OPTIONS -- Encoder Decoder config: {ddconfig}")

        self.loss = build_loss_from_config(loss_config)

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

    def forward_generator(
        self,
        batch,
    ):
        inputs = self.get_input(batch, self.input_keys)
        return inputs, self.forward(inputs)

    def forward(self, input):
        return self.autoencoder(input)

    def cal_ae_loss(self, inputs, outputs, global_step):
        aeloss, log_dict_ae = self.loss(
            inputs,
            outputs,
            optimizer_idx=0,
            global_step=global_step,
            split="train",
            # last_layer=self.get_last_layer_weight(),
        )
        return aeloss, log_dict_ae

    def cal_disc_loss(self, inputs, outputs, global_step):
        discloss, log_dict_disc = self.loss(
            inputs,
            outputs,
            optimizer_idx=1,
            global_step=global_step,
            split="train",
        )

        return discloss, log_dict_disc

    def get_last_layer_weight(self):
        """Get the weight of the last layer of the decoder."""
        return self.autoencoder.decoder.conv_out.weight

    def backward_generator(self, inputs, outputs, **kwargs):
        loss_accumulator, loss_dict = self.cal_ae_loss(
            inputs, outputs, **kwargs)
        self.backprop_loss(loss_accumulator)
        # self.fsdp_synchronize_streams()
        return loss_dict

    def forward_backward_disc(self, inputs, outputs, **kwargs):
        loss_accumulator, loss_dict = self.cal_disc_loss(
            inputs, outputs, **kwargs)
        self.backprop_loss(loss_accumulator)
        # self.fsdp_synchronize_streams()
        return loss_dict

    def backprop_loss(self, loss):
        if self.fp16_scaler is not None:
            self.fp16_scaler.scale(loss).backward()
        else:
            loss.backward()

    def get_input(self, batch, k):
        x = batch[k]
        if isinstance(x, list):
            x = x[0]  # Assuming the seq_len = 1
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.to(memory_format=torch.contiguous_format).cuda(non_blocking=True)
        return x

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
        all_params_groups_dict["opt_ae"] = []
        all_params_groups_dict["opt_disc"] = []

        all_params_groups_dict["opt_ae"] += self.get_maybe_fused_params_for_submodel(
            self.autoencoder
        )

        all_params_groups_dict["opt_disc"] += self.get_maybe_fused_params_for_submodel(
            self.loss
        )

        return all_params_groups_dict

    def prepare_for_distributed_training(self):
        logger.info(
            "DISTRIBUTED FSDP -- preparing model for distributed training")

        # DEFINE FSDP PARTS
        module_for_wrap = get_module_cls_by_names(
            self.cfg.fsdp_config.autoencoder.fsdp_modules
        )

        loss_module_for_fsdp = get_module_cls_by_names(
            self.cfg.fsdp_config.loss.fsdp_modules
        )

        logger.info(
            f"DISTRIBUTED FSDP -- module for fsdp wrap: {module_for_wrap}")
        logger.info(
            f"DISTRIBUTED FSDP -- loss module for fsdp wrap: {loss_module_for_fsdp}"
        )

        module_for_activation_ckpt = get_module_cls_by_names(
            self.cfg.fsdp_config.autoencoder.activation_ckpt_modules
        )
        loss_for_activation_ckpt = get_module_cls_by_names(
            self.cfg.fsdp_config.loss.activation_ckpt_modules
        )

        logger.info(
            f"DISTRIBUTED FSDP -- Autoencoder-module for gradient checkpoint : {module_for_activation_ckpt} "
        )
        logger.info(
            f"DISTRIBUTED FSDP -- Loss-module for gradient checkpoint : {loss_for_activation_ckpt} "
        )

        # self.autoencoder = get_fsdp_wrapper(
        #     self.cfg.fsdp_config.autoencoder,
        #     modules_to_wrap=module_for_wrap,
        # )(self.autoencoder)

        fsdp_wrapper = get_fsdp_wrapper(
            self.cfg.fsdp_config.autoencoder,
            modules_to_wrap=module_for_wrap,
        )

        loss_fsdp_wrapper = get_fsdp_wrapper(
            self.cfg.fsdp_config.loss,
            modules_to_wrap=loss_module_for_fsdp,
        )

        ae_gradient_warpper = get_activation_checkpointing_wrapper(
            module_for_activation_ckpt
        )

        loss_gradient_warpper = get_activation_checkpointing_wrapper(
            loss_for_activation_ckpt
        )

        if hasattr(self.autoencoder, "apply_fsdp_and_gradient_ckpt"):
            self.autoencoder.apply_fsdp_and_gradient_ckpt(
                fsdp_wrapper, ae_gradient_warpper
            )
            # self.autoencoder.cuda()  # THis is very very important
        else:
            logger.warning(
                "DISTRIBUTED FSDP -- autoencoder does not have apply_fsdp_and_gradient_ckpt method"
            )
            self.autoencoder = fsdp_wrapper(self.autoencoder)
            ae_gradient_warpper(self.autoencoder)

        if hasattr(self.loss, "apply_fsdp_and_gradient_ckpt"):
            self.loss.apply_fsdp_and_gradient_ckpt(
                loss_fsdp_wrapper, loss_gradient_warpper
            )

        else:
            logger.warning(
                "DISTRIBUTED FSDP -- loss does not have apply_fsdp_and_gradient_ckpt method"
            )
            self.loss = loss_fsdp_wrapper(self.loss)
            loss_gradient_warpper(self.loss)

        # print name of fsdp modules
        logger.info("Model Architecture             Encoder -----------------")
        logger.info(f"{self.autoencoder}")
        logger.info("Model Architecture             Loss    -----------------")
        logger.info(f"loss fsdp modules: {self.loss}")

        logger.info("-" * 20 + "PARAMETERS" + "-" * 20)

        self.autoencoder.logging_parameters(
            learable=True,
        )
        if hasattr(self.loss, "logging_parameters"):
            self.loss.logging_parameters(
                learable=True,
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

    @torch.no_grad()
    def log_images(self, batch, only_inputs=False, max_samples=2,  **kwargs):
        max_samples = max(max_samples, 1)
        log = dict()
        x = self.get_input(batch, self.input_keys)[:max_samples]
        if only_inputs:
            log[f"{self.input_keys}"] = x.cpu()
            return log

        self.autoencoder.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            if self.autoencoder_type == "vq":
                latent = outputs["latents"]
                random_latent = torch.randn_like(latent)
                log["samples"] = self.autoencoder.decode(random_latent)[
                    "x_recon"].cpu()

                _ret_of_quantize = self.autoencoder.quantize(random_latent)

                if isinstance(_ret_of_quantize, tuple):
                    _ret_of_quantize = _ret_of_quantize[0]
                log["samples_quantized"] = self.autoencoder.decode(
                    _ret_of_quantize)["x_recon"].cpu()
                # log["samples_quantized"] = self.autoencoder.decode(
                #     self.autoencoder.quantize(random_latent)
                # )["x_recon"]
                log["latents_incids_heatmap"] = (
                    self.autoencoder.quantize.get_codebook_indices(
                        latent.float(), keep_shape=True
                    ).unsqueeze(1)
                ).cpu()
                log["samples_quantize_incids_heatmap"] = (
                    self.autoencoder.quantize.get_codebook_indices(
                        random_latent.float(), keep_shape=True
                    ).unsqueeze(1)
                ).cpu()

            elif self.autoencoder_type == "vae":
                sample = self.autoencoder.vae_sample(
                    outputs["mean"], outputs["log_var"]
                )

                log["samples_vae"] = self.autoencoder.decode(sample)[
                    "x_recon"].cpu()
                log["samples"] = self.autoencoder.decode(torch.randn_like(sample))[
                    "x_recon"
                ].cpu()

        log[f"{self.input_keys}"] = x.cpu()
        log[f"recon_{self.input_keys}"] = outputs["x_recon"].cpu()
        self.autoencoder.train()

        # for k, v in log.items():
        #     if v.shape[1] > 3:
        #         log[k] = self.to_rgb(v)
        return log
