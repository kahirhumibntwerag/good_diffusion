# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# from .train import get_args_parser, main


def build_train_arch(cfg):
    import importlib
    if "AutoEncoderArch" in cfg.model.target:
        module, cls = cfg.model.target.rsplit(".", 1)
        module = importlib.import_module(module)
        train_arch = getattr(module, cls)

        ae_kwargs = dict(
            autoencoder_type=cfg.model.params.autoencoder_type,
            autoencoder_config=cfg.model.params.autoencoder_config,
            loss_config=cfg.loss_config,
            ckpt_path=cfg.model.params.ckpt_path,
            input_keys=cfg.model.params.input_keys,
            use_ema=cfg.model.params.use_ema,
        )
        return train_arch(cfg, **ae_kwargs)

    # the following is for LDM
    # https://github.com/CompVis/latent-diffusion/blob/main/ldm/modules/encoders/modules.py#L137
    elif 'CondEncoderArch' in cfg.model.target:
        module, cls = cfg.model.target.rsplit(".", 1)
        module = importlib.import_module(module)
        encoder_arch = getattr(module, cls)
        cond_stage_trainable = cfg.get(
            'model.params.cond_stage_trainable', False)
        encoder_type = cfg.model.encoder_type
        return encoder_arch(cfg, encoder_type=encoder_type, cond_stage_trainable=cond_stage_trainable, model_params=cfg.model.params)


def build_train_arch_from_cfg(cfg):
    return build_train_arch(cfg)
