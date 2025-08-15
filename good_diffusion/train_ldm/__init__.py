# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# from .train import get_args_parser, main


def build_train_arch(cfg):
    import importlib

    module, cls = cfg.model.target.rsplit(".", 1)
    module = importlib.import_module(module)
    train_arch = getattr(module, cls)

    cond_stage_config = cfg.get("cond_stage_config", None)
    ldm_kwargs = dict(
        ckpt_path=cfg.model.params.ckpt_path,
        first_stage_config=cfg.first_stage_config,
        cond_stage_config=cond_stage_config,
        loss_config=cfg.loss_config,
        ignore_keys=cfg.model.params.ignore_keys,
        input_keys=cfg.model.params.input_keys,
        cond_stage_keys=cfg.model.params.cond_stage_keys,
        use_ema=cfg.model.params.use_ema,
        prediction_type=cfg.model.params.prediction_type,
        use_positional_encodings=cfg.model.params.use_positional_encodings,
        scale_factor=cfg.model.params.scale_factor,
        seq_len=cfg.model.params.get('seq_len', 1),
    )

    return train_arch(cfg, **ldm_kwargs)


def build_train_arch_from_cfg(cfg):
    return build_train_arch(cfg)
