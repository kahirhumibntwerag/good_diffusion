# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import importlib
import logging


logger = logging.getLogger("good_diffusion")


def build_loss(
    cfg,
):
    module, cls = cfg.target.rsplit(".", 1)
    module = importlib.import_module(module)
    loss = getattr(module, cls)

    if ".AutoEncoderLoss" in cfg.target:
        loss_kwargs = cfg.params
    else:
        loss_kwargs = {}

    return loss(**loss_kwargs)


def build_loss_from_config(loss_cfg):
    return build_loss(loss_cfg)
