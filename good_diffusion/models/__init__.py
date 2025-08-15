# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from good_diffusion.layers.autoencoder_layers.layers import (
    Downsample,
    ResNetBlock,
    AttentionLayer,
    Upsample,
)


from good_diffusion.layers.diffusionmodules.openaimodel import (
    ResBlock,
    AttentionBlock,
)


import logging
import torch.nn

logger = logging.getLogger("good_diffusion")


def build_model(
    args,
):
    return torch.nn.Conv2d(3, 3, 3)


def build_model_from_cfg(cfg):
    return build_model(cfg)


modules_name_to_cls_map = {
    "downsample": Downsample,
    "upsample": Upsample,
    "resnetblock": ResNetBlock,
    "attentionlayer": AttentionLayer,
    "resblock": ResBlock,
    "attentionblock": AttentionBlock,
}


def get_module_cls_by_names(module_names):
    if module_names is None or len(module_names) == 0:
        return list()
    module_names = list(set(module_names))
    module_names = [_.lower() for _ in module_names]
    module_cls = [modules_name_to_cls_map[name] for name in module_names]
    return list(module_cls)
