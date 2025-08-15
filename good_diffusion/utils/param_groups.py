# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections import defaultdict
import logging


logger = logging.getLogger("good_diffusion")


def get_params_groups(model):
    all_param_groups = []

    for name, param in model.named_parameters():
        name = name.replace("_fsdp_wrapped_module.", "")
        if not param.requires_grad:
            continue
        # d = {"params": param, "lr_multiplier": 1.0, "wd_multiplier": 1.0, "name": name}
        d = {"params": param, "name": name}

        all_param_groups.append(d)
        # logger.info(f"""{name}: lr_multiplier: {d["lr_multiplier"]}, wd_multiplier: {d["wd_multiplier"]}""")
        # logger.info(f"""{name}""")
    return all_param_groups


# def get_params_groups_with_decay(model, lr_decay_rate=1.0, patch_embed_lr_mult=1.0):
#     chunked_blocks = False
#     if hasattr(model, "n_blocks"):
#         logger.info("chunked fsdp")
#         n_blocks = model.n_blocks
#         chunked_blocks = model.chunked_blocks
#     elif hasattr(model, "blocks"):
#         logger.info("first code branch")
#         n_blocks = len(model.blocks)
#     elif hasattr(model, "backbone"):
#         logger.info("second code branch")
#         n_blocks = len(model.backbone.blocks)
#     else:
#         logger.info("else code branch")
#         n_blocks = 0
#     all_param_groups = []

#     for name, param in model.named_parameters():
#         name = name.replace("_fsdp_wrapped_module.", "")
#         if not param.requires_grad:
#             continue
#         decay_rate = get_vit_lr_decay_rate(
#             name, lr_decay_rate, num_layers=n_blocks, force_is_backbone=n_blocks > 0, chunked_blocks=chunked_blocks
#         )
#         d = {"params": param, "is_last_layer": False, "lr_multiplier": decay_rate, "wd_multiplier": 1.0, "name": name}

#         if "last_layer" in name:
#             d.update({"is_last_layer": True})

#         if name.endswith(".bias") or "norm" in name or "gamma" in name:
#             d.update({"wd_multiplier": 0.0})

#         if "patch_embed" in name:
#             d.update({"lr_multiplier": d["lr_multiplier"] * patch_embed_lr_mult})

#         all_param_groups.append(d)
#         logger.info(f"""{name}: lr_multiplier: {d["lr_multiplier"]}, wd_multiplier: {d["wd_multiplier"]}""")

#     return all_param_groups


def fuse_params_groups(all_params_groups, keys=()):
    # keys=("lr_multiplier", "wd_multiplier")
    fused_params_groups = defaultdict(lambda: {"params": []})
    for d in all_params_groups:
        identifier = ""
        for k in keys:
            identifier += k + str(d[k]) + "_"

        for k in keys:
            fused_params_groups[identifier][k] = d[k]
        fused_params_groups[identifier]["params"].append(d["params"])
    return fused_params_groups.values()
