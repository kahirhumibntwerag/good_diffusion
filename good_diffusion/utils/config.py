# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
import logging
import os
import re
from omegaconf import OmegaConf
from good_diffusion.utils.config_check import weak_cfg_check
import good_diffusion.distributed as distributed
from good_diffusion.logging import setup_logging
from good_diffusion.utils import utils
import torch.distributed as dist
from collections.abc import Iterable
logger = logging.getLogger("good_diffusion")


def apply_scaling_rules_to_cfg(cfg):  # to fix
    if (
        "accumulate_grad_batches" not in cfg.optim
        or cfg.train.accumulate_grad_batches <= 1
    ):
        cfg.train.accumulate_grad_batches = 1

    if cfg.optim.scaling_rule == "sqrt_wrt_1024":
        if hasattr(cfg.optim, "base_lr"):
            base_lr = cfg.optim.base_lr
            cfg.optim.lr = base_lr
            cfg.optim.lr *= math.sqrt(cfg.train.global_batch_size / 1024.0)
            logger.info(
                f"sqrt scaling learning rate; base: {base_lr}, new: {cfg.optim.lr}"
            )
        else:
            def _modify_lr_rate(opt_key):
                base_lr = cfg.optim[opt_key].base_lr
                cfg.optim[opt_key].lr = base_lr
                cfg.optim.lr *= math.sqrt(cfg.train.global_batch_size / 1024.0)

                logger.info(
                    f"sqrt scaling learning rate for {opt_key}; base: {base_lr}, new: {cfg.optim[opt_key].lr}"
                )

            # for autoencoder(GAN) training:
            _FOUND_LR = 0
            for opt_k in cfg.optim:
                # if optiom is iterable
                if hasattr(cfg.optim[opt_k], "base_lr"):
                    _modify_lr_rate(opt_k)
                    _FOUND_LR += 1

            if not _FOUND_LR:
                raise ValueError("No optimizers found in config file")

    elif cfg.optim.scaling_rule == "linear":
        if hasattr(cfg.optim, "base_lr"):
            base_lr = cfg.optim.base_lr
            cfg.optim.lr = base_lr * cfg.train.global_batch_size
            logger.info(
                f"linear scaling learning rate; base: {base_lr}, new: {cfg.optim.lr}"
            )
        else:
            def _modify_lr_rate(opt_key):
                base_lr = cfg.optim[opt_key].base_lr
                cfg.optim[opt_key].lr = base_lr * cfg.train.global_batch_size
                logger.info(
                    f"linear scaling learning rate for {opt_key}; base: {base_lr}, new: {cfg.optim[opt_key].lr}"
                )

            # for autoencoder(GAN) training:
            _FOUND_LR = 0

            for opt_k in cfg.optim:
                # if optiom is iterable
                if hasattr(cfg.optim[opt_k], "base_lr"):
                    _modify_lr_rate(opt_k)
                    _FOUND_LR += 1

            if not _FOUND_LR:
                raise ValueError("No optimizers found in config file")

    else:
        raise NotImplementedError
    return cfg


def name_output_dir(output_dir):
    if output_dir == "":
        output_dir = "logs_default"

    if os.path.exists(output_dir):
        output_dir_parent = os.path.dirname(output_dir)
        output_dir_name = os.path.basename(output_dir)
        if "_EXP_" not in output_dir:
            output_dir_name = output_dir_name + "_EXP_2"

        prefix, suffix = output_dir_name.split("_EXP_")
        try:
            all_folders = os.listdir(output_dir_parent)
            all_folders = [re.search(rf"{prefix}_EXP_(\d+)", _)
                           for _ in all_folders]
            all_folders = [1 if _ is None else int(
                _.group(1)) for _ in all_folders]
            suffix = max(all_folders) + 1
        except:
            suffix = 2
        output_dir = prefix + "_EXP_" + str(suffix)
        output_dir = os.path.join(output_dir_parent, output_dir)
        if os.path.exists(output_dir):
            prefix, suffix = output_dir.split("_EXP_")
            output_dir = prefix + "_EXP_" + str(int(suffix) + 1)

    return output_dir


def write_config(cfg, output_dir, name="config.yaml"):
    logger.info(OmegaConf.to_yaml(cfg))
    saved_cfg_path = os.path.join(output_dir, name)
    with open(saved_cfg_path, "w") as f:
        OmegaConf.save(config=cfg, f=f)
    return saved_cfg_path


def get_cfg_from_args(args):
    args.output_dir = name_output_dir(args.output_dir)
    args.opts += [f"train.output_dir={args.output_dir}"]
    cfg = OmegaConf.load(args.config_file)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli(args.opts))
    # cfg = weak_cfg_check(cfg)
    return OmegaConf.create(cfg)


def default_setup(args, cfg):
    distributed.enable(overwrite=True)

    #  === To broadcase the output_dir to all nodes ===
    if distributed.is_main_process() and distributed.get_local_rank() == 0:
        broadcast_output_dir = [args.output_dir]
    else:
        broadcast_output_dir = [None]
    dist.broadcast_object_list(
        broadcast_output_dir,
        src=0,
    )
    assert broadcast_output_dir[0] is not None
    args.output_dir = broadcast_output_dir[0]
    cfg.logger.output_dir = args.output_dir
    os.makedirs(args.output_dir, exist_ok=True)
    # === To broadcase the output_dir to all nodes ===

    if hasattr(args, "seed"):
        seed = int(
            getattr(
                args,
                "seed",
            )
        )
        cfg.train.seed = seed
    elif not hasattr(cfg.train, "seed"):
        cfg.train.seed = -1

    if cfg.train.seed < 0:
        from time import time

        seed = int(time())
    else:
        seed = cfg.train.seed
    cfg.train.seed = seed

    logging.info(f"Using seed {seed}")
    rank = distributed.get_global_rank()

    global logger
    setup_logging(output=args.output_dir, level=logging.INFO)
    logger = logging.getLogger("good_diffusion")

    utils.fix_random_seeds(seed + rank)
    logger.info("git:\n  {}\n".format(utils.get_sha()))
    logger.info(
        "\n".join("%s: %s" % (k, str(v))
                  for k, v in sorted(dict(vars(args)).items()))
    )

    accumulated_grad_batches = cfg.train.get('accumulate_grad_batches', 1)
    cfg.train.global_batch_size = cfg.train.batch_size_per_gpu * \
        distributed.get_global_size() * accumulated_grad_batches


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg_from_args(args)
    # os.makedirs(args.output_dir, exist_ok=True)
    # Note - I moved the output_dir creation to default_setup to ensure all nodes create the same folder
    default_setup(args, cfg)
    apply_scaling_rules_to_cfg(cfg)
    write_config(cfg, args.output_dir)
    return cfg
