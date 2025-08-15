# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import torch.distributed
import wandb

import argparse
import logging
import math
import os
from functools import partial

import torch
from good_diffusion.utils.config import setup
import good_diffusion.distributed as distributed
from good_diffusion.fsdp import FSDPCheckpointer, PeriodicCheckpointer
from good_diffusion.utils.utils import (
    apply_optim_schedule,
    update_optimizer_with_clip,
)
import copy
from good_diffusion.utils.builder import build_optimizers, build_schedulers, build_augment_transform, build_dataset, build_dataloader, build_train_logger
from good_diffusion.utils.profiler import OptionalProfiler

from good_diffusion.train_autoencoder import build_train_arch_from_cfg


# PyTorch 1.12 sets this to False by default
torch.backends.cuda.matmul.allow_tf32 = True
logger = logging.getLogger("good_diffusion")


def get_args_parser(add_help: bool = True):
    parser = argparse.ArgumentParser("Autoencoder training", add_help=add_help)
    parser.add_argument(
        "--config-file", default="", metavar="FILE", help="path to config file"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Whether to not attempt to resume from the checkpoint directory. ",
    )
    parser.add_argument(
        "--eval-only", action="store_true", help="perform evaluation only"
    )
    parser.add_argument(
        "--enable-profiling",
        action="store_true",
        help="perform evaluation only",
        default=False,
    )
    parser.add_argument("--eval", type=str, default="",
                        help="Eval type to perform")
    parser.add_argument(
        "opts",
        help="""
Modify config options at the end of the command. For Yacs configs, use
space-separated "PATH.KEY VALUE" pairs.
For python-based LazyConfig, use "path.key=value".
        """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default="",
        type=str,
        help="Output directory to save logs and checkpoints",
    )

    return parser


def do_test(logger_configs, model, iteration):
    state_dict = model.state_dict()
    if distributed.is_main_process():
        iterstring = str(iteration)
        eval_dir = os.path.join(
            logger_configs.output_dir, "eval", iterstring)
        os.makedirs(eval_dir, exist_ok=True)
        # save teacher checkpoint
        ckp_path = os.path.join(eval_dir, "checkpoint.pth")
        torch.save(state_dict, ckp_path)


def do_train(cfg, model, resume=False, profiler_enabled=False):
    model.train()

    # get configurations
    copy_of_cfg = copy.deepcopy(cfg)
    inputs_dtype = model.inputs_dtype
    fp16_scaler = model.fp16_scaler  # for mixed precision training
    model_is_shard = model.is_shard

    train_configs = cfg.pop('train')
    optim_configs = cfg.pop('optim')
    eval_configs = cfg.pop('evaluation')
    logger_configs = cfg.pop('logger')
    data_configs = cfg.pop('data')

    OFFICIAL_EPOCH_LENGTH = train_configs.OFFICIAL_EPOCH_LENGTH
    max_iter = train_configs.epochs * OFFICIAL_EPOCH_LENGTH
    # ===== FINISH CONFIGS READING =======

    # setup optimizer
    optimizers = build_optimizers(optim_configs, model.get_params_groups())
    assert "opt_ae" in optimizers and "opt_disc" in optimizers

    # setup lr/wd schedulers
    (
        lr_schedules,
        wd_schedules,
    ) = build_schedulers(optim_configs, max_iter, OFFICIAL_EPOCH_LENGTH, optimizers.keys())

    # setup checkpointer
    # os.makedirs(os.path.join(logger_configs.output_dir,
    #             "checkpoints"), exist_ok=True)
    checkpointer = FSDPCheckpointer(
        model=model,
        save_dir=os.path.join(logger_configs.output_dir, "checkpoints"),
        is_shard=model_is_shard,
        opt_ae=optimizers["opt_ae"],
        opt_disc=optimizers["opt_disc"],
        save_to_disk=True,
    )

    start_iter = (
        checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=resume).get(
            "iteration", -1) + 1)

    periodic_checkpointer = PeriodicCheckpointer(
        checkpointer,
        period=logger_configs.get(
            'checkpoint_frequency_per_epoch', 3) * OFFICIAL_EPOCH_LENGTH,
        max_iter=max_iter,
        max_to_keep=logger_configs.get('max_checkpoints_to_keep', 2),
    )

    logger.info(
        f"INIT -- Checkpointer ready. Every {periodic_checkpointer.period} iterations, and max to keep: {periodic_checkpointer.max_to_keep}")

    # setup data augmentation, dataset, and dataloader
    data_transform = build_augment_transform(
        data_configs.get('train_augmentation', None))

    dataset = build_dataset(
        input_dtype=inputs_dtype,
        dataset_cfg=data_configs.get('train_dataset'),
        transform=data_transform,
    )

    data_loader = build_dataloader(
        dataset=dataset,
        batch_size=train_configs.batch_size_per_gpu,
        num_workers=data_configs.train_dataset.get('num_workers', 1),
        # seed=start_iter,  # TODO: Fix this -- cfg.train_dino.seed
        seed=train_configs.seed,
        sampler_type='SHARDED_INFINITE',  # SamplerType.INFINITE
        # sampler_advance=0,  # TODO(qas): fix this -- start_iter * cfg.train_dino.batch_size_per_gpu,
        sampler_advance=start_iter * train_configs.batch_size_per_gpu,
    )

    # Setup the logger
    train_logger = build_train_logger(logger_configs)
    progress_bar_header = 'train'
    train_logger.set_metric_logger()
    train_logger.set_colorizer(
        input_keys=model.input_keys, cond_key=model.cond_key)
    train_logger.set_wandb_logger(copy_of_cfg)

    # ========================================================
    # training loop
    iteration = start_iter
    logger.info("Starting training from iteration {}".format(start_iter))

    with OptionalProfiler(profiler_enabled, logger_configs.output_dir) as prof:
        logger.info("Start training")
        for data in train_logger.metric_logger.log_every(
            data_loader,
            10,
            progress_bar_header,
            max_iter,
            start_iter,
        ):
            prof.step()
            if iteration > max_iter:
                return

            lr, wd = apply_optim_schedule(
                optimizers, lr_schedules, wd_schedules, iteration=iteration
            )

            opt_ae, opt_disc = optimizers["opt_ae"], optimizers["opt_disc"]
            # ===================== Forward Generator  =====================
            inputs, outputs = model.forward_generator(data)
            # ===================== Optimize Generator  =====================
            opt_ae.zero_grad(set_to_none=True)
            loss_ae_dict = model.backward_generator(
                inputs, outputs, global_step=iteration
            )
            update_optimizer_with_clip(
                fp16_scaler, opt_ae, model.autoencoder, optim_configs.opt_ae.get('clip_grad', 0))

            # ==================== Fwd/Bwd DISC =====================
            opt_disc.zero_grad(set_to_none=True)
            loss_disc_dict = model.forward_backward_disc(
                inputs, outputs, global_step=iteration
            )

            if (
                not hasattr(model.loss, "curr_disc_factor")
                or model.loss.curr_disc_factor > 0
            ):
                update_optimizer_with_clip(
                    fp16_scaler, opt_disc, model.loss, optim_configs.opt_disc.get('clip_grad', 0))
            elif not hasattr(model.loss, "curr_disc_factor"):
                logger.warning(
                    "curr_disc_factor is not found in the loss function")

            # ===================== ALL Reduce Metric =====================
            # logging
            if distributed.get_global_size() > 1:
                # for v in loss_ae_dict.values():
                for k, v in loss_ae_dict.items():
                    torch.distributed.all_reduce(v)
                for v in loss_disc_dict.values():
                    torch.distributed.all_reduce(v)
            loss_ae_dict_reduced = {
                k: v.item() / distributed.get_global_size()
                for k, v in loss_ae_dict.items()
            }

            loss_disc_dict_reduced = {
                k: v.item() / distributed.get_global_size()
                for k, v in loss_disc_dict.items()
            }
            if math.isnan(sum(loss_disc_dict_reduced.values())) or math.isnan(
                sum(loss_ae_dict_reduced.values())
                or math.isinf(sum(loss_disc_dict_reduced.values()))
                or math.isinf(sum(loss_ae_dict_reduced.values()))
            ):
                logger.info("NaN/INF detected")
                for k, v in loss_ae_dict_reduced.items():
                    if math.isnan(v) or math.isinf(v):
                        logger.info(f"NaN/Inf detected in {k}")
                for k, v in loss_disc_dict_reduced.items():
                    if math.isnan(v) or math.isinf(v):
                        logger.info(f"NaN /Infdetected in {k}")
                raise AssertionError

            # ===================== DONE

            for optimizer_key in optimizers.keys():
                train_logger.update_metric_logger(
                    {f"lr_{optimizer_key}": lr[optimizer_key]})
                train_logger.update_metric_logger(
                    {f"wd_{optimizer_key}": wd[optimizer_key]})

            # current_batch_size = model.current_batch_size
            # train_logger.update_metric_logger.update(
            #     current_batch_size=current_batch_size)
            train_logger.update_metric_logger(loss_ae_dict_reduced)
            train_logger.update_metric_logger(loss_disc_dict_reduced)
            # checkpointing and testing
            if (
                eval_configs.eval_period_iterations > 0
                and (iteration + 1) % eval_configs.eval_period_iterations == 0
            ):
                do_test(logger_configs, model, f"training_{iteration}")
                torch.cuda.synchronize()
                torch.distributed.barrier()

            if distributed.is_main_process() and distributed.get_local_rank() == 0:
                wandb.log(loss_ae_dict_reduced, step=iteration)
                wandb.log(loss_disc_dict_reduced, step=iteration)

                for optimizer_key in optimizers.keys():
                    wandb.log(
                        {f"lr_{optimizer_key}": lr[optimizer_key]}, step=iteration
                    )
                    wandb.log(
                        {f"wd_{optimizer_key}": wd[optimizer_key]}, step=iteration
                    )

                wandb.log(
                    {k: meter.value for k,
                        meter in train_logger.metric_logger.meters.items()},
                    step=iteration,
                )

                if iteration % train_logger.image_logger_config.img_log_iter_frequency == 0:
                    with torch.no_grad():
                        imgs_to_log = model.log_images(
                            data, max_samples=train_logger.image_logger_config.max_images_to_log)
                    _suffix = "gs-{:06}_e-{:06}".format(
                        iteration, iteration // train_configs.OFFICIAL_EPOCH_LENGTH
                    )
                    imgs_to_log = train_logger.convert_log_images_to_np(
                        imgs_to_log,
                        suffix=_suffix,
                    )
                    # imgs_to_log = {k: [wandb.Image(v)]
                    #                for k, v in imgs_to_log.items()}
                    # wandb.log(imgs_to_log, step=iteration)

                    for img_idx, img_to_plot in enumerate(imgs_to_log):
                        _tmp = {f"{k}={img_idx}": [wandb.Image(v)]
                                for k, v in img_to_plot.items()}
                        wandb.log(_tmp, step=iteration)

            torch.distributed.barrier()

            # =======

            periodic_checkpointer.step(iteration)
            iteration = iteration + 1

    if profiler_enabled:
        prof.stop()
        logger.info(
            prof.key_averages().table(sort_by="cuda_memory_usage", row_limit=50)
        )

    checkpointer.save("model_last")
    train_logger.metric_logger.synchronize_between_processes()

    do_test(logger_configs, model, f"last")

    return {k: meter.global_avg for k, meter in train_logger.metric_logger.meters.items()}


def main(args):
    # torch.hub.set_dir('pretrained_models')
    cfg = setup(args)
    logger.info(
        f"  +++++ Overall GPUs: {distributed.get_global_size()}  +++++")
    model = build_train_arch_from_cfg(cfg)
    model.prepare_for_distributed_training()

    print("@" * 30)
    #
    # logger.info("Model:\n{}".format(model))
    # if args.eval_only:
    #     iteration = (
    #         FSDPCheckpointer(model, save_dir=cfg.logger_configs.output_dir, 'checkpoints'))
    #         .resume_or_load(cfg.MODEL.WEIGHTS, resume=not args.no_resume)
    #         .get("iteration", -1)
    #         + 1
    #     )
    #     return do_test(cfg.logger_config, model, f"manual_{iteration}")
    #
    do_train(
        cfg, model, resume=not args.no_resume, profiler_enabled=args.enable_profiling
    )

# python ./good_diffusion/train_autoencoder/train.py --config-file=./configs/autoencoder/1024_mm2.yaml --output_dir=logs_test/test opts optim.epochs=5 data.train_dataset.params.dataset_root=./sungan_data/ \
# data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_335A_train.txt


if __name__ == "__main__":
    args = get_args_parser(add_help=True).parse_args()
    main(args)
