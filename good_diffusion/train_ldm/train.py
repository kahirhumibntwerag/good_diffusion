# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import wandb

import argparse
import logging
import math
import os
from functools import partial
import time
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

# from good_diffusion.train.ssl_meta_arch import SSLMetaArch
from good_diffusion.train_ldm import build_train_arch_from_cfg


# PyTorch 1.12 sets this to False by default
torch.backends.cuda.matmul.allow_tf32 = True
logger = logging.getLogger("good_diffusion")


def get_args_parser(add_help: bool = True):
    parser = argparse.ArgumentParser("Diffusion training", add_help=add_help)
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
        optim=optimizers["optim"],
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
            # TODO
            prof.step()
            if iteration > max_iter:
                return

            lr, wd = apply_optim_schedule(
                optimizers, lr_schedules, wd_schedules, iteration=iteration
            )

            optim = optimizers["optim"]
            outputs = model.forward_ldm(data)
            optim.zero_grad(set_to_none=True)
            loss_ldm = model.backward_ldm(outputs)

            update_optimizer_with_clip(
                fp16_scaler, optim, model.unet, optim_configs.optim.get('clip_grad', 0))

            # TODO: EMA
            # perform teacher EMA update
            # if cfg.teacher.use_teacher:
            #     model.update_teacher(mom)

            # logging

            if distributed.get_global_size() > 1:
                for v in loss_ldm.values():
                    torch.distributed.all_reduce(v)
            loss_ldm_dict_reduced = {
                k: v.item() / distributed.get_global_size() for k, v in loss_ldm.items()
            }

            if math.isnan(sum(loss_ldm_dict_reduced.values())) or math.isinf(
                sum(loss_ldm_dict_reduced.values())
            ):
                logger.info("NaN/INF detected")

                for k, v in loss_ldm_dict_reduced.items():
                    if math.isnan(v) or math.isinf(v):
                        logger.info(f"NaN/Inf detected in {k}")
                raise AssertionError

            # ===================== DONE

            for optimizer_key in optimizers.keys():
                train_logger.metric_logger.update(
                    **{f"lr_{optimizer_key}": lr[optimizer_key]})
                train_logger.metric_logger.update(
                    **{f"wd_{optimizer_key}": wd[optimizer_key]})

            train_logger.metric_logger.update(**loss_ldm_dict_reduced)
            # checkpointing and testing
            if (
                eval_configs.eval_period_iterations > 0
                and (iteration + 1) % eval_configs.eval_period_iterations == 0
            ):
                do_test(logger_configs, model, f"training_{iteration}")
                torch.cuda.synchronize()
                torch.distributed.barrier()

            if distributed.is_main_process() and distributed.get_local_rank() == 0:
                wandb.log(loss_ldm_dict_reduced, step=iteration)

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

                # here to log the gradient of the network, for learnable parts only
                # for name, param in model.named_parameters():
                #     if param.requires_grad and param.grad is not None:
                #         wandb.log(
                #             {f"gradient/{name}": param.grad.mean().cpu()},
                #             step=iteration,
                #         )

            torch.distributed.barrier()
            if iteration % train_logger.image_logger_config.img_log_iter_frequency == 0:
                with torch.no_grad():
                    imgs_to_log = model.log_images(
                        data, max_samples=train_logger.image_logger_config.max_images_to_log)

                _suffix = "gs-{:06}_e-{:06}".format(
                    iteration, iteration // train_configs.OFFICIAL_EPOCH_LENGTH
                )

                if distributed.is_main_process() and distributed.get_local_rank() == 0:
                    imgs_to_log = train_logger.convert_log_images_to_np(
                        imgs_to_log,
                        suffix=_suffix,
                    )

                    for img_idx, img_to_plot in enumerate(imgs_to_log):
                        _tmp = {f"{k}={img_idx}": [wandb.Image(v)]
                                for k, v in img_to_plot.items()}
                        wandb.log(_tmp, step=iteration)

            torch.distributed.barrier()

            periodic_checkpointer.step(iteration)
            iteration = iteration + 1

            # cost_time = time.time() - start_time
            # print(f"   iteration: {iteration}, cost_time: {cost_time}")

    if profiler_enabled:
        prof.stop()
        logger.info(
            prof.key_averages().table(sort_by="cuda_memory_usage", row_limit=50)
        )

    checkpointer.save("model_last")
    train_logger.metric_logger.synchronize_between_processes()

    do_test(cfg, model, f"last")

    return {k: meter.global_avg for k, meter in train_logger.metric_logger.meters.items()}


def main(args):
    cfg = setup(args)
    logger.info(
        f"  +++++ Overall GPUs: {distributed.get_global_size()}  +++++")
    model = build_train_arch_from_cfg(cfg)
    model.prepare_for_distributed_training()
    # raise NotImplementedError
    print("@" * 30)
    #
    # logger.info("Model:\n{}".format(model))
    # if args.eval_only:
    #     iteration = (
    #         FSDPCheckpointer(model, save_dir=cfg.train.output_dir, 'checkpoints'))
    #         .resume_or_load(cfg.MODEL.WEIGHTS, resume=not args.no_resume)
    #         .get("iteration", -1)
    #         + 1
    #     )
    #     return do_test(cfg, model, f"manual_{iteration}")
    #
    do_train(
        cfg, model, resume=not args.no_resume, profiler_enabled=args.enable_profiling
    )


if __name__ == "__main__":
    args = get_args_parser(add_help=True).parse_args()
    main(args)


'''
torchrun --nnodes=1 --nproc_per_node=1 ./good_diffusion/train_ldm/train.py \
    --config-file=./configs/ldm/cond_1024_vq_f32.yaml \
    --output_dir=logs_test/test opts first_stage_config.model.params.ckpt_path=logs_archive/stage_1/logs_first_stage_DINO/1024_vq_f32_dino/eval/last/checkpoint.pth \
    cond_stage_config.model.params.ckpt_path=logs_archive/stage_1/logs_first_stage_DINO/335_1024_vq_f32_dino/eval/last/checkpoint.pth \
    train.dataset_str=SolarCond data.train_dataset.params.dataset_root=./sungan_data/ \
    data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_335A_train.txt \
    model.params.unet_config.conditioning_key=concat model.params.unet_config.in_channels=128 \
    cond_stage_config.cond_stage_trainable=true train.batch_size_per_gpu=4


python ./good_diffusion/train_ldm/train.py --config-file=./configs/ldm/1024_vq_f32.yaml \
    --output_dir=logs_test/test opts data.train_dataset.params.dataset_root=./sungan_data/ \
    first_stage_config.model.params.ckpt_path=logs_archive/stage_1/logs_first_stage_DINO/1024_vq_f32_dino/eval/last/checkpoint.pth \
        data.train_dataset.params.dataset_split=./sungan_data/splits/40k_193A_train.txt train.batch_size_per_gpu=4
'''
