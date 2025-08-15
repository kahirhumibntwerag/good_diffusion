from torch import nn
import torch
import logging
from good_diffusion.utils.utils import get_obj_from_str
import numpy as np
logger = logging.getLogger("good_diffusion")


def build_augment_transform(augment_cfg):
    from torchvision import transforms
    if augment_cfg is None:
        return transforms.Compose([])

    augment_cls = get_obj_from_str(augment_cfg.target)
    data_transform = augment_cls(**augment_cfg.params)
    return data_transform


def build_dataset(input_dtype, dataset_cfg, transform):
    from good_diffusion.utils.utils import get_obj_from_str
    if dataset_cfg.target == 'RandomDataset':
        from good_diffusion.datasets import RandomImageDataset
        class_ = RandomImageDataset
    elif dataset_cfg.target == 'SolarBase':
        from good_diffusion.datasets import SolarBase
        class_ = SolarBase
    elif dataset_cfg.target == 'SolarCond':
        from good_diffusion.datasets import SolarCond
        class_ = SolarCond
    else:
        class_ = get_obj_from_str(dataset_cfg.target)

    return class_(input_dtype=input_dtype, transform=transform, **dataset_cfg.params)


def build_dataloader(
        dataset,
        batch_size,
        seed=0,
        sampler_advance=0,
        sampler_type='SHARDED_INFINITE',
        shuffle=True,
        drop_last=True,
        num_workers=1,):
    from good_diffusion.datasets.loaders import make_data_loader, SamplerType

    sampler_type = SamplerType[sampler_type]  # SamplerType.INFINITE
    data_loader = make_data_loader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        # seed=start_iter,  # TODO: Fix this -- cfg.train_dino.seed
        seed=seed,
        sampler_type=sampler_type,  # SamplerType.INFINITE
        # sampler_advance=0,  # TODO(qas): fix this -- start_iter * cfg.train_dino.batch_size_per_gpu,
        sampler_advance=sampler_advance,
        drop_last=drop_last,
    )
    return data_loader


def build_optimizers(optim_cfg, params_groups_dict):
    """
    Two optimizers are supposed to named as "opt_ae' and "opt_disc"
    """

    assert isinstance(params_groups_dict, dict)
    optimizers = {
        optimizer_key: torch.optim.AdamW(
            params_groups,
            betas=(
                optim_cfg[optimizer_key].adamw_beta1,
                optim_cfg[optimizer_key].adamw_beta2,
            ),
        )
        for optimizer_key, params_groups in params_groups_dict.items()
    }
    for opt_key in optimizers.keys():
        optimizers[opt_key].zero_grad()

    logger.info(
        f"INIT -- Optimizers ready. There are {len(optimizers)} optimizers: {optimizers.keys()}")

    return optimizers


def build_schedulers(optim_cfg, max_iter, OFFICIAL_EPOCH_LENGTH, optimizer_keys):
    """
    Two optimizers are supposed to named as "opt_ae' and "opt_disc"
    """

    lr_scheduler = optim_cfg.get("lr_scheduler", "constant")
    wd_scheduler = optim_cfg.get("wd_scheduler", "constant")

    lr_scheduler = lr_scheduler or 'constant'
    wd_scheduler = wd_scheduler or 'constant'

    lr_scheduler = SCHEDULARS_MAP[lr_scheduler]
    wd_scheduler = SCHEDULARS_MAP[wd_scheduler]

    wd_dict = {
        optimizer_key: dict(
            base_value=optim_cfg[optimizer_key]["weight_decay"],
        )
        for optimizer_key in optimizer_keys
    }

    lr_schedules = {
        optimizer_key: lr_scheduler(
            base_value=optim_cfg[optimizer_key]["lr"],
            final_value=optim_cfg[optimizer_key].get(
                "min_lr", optim_cfg[optimizer_key]["lr"]),
            total_iters=max_iter,
            warmup_iters=optim_cfg[optimizer_key].get("warmup_epochs", 0),
            start_warmup_value=0,
        )
        for optimizer_key in optimizer_keys
    }
    wd_schedules = {
        optimizer_key: wd_scheduler(
            base_value=optim_cfg[optimizer_key]["weight_decay"],
            final_value=optim_cfg[optimizer_key].get(
                "weight_decay_end", optim_cfg[optimizer_key]["weight_decay"]),
            total_iters=max_iter,
            warmup_iters=optim_cfg[optimizer_key].get("warmup_epochs", 0),
            start_warmup_value=0,
        )
        for optimizer_key in optimizer_keys
    }

    logger.info("INIT -- Schedulers ready.")

    return (
        lr_schedules,
        wd_schedules,
    )


class CosineScheduler(object):
    def __init__(
        self,
        base_value,
        final_value,
        total_iters,
        warmup_iters=0,
        start_warmup_value=0,
        freeze_iters=0,
        **kwargs
    ):
        super().__init__()
        self.final_value = final_value
        self.total_iters = total_iters

        freeze_schedule = np.zeros((freeze_iters))

        warmup_schedule = np.linspace(
            start_warmup_value, base_value, warmup_iters)

        iters = np.arange(total_iters - warmup_iters - freeze_iters)
        schedule = final_value + 0.5 * (base_value - final_value) * (
            1 + np.cos(np.pi * iters / len(iters))
        )
        self.schedule = np.concatenate(
            (freeze_schedule, warmup_schedule, schedule))

        assert len(self.schedule) == self.total_iters

    def __getitem__(self, it):
        if it >= self.total_iters:
            return self.final_value
        else:
            return self.schedule[it]


class ConstantScheduler(object):
    def __init__(self, base_value, **kwargs):
        super().__init__()
        self.value = base_value

    def __getitem__(self, it):
        return self.value


SCHEDULARS_MAP = {
    "constant": ConstantScheduler,
    "cosine": CosineScheduler,
}


def build_train_logger(logger_config):
    from good_diffusion.logger.logger import Logger
    train_logger = Logger(
        output_dir=logger_config.output_dir, logger_config=logger_config)

    # if hasattr(logger_config, "colorizer"):
    #     colorizer_cls = get_obj_from_str(logger_config.colorizer.target)
    #     logger_colorizer = {k: colorizer_cls(v)
    #                         for k, v in logger_config.colorizer.params.items()}
    #     train_logger.set_colorizer(logger_colorizer)
    return train_logger
