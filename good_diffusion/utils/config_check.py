import logging

logger = logging.getLogger("good_diffusion")


def get_default_autoencoder_config():
    model_default_config = default_autoencoder_config
    default_cfgs = dict()
    default_cfgs.update(model_default_config)
    default_cfgs.update(default_ae_optim_config)
    default_cfgs.update(default_train)
    default_cfgs.update(default_ae_fsdp_config)
    default_cfgs.update(default_logger)
    default_cfgs.update(default_data_augmentation)
    default_cfgs.update(default_evaluation)
    return default_cfgs


def get_default_ldm_config():
    return {}


def weak_cfg_check(cfg_to_check):
    assert "target" in cfg_to_check["model"], "target not in model"

    if "autoencoder" in cfg_to_check["model"]["target"]:
        default_cfgs = get_default_autoencoder_config()
    elif "LDMArch" in cfg_to_check["model"]["target"]:
        default_cfgs = get_default_ldm_config()

    logger.info(
        f"                   -- Important! --       Trying to fill up config with default values."
    )
    cfg = filled_up_configs(cfg_to_check, default_cfgs)
    return cfg


def filled_up_configs(cfg_to_check, default_cfgs, parrent=""):
    for key in default_cfgs:
        if key not in cfg_to_check:
            cfg_to_check[key] = default_cfgs[key]
            logger.warning(
                f"   -- Important! -- {parrent+key} not in config. Using default value. {default_cfgs[key]}"
            )
        elif isinstance(default_cfgs[key], dict):
            cfg_to_check[key] = filled_up_configs(
                cfg_to_check[key], default_cfgs[key], parrent=parrent + key + "."
            )

    return cfg_to_check


default_autoencoder_config = {
    "MODEL": {"WEIGHTS": ""},
    "model": {
        "target": "good_diffusion.train_autoencoder.autoencoder_arch.AutoEncoderArch",
        "params": {
            "ckpt_path": None,
            "input_keys": ["image"],
            "ignore_keys": [],
            "use_ema": False,
            "autoencoder_type": "VQ",
            "autoencoder_config": {
                "input_channels": 3,
                "output_channels": 3,
                "hidden_channels": 128,
                "latent_channels": 4,
                "coodbook_size": 1024,
                "channel_multipliers": [1, 2, 2, 4],
                "num_residual_blocks": 2,
                "resample_with_conv": True,
                "downsample_att": [32],
                "upsample_att": [32],
                "dropout_probability": 0.0,
                "attn_type": "efficient_xformer",
            },
        },
    },
    "loss_config": {
        "target": "good_diffusion.loss.AutoEncoderLoss.AutoEncoderLoss",
        "params": {
            "disc_start": 0,
            "g_start": 0,
            "disc_factor": 1.0,
            "disc_init_factor": 0.0,
            "g_factor": 1.0,
            "g_init_factor": 0.0,
            "disc_weight": 1.0,
            "perceptual_weight": 1.0,
            "use_adaptive_weight": True,
            "codebook_weight": 1.0,
            "quant_loss_beta": 1.0,
            "learn_log_var": True,
            "log_var_init": 0.0,
            "kl_weight": 1.0,
            # "disc_num_layers": 3,
            # "disc_in_channels": 3,
            # "disc_ndf": 64,
            "disc_conditional": False,
            "perceptual_loss": "lpips",
        },
    },
}

default_ldm_config = {
    "MODEL": {"WEIGHTS": ""},
    "model": {
        "target": "good_diffusion.train_ldm.ldm_arch.LDMArch",
    },
}


default_ae_fsdp_config = {
    "fsdp_config": {
        "grad_scaler": True,
        "inputs_dtype": "bf16",
        "autoencoder": {
            "sharding_strategy": "NO_SHARD",
            "mixed_precision": {
                "param_dtype": "bf16",
                "reduce_dtype": "bf16",
                "buffer_dtype": "fp32",
            },
            "fsdp_modules": [],
            "activation_ckpt_modules": ["resnetblock", "attentionlayer"],
        },
        "loss": {
            "sharding_strategy": "NO_SHARD",
            "mixed_precision": {
                "param_dtype": "bf16",
                "reduce_dtype": "bf16",
                "buffer_dtype": "fp32",
            },
            "fsdp_modules": [],
            "activation_ckpt_modules": [],
        },
    },
}

default_ldm_precision = {
    "fsdp_config": {
        "grad_scaler": True,
        "inputs_dtype": "bf16",
        "unet": {
            "sharding_strategy": "SHARD_GRAD_OP",
            "mixed_precision": {
                "param_dtype": "bf16",
                "reduce_dtype": "bf16",
                "buffer_dtype": "fp32",
            },
        },
        "autoencoder": {
            "sharding_strategy": "SHARD_GRAD_OP",
            "mixed_precision": {
                "param_dtype": "bf16",
                "reduce_dtype": "bf16",
                "buffer_dtype": "fp32",
            },
        },
        "loss": {
            "sharding_strategy": "SHARD_GRAD_OP",
            "mixed_precision": {
                "param_dtype": "bf16",
                "reduce_dtype": "bf16",
                "buffer_dtype": "fp32",
            },
        },
    }
}

default_train = {
    "train": {
        "dataset_str": "RandomDataset",
        # "params": {"resolution": 256, "channels": 3},
        "params": {},
        "batch_size_per_gpu": 4,
        "seed": 123,
        "num_workers": 1,
        "OFFICIAL_EPOCH_LENGTH": 2,
    },
}

default_ae_optim_config = {
    "optim": {
        "epochs": 10,
        "scaling_rule": "linear",
        "accumulate_grad_batches": 1,
        "opt_ae": {
            "lr": 0.0,
            "base_lr": 0.0001,
            "weight_decay": 0.01,
            "adamw_beta1": 0.9,
            "adamw_beta2": 0.999,
            "clip_grad": 1.0,
        },
        "opt_disc": {
            "lr": 0.0,
            "base_lr": 0.0001,
            "weight_decay": 0.01,
            "adamw_beta1": 0.9,
            "adamw_beta2": 0.999,
            "clip_grad": 1.0,
        },
    },
}

default_optim_ldm = {"optim": {}}

default_logger = {
    "logger": {
        "img_log_iter_frequency": 50,
        "max_images_to_log": 4,
        "clamp_log_images": True,
        "rescale_log_images": True,
        "colorizer": {},
    },
}

default_data_augmentation = {
    "data_augmentation": {"image_size": 512, "mean": 127.5, "std": 1.0},
}

default_evaluation = {"evaluation": {"eval_period_iterations": 12500}}
