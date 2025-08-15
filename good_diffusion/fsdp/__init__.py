# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import os
from typing import Any, Dict
import shutil
import torch
import good_diffusion.distributed as distributed
from functools import partial
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp import StateDictType
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.fsdp.wrap import ModuleWrapPolicy, lambda_auto_wrap_policy
from torch.distributed.fsdp._runtime_utils import _reshard
from good_diffusion.fsdp.checkpoint import Checkpointer, PeriodicCheckpointer

from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
    apply_activation_checkpointing,
    CheckpointImpl,
)

DTYPE_DICT = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def get_fsdp_wrapper(model_cfg, modules_to_wrap=set()):
    sharding_strategy_dict = {
        "NO_SHARD": ShardingStrategy.NO_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
    }

    mixed_precision_config = MixedPrecision(
        param_dtype=DTYPE_DICT[model_cfg.mixed_precision.param_dtype],
        reduce_dtype=DTYPE_DICT[model_cfg.mixed_precision.reduce_dtype],
        buffer_dtype=DTYPE_DICT[model_cfg.mixed_precision.buffer_dtype],
    )

    sharding_strategy_config = sharding_strategy_dict[model_cfg.sharding_strategy]

    local_rank = distributed.get_local_rank()

    fsdp_wrapper = partial(
        FSDP,
        sharding_strategy=sharding_strategy_config,
        mixed_precision=mixed_precision_config,
        device_id=local_rank,
        sync_module_states=True,
        use_orig_params=True,
        auto_wrap_policy=ModuleWrapPolicy(modules_to_wrap),
    )
    return fsdp_wrapper


def wrap_by_module_cls(submodule, module_cls):
    return isinstance(submodule, module_cls)


def get_activation_checkpointing_wrapper(modules_to_wrap):
    if not isinstance(modules_to_wrap, tuple):
        modules_to_wrap = tuple(modules_to_wrap)
    non_reentrant_wrapper = partial(
        checkpoint_wrapper,
        checkpoint_impl=CheckpointImpl.NO_REENTRANT,
    )

    gradient_checkpointing_wrapper = partial(
        apply_activation_checkpointing,
        checkpoint_wrapper_fn=non_reentrant_wrapper,
        check_fn=partial(wrap_by_module_cls, module_cls=modules_to_wrap),
    )

    return gradient_checkpointing_wrapper


def is_fsdp(x):
    return isinstance(x, FSDP)


def is_sharded_fsdp(x):
    return is_fsdp(x) and x.sharding_strategy is not ShardingStrategy.NO_SHARD


def free_if_fsdp(x):
    if is_sharded_fsdp(x):
        handles = x._handles
        true_list = [True for h in handles]
        _reshard(x, handles, true_list)


def get_fsdp_modules(x):
    return FSDP.fsdp_modules(x)


def reshard_fsdp_model(x):
    for m in get_fsdp_modules(x):
        free_if_fsdp(m)


def rankstr():
    return f"rank_{distributed.get_global_rank()}"


class FSDPCheckpointer(Checkpointer):
    def __init__(self, is_shard=True, **kwargs):
        self.is_shard = is_shard
        self.is_head_rank = (
            distributed.is_main_process() and distributed.get_local_rank() == 0
        )
        super().__init__(**kwargs)

    def save(self, name: str, **kwargs: Any) -> None:
        """
        Dump model and checkpointables to a file.

        Args:
            name (str): name of the file.
            kwargs (dict): extra arbitrary data to save.
        """
        if not self.save_dir or not self.save_to_disk:
            return

        if self.is_shard is False and self.is_head_rank is False:
            return

        data = {}
        with FSDP.state_dict_type(self.model, StateDictType.LOCAL_STATE_DICT):
            data["model"] = self.model.state_dict()

        for key, obj in self.checkpointables.items():
            data[key] = obj.state_dict()
        data.update(kwargs)

        basename = f"checkpoint.{rankstr()}.pth"
        ckpt_tgt_dir = os.path.join(self.save_dir, name)
        os.makedirs(ckpt_tgt_dir, exist_ok=True)
        save_file = os.path.join(ckpt_tgt_dir, basename)
        assert os.path.basename(save_file) == basename, basename
        self.logger.info("Saving checkpoint to {}".format(save_file))
        with self.path_manager.open(save_file, "wb") as f:
            torch.save(data, f)

    def load(self, *args, **kwargs):
        with FSDP.state_dict_type(self.model, StateDictType.LOCAL_STATE_DICT):
            return super().load(*args, **kwargs)

    def has_checkpoint(self, ckpt_file) -> bool:
        """
        Returns:
            bool: whether a checkpoint exists in the target directory.
        """
        return self.path_manager.exists(ckpt_file)

    def get_checkpoint_file(self, path) -> str:
        """
        Returns:
            str: The latest checkpoint file in target directory.
        """
        return os.path.join(path, f"checkpoint.{rankstr()}.pth")

    def tag_last_checkpoint(self, last_filename_basename: str) -> None:
        """
        DO NOTHING
        """
        pass

    def resume_or_load(self, path: str, *, resume: bool = True) -> Dict[str, Any]:
        """
        If `resume` is True, this method attempts to resume from the last
        checkpoint, if exists. Otherwise, load checkpoint from the given path.
        This is useful when restarting an interrupted training job.

        Args:
            path (str): path to the checkpoint.
            resume (bool): if True, resume from the last checkpoint if it exists
                and load the model together with all the checkpointables. Otherwise
                only load the model without loading any checkpointables.

        Returns:
            same as :meth:`load`.
        """

        if self.is_shard:
            try_get_checkpoint_file = self.get_checkpoint_file(path)

            if resume and self.has_checkpoint(try_get_checkpoint_file):
                return self.load(try_get_checkpoint_file)
            else:
                path = os.path.join(path, f"checkpoint.{rankstr()}.pth")

                if self.path_manager.exists(path):
                    return self.load(path, checkpointables=[])
                else:
                    return {}
        elif self.is_shard is False:
            try_get_checkpoint_file = os.path.join(
                path, f"checkpoint.rank_0.pth")
            if resume and self.has_checkpoint(try_get_checkpoint_file):
                return self.load(try_get_checkpoint_file)
            else:
                self.logger.warning(
                    f"checkpoint file {try_get_checkpoint_file} does not exist on node rank {distributed.get_global_rank()}"
                )
                return {}

    def remove_checkpoint(self, file_to_delete, delete_folder=False) -> None:

        if not self.path_manager.exists(file_to_delete):
            return False

        # assert if file_to_delete is a foler
        if file_to_delete.endswith(".pth"):
            try:
                self.path_manager.rm(file_to_delete)
            except:
                self.logger.warning(f"failed to remove {file_to_delete}")

        if delete_folder and self.is_head_rank:
            try:
                shutil.rmtree(os.path.dirname(file_to_delete))
            except:
                self.logger.warning(f"failed to remove {file_to_delete}")


ShardedGradScaler = ShardedGradScaler
