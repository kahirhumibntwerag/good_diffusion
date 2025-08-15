# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import random
import subprocess
from urllib.parse import urlparse
import torchvision
import numpy as np
import torch
from torch import nn
from PIL import Image
import matplotlib.pyplot as plt
from torch.nn.utils import clip_grad_norm_
import importlib

logger = logging.getLogger("good_diffusion")


def load_pretrained_weights(model, pretrained_weights, checkpoint_key):
    if urlparse(pretrained_weights).scheme:  # If it looks like an URL
        state_dict = torch.hub.load_state_dict_from_url(
            pretrained_weights, map_location="cpu"
        )
    else:
        state_dict = torch.load(pretrained_weights, map_location="cpu")
    if checkpoint_key is not None and checkpoint_key in state_dict:
        logger.info(f"Take key {checkpoint_key} in provided checkpoint dict")
        state_dict = state_dict[checkpoint_key]
    # remove `module.` prefix
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    # remove `backbone.` prefix induced by multicrop wrapper
    state_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
    msg = model.load_state_dict(state_dict, strict=False)
    logger.info(
        "Pretrained weights found at {} and loaded with msg: {}".format(
            pretrained_weights, msg
        )
    )


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


def fix_random_seeds(seed=31):
    """
    Fix random seeds.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_sha():
    cwd = os.path.dirname(os.path.abspath(__file__))

    def _run(command):
        return subprocess.check_output(command, cwd=cwd).decode("ascii").strip()

    sha = "N/A"
    diff = "clean"
    branch = "N/A"
    try:
        sha = _run(["git", "rev-parse", "HEAD"])
        subprocess.check_output(["git", "diff"], cwd=cwd)
        diff = _run(["git", "diff-index", "HEAD"])
        diff = "has uncommitted changes" if diff else "clean"
        branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    except Exception:
        pass
    message = f"sha: {sha}, status: {diff}, branch: {branch}"
    return message


def apply_optim_schedule(optimizers, lr_schedules, wd_schedules, iteration=0):
    """
    You only need to take acre about this function if you need layer-wise lr decay, espicallly for transformers
    other wise, it is simply adjust the learning rate and weight decay for each optimizer
    """

    lr = {}
    wd = {}

    for optimizer_key in optimizers.keys():
        for param_group in optimizers[optimizer_key].param_groups:
            lr_multiplier = (
                param_group["lr_multiplier"] if "lr_multiplier" in param_group else 1.0
            )
            wd_multiplier = (
                param_group["wd_multiplier"] if "wd_multiplier" in param_group else 1.0
            )
            param_group["weight_decay"] = (
                wd_schedules[optimizer_key][iteration] * wd_multiplier
            )
            param_group["lr"] = lr_schedules[optimizer_key][iteration] * \
                lr_multiplier

            lr[optimizer_key] = lr_schedules[optimizer_key][iteration]
            wd[optimizer_key] = wd_schedules[optimizer_key][iteration]

            # TODO
            # As we did not use layer wise lr decay, lr and wd multiplier are set to 1.0
    return lr, wd


def has_batchnorms(model):
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d,
                nn.BatchNorm3d, nn.SyncBatchNorm)
    for name, module in model.named_modules():
        if isinstance(module, bn_types):
            return True
    return False


def apply_heatmap(img_tensor):
    # Normalize the image tensor to [0, 1]
    normalized_img = (img_tensor - img_tensor.min()) / (
        img_tensor.max() - img_tensor.min()
    )
    # Apply colormap (plt.cm.hot returns an RGBA image)
    heatmap = plt.cm.hot(normalized_img.numpy())[..., :3]  # Drop alpha channel
    return heatmap


def covert_log_tensor_dict_to_np(
    imgs_to_log,
    save_dir,
    suffix,
    num_of_samples=1,
    rescale=True,
    colorizes=None,
    save_on_local=True,
):
    converted_imgs = [{} for _ in range(num_of_samples)]

    for image_idx in range(num_of_samples):
        for k in imgs_to_log:
            filename = f"{k}_{suffix}={image_idx}.png"
            path = os.path.join(save_dir, filename)

            if "heatmap" in k:
                tensor_to_plot = imgs_to_log[k][image_idx].unsqueeze(
                    0).float()

                # if len(tensor_to_plot.shape) == 2:
                #     tensor_to_plot = tensor_to_plot.unsqueeze(0)

                # interp tensor_to_plot to 256x256
                tensor_to_plot = nn.functional.interpolate(
                    tensor_to_plot.float(),
                    size=(256, 256),
                    mode="bilinear",
                    align_corners=False,
                )

                heatmapped_images = apply_heatmap(tensor_to_plot.squeeze())
                converted_imgs[image_idx][k] = Image.fromarray(
                    (heatmapped_images * 255).astype(np.uint8)
                )

                if save_on_local:
                    converted_imgs[image_idx][k].save(path)
                continue

            img = imgs_to_log[k][image_idx]  # C, H, W

            if rescale:
                img = (img + 1.0) / 2.0
            img = img * 255.0

            # c, h, w = img.shape
            # print('------ CHW', c, h, w)
            colorizer, splits = colorizes[k]
            # print(f"key {k}    {splits}, {colorizer}")
            splited_img = torch.split(img.permute(
                1, 2, 0).float(), splits, dim=-1)  # c,h,w -> h,w,c

            concat_imgs = np.concatenate([
                np.expand_dims(colorizer[i](
                    splited_img[i].numpy()), 0)
                for i in range(len(splited_img))], 0).transpose(0, 3, 1, 2)  # h, w, c -> B, c, h, w

            _ = torch.Tensor(concat_imgs)  # .unsqueeze(0)
            grid = torchvision.utils.make_grid(
                _, nrow=4)  # c,h,w

            grid = grid.permute(1, 2, 0).numpy()  # h,w,c
            # filename = "{}_gs-{:06}_e-{:06}_b-{:06}.png".format(
            #     k, global_step, current_epoch, batch_idx
            # )

            converted_imgs[image_idx][k] = Image.fromarray(
                grid.astype(np.uint8), mode="RGBA")
            if save_on_local:
                converted_imgs[image_idx][k].save(path)
    return converted_imgs


def scale_and_clip_grad(module, clip_grad=1.0):
    # Orignal implementation does not use clip
    if clip_grad > 0:
        clip_grad_norm_(module.parameters(), clip_grad)


def update_optimizer_with_clip(amp_scaler, optimizer, model, clip_grad=0):
    if amp_scaler is not None:
        if clip_grad:
            amp_scaler.unscale_(optimizer)
            scale_and_clip_grad(
                model,
                1,
                clip_grad,
            )
        amp_scaler.step(optimizer)
        amp_scaler.update()
    else:
        scale_and_clip_grad(
            model,
            1,
            clip_grad
        )
        optimizer.step()
