# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import torch
from torchvision import transforms


logger = logging.getLogger("good_diffusion")

precesions_dict = {
    "fp32": torch.float32,
    "fp64": torch.float64,
    "bf16": torch.bfloat16,
    "half": torch.half,
    "float": torch.float,
    "double": torch.double,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "int": torch.int,
    "long": torch.long,
}


class DataAugmentation(object):
    def __init__(
        self,
        input_type=torch.float,
        image_size=256,
        flip_p=0.0,
        rotate_degree=0.0,
        mean=127.5,
        std=1.0,
    ):
        self.dtype = input_type
        self.image_size = image_size
        self.flip_p = flip_p
        self.rotate_degree = rotate_degree
        self.mean = mean
        self.std = std

        logger.info("###################################")
        logger.info("Using data augmentation parameters:")
        logger.info(f"image_size: {self.image_size}")
        logger.info(f"flip_p: {self.flip_p}")
        logger.info(f"mean: {self.mean} and std: {self.std}")
        logger.info("###################################")

        self.resize_images = transforms.Resize(
            (self.image_size, self.image_size))

        # self.geometric_augmentation_local = transforms.Compose(
        #     [
        #         transforms.RandomHorizontalFlip(p=self.flip_p),
        #         transforms.RandomVerticalFlip(p=self.flip_p),
        #         transforms.RandomRotation(
        #             degrees=self.rotate_degree, expand=False, center=None, fill=0
        #         ),
        #     ]
        # )
        # normalization
        self.normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    def __call__(self, image):
        output = {}
        image = self.resize_images(image)
        # Todo: Check if geometric augmentation is needed
        # image = self.geometric_augmentation_global(image)
        image = self.normalize(image).to(self.dtype)

        return {"image": image}
