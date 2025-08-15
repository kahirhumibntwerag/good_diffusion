import os
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
import torch
from PIL import Image


class RandomDataset(Dataset):
    def __init__(
        self,
        resolution,
        channels,
        input_dtype=torch.float32,
        transform=transforms.Compose([]),
        **kwargs,
    ):
        # TODO Add degradation
        # ! Note Add degradation

        self.resolution = resolution
        self.channels = channels
        self.input_dtype = input_dtype
        self._length = 50000
        self.transform = transform

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        example = {
            "image": torch.randn(self.channels, self.resolution, self.resolution).to(
                self.input_dtype
            ),
        }

        return example
