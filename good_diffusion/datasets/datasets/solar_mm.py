import os
import numpy as np
import PIL
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch


class SolarMM(Dataset):
    def __init__(self, dataset_root, dataset_split, transform=None, input_dtype=torch.float32, seq_len=1, **kwargs):
        # TODO Add degradation
        # ! Note Add degradation
        self.dataset_split_txt = dataset_split
        self.data_root = dataset_root

        with open(self.dataset_split_txt, "r") as f:
            image_paths = f.read().splitlines()
        image_paths = [_.split(',') for _ in image_paths]

        # max seq_len
        self._length = len(image_paths) - seq_len + 1
        # chunk to seq_len

        self.seq_len = seq_len

        self.image_paths = [os.path.join(
            self.data_root, _[0]) for _ in image_paths]
        self.cond_paths = [os.path.join(self.data_root, _[1])
                           for _ in image_paths]

        self.transform = transform
        self.input_dtype = input_dtype

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        # example = dict((k, self.labels[k][i]) for k in self.labels)

        example = {
            'img_path': self.image_paths[i],
            'cond_path': self.cond_paths[i],
            'img_rel_path': self.image_paths[i].split('/')[-1],
            'cond_rel_path': self.cond_paths[i].split('/')[-1]
        }

        # example["image"] = []
        # example["cond"] = []

        img = Image.open(self.image_paths[i])
        img = self.transform(img)["image"].to(self.input_dtype)

        cond = Image.open(self.cond_paths[i])
        cond = self.transform(cond)["image"].to(self.input_dtype)

        example["image"] = torch.cat([img, cond], dim=0)
        return example
