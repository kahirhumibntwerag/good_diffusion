import os
import numpy as np
import PIL
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import re
import torch


class SolarBase(Dataset):
    def __init__(self, dataset_root, dataset_split, transform=None, input_dtype=torch.float32, seq_len=1, **kwargs):
        # TODO Add degradation
        # ! Note Add degradation
        self.dataset_split_txt = dataset_split
        self.data_root = dataset_root

        with open(self.dataset_split_txt, "r") as f:
            self.image_paths = f.read().splitlines()

        self.transform = transform
        self.input_dtype = input_dtype
        self.seq_len = seq_len
        # self._length = len(self.image_paths)
        self._length = len(self.image_paths) - seq_len + 1

        self.relative_file_path = [l for l in self.image_paths]
        self.file_path = [os.path.join(self.data_root, l)
                          for l in self.image_paths]

        if 'timestamps' in kwargs:
            with open(kwargs['timestamps'], "r") as f:
                timestamps = f.read().splitlines()

            # /p/project/sunganboost/data/Raw/SDO/AIA/193/2011/01/aia_lev1_193a_2011_01_02t04_00_07_84z_image_lev1.fits
            pattern = r"aia_lev1_\d+a_(\d{4})_(\d{2})_(\d{2})t(\d{2})_(\d{2})"
            for line_i in range(len(timestamps)):
                line = timestamps[line_i].split('/')[-1]
                # aia_lev1_193a_2011_01_02t04_00_07_84z_image_lev1.fits
                # use regex to extract the year, month, day, hour, minute
                match = re.search(pattern, line)
                if match:
                    year, month, day, hour, minute = match.groups()
                    timestamps[line_i] = (int(year), int(
                        month), int(day), int(hour), int(minute))
                else:
                    raise ValueError(f"Could not parse timestamp from {line}")

            self.timestamps = timestamps
        else:
            self.timestamps = None

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        # image = Image.open(example["file_path_"])
        # TODO FLAG: Modified code

        example = {
            "file_path_": self.file_path[i],
            "relative_file_path": self.relative_file_path[i]
        }

        if self.timestamps is not None:
            index = int(example['file_path_'].split('/')[-1][3:-4])
            example['timestamp'] = torch.Tensor(
                self.timestamps[index]).to(self.input_dtype)

        # example["image"] = self.transform(image)["image"].to(self.input_dtype)
        example["image"] = []
        for seq_i in range(self.seq_len):
            image = Image.open(self.file_path[i + seq_i])
            example["image"].append(self.transform(
                image)["image"].to(self.input_dtype))

        return example
