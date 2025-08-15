import numpy as np


class AutoColorizer:
    # convert grayscale to RGB
    # if input is already RGB, do nothing
    # !!!!! assume input is [0, 255]
    def __call__(self, data):
        if len(data.shape) == 2:
            data = np.stack([data] * 3, axis=2)
        if len(data.shape) == 3 and data.shape[2] > 3:
            data = data[:, :, :3]
        if len(data.shape) == 3 and data.shape[2] == 1:
            data = np.repeat(data, 3, axis=2)

        # convert RGB to RGBA
        data = np.concatenate(
            [data, np.ones(data.shape[:2] + (1,))*255], axis=2)
        return data
