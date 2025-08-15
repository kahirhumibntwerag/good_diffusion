import sunpy.map
import PIL.Image
import numpy as np
from sunpy.visualization.colormaps import cm as sunpy_cm
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from astropy.visualization import (
    AsymmetricPercentileInterval,
    HistEqStretch,
    ImageNormalize,
    SqrtStretch,
    LogStretch,
)

import argparse


class Colorizer:
    def __init__(self, cmap='sdoaia193'):
        self.cmap = cmap

    def __call__(self, data):
        return colorize_data_from_numpy(data, cmap=self.cmap)


def colorize_data(data, cmap=sunpy_cm.sdoaia193):
    # n=ImageNormalize(vmin=0, vmax=5e3, stretch=SqrtStretch())
    n = ImageNormalize(stretch=LogStretch(10), vmin=20, vmax=2500, clip=False)

    if cmap.name == "SDO AIA 193.0 Angstrom":
        mapper = cm.ScalarMappable(norm=n, cmap=cmap)
    else:
        mapper = cm.ScalarMappable(cmap=cmap)
    rgba = mapper.to_rgba(data)
    return rgba


def colorize_data_from_numpy(data, cmap="sdoaia193"):
    # d: h x w x C
    if len(data.shape) == 3:
        d = data[:, :, 0]
    else:
        d = data
    if cmap == 'sdoaia193':
        Z = np.exp(d / 255 * 10.248578071594238)
    else:
        Z = d
    return colorize_data(Z, cmap=getattr(sunpy_cm, cmap))*255


if __name__ == "__main__":
    colormaps = [str(x) for x in sunpy_cm.cmlist.keys()]
    parser = argparse.ArgumentParser(
        prog="colorizer.py",
        description="colorizes png files that were created with our scripts",
    )

    # parser.add_argument('--colormap', choices=colormaps, default="sdoaia171" )
    parser.add_argument("--colormap", choices=colormaps, default="sdoaia193")
    parser.add_argument(
        "files", metavar="file", type=str, nargs="+", help="files to colorize"
    )

    args = parser.parse_args()

    for infile in args.files:
        if infile.endswith("_color.png"):
            continue
        print("colorizing", infile)
        d = PIL.Image.open(
            infile,
        )
        d = np.array(d)
        Z = np.exp(d / 255 * 10.248578071594238)
        outfile = infile[:-4] + "_color.png"
        plt.imsave(outfile, colorize_data(
            Z, cmap=getattr(sunpy_cm, args.colormap)))

    # find /p/home/jusers/wang55/juwels/sunganboost/copyed_data/00038/ -maxdepth 1 -type f -iname "*.png" -exec python colorize.py {} \;
