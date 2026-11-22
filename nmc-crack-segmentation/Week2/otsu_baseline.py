"""Baseline: mark every pixel darker than the image's Otsu threshold as crack."""

import argparse

import numpy as np
from skimage.filters import threshold_otsu

from common import area_error, load_split, pooled_dice


def otsu_predict(images):
    return np.stack([image < threshold_otsu(image) for image in images])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-csv", default="split.csv")
    args = parser.parse_args()

    _, images, masks = load_split(args.data_dir, args.split_csv, "test")
    pred = otsu_predict(images)
    print(f"Otsu on {len(images)} test images | Dice {pooled_dice(pred, masks):.3f} "
          f"| area error {area_error(pred, masks):.2f} pp | marked {100 * pred.mean():.1f}%")


if __name__ == "__main__":
    main()
