"""Shared helpers: loading tiles and masks, metrics, and overlays."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageSequence

CRACK_COLOR = (242, 169, 59)


def load_image(path):
    """Load a grayscale SEM tile as a (H, W) uint8 array."""
    return np.array(Image.open(path))


def load_mask(path):
    """Load a 3-page crack mask and merge all crack types into one boolean (H, W) mask."""
    pages = [np.array(page) for page in ImageSequence.Iterator(Image.open(path))]
    return (np.stack(pages) > 0).any(axis=0)


def load_split(data_dir, split_csv, name):
    """Return (rows, images, masks) for one split: 'train', 'val' or 'test'."""
    df = pd.read_csv(split_csv)
    df = df[df["split"] == name].reset_index(drop=True)
    data_dir = Path(data_dir)
    images = np.stack([load_image(data_dir / p) for p in df["image"]])
    masks = np.stack([load_mask(data_dir / p) for p in df["mask"]])
    return df, images, masks


def pooled_dice(pred, gt):
    """Dice over all pixels of all images together."""
    total = pred.sum() + gt.sum()
    return float(2 * np.logical_and(pred, gt).sum() / total) if total else 1.0


def area_error(pred, gt):
    """Mean absolute difference in crack area per image, in percentage points."""
    pred_pct = 100 * pred.mean(axis=(1, 2))
    gt_pct = 100 * gt.mean(axis=(1, 2))
    return float(np.mean(np.abs(pred_pct - gt_pct)))


def overlay(image, mask, color=CRACK_COLOR):
    """Paint mask pixels in color on top of a grayscale image."""
    rgb = np.stack([image] * 3, axis=-1).copy()
    rgb[mask] = color
    return rgb
