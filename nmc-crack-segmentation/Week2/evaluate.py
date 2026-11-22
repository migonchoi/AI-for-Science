"""Score Otsu and a trained U-Net on the test tiles and draw a side-by-side figure."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import area_error, load_split, overlay, pooled_dice
from model import load_checkpoint, predict
from otsu_baseline import otsu_predict


def comparison_figure(rows, images, masks, otsu, unet, path):
    """One row per sample (its most cracked test tile): original, expert, Otsu, U-Net."""
    picks = [rows[rows["sample"] == s]["expert_pct"].idxmax() for s in rows["sample"].unique()]
    fig, axes = plt.subplots(len(picks), 4, figsize=(20, 5 * len(picks)), squeeze=False)
    for r, i in enumerate(picks):
        panels = [
            (images[i], None, f"{rows.loc[i, 'sample']}: original"),
            (images[i], masks[i], f"Expert ({100 * masks[i].mean():.2f}%)"),
            (images[i], otsu[i], f"Otsu ({100 * otsu[i].mean():.1f}%, Dice {pooled_dice(otsu[i], masks[i]):.2f})"),
            (images[i], unet[i], f"U-Net ({100 * unet[i].mean():.2f}%, Dice {pooled_dice(unet[i], masks[i]):.2f})"),
        ]
        for ax, (image, mask, title) in zip(axes[r], panels):
            ax.imshow(image if mask is None else overlay(image, mask), cmap="gray")
            ax.set_title(title)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-csv", default="split.csv")
    parser.add_argument("--checkpoint", default="outputs/unet_n235.pt")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, mean, std = load_checkpoint(args.checkpoint, device)
    if mean is None:
        _, train_images, _ = load_split(args.data_dir, args.split_csv, "train")
        mean, std = train_images.mean() / 255, train_images.std() / 255

    rows, images, masks = load_split(args.data_dir, args.split_csv, "test")
    otsu = otsu_predict(images)
    unet = predict(model, images, mean, std, device)

    summary = pd.DataFrame({
        "method": ["Otsu", "U-Net"],
        "test_dice": [pooled_dice(otsu, masks), pooled_dice(unet, masks)],
        "area_error_pp": [area_error(otsu, masks), area_error(unet, masks)],
    })
    print(summary.round(3).to_string(index=False))

    rows["expert_pct"] = 100 * masks.mean(axis=(1, 2))
    rows["otsu_pct"] = 100 * otsu.mean(axis=(1, 2))
    rows["unet_pct"] = 100 * unet.mean(axis=(1, 2))
    rows.to_csv(out_dir / "test_results.csv", index=False)
    summary.to_csv(out_dir / "test_summary.csv", index=False)
    comparison_figure(rows, images, masks, otsu, unet, out_dir / "comparison.png")
    print(f"saved results and figure to {out_dir}/")


if __name__ == "__main__":
    main()
