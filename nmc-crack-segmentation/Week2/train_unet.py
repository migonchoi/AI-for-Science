"""Train a U-Net (ImageNet-pretrained ResNet34 encoder) on expert-marked SEM tiles.

Each epoch draws random 512 px crops with flips and 90 degree rotations.
The checkpoint with the best validation Dice is kept.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from common import load_split, pooled_dice
from model import build_model, predict, to_tensor


class RandomCrops(Dataset):
    def __init__(self, images, masks, mean, std, crop=512, repeats=4):
        self.images, self.masks = images, masks
        self.mean, self.std = mean, std
        self.crop, self.repeats = crop, repeats

    def __len__(self):
        return len(self.images) * self.repeats

    def __getitem__(self, i):
        i %= len(self.images)
        c = self.crop
        h, w = self.images.shape[1:]
        y, x = np.random.randint(0, h - c + 1), np.random.randint(0, w - c + 1)
        image, mask = self.images[i, y:y + c, x:x + c], self.masks[i, y:y + c, x:x + c]
        if np.random.rand() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if np.random.rand() < 0.5:
            image, mask = image[::-1], mask[::-1]
        k = np.random.randint(4)
        image, mask = np.rot90(image, k), np.rot90(mask, k)
        x_t = to_tensor(image[None], self.mean, self.std)[0]
        y_t = torch.from_numpy(np.ascontiguousarray(mask)).float()[None]
        return x_t, y_t


def pick_subset(rows, n, seed):
    """Pick n training tiles that do not overlap each other (even row and column)."""
    candidates = rows.index[(rows["grid_row"] % 2 == 0) & (rows["grid_col"] % 2 == 0)]
    if n > len(candidates):
        raise ValueError(f"only {len(candidates)} non-overlapping tiles available")
    return np.sort(np.random.default_rng(seed).choice(candidates, size=n, replace=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-csv", default="split.csv")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--n-train", type=int, default=None, help="train on N non-overlapping tiles (default: all)")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows, train_images, train_masks = load_split(args.data_dir, args.split_csv, "train")
    _, val_images, val_masks = load_split(args.data_dir, args.split_csv, "val")
    if args.n_train:
        keep = pick_subset(train_rows, args.n_train, args.seed)
        train_images, train_masks = train_images[keep], train_masks[keep]
    mean, std = float(train_images.mean() / 255), float(train_images.std() / 255)
    print(f"device {device} | train {len(train_images)} | val {len(val_images)}")

    # Fewer images get more crops per epoch, so every run sees a similar number of steps.
    repeats = max(4, round(4 * 235 / len(train_images)))
    loader = DataLoader(RandomCrops(train_images, train_masks, mean, std, repeats=repeats),
                        batch_size=args.batch_size, shuffle=True, drop_last=True)

    model = build_model().to(device)
    bce = nn.BCEWithLogitsLoss()
    dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    name = f"unet_n{len(train_images)}"
    history, best = [], -1.0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = bce(logits, y) + dice_loss(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        val_dice = pooled_dice(predict(model, val_images, mean, std, device), val_masks)
        history.append({"epoch": epoch, "train_loss": np.mean(losses), "val_dice": val_dice})
        if val_dice > best:
            best = val_dice
            torch.save({"state_dict": model.state_dict(), "encoder": "resnet34", "mean": mean, "std": std,
                        "n_train": len(train_images), "epoch": epoch, "val_dice": val_dice},
                       out_dir / f"{name}.pt")
        print(f"epoch {epoch:2d} | loss {np.mean(losses):.3f} | val Dice {val_dice:.3f} | {time.time() - start:.0f}s")

    pd.DataFrame(history).to_csv(out_dir / f"{name}_history.csv", index=False)
    print(f"best val Dice {best:.3f} -> {out_dir / f'{name}.pt'}")


if __name__ == "__main__":
    main()
