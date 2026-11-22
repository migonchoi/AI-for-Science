"""Split the tiles by position in their source panorama.

Neighbouring tiles overlap by half (32 tiles per row, 512 px stride), so a random
split would leak test pixels into training. Each panorama is split by column:
train 0-17, val 19-22, test 24-31. Columns 18 and 23 overlap two sets and are dropped.
"""

import argparse
from pathlib import Path

import pandas as pd

from common import load_mask

SAMPLES = ["initial", "cycled_aged", "calendar_aged"]
TILES_PER_ROW = 32


def split_of(col):
    if col <= 17:
        return "train"
    if col in (18, 23):
        return "buffer"
    if col <= 22:
        return "val"
    return "test"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data", help="folder that contains annotated_tiles/")
    parser.add_argument("--out", default="split.csv")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    rows = []
    for sample in SAMPLES:
        image_dir = data_dir / "annotated_tiles" / "assisted" / sample / "images"
        for i, image_path in enumerate(sorted(image_dir.glob("*.png"))):
            mask_path = image_path.parent.parent / "masks" / f"{image_path.stem}_mask.tif"
            col = i % TILES_PER_ROW
            rows.append({
                "image": image_path.relative_to(data_dir).as_posix(),
                "mask": mask_path.relative_to(data_dir).as_posix(),
                "sample": sample,
                "grid_row": i // TILES_PER_ROW,
                "grid_col": col,
                "split": split_of(col),
                "crack_pct": round(100 * load_mask(mask_path).mean(), 4),
            })

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
