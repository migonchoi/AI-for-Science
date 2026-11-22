# Crack segmentation in NMC cathode SEM images

How many expert-marked images does a model need to find cracks in battery cathode particles?
This repository compares a brightness rule (Otsu) with a U-Net on cross-section SEM images of NMC cathodes.

## Results so far (week 2)

96 test tiles that no model saw during training.

| Method | Training images | Test Dice | Crack area error (pp) |
| --- | --- | --- | --- |
| Otsu threshold | 0 | 0.023 | 37.8 |
| U-Net (ResNet34 encoder, ImageNet weights) | 235 | 0.561 | 0.32 |

- Otsu marks every dark pixel, including the gaps between particles (about 40% of each image).
- U-Net marks mainly the thin cracks inside particles.
- For reference, two expert labelings of the same 79 tiles agree at Dice 0.43.

**Dice** is computed over all test pixels together (0 = no overlap with the expert, 1 = identical).
**Crack area error** is the mean absolute difference in crack area per image, in percentage points.

## Data

[NMC crack segmentation data](https://doi.org/10.6084/m9.figshare.32975921) from RWTH Aachen (CC BY 4.0),
accompanying Tegetmeyer-Kleine et al., [arXiv:2608.27162](https://arxiv.org/abs/2608.27162).

Download `data.zip`, unzip it, and place `annotated_tiles/` under `data/`:

```
data/annotated_tiles/assisted/{initial,cycled_aged,calendar_aged}/{images,masks}/
```

Only the 403 expert-corrected tiles (`assisted/`) are used. The three crack classes are merged into one.

## Split

Tiles are cut from three panoramas, 32 per row with 50% overlap, so a random split would leak test pixels into training.
`make_split.py` splits each panorama by column instead:

| Set | Columns | Tiles |
| --- | --- | --- |
| train | 0–17 | 235 |
| val | 19–22 | 48 |
| test | 24–31 | 96 |
| dropped | 18, 23 | 24 |

## Usage

```bash
pip install -r requirements.txt

python make_split.py                 # writes split.csv
python otsu_baseline.py              # Otsu scores on the test set
python train_unet.py                 # trains on all 235 tiles, about 15 min on a T4 GPU
python evaluate.py                   # scores, per-tile results and comparison.png in outputs/
```

Train on fewer images (week 3):

```bash
python train_unet.py --n-train 5
python train_unet.py --n-train 20
python evaluate.py --checkpoint outputs/unet_n20.pt
```

`--n-train` picks tiles that do not overlap each other. Smaller sets get more crops per epoch,
so every run takes a similar number of training steps.

## Training setup

- U-Net with an ImageNet-pretrained ResNet34 encoder ([segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)), one input channel
- Random 512 px crops, flips and 90° rotations
- Loss: binary cross-entropy + Dice, Adam (lr 3e-4), batch 8, 25 epochs
- The checkpoint with the best validation Dice is kept; prediction threshold 0.5

## Limitations

One material, one microscope setup and one lab's labels. The model over-marks tiles with few cracks
and under-marks heavily cracked tiles (expert 2.8% vs model 1.9% on the six tiles above 2%).
