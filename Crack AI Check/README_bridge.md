# Crack AI Check

**Check a crack detection AI on your own bridge photos before you trust it.**

Crack AI Check compares the crack masks an AI produced with an inspector's crack labels, photo by photo. Instead of one average score, it follows each labeled crack along its center line and reports how much of the crack the AI found, whether it reached the crack tips, whether it misses cracks in one direction, and whether it breaks cracks into pieces. Everything runs in the browser; no file leaves your computer.

Live demo: [claude.ai/artifact/Ly3T8Zq43Jrq6jPEkpPbd4](https://claude.ai/artifact/Ly3T8Zq43Jrq6jPEkpPbd4)

> This is a demo built during a 100-day AI for Science fellowship. It checks an AI against your labels. It does not rate the condition of a bridge.

## Why

- The US has about 624,000 public road bridges, and each must generally be inspected at least every 24 months under the National Bridge Inspection Standards.
- Drones now take tens of thousands of photos of a single bridge, more than engineers can review by hand, so agencies buy crack detection AI from vendors.
- Vendors and papers usually report one average score, such as "90% accurate", measured on photos they chose.

One average score does not show whether the AI works on **your** photos, or whether it fails where inspectors care most. Cracks grow from their tips, so an AI that stops short of the tips will under-report crack growth between inspections.

| | Usual evaluation | Crack AI Check |
| --- | --- | --- |
| What it looks at | How many pixels overlap, as one number | Each crack, followed along its center line |
| What it tells you | How right the AI is on average | How much of each crack it follows, whether it reaches the crack tips, whether it misses one direction, whether it breaks cracks into pieces |
| Whose photos | Photos the vendor or the paper chose | Your photos and your labels |
| Example result | "Dice 0.55" | "Finds half of each crack, but reaches only 1 in 4 crack tips" |

**Hypothesis we are testing:** bridge owners and inspection firms that buy crack detection AI want to check it on their own photos before they trust the vendor's accuracy claim. If this is useful to you, or not, please open an issue and tell us why.

## How it works

1. **Upload** your photos, your inspector's crack labels, and the AI's output masks (one or two models).
2. **Compare.** The page matches files by name and compares them in your browser.
3. **Review** a verdict, a score card for each model, and an error map for every photo, worst first.

On the error map, green is crack the AI found, orange is crack it missed, blue is marked by mistake, and circles mark crack tips (green if reached, orange if missed).

### Input format

- Photos: any image format the browser can open.
- Labels and AI masks: images of the same size as the photo, white for crack, black for background.
- Files are matched by name: `pier_01.jpg` ↔ `pier_01.png`. Suffixes such as `_mask`, `_label`, `_gt`, `_pred` are ignored.

## Results on a public crack AI

We tested a public deep learning crack model, [ishaan1402/crack-seg](https://huggingface.co/ishaan1402/crack-seg) (U-Net for drone bridge imagery, Apache-2.0), on real bridge inspection photos from SegCODEBRIM. The model was never trained on these photos, which is the situation a buyer faces with a vendor's model.

Results on the 16 photos built into the demo:

| Metric | U-Net v3 (newest) | U-Net v2 (older, narrow) |
| --- | --- | --- |
| Agreement (F1, 3 px tolerance) | 0.55 | 0.43 |
| Crack length found | 54% | 31% |
| False alarms among marked pixels | 43% | 32% |
| Crack tips reached | 27% (13 of 48) | 10% (5 of 48) |
| Gaps per crack | 1.3 | 1.3 |
| Length found: horizontal / vertical / diagonal | 45% / 57% / 56% | 27% / 33% / 32% |

- Both versions miss crack tips far more often than the rest of the crack.
- The newer version finds more of each crack, but also marks more rebar edges and joints as cracks.
- Both miss faint hairline cracks on stained concrete.
- On all 36 photos (see Data), the newest version reaches F1 0.58 and the older version 0.46, the same pattern.

## Data

| Count | Photos |
| --- | --- |
| 441 | SegCODEBRIM bridge photos with hand-drawn crack labels |
| 414 | After removing photos with almost no crack (0.4% of pixels or less) |
| 36 | One photo per original image; the model was run on all 36 |
| 16 of the 36 | Built into the demo |
| The other 20 | In the downloadable sample set |

There is no training or validation split: we did not train or tune the model, so every photo is a test photo.

**Selection.** Crack pixel share was computed on the original masks, and photos at or below 0.4% were removed. The remaining list (sorted by file name) was shuffled with Python `random.seed(3)`, and photos were taken in that order so that no two share an original image number (the second field of the file name, for example `0000043` in `strymonas_0000043_3000_2532`). The 36 photos were sorted by name, shuffled with `random.seed(11)`, and split into the first 16 (demo) and the other 20 (sample set). The full list is in `data/photo_list.csv`.

**Preprocessing.** Photos were resized so the long side is 1000 pixels (Lanczos) and saved as JPEG (quality 85). Masks were resized the same way (bilinear) and binarized at a value above 100 of 255.

## Model run

- Checkpoints: `unet_v3.pth` and `unet_narrow_v2.pth` from [ishaan1402/crack-seg](https://huggingface.co/ishaan1402/crack-seg), loaded with `load_unet_checkpoint` from [github.com/Ishaan1402/crack-seg](https://github.com/Ishaan1402/crack-seg), with no fine-tuning.
- Input normalized with ImageNet mean and standard deviation.
- Inference on 448 × 448 tiles with a 224-pixel step (50% overlap), blended with Gaussian weights (σ = 448 / 6), sigmoid, threshold 0.5, no test-time augmentation.
- Run on Google Colab (CPU, about 5 minutes per checkpoint for 36 photos) with `notebooks/run_public_crack_model.ipynb`.

## Metrics

All metrics are computed in the page's JavaScript. Counts are pooled over all photos before dividing.

| Metric | Definition |
| --- | --- |
| Center line | Labels are thinned to a one-pixel center line (Zhang–Suen); branches of 12 pixels or less from an end to a junction are pruned twice |
| Crack length found | Center line pixels with an AI pixel within 3 pixels, divided by all center line pixels |
| False alarms | AI pixels more than 3 pixels from any labeled crack, divided by all AI pixels |
| Agreement (F1) | 2PR / (P + R), with R = crack length found and P = 1 − false alarm share |
| Crack tips reached | Center line end points with an AI pixel within 5 pixels; end points within 4 pixels of the photo edge are left out, since the crack may continue outside the frame |
| Direction | Orientation of the center line in an 11 × 11 window: horizontal under 30°, vertical over 60°, diagonal in between |
| Gaps per crack | Stretches of 8 or more missed center line pixels, divided by the number of labeled cracks (center line pieces of 20 pixels or more) |
| Width | Twice the distance from the center line to the crack edge. With a pixel size (mm per pixel), widths are sorted into the AASHTO classes for reinforced concrete: under 0.012 in (0.3 mm), 0.012 to 0.05 in, over 0.05 in (1.3 mm) |

Distances use a two-pass chamfer transform (1 and √2). The 3-pixel tolerance keeps small offsets in hand-drawn labels from being counted as errors. When the labels are drawn with one brush width, as in SegCODEBRIM, the page detects it and skips the width analysis.

## Try it yourself

1. Open the [live demo](https://claude.ai/artifact/Ly3T8Zq43Jrq6jPEkpPbd4), or open `index.html` from this repository in a browser.
2. Select **Load sample** to see the 16 built-in photos, or **Use my own files**.
3. To try the upload flow, unzip `sample-data/bridge-crack-sample.zip` and select `photos/`, `labels/`, `unet_v3/` (Model A) and `unet_v2_narrow/` (Model B).

To check your own AI, export its masks with the same file names as your photos and upload them as Model A.

## Reproduce from scratch

1. Download `SegCODEBRIM.zip` (about 917 MB) from [Zenodo 10071534](https://zenodo.org/records/10071534) and unzip it.
2. Pick the 36 photos in `data/photo_list.csv` (or apply the selection rules above) and resize them as described.
3. Open `notebooks/run_public_crack_model.ipynb` in Colab, upload a zip of the 36 resized photos in the first cell, and run all cells. It downloads `public_model_masks.zip`.
4. Upload the photos, labels and masks to Crack AI Check. The 16 demo photos give the numbers in the results table above.

## Repository layout

```
index.html                              Crack AI Check page (open in a browser)
sample.js                               16 built-in photos, labels and model masks
notebooks/run_public_crack_model.ipynb  runs the public U-Net on the photos
sample-data/bridge-crack-sample.zip     20 photos, labels and masks for the upload flow
data/photo_list.csv                     the 36 photos and their split
```

## Limitations

- Only one public model (two versions) was tested; no commercial product yet.
- SegCODEBRIM labels use one brush width and have no pixel size, so the width and AASHTO features cannot be shown on this data.
- Tips come from the label's center line, so a crack drawn in two pieces creates false tips. Short branches are pruned, but not perfectly.
- Where a crack sits on the structure (bearing, mid-span) and how it grows over time need location data and repeated photos, which this demo does not use.
- You need to draw your own labels; the page has no labeling tool.

## Earlier experiment

Before moving to bridge photos, we checked the metric design on the DeepCrack test set (237 close-up concrete and pavement photos, 544 × 384) with two simple filters: a black top-hat line filter (disk radius 8, threshold 50, objects under 150 pixels removed) and a dark-pixel threshold (below the smaller of Otsu and mean − 2 × standard deviation, objects under 30 pixels removed). Strict pixel Dice was 0.35 and 0.78. The filter settings were chosen on the same photos, so these numbers only served to test the method.

## Credits and licenses

- Photos and labels: SegCODEBRIM. Jaziri, A., Mundt, M., Fernandez Rodriguez, A., Ramesh, V., "Designing a Hybrid Neural System to Learn Real-world Crack Segmentation from Fractal-based Simulation", WACV 2024. [Zenodo 10071534](https://zenodo.org/records/10071534), MIT License. Built on the CODEBRIM dataset.
- Model: [ishaan1402/crack-seg](https://huggingface.co/ishaan1402/crack-seg), Apache-2.0.
- Earlier experiment: DeepCrack, Liu, Y. et al., Neurocomputing 338 (2019) 139–153, [github.com/yhlleo/DeepCrack](https://github.com/yhlleo/DeepCrack).
- Bridge facts: Congressional Research Service, *Highway Bridges: Conditions, Funding Programs, and Issues for Congress* (R47194); AASHTO *Manual for Bridge Element Inspection* crack width classes as summarized by the New Jersey Turnpike Authority.
