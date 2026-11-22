"""U-Net model, input normalisation and prediction."""

import numpy as np
import segmentation_models_pytorch as smp
import torch


def build_model(encoder="resnet34", pretrained=True):
    return smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=1,
        classes=1,
    )


def to_tensor(images, mean, std):
    """(N, H, W) uint8 -> (N, 1, H, W) normalised float tensor."""
    x = torch.from_numpy(np.ascontiguousarray(images)).float() / 255
    return ((x - mean) / std).unsqueeze(1)


@torch.no_grad()
def predict(model, images, mean, std, device, threshold=0.5, batch_size=4):
    """Return boolean crack masks for full-size images."""
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        logits = model(to_tensor(images[i:i + batch_size], mean, std).to(device))
        out.append((torch.sigmoid(logits)[:, 0] > threshold).cpu().numpy())
    return np.concatenate(out)


def load_checkpoint(path, device):
    """Load a checkpoint. Returns (model, mean, std).

    mean and std are None for a bare state_dict (as saved by the Colab notebook);
    recompute them from the training images in that case.
    """
    ckpt = torch.load(path, map_location=device)
    if "state_dict" not in ckpt:
        ckpt = {"state_dict": ckpt, "encoder": "resnet34", "mean": None, "std": None}
    model = build_model(ckpt["encoder"], pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt["mean"], ckpt["std"]
