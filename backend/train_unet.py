"""
MED-HOLO 3D — U-Net training script
=====================================
Produces unet_weights.pth, which main.py auto-loads on startup (see the
try/except block near the top of main.py). Delete or move that file to
fall back to plain Otsu thresholding at any time — the swap is safe and
non-breaking either way.

TWO TRAINING MODES
-------------------
1. WEAK SUPERVISION (default — use this if you have no labeled masks yet):
       python train_unet.py --data-dir ./uploads --weak-supervision

   Pseudo-labels are generated from each unlabeled image using Otsu
   thresholding + morphological cleanup (see make_pseudo_label()) — the
   same classical technique main.py already uses, just cleaned up before
   being treated as a training target. This is a real, established
   technique (self-training / pseudo-labeling with a classical-CV
   teacher), and it is honest to describe it that way in a viva: the
   U-Net does NOT learn from expert ground truth here, it learns to
   reproduce a CLEANED-UP, more consistent, more noise-robust version of
   what Otsu already does — plus whatever shape/texture prior it picks
   up from seeing many images. It will typically generalize better and
   denoise better than raw per-image Otsu, but it is not clinically
   validated. main.py's /api/segment response already labels this
   honestly as "trained_unet (weakly-supervised, see train_unet.py)".

2. SUPERVISED (use this once you have real labeled masks — e.g. after
   downloading a public dataset like BTCV or TotalSegmentator, see the
   note at the bottom of this file):
       python train_unet.py --data-dir ./data/images --masks-dir ./data/masks

   Expects matching filenames in the two directories (image.png <->
   image.png, same name). For multi-organ / multi-class datasets, masks
   should be single-channel PNGs where pixel value = class index
   (0 = background, 1..N = organ classes), and you should pass
   --out-channels N+1.

USAGE EXAMPLES
--------------
  # Bootstrap from whatever scan images you already have on disk, no labels:
  python train_unet.py --data-dir ./uploads --weak-supervision --epochs 40

  # Later, with a real labeled dataset, binary bone segmentation:
  python train_unet.py --data-dir ./btcv/images --masks-dir ./btcv/masks_bone --epochs 60

  # Multi-organ (e.g. 5 classes: background + 4 organs):
  python train_unet.py --data-dir ./btcv/images --masks-dir ./btcv/masks_multi \\
      --out-channels 5 --epochs 80
"""

import argparse
import glob
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_closing, binary_opening, label as cc_label
from skimage.filters import threshold_otsu
from torch.utils.data import DataLoader, Dataset

from unet_model import UNet

IMG_SIZE = 256


# ---------------------------------------------------------------------------
# Weak-supervision pseudo-labels
# ---------------------------------------------------------------------------
def make_pseudo_label(gray: np.ndarray, min_component_size: int = 40) -> np.ndarray:
    """
    Otsu threshold + morphological cleanup, used as a training TARGET when
    no real labels exist. The cleanup (opening to remove speckle noise,
    closing to fill small holes, keeping only components above a minimum
    size) removes a lot of the per-pixel noise that raw Otsu produces —
    that cleaned-up consistency is what the U-Net actually learns to
    reproduce, which is why it can end up more robust than calling Otsu
    fresh on every new image at inference time.
    """
    thresh = threshold_otsu(gray)
    mask = gray > thresh

    mask = binary_opening(mask, iterations=1)
    mask = binary_closing(mask, iterations=2)

    labeled, n = cc_label(mask)
    if n > 0:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0  # background
        keep = sizes >= min_component_size
        mask = keep[labeled]

    return mask.astype(np.uint8)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class SegmentationDataset(Dataset):
    """
    Loads grayscale images and either (a) real masks from --masks-dir, or
    (b) generates weak-supervision pseudo-labels on the fly.

    Applies light augmentation (random flip, random rotation in 90-degree
    steps, random brightness/contrast jitter) — cheap, dependency-free
    augmentations that meaningfully help a U-Net generalize on small
    medical-imaging datasets, which are almost always small.
    """

    def __init__(self, image_paths, masks_dir=None, out_channels=1, augment=True):
        self.image_paths = image_paths
        self.masks_dir = masks_dir
        self.out_channels = out_channels
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def _load_gray(self, path):
        img = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE))
        return np.array(img).astype(np.float32)

    def _load_mask(self, image_path, gray):
        if self.masks_dir is not None:
            name = os.path.basename(image_path)
            mask_path = os.path.join(self.masks_dir, name)
            if not os.path.exists(mask_path):
                raise FileNotFoundError(
                    f"No matching mask for {image_path} — expected {mask_path}. "
                    "Image and mask filenames must match exactly."
                )
            mask_img = Image.open(mask_path).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
            mask = np.array(mask_img)
            if self.out_channels == 1:
                mask = (mask > 0).astype(np.float32)
            return mask
        else:
            return make_pseudo_label(gray).astype(np.float32)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        gray = self._load_gray(path)
        mask = self._load_mask(path, gray)

        if self.augment:
            if random.random() < 0.5:
                gray = np.fliplr(gray).copy()
                mask = np.fliplr(mask).copy()
            if random.random() < 0.5:
                gray = np.flipud(gray).copy()
                mask = np.flipud(mask).copy()
            k = random.choice([0, 1, 2, 3])
            if k:
                gray = np.rot90(gray, k).copy()
                mask = np.rot90(mask, k).copy()
            if random.random() < 0.4:
                # brightness/contrast jitter — image only, not the mask
                alpha = random.uniform(0.85, 1.15)  # contrast
                beta = random.uniform(-15, 15)       # brightness
                gray = np.clip(gray * alpha + beta, 0, 255)

        gray_t = torch.from_numpy(gray / 255.0).float().unsqueeze(0)  # (1, H, W)

        if self.out_channels == 1:
            mask_t = torch.from_numpy(mask).float().unsqueeze(0)  # (1, H, W)
        else:
            mask_t = torch.from_numpy(mask).long()  # (H, W) class indices

        return gray_t, mask_t


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def dice_loss_binary(probs, targets, eps=1e-6):
    probs = probs.view(probs.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    intersection = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def dice_score_binary(probs, targets, threshold=0.5, eps=1e-6):
    preds = (probs > threshold).float()
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean().item()


def dice_loss_multiclass(logits, targets, n_classes, eps=1e-6):
    probs = F.softmax(logits, dim=1)
    targets_onehot = F.one_hot(targets, n_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = (probs * targets_onehot).sum(dims)
    union = probs.sum(dims) + targets_onehot.sum(dims)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_unet] device: {device}")

    image_paths = sorted(
        p for p in glob.glob(os.path.join(args.data_dir, "*"))
        if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
        and "_mask" not in os.path.basename(p)  # skip mask files if data-dir has both
    )
    if len(image_paths) < 4:
        raise SystemExit(
            f"Found only {len(image_paths)} usable images in {args.data_dir}. "
            "Need at least a handful of images to train — point --data-dir at a "
            "folder of scan slices (the existing uploads/ folder works for a "
            "weak-supervision bootstrap run)."
        )

    if not args.weak_supervision and args.masks_dir is None:
        raise SystemExit(
            "No --masks-dir given and --weak-supervision not set. Either pass "
            "--weak-supervision to bootstrap from Otsu pseudo-labels, or pass "
            "--masks-dir pointing at real ground-truth masks."
        )

    random.shuffle(image_paths)
    n_val = max(1, int(len(image_paths) * 0.15))
    val_paths, train_paths = image_paths[:n_val], image_paths[n_val:]
    print(f"[train_unet] {len(train_paths)} train / {len(val_paths)} val images")

    masks_dir = None if args.weak_supervision else args.masks_dir
    train_ds = SegmentationDataset(train_paths, masks_dir, args.out_channels, augment=True)
    val_ds = SegmentationDataset(val_paths, masks_dir, args.out_channels, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = UNet(in_channels=1, out_channels=args.out_channels, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()

    best_dice = -1.0
    weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unet_weights.pth")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)

            if args.out_channels == 1:
                loss = bce(logits, masks) + dice_loss_binary(torch.sigmoid(logits), masks)
            else:
                loss = ce(logits, masks) + dice_loss_multiclass(logits, masks, args.out_channels)

            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        train_loss = running_loss / len(train_ds)

        model.eval()
        val_dice = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)
                logits = model(imgs)
                if args.out_channels == 1:
                    val_dice += dice_score_binary(torch.sigmoid(logits), masks) * imgs.size(0)
                else:
                    preds = logits.argmax(dim=1)
                    correct_fg = ((preds == masks) & (masks > 0)).float().sum()
                    total_fg = (masks > 0).float().sum() + 1e-6
                    val_dice += (correct_fg / total_fg).item() * imgs.size(0)
        val_dice /= max(1, len(val_ds))
        scheduler.step(val_dice)

        print(f"[epoch {epoch:03d}/{args.epochs}] train_loss={train_loss:.4f}  val_dice={val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), weights_path)
            print(f"           -> saved new best weights ({weights_path}, val_dice={best_dice:.4f})")

    print(f"[train_unet] done. best val_dice={best_dice:.4f}. Weights at {weights_path}")
    print("[train_unet] restart the FastAPI server — main.py auto-loads unet_weights.pth on startup.")


def build_arg_parser():
    p = argparse.ArgumentParser(description="Train the MED-HOLO 3D U-Net")
    p.add_argument("--data-dir", required=True, help="Folder of grayscale scan images")
    p.add_argument("--masks-dir", default=None, help="Folder of real ground-truth masks (same filenames as data-dir)")
    p.add_argument("--weak-supervision", action="store_true",
                    help="Bootstrap training targets from cleaned-up Otsu pseudo-labels instead of real masks")
    p.add_argument("--out-channels", type=int, default=1,
                    help="1 = binary bone segmentation. >1 = multi-class/multi-organ (mask pixel value = class id)")
    p.add_argument("--base-channels", type=int, default=32, help="U-Net width; drop to 16 for faster CPU training")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train(args)

# ---------------------------------------------------------------------------
# MULTI-ORGAN UPGRADE PATH (once you want real ground truth, not weak labels)
# ---------------------------------------------------------------------------
# Two well-known public CT datasets with real multi-organ annotations:
#
#   - BTCV (Beyond the Cranial Vault, "Multi-Atlas Labeling"): 13 abdominal
#     organs, ~30-50 labeled CT volumes. Good project-sized starting point.
#     https://www.synapse.org/Synapse:syn3193805
#
#   - TotalSegmentator: 104 anatomical structures across >1200 CT volumes,
#     much larger and more comprehensive, openly licensed.
#     https://github.com/wasserth/TotalSegmentator
#
# Both ship as 3D NIfTI volumes, not 2D PNG slices, so you'd add a small
# preprocessing step that slices each volume along the z-axis into 2D PNGs
# (image + matching label-map PNG) before pointing --data-dir/--masks-dir
# at the result. Once you have that, this same script trains a real
# multi-class model with --out-channels set to (number of organs + 1).
