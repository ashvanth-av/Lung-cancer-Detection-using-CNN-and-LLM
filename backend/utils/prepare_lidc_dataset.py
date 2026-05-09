"""
LIDC-IDRI Dataset Preparation Script
Downloads and processes the LIDC-IDRI dataset into benign/malignant PNG patches.

Usage:
    python utils/prepare_lidc_dataset.py --lidc_dir /path/to/LIDC-IDRI --output_dir ./data/processed

Requirements:
    pip install pylidc SimpleITK
"""

import os
import argparse
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import random
import shutil


def hu_window(img: np.ndarray, win_min: float = -1200, win_max: float = 600) -> np.ndarray:
    img = np.clip(img, win_min, win_max)
    img = (img - win_min) / (win_max - win_min)
    return (img * 255).astype(np.uint8)


def extract_nodule_patch(volume: np.ndarray, centroid: tuple,
                          patch_size: int = 64) -> np.ndarray:
    """Extract a 2D patch around a nodule centroid from a 3D volume."""
    z, y, x = [int(c) for c in centroid]
    z = max(0, min(z, volume.shape[0] - 1))
    h, w = volume.shape[1], volume.shape[2]
    half = patch_size // 2

    y_start = max(0, y - half)
    y_end   = min(h, y + half)
    x_start = max(0, x - half)
    x_end   = min(w, x + half)

    patch = volume[z, y_start:y_end, x_start:x_end]
    if patch.shape[0] == 0 or patch.shape[1] == 0:
        return None
    return cv2.resize(patch, (patch_size, patch_size))


def process_lidc_dataset(lidc_dir: str, output_dir: str,
                          patch_size: int = 64, malignancy_threshold: int = 3):
    """
    Process LIDC-IDRI dataset.

    Nodule malignancy is rated 1-5 by radiologists:
    - 1-2: Definitely/likely benign → label 0
    - 4-5: Definitely/likely malignant → label 1
    - 3: Ambiguous → skip
    """
    try:
        import pylidc as pl
        import SimpleITK as sitk
    except ImportError:
        print("ERROR: Install pylidc and SimpleITK:\n  pip install pylidc SimpleITK")
        return

    # Configure pylidc
    pl.utils.CONSENSUS_LEVEL = 0.5

    for split in ["train", "val", "test"]:
        for cls in ["benign", "malignant"]:
            os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)

    print(f"[LIDC] Scanning {lidc_dir} ...")
    scans = pl.query(pl.Scan).all()
    print(f"[LIDC] Found {len(scans)} scans")

    benign_patches = []
    malignant_patches = []

    for scan in tqdm(scans, desc="Processing scans"):
        try:
            vol = scan.to_volume()  # (Z, Y, X) in HU
            nodules = scan.cluster_annotations()

            for nodule_anns in nodules:
                if not nodule_anns:
                    continue

                # Consensus malignancy rating
                mal_ratings = [ann.malignancy for ann in nodule_anns if ann.malignancy]
                if not mal_ratings:
                    continue
                avg_mal = np.mean(mal_ratings)

                if avg_mal <= 2.0:
                    label = "benign"
                elif avg_mal >= 4.0:
                    label = "malignant"
                else:
                    continue  # Skip ambiguous

                # Centroid from consensus
                centroids = [ann.centroid for ann in nodule_anns]
                centroid = np.mean(centroids, axis=0)  # (z, y, x)

                patch = extract_nodule_patch(vol, centroid, patch_size)
                if patch is None:
                    continue

                patch_hu = hu_window(patch)
                patch_rgb = np.stack([patch_hu] * 3, axis=-1)

                if label == "benign":
                    benign_patches.append(patch_rgb)
                else:
                    malignant_patches.append(patch_rgb)

        except Exception as e:
            continue

    print(f"\n[LIDC] Extracted: {len(benign_patches)} benign, {len(malignant_patches)} malignant patches")

    # Split and save
    random.seed(42)
    random.shuffle(benign_patches)
    random.shuffle(malignant_patches)

    for patches, cls_name in [(benign_patches, "benign"), (malignant_patches, "malignant")]:
        n = len(patches)
        n_train = int(n * 0.70)
        n_val   = int(n * 0.15)
        splits = {
            "train": patches[:n_train],
            "val":   patches[n_train:n_train + n_val],
            "test":  patches[n_train + n_val:],
        }
        for split_name, split_patches in splits.items():
            for i, patch in enumerate(split_patches):
                save_path = os.path.join(output_dir, split_name, cls_name, f"{cls_name}_{i:05d}.png")
                cv2.imwrite(save_path, cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))

    print(f"[LIDC] Dataset saved to {output_dir}")
    _print_split_stats(output_dir)


def _print_split_stats(output_dir: str):
    for split in ["train", "val", "test"]:
        benign_count    = len(list(Path(os.path.join(output_dir, split, "benign")).glob("*.png")))
        malignant_count = len(list(Path(os.path.join(output_dir, split, "malignant")).glob("*.png")))
        print(f"  {split:5s}: benign={benign_count:4d}, malignant={malignant_count:4d}")


def generate_demo_dataset(output_dir: str, n_samples: int = 200):
    """
    Generate a small synthetic demo dataset for testing without LIDC access.
    Creates random noise images with simple patterns.
    """
    print(f"[Demo] Generating {n_samples} synthetic samples...")
    random.seed(42)
    np.random.seed(42)

    for split, ratio in [("train", 0.7), ("val", 0.15), ("test", 0.15)]:
        n = max(10, int(n_samples * ratio))
        for cls_name, label in [("benign", 0), ("malignant", 1)]:
            out_dir = os.path.join(output_dir, split, cls_name)
            os.makedirs(out_dir, exist_ok=True)
            for i in range(n // 2):
                # Synthetic lung-like patch
                img = np.random.randint(30, 80, (64, 64, 3), dtype=np.uint8)
                # Add a nodule-like circle
                cx, cy = 32 + np.random.randint(-8, 8), 32 + np.random.randint(-8, 8)
                radius = 8 + (label * 4) + np.random.randint(0, 4)
                brightness = 120 + label * 60 + np.random.randint(0, 30)
                cv2.circle(img, (cx, cy), radius, (brightness, brightness, brightness), -1)
                # Add Gaussian blur
                img = cv2.GaussianBlur(img, (3, 3), 0)
                cv2.imwrite(os.path.join(out_dir, f"{cls_name}_{i:05d}.png"), img)

    print(f"[Demo] Synthetic dataset saved to {output_dir}")
    _print_split_stats(output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare LIDC-IDRI dataset")
    parser.add_argument("--lidc_dir",   default=None,
                        help="Path to LIDC-IDRI data (if None, generates demo dataset)")
    parser.add_argument("--output_dir", default="./data/processed")
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--demo",       action="store_true",
                        help="Generate synthetic demo dataset instead of processing LIDC")
    args = parser.parse_args()

    if args.demo or args.lidc_dir is None:
        generate_demo_dataset(args.output_dir)
    else:
        process_lidc_dataset(args.lidc_dir, args.output_dir, args.patch_size)
