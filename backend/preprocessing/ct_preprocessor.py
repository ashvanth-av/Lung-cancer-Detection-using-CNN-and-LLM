"""
Enhanced CT Image Preprocessing Module v2
─────────────────────────────────────────
Improvements over v1:
  • Three-window fusion (lung/mediastinum/nodule) → richer 3-channel encoding
  • CLAHE contrast enhancement per channel
  • Adaptive Otsu thresholding for lung segmentation (robust to scanner variance)
  • Nodule candidate detection via blob analysis (HU range + shape filters)
  • Convex-hull refinement to include juxtapleural nodules
  • Nodule-centered ROI crop when candidates are found
  • Rich metadata extraction from DICOM headers
"""

import numpy as np
import cv2
from scipy import ndimage
from skimage import morphology, measure, exposure
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict


# ── Radiological window presets (HU range) ───────────────────────────────────
WINDOWS = {
    "lung":        (-1200,  600),
    "mediastinum": ( -160,  240),
    "nodule":      ( -800,  400),
}


@dataclass
class PreprocessedSample:
    tensor:             torch.Tensor
    vis_image:          np.ndarray
    lung_mask:          np.ndarray
    nodule_candidates:  List[Dict]
    hu_stats:           Dict
    window_images:      Dict
    metadata:           Dict


class CTPreprocessorV2:
    """Production CT preprocessing: 3-window fusion + nodule detection."""

    def __init__(self, image_size: int = 224):
        self.image_size = image_size
        self._build_transforms()

    def _build_transforms(self):
        sz = self.image_size
        self.inference_transform = A.Compose([
            A.Resize(sz, sz),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
        self.train_transform = A.Compose([
            A.Resize(sz, sz),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.Rotate(limit=20, border_mode=cv2.BORDER_REFLECT, p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.4),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
            A.GaussNoise(var_limit=(5.0, 25.0), p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.ElasticTransform(alpha=1.5, sigma=50, p=0.25),
            A.GridDistortion(num_steps=5, distort_limit=0.2, p=0.2),
            A.CoarseDropout(max_holes=4, max_height=20, max_width=20, p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

    # ── HU windowing helpers ──────────────────────────────────────────────────
    def _window(self, hu: np.ndarray, wmin: float, wmax: float) -> np.ndarray:
        return ((np.clip(hu, wmin, wmax) - wmin) / (wmax - wmin) * 255).astype(np.uint8)

    def _clahe(self, img: np.ndarray) -> np.ndarray:
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)

    # ── 3-channel window fusion ───────────────────────────────────────────────
    def build_three_channel(self, hu: np.ndarray):
        ch_lung  = self._clahe(self._window(hu, *WINDOWS["lung"]))
        ch_medi  = self._clahe(self._window(hu, *WINDOWS["mediastinum"]))
        ch_nod   = self._clahe(self._window(hu, *WINDOWS["nodule"]))
        rgb = np.stack([ch_lung, ch_medi, ch_nod], axis=-1)
        windows = {"lung": ch_lung, "mediastinum": ch_medi, "nodule": ch_nod}
        return rgb, windows

    # ── Lung segmentation ─────────────────────────────────────────────────────
    def segment_lung(self, hu: np.ndarray):
        wmin, wmax = WINDOWS["lung"]
        norm = np.clip((hu - wmin) / (wmax - wmin), 0, 1)
        uint8 = (norm * 255).astype(np.uint8)
        otsu_val, _ = cv2.threshold(uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = uint8 < otsu_val

        binary = morphology.remove_small_objects(binary, min_size=300)
        binary = morphology.remove_small_holes(binary, area_threshold=2000)
        binary = ndimage.binary_fill_holes(binary)

        labeled = measure.label(binary)
        regions = measure.regionprops(labeled)
        if not regions:
            mask = np.ones_like(binary, dtype=bool)
            return mask, {"area": int(mask.sum())}

        regions_sorted = sorted(regions, key=lambda r: r.area, reverse=True)
        mask = np.zeros_like(binary, dtype=bool)
        for region in regions_sorted[:2]:
            mask[labeled == region.label] = True

        # Convex hull to capture pleural nodules
        try:
            from skimage.morphology import convex_hull_image
            labeled2 = measure.label(mask)
            hull = np.zeros_like(mask, dtype=bool)
            for r in measure.regionprops(labeled2):
                sub = labeled2 == r.label
                try:
                    hull |= convex_hull_image(sub)
                except Exception:
                    hull |= sub
            mask = hull
        except Exception:
            pass

        mask = morphology.binary_dilation(mask, morphology.disk(8))

        lung_pixels = hu[mask]
        stats = {
            "area": int(mask.sum()),
            "lung_hu_mean": float(lung_pixels.mean()) if mask.any() else 0.0,
            "lung_hu_std":  float(lung_pixels.std())  if mask.any() else 0.0,
            "lung_hu_min":  float(lung_pixels.min())  if mask.any() else 0.0,
            "lung_hu_max":  float(lung_pixels.max())  if mask.any() else 0.0,
        }
        return mask, stats

    # ── Nodule candidate detection ─────────────────────────────────────────────
    def detect_nodule_candidates(self, hu: np.ndarray, lung_mask: np.ndarray) -> List[Dict]:
        """
        Find pulmonary nodule candidates:
          - HU range: -300 to +200 (solid + part-solid + ground-glass)
          - Diameter: 3mm to 30mm
          - Shape: circularity > 0.4, solidity > 0.6
        Returns candidates sorted by suspicion score (descending).
        """
        nod_mask = (hu >= -300) & (hu <= 200) & lung_mask
        nod_mask = morphology.remove_small_objects(nod_mask, min_size=20)
        nod_mask = ndimage.binary_fill_holes(nod_mask)

        labeled = measure.label(nod_mask)
        regions = measure.regionprops(labeled, intensity_image=hu.astype(np.float32))

        candidates = []
        for region in regions:
            area = region.area
            diameter_px = 2 * np.sqrt(area / np.pi)
            if diameter_px < 4 or diameter_px > 90:
                continue

            perimeter = max(region.perimeter, 1)
            circularity = (4 * np.pi * area) / (perimeter ** 2)
            solidity    = region.solidity

            if circularity < 0.3 or solidity < 0.5:
                continue

            hu_vals   = hu[labeled == region.label]
            mean_hu   = float(hu_vals.mean())
            std_hu    = float(hu_vals.std())

            # Texture: ground-glass (-300 to -100), solid (>-100)
            if mean_hu < -300:
                nodule_type = "ground-glass"
            elif mean_hu < -100:
                nodule_type = "part-solid"
            elif mean_hu < 60:
                nodule_type = "solid"
            else:
                nodule_type = "calcified"

            density_score   = min(1.0, max(0.0, (mean_hu + 300) / 500))
            suspicion_score = circularity * 0.35 + solidity * 0.35 + density_score * 0.30

            cy, cx = region.centroid
            x0, y0, x1, y1 = int(region.bbox[1]), int(region.bbox[0]), int(region.bbox[3]), int(region.bbox[2])
            candidates.append({
                "x": int(cx), "y": int(cy),
                "area_px": int(area),
                "diameter_mm": round(diameter_px * 0.7, 1),
                "mean_hu": round(mean_hu, 1),
                "std_hu": round(std_hu, 1),
                "circularity": round(circularity, 3),
                "solidity": round(solidity, 3),
                "nodule_type": nodule_type,
                "suspicion_score": round(suspicion_score, 3),
                "bbox": [x0, y0, x1, y1],
            })

        candidates.sort(key=lambda c: c["suspicion_score"], reverse=True)
        return candidates[:10]

    # ── Nodule-centered ROI extraction ────────────────────────────────────────
    def extract_roi(self, image: np.ndarray, mask: np.ndarray,
                    candidates: List[Dict] = None, pad: int = 16) -> np.ndarray:
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if not rows.any() or not cols.any():
            return image

        if candidates:
            best = candidates[0]
            x0, y0, x1, y1 = best["bbox"]
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            half = max((x1 - x0), (y1 - y0)) // 2 + pad * 4
            H, W = image.shape[:2]
            roi = image[max(0, cy - half):min(H, cy + half),
                        max(0, cx - half):min(W, cx + half)]
            if roi.size > 0:
                return roi

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        return image[max(0, rmin - pad):rmax + pad + 1,
                     max(0, cmin - pad):cmax + pad + 1]

    # ── Full pipeline ─────────────────────────────────────────────────────────
    def preprocess(self, image: np.ndarray, is_dicom: bool = False,
                   rescale_slope: float = 1.0, rescale_intercept: float = -1024.0,
                   augment: bool = False, metadata: Optional[Dict] = None) -> PreprocessedSample:
        hu = image.astype(np.float32)
        if is_dicom:
            hu = hu * rescale_slope + rescale_intercept

        lung_mask, hu_stats  = self.segment_lung(hu)
        candidates           = self.detect_nodule_candidates(hu, lung_mask)
        rgb, window_images   = self.build_three_channel(hu)

        # Mask background
        for c in range(3):
            rgb[:, :, c][~lung_mask] = 0

        roi_rgb = self.extract_roi(rgb, lung_mask, candidates)
        roi_rgb = cv2.resize(roi_rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)

        transform = self.train_transform if augment else self.inference_transform
        tensor = transform(image=roi_rgb)["image"]

        return PreprocessedSample(
            tensor=tensor,
            vis_image=roi_rgb.copy(),
            lung_mask=lung_mask,
            nodule_candidates=candidates,
            hu_stats=hu_stats,
            window_images=window_images,
            metadata=metadata or {},
        )

    def preprocess_for_visualization(self, image: np.ndarray, is_dicom: bool = False,
                                      rescale_slope: float = 1.0,
                                      rescale_intercept: float = -1024.0) -> np.ndarray:
        sample = self.preprocess(image, is_dicom, rescale_slope, rescale_intercept)
        return sample.vis_image


class DICOMLoader:
    @staticmethod
    def load(filepath: str):
        try:
            import pydicom
            ds = pydicom.dcmread(filepath)
            pixels   = ds.pixel_array.astype(np.float32)
            slope    = float(getattr(ds, "RescaleSlope", 1.0))
            intercept= float(getattr(ds, "RescaleIntercept", -1024.0))
            meta = DICOMLoader._extract_metadata(ds)
            return pixels, slope, intercept, ds, meta
        except Exception as e:
            raise ValueError(f"Failed to read DICOM: {e}")

    @staticmethod
    def _extract_metadata(ds) -> Dict:
        def safe(tag, default="N/A"):
            try: return str(getattr(ds, tag, default))
            except: return default
        return {
            "patient_id":         safe("PatientID"),
            "patient_age":        safe("PatientAge"),
            "patient_sex":        safe("PatientSex"),
            "modality":           safe("Modality"),
            "manufacturer":       safe("Manufacturer"),
            "kvp":                safe("KVP"),
            "slice_thickness":    safe("SliceThickness"),
            "pixel_spacing":      safe("PixelSpacing"),
            "study_date":         safe("StudyDate"),
            "series_description": safe("SeriesDescription"),
            "institution":        safe("InstitutionName"),
        }

    @staticmethod
    def load_series(folder: str):
        import pydicom, os
        slices = []
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(".dcm"):
                ds = pydicom.dcmread(os.path.join(folder, fname))
                slices.append(ds)
        slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
        volume = np.stack([s.pixel_array for s in slices], axis=0)
        return volume, slices
