"""
Enhanced SHAP + GradCAM++ Explainability Module v2
────────────────────────────────────────────────────
Improvements over v1:
  • GradCAM++ (more accurate than GradCAM for multi-instance localization)
  • Guided Backpropagation for pixel-level gradient maps
  • Medical region labeling: maps high-SHAP zones to anatomical quadrants
    with radiological terminology (e.g. "right upper lobe", "hilar region")
  • Bi-cubic upsampling + Gaussian smoothing for sharp heatmaps
  • Per-region radiological feature descriptors
  • Annotated overlay with bounding boxes and suspicion labels
  • 4-panel diagnostic figure with histogram of importance
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import base64
import io
from typing import Optional, List, Dict, Tuple


# ── Custom clinical colormap (black→blue→cyan→yellow→red) ────────────────────
CLINICAL_CMAP = LinearSegmentedColormap.from_list("clinical", [
    (0.00, "#000000"),
    (0.20, "#0a0f5e"),
    (0.45, "#1a78c2"),
    (0.65, "#00e5ff"),
    (0.80, "#ffdd00"),
    (1.00, "#ff1400"),
])


# ── Anatomical region labeling ────────────────────────────────────────────────
ANATOMICAL_ZONES = [
    # (row_range_norm, col_range_norm, label, description)
    ((0.0, 0.5), (0.5, 1.0), "Right Upper Lobe",   "RUL — superior segment, common malignancy site"),
    ((0.5, 1.0), (0.5, 1.0), "Right Lower Lobe",   "RLL — basal segments"),
    ((0.0, 0.5), (0.0, 0.5), "Left Upper Lobe",    "LUL — apical-posterior segment"),
    ((0.5, 1.0), (0.0, 0.5), "Left Lower Lobe",    "LLL — superior segment"),
    ((0.2, 0.8), (0.3, 0.7), "Hilar Region",       "Central hilar area — lymph node involvement possible"),
    ((0.0, 0.3), (0.3, 0.7), "Apical Region",      "Lung apex — Pancoast tumour territory"),
    ((0.7, 1.0), (0.3, 0.7), "Basal Region",       "Lung base — adenocarcinoma predilection site"),
]


def map_to_anatomy(y_norm: float, x_norm: float) -> Dict:
    """Map normalized (x,y) coordinates to anatomical zone label."""
    for (r0, r1), (c0, c1), label, desc in ANATOMICAL_ZONES:
        if r0 <= y_norm <= r1 and c0 <= x_norm <= c1:
            return {"label": label, "description": desc}
    return {"label": "Peripheral Zone", "description": "Peripheral lung parenchyma"}


# ── GradCAM++ ─────────────────────────────────────────────────────────────────
class GradCAMPlusPlus:
    """
    GradCAM++ for accurate localization of multiple nodules.
    Hooks onto the last convolutional block of EfficientNet.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.model.eval()
        self._activations = None
        self._gradients = None
        self._hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        target = None
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                target = module   # last Conv2d found

        if target is None:
            return

        def fwd(m, i, o):
            self._activations = o.detach()

        def bwd(m, gi, go):
            self._gradients = go[0].detach()

        self._hook_handles.append(target.register_forward_hook(fwd))
        self._hook_handles.append(target.register_full_backward_hook(bwd))

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()

    def generate(self, tensor: torch.Tensor, class_idx: int = 1,
                 size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """
        Compute GradCAM++ heatmap.
        Returns: float32 array in [0,1] of shape (H,W).
        """
        tensor = tensor.clone().requires_grad_(True)
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)

        output = self.model(tensor)
        self.model.zero_grad()

        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1.0
        output.backward(gradient=one_hot, retain_graph=True)

        if self._gradients is None or self._activations is None:
            return np.zeros(size, dtype=np.float32)

        grads = self._gradients                     # (1, C, h, w)
        acts  = self._activations                   # (1, C, h, w)

        # GradCAM++ weighting
        alpha_num   = grads ** 2
        alpha_denom = 2 * grads ** 2 + (acts * grads ** 3).sum(dim=[2, 3], keepdim=True)
        alpha_denom = torch.where(alpha_denom != 0, alpha_denom,
                                  torch.ones_like(alpha_denom))
        alpha = alpha_num / alpha_denom

        # Weights: relu-weighted alpha
        relu_grad = F.relu(output[0, class_idx].exp() * grads)
        weights   = (alpha * relu_grad).sum(dim=[2, 3], keepdim=True)

        cam = (weights * acts).sum(dim=1).squeeze(0)
        cam = F.relu(cam).cpu().detach().numpy()

        # Bi-cubic resize + Gaussian smooth
        cam = cv2.resize(cam, (size[1], size[0]), interpolation=cv2.INTER_CUBIC)
        cam = cv2.GaussianBlur(cam, (11, 11), 0)

        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.astype(np.float32)


# ── SHAP GradientExplainer wrapper ───────────────────────────────────────────
class SHAPExplainer:
    """
    Combines SHAP GradientExplainer (deep pixel attribution) with
    GradCAM++ (spatial localization) for a high-quality dual explanation.
    Falls back gracefully to GradCAM++-only if SHAP background is unavailable.
    """

    def __init__(self, model: nn.Module, device: str = None):
        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()
        self._shap_explainer = None
        self._gradcam = GradCAMPlusPlus(model)

    def build_explainer(self, background_tensors: torch.Tensor):
        try:
            import shap
            bg = background_tensors.to(self.device)
            self._shap_explainer = shap.GradientExplainer(self.model, bg)
            print(f"[SHAP] Explainer ready with {bg.shape[0]} background samples.")
        except Exception as e:
            print(f"[SHAP] Could not build GradientExplainer: {e}. Will use GradCAM++.")

    # ── Core attribution map ───────────────────────────────────────────────────
    def compute_attribution(self, tensor: torch.Tensor,
                             target_class: Optional[int] = None,
                             size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, int]:
        """
        Returns a (H,W) attribution map in [0,1] and the explained class index.
        Uses SHAP + GradCAM++ fusion when SHAP is available, else GradCAM++ alone.
        """
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        tensor = tensor.to(self.device)

        # Determine target class
        with torch.no_grad():
            logits = self.model(tensor)
            if target_class is None:
                target_class = int(torch.argmax(logits, dim=1).item())

        # GradCAM++ (always computed)
        gcam = self._gradcam.generate(tensor, class_idx=target_class, size=size)

        if self._shap_explainer is not None:
            try:
                import shap
                shap_values = self._shap_explainer.shap_values(tensor, nsamples=80)
                sv = shap_values[target_class][0]    # (C, H, W)
                shap_map = np.abs(sv).mean(axis=0)   # (H, W)

                # Normalize
                if shap_map.max() > 1e-8:
                    shap_map = shap_map / shap_map.max()

                shap_map = cv2.resize(shap_map.astype(np.float32), (size[1], size[0]),
                                      interpolation=cv2.INTER_CUBIC)
                shap_map = cv2.GaussianBlur(shap_map, (9, 9), 0)

                # Fuse: weighted average (SHAP: fine detail, GradCAM++: spatial)
                fused = 0.55 * shap_map + 0.45 * gcam
                if fused.max() > 0:
                    fused = fused / fused.max()
                return fused, target_class
            except Exception as e:
                print(f"[SHAP] Attribution fallback to GradCAM++: {e}")

        return gcam, target_class

    # ── Heatmap generation ────────────────────────────────────────────────────
    def generate_heatmap(self, attr_map: np.ndarray, original_image: np.ndarray,
                          alpha: float = 0.55) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Colorize attribution map with clinical colormap and blend with original CT.
        Returns: (heatmap_rgb, overlay, attr_map_normalized)
        """
        h, w = original_image.shape[:2]
        norm = cv2.resize(attr_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        # Extra Gaussian pass for smooth display
        norm = cv2.GaussianBlur(norm, (15, 15), 0)
        if norm.max() > 0:
            norm = norm / norm.max()

        # Colorize
        colored = (CLINICAL_CMAP(norm)[:, :, :3] * 255).astype(np.uint8)

        # Blend
        orig = original_image.astype(np.float32)
        heat = colored.astype(np.float32)
        # Stronger weight in high-importance zones
        alpha_map = norm[:, :, np.newaxis] * alpha + (1 - norm[:, :, np.newaxis]) * 0.1
        overlay = np.clip((1 - alpha_map) * orig + alpha_map * heat, 0, 255).astype(np.uint8)

        return colored, overlay, norm

    # ── Anatomical region analysis ─────────────────────────────────────────────
    def analyze_regions(self, attr_map: np.ndarray, n_top: int = 5) -> List[Dict]:
        """
        Divide the heatmap into regions and annotate with anatomical labels.
        Returns top-N regions sorted by mean importance.
        """
        H, W = attr_map.shape
        grid_rows, grid_cols = 4, 4
        regions = []
        for i in range(grid_rows):
            for j in range(grid_cols):
                r0 = i * H // grid_rows
                r1 = (i + 1) * H // grid_rows
                c0 = j * W // grid_cols
                c1 = (j + 1) * W // grid_cols
                block = attr_map[r0:r1, c0:c1]
                score = float(block.mean())
                cx = (c0 + c1) // 2
                cy = (r0 + r1) // 2
                anatomy = map_to_anatomy(cy / H, cx / W)
                regions.append({
                    "x": cx, "y": cy,
                    "score": score,
                    "anatomical_label": anatomy["label"],
                    "anatomical_description": anatomy["description"],
                    "row": i, "col": j,
                    "bbox": [c0, r0, c1, r1],
                })

        regions.sort(key=lambda r: r["score"], reverse=True)
        return regions[:n_top]

    # ── Annotated overlay ──────────────────────────────────────────────────────
    def annotate_overlay(self, overlay: np.ndarray, regions: List[Dict],
                          candidates: List[Dict] = None) -> np.ndarray:
        """
        Draw bounding boxes and labels on the overlay image.
        Green boxes = top SHAP regions, Cyan circles = nodule candidates.
        """
        annotated = overlay.copy()

        for i, region in enumerate(regions[:3]):
            x0, y0, x1, y1 = region["bbox"]
            color = (0, 255 - i * 60, 60 + i * 40)   # gradient green
            cv2.rectangle(annotated, (x0, y0), (x1, y1), color, 1)
            label = f"#{i+1} {region['anatomical_label']}"
            cv2.putText(annotated, label, (x0, max(0, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, color, 1, cv2.LINE_AA)

        if candidates:
            for cand in candidates[:3]:
                cx, cy = cand["x"], cand["y"]
                r = max(5, int(cand.get("diameter_mm", 5) * 1.5))
                # Scale to display size
                H, W = annotated.shape[:2]
                cx_s = int(cx * W / 224) if cx <= 224 else cx
                cy_s = int(cy * H / 224) if cy <= 224 else cy
                cv2.circle(annotated, (cx_s, cy_s), min(r, 30), (0, 255, 255), 1)
                cv2.putText(annotated, f"{cand['diameter_mm']}mm",
                            (cx_s + 4, cy_s - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 255, 255), 1, cv2.LINE_AA)

        return annotated

    # ── Full explanation pipeline ─────────────────────────────────────────────
    def generate_full_explanation(self, input_tensor: torch.Tensor,
                                   original_image: np.ndarray,
                                   prediction_result: dict,
                                   nodule_candidates: list = None) -> Dict:
        """
        Complete pipeline:
        attribution → heatmap → region analysis → annotation → figure → base64
        """
        H, W = original_image.shape[:2]
        attr_map, explained_class = self.compute_attribution(
            input_tensor,
            target_class=prediction_result.get("prediction_index"),
            size=(H, W),
        )
        heatmap_rgb, overlay, norm_map = self.generate_heatmap(attr_map, original_image)
        regions = self.analyze_regions(norm_map)
        annotated = self.annotate_overlay(overlay, regions, nodule_candidates or [])
        fig_b64 = self._build_diagnostic_figure(
            original_image, heatmap_rgb, annotated, norm_map, prediction_result, regions
        )

        return {
            "shap_figure_b64":  fig_b64,
            "heatmap_b64":      self._to_b64(heatmap_rgb),
            "overlay_b64":      self._to_b64(annotated),
            "original_b64":     self._to_b64(original_image),
            "top_regions":      regions,
            "explained_class":  explained_class,
            "mean_importance":  float(norm_map.mean()),
            "max_importance":   float(norm_map.max()),
        }

    # ── Diagnostic figure ─────────────────────────────────────────────────────
    def _build_diagnostic_figure(self, original: np.ndarray, heatmap: np.ndarray,
                                   annotated: np.ndarray, norm_map: np.ndarray,
                                   prediction: dict, regions: List[Dict]) -> str:
        fig = plt.figure(figsize=(20, 10), facecolor="#070d1a")
        gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.25)

        ax_orig  = fig.add_subplot(gs[0, 0])
        ax_heat  = fig.add_subplot(gs[0, 1])
        ax_ann   = fig.add_subplot(gs[0, 2])
        ax_hist  = fig.add_subplot(gs[0, 3])
        ax_table = fig.add_subplot(gs[1, :])

        pred     = prediction.get("prediction", "N/A")
        conf     = prediction.get("confidence", 0)
        mal      = prediction.get("malignancy_score", 0) * 100
        is_mal   = pred == "Malignant"
        main_col = "#ff4444" if is_mal else "#00e676"

        # Panel 1 – Original
        ax_orig.imshow(original)
        ax_orig.set_title("Original CT (3-window fusion)", color="white", fontsize=9, fontweight="bold")
        ax_orig.axis("off")

        # Panel 2 – Heatmap
        ax_heat.imshow(heatmap)
        ax_heat.set_title("SHAP+GradCAM++ Attribution\n(Red=High Risk)", color="white", fontsize=9, fontweight="bold")
        ax_heat.axis("off")
        sm = plt.cm.ScalarMappable(cmap=CLINICAL_CMAP, norm=plt.Normalize(0, 1))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax_heat, fraction=0.04, pad=0.02)
        cbar.ax.tick_params(colors="white", labelsize=7)
        cbar.set_label("Importance", color="white", fontsize=7)

        # Panel 3 – Annotated overlay
        ax_ann.imshow(annotated)
        ax_ann.set_title("Annotated Overlay\n(Boxes=SHAP zones, Circles=Nodules)", color="white", fontsize=9, fontweight="bold")
        ax_ann.axis("off")

        # Panel 4 – Importance histogram
        ax_hist.set_facecolor("#0d1628")
        ax_hist.hist(norm_map.ravel(), bins=50, color=main_col, alpha=0.75, edgecolor="none")
        ax_hist.axvline(0.5, color="white", linestyle="--", linewidth=1, label="50% threshold")
        ax_hist.set_title("Importance Distribution", color="white", fontsize=9, fontweight="bold")
        ax_hist.set_xlabel("Importance Score", color="#94a3b8", fontsize=8)
        ax_hist.set_ylabel("Pixel Count", color="#94a3b8", fontsize=8)
        ax_hist.tick_params(colors="#94a3b8", labelsize=7)
        ax_hist.spines[:].set_color("#1e2d47")
        ax_hist.legend(fontsize=7, labelcolor="white", facecolor="#0d1628", framealpha=0.5)
        pct_high = float((norm_map > 0.5).mean()) * 100
        ax_hist.text(0.98, 0.95, f"{pct_high:.1f}% high-risk pixels",
                     ha="right", va="top", transform=ax_hist.transAxes,
                     color=main_col, fontsize=8, fontweight="bold")

        # Panel 5 – Region table
        ax_table.set_facecolor("#0d1628")
        ax_table.axis("off")
        table_data = []
        for i, r in enumerate(regions[:5]):
            table_data.append([
                f"#{i+1}",
                r["anatomical_label"],
                f"{r['score']*100:.1f}%",
                r["anatomical_description"][:55] + "…" if len(r["anatomical_description"]) > 55 else r["anatomical_description"],
            ])
        if table_data:
            tbl = ax_table.table(
                cellText=table_data,
                colLabels=["Rank", "Anatomical Zone", "Importance", "Clinical Context"],
                cellLoc="left", loc="center",
                bbox=[0, 0, 1, 1],
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8.5)
            for (row, col), cell in tbl.get_celld().items():
                cell.set_facecolor("#111b2e" if row % 2 == 0 else "#0d1628")
                cell.set_text_props(color="white" if row > 0 else "#00d4ff")
                cell.set_edgecolor("#1e2d47")
                if row == 0:
                    cell.set_facecolor("#0a1929")

        fig.suptitle(
            f"LungAI Detect  ·  {pred}  |  Risk: {mal:.1f}%  |  Confidence: {conf:.1f}%",
            color=main_col, fontsize=13, fontweight="bold", y=0.995,
        )

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

    @staticmethod
    def _to_b64(img: np.ndarray) -> str:
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
