from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from model import build_fpn, build_unet


DEFECT_TYPES = ["defect_a", "defect_b", "defect_c", "defect_d"]
THRESHOLDS = {
    "defect_a": 0.35,
    "defect_b": 0.35,
    "defect_c": 0.40,
    "defect_d": 0.45,
}
MIN_SIZES = {
    "defect_a": 15,
    "defect_b": 15,
    "defect_c": 60,
    "defect_d": 100,
}
MODEL_HEIGHT = 128
MODEL_WIDTH = 800
ENSEMBLE_FPN_WEIGHT = 0.65
ENSEMBLE_UNET_WEIGHT = 0.35


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Same connected-component filtering logic used in the notebook."""
    if min_size <= 1 or int(mask.sum()) == 0:
        return mask.astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    for component_id in range(1, count):
        if stats[component_id, cv2.CC_STAT_AREA] >= min_size:
            cleaned[labels == component_id] = 1
    return cleaned


class DefectPredictor:
    def __init__(self, weights_dir: str = "weights"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = Path(weights_dir)

        unet_path = weights / "best_pretrained_unet.pth"
        fpn_path = weights / "best_additional_fpn.pth"
        missing = [str(p) for p in (unet_path, fpn_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "Required checkpoint(s) not found: " + ", ".join(missing)
            )

        self.unet = build_unet().to(self.device)
        self.fpn = build_fpn().to(self.device)

        # Checkpoints are state_dict files saved by torch.save(model.state_dict(), ...).
        self.unet.load_state_dict(
            torch.load(unet_path, map_location=self.device, weights_only=True)
        )
        self.fpn.load_state_dict(
            torch.load(fpn_path, map_location=self.device, weights_only=True)
        )
        self.unet.eval()
        self.fpn.eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image):
        if image is None:
            raise ValueError("Please upload an image.")

        gray = np.asarray(image.convert("L"))
        original_h, original_w = gray.shape

        # Match the notebook: grayscale, resize to 128 x 800, scale to [0, 1].
        resized = cv2.resize(
            gray, (MODEL_WIDTH, MODEL_HEIGHT), interpolation=cv2.INTER_LINEAR
        )
        base = torch.from_numpy(resized.copy()).float()[None, None] / 255.0

        # Four-way TTA: original, horizontal, vertical, horizontal + vertical.
        hflip = torch.flip(base, dims=[3])
        vflip = torch.flip(base, dims=[2])
        hvflip = torch.flip(base, dims=[2, 3])
        batch = torch.cat([base, hflip, vflip, hvflip], dim=0).to(self.device)

        # Keep inference in float32 for broad CPU/GPU compatibility.
        p_unet = torch.sigmoid(self.unet(batch))
        p_fpn = torch.sigmoid(self.fpn(batch))
        predictions = (
            ENSEMBLE_FPN_WEIGHT * p_fpn + ENSEMBLE_UNET_WEIGHT * p_unet
        ).float().cpu().numpy()

        # Undo each flip before averaging probabilities.
        p0 = predictions[0]
        ph = np.flip(predictions[1], axis=2)
        pv = np.flip(predictions[2], axis=1)
        phv = np.flip(predictions[3], axis=(1, 2))
        probabilities = (p0 + ph + pv + phv) / 4.0

        # Build class masks at model resolution, then resize masks to input size.
        masks_original_size = []
        counts = {}
        for index, defect in enumerate(DEFECT_TYPES):
            binary = (probabilities[index] > THRESHOLDS[defect]).astype(np.uint8)
            binary = remove_small_components(binary, MIN_SIZES[defect])
            if binary.shape != (original_h, original_w):
                binary = cv2.resize(
                    binary,
                    (original_w, original_h),
                    interpolation=cv2.INTER_NEAREST,
                )
            masks_original_size.append(binary)
            counts[defect] = int(binary.sum())

        return gray, masks_original_size, counts
