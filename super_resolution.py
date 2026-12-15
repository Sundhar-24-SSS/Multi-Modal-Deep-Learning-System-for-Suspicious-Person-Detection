import cv2
import numpy as np
import torch
from pathlib import Path
from config import CONFIG

class SRProcessor:
    """
    M4 Swin2SR selective super-resolution / compression artifact removal.
    Operates on Y channel (luminance) in YCrCb color space.
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self._enabled = CONFIG["sr_enabled"]
        if self._enabled:
            self._load()

    def _load(self):
        path = CONFIG["sr_model_path"]
        if not Path(path).exists():
            print(f"[M4] SR weights not found at '{path}'. SR disabled.")
            self._enabled = False
            return
        try:
            from enhancement.swin2sr_model import Swin2SR
            self.model = Swin2SR(
                img_size=126, patch_size=1, in_chans=1, embed_dim=180,
                depths=(6, 6, 6, 6, 6, 6), num_heads=(6, 6, 6, 6, 6, 6),
                window_size=7, mlp_ratio=2.0, qkv_bias=True, upscale=1,
                img_range=1.0, upsampler='', resi_connection='1conv'
            ).to(self.device)

            state = torch.load(path, map_location=self.device, weights_only=True)
            if "params_ema" in state: state = state["params_ema"]
            elif "params" in state: state = state["params"]
            elif "state_dict" in state: state = state["state_dict"]

            cleaned = {k.replace('module.', ''): v for k, v in state.items()}
            self.model.load_state_dict(cleaned, strict=True)
            self.model.eval()
            print(f"[M4] Swin2SR loaded successfully from {path}")
        except Exception as e:
            print(f"[M4] SR load failed: {e} — SR disabled.")
            self._enabled = False

    @torch.no_grad()
    def enhance(self, patch_bgr: np.ndarray) -> np.ndarray:
        if not self._enabled or self.model is None or patch_bgr is None or patch_bgr.size == 0:
            return patch_bgr
        h, w = patch_bgr.shape[:2]
        if h < CONFIG["sr_min_patch"] or w < CONFIG["sr_min_patch"]:
            return patch_bgr
        try:
            target = CONFIG["sr_patch_resize"]
            if h > target or w > target:
                scale = target / max(h, w)
                rh, rw = max(8, int(h * scale)), max(8, int(w * scale))
                work = cv2.resize(patch_bgr, (rw, rh), interpolation=cv2.INTER_AREA)
            else:
                work, rh, rw = patch_bgr, h, w

            ycrcb = cv2.cvtColor(work, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)
            y_norm = y.astype(np.float32) / 255.0
            t = torch.from_numpy(y_norm).unsqueeze(0).unsqueeze(0).to(self.device)

            out = self.model(t).squeeze().clamp(0, 1).cpu().numpy()
            out_y = (out * 255.0).astype(np.uint8)
            if out_y.shape[:2] != (rh, rw):
                out_y = cv2.resize(out_y, (rw, rh), interpolation=cv2.INTER_CUBIC)

            enhanced = cv2.cvtColor(cv2.merge([out_y, cr, cb]), cv2.COLOR_YCrCb2BGR)
            if (rh, rw) != (h, w):
                enhanced = cv2.resize(enhanced, (w, h), interpolation=cv2.INTER_CUBIC)
            return enhanced
        except Exception:
            return patch_bgr
