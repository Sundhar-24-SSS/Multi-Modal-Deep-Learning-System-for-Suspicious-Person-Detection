import cv2
import numpy as np
from typing import Optional, Tuple
from config import (
    CONFIG, KP_NOSE, KP_L_EYE, KP_L_SHLDR,
    KP_L_ANKLE, KP_R_ANKLE, KP_L_KNEE, KP_R_KNEE
)

class HeightEstimator:
    """
    M3 — Reference-based height estimation calibrated against WTMD (220 cm).
    Hierarchical head fallback: nose -> eye -> shoulder.
    Feet fallback: ankle -> knee + 40px offset.
    """

    def __init__(self, ref_height_cm: float = 220.0):
        self.ref_height_cm = ref_height_cm
        self.pixels_per_cm: Optional[float] = None

    def calibrate_from_points(self, y_top: int, y_bottom: int):
        px = abs(y_bottom - y_top)
        if px > 10:
            self.pixels_per_cm = px / self.ref_height_cm
            print(f"[M3] Calibrated: {px}px = {self.ref_height_cm}cm -> {self.pixels_per_cm:.4f} px/cm")

    def _get_head_feet(self, kps, confs) -> Tuple[Optional[float], Optional[float]]:
        t = CONFIG["height_conf_thr"]
        def vis(i): return i < len(confs) and float(confs[i]) > t
        def ky(i):  return float(kps[i][1])

        head_y = None
        if vis(KP_NOSE):      head_y = ky(KP_NOSE)    - 25
        elif vis(KP_L_EYE):   head_y = ky(KP_L_EYE)   - 25
        elif vis(KP_L_SHLDR): head_y = ky(KP_L_SHLDR) - 45

        feet_y = None
        ankles = [i for i in [KP_L_ANKLE, KP_R_ANKLE] if vis(i)]
        if ankles:
            feet_y = max(ky(i) for i in ankles)
        else:
            knees = [i for i in [KP_L_KNEE, KP_R_KNEE] if vis(i)]
            if knees:
                feet_y = max(ky(i) for i in knees) + 40

        return head_y, feet_y

    def estimate(self, kps, confs) -> Optional[float]:
        if self.pixels_per_cm is None or kps is None or confs is None:
            return None
        head_y, feet_y = self._get_head_feet(kps, confs)
        if head_y is None or feet_y is None:
            return None
        return abs(feet_y - head_y) / self.pixels_per_cm