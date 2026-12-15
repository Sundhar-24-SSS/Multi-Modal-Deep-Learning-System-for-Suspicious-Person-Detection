import math
import cv2
import numpy as np
from typing import Optional, Tuple
from config import CONFIG, ACTIVE_ZONES, FACE_KP_INDICES

class IntentScorer:
    """
    M6 Intent Scoring:
    Computes GFS (Gaze Fixation Score), Proximity to Sensitive Zones,
    Concealment, and Fused Suspicion Score.
    """

    def __init__(self, height_estimator=None):
        self.height_est = height_estimator
        self.w1 = CONFIG["w1"]
        self.w2 = CONFIG["w2"]
        self.w3 = CONFIG["w3"]
        self.threshold = CONFIG["score_threshold"]

    def compute_gfs(self, gaze_buffer) -> float:
        n = len(gaze_buffer)
        return 0.0 if n < 3 else float(sum(gaze_buffer)) / n

    def project_gaze(self, gaze_vec, head_xy, person_h) -> Tuple[int, int]:
        depth = person_h * CONFIG["projection_factor"]
        return (int(head_xy[0] + gaze_vec[0] * depth), int(head_xy[1] + gaze_vec[1] * depth))

    def zone_hit(self, pt) -> Optional[str]:
        fpt = (float(pt[0]), float(pt[1]))
        for name, poly in ACTIVE_ZONES.items():
            if cv2.pointPolygonTest(poly, fpt, False) >= 0:
                return name
        return None

    def detect_concealment(self, kp_conf) -> int:
        if kp_conf is None:
            return 1
        n = sum(1 for i in FACE_KP_INDICES if i < len(kp_conf) and float(kp_conf[i]) > 0.25)
        return 0 if n >= 3 else 1

    def nearest_zone_edge_distance_px(self, centroid) -> float:
        if not ACTIVE_ZONES:
            return 0.0
        pt = (float(centroid[0]), float(centroid[1]))
        best = None
        for poly in ACTIVE_ZONES.values():
            d = cv2.pointPolygonTest(poly, pt, True)
            edge_dist = 0.0 if d >= 0 else -d
            if best is None or edge_dist < best:
                best = edge_dist
        return best if best is not None else 0.0

    def compute_score(self, gfs: float, centroid: Tuple[int, int], bf: float) -> Tuple[float, float]:
        dist_px = self.nearest_zone_edge_distance_px(centroid)
        ppc = self.height_est.pixels_per_cm if self.height_est else None
        if ppc and ppc > 1e-6:
            dist_cm = dist_px / ppc
            prox = math.exp(-dist_cm / CONFIG["prox_decay_cm"])
        else:
            prox = math.exp(-dist_px / CONFIG["prox_decay_px"])
        score = self.w1 * gfs + self.w2 * prox + self.w3 * float(bf)
        return float(np.clip(score, 0.0, 1.0)), float(prox)
