import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from sklearn.cluster import KMeans
from typing import Optional, Tuple, Dict
from pathlib import Path
from config import CONFIG

class ColourDetector:
    """
    M1 — Dynamic anatomy-driven ROI polygon from MediaPipe BlazePose keypoints.
    K-Means (k=3) → dominant cluster → 865-shade Manhattan distance lookup.
    """

    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose    = self.mp_pose.Pose(
            static_image_mode=True, model_complexity=1,
            min_detection_confidence=0.5)
        self._csv_data = None
        self._load_csv()

    def _load_csv(self):
        path = CONFIG["colors_csv_path"]
        if Path(path).exists():
            cols = ["color_code","color_name","hex","R","G","B"]
            self._csv_data = pd.read_csv(path, names=cols, header=None, encoding='utf-8')
            print(f"[M1] Loaded {len(self._csv_data)} colour shades from {path}")
        else:
            print(f"[M1] colors.csv not found at {path} — colour names will be hex strings.")

    def _get_colour_name(self, R, G, B) -> str:
        if self._csv_data is None:
            return f"#{R:02X}{G:02X}{B:02X}"
        rr  = (self._csv_data["R"].astype(int) - R).abs()
        gg  = (self._csv_data["G"].astype(int) - G).abs()
        bb  = (self._csv_data["B"].astype(int) - B).abs()
        idx = (rr + gg + bb).idxmin()
        return str(self._csv_data.loc[idx, "color_name"])

    def _dominant_colour(self, crop: np.ndarray) -> Optional[Tuple[int,int,int]]:
        if crop is None or crop.shape[0] < 5 or crop.shape[1] < 5:
            return None
        pixels = crop.reshape(-1, 3)
        k   = min(CONFIG["colour_kmeans_k"], len(pixels))
        clt = KMeans(n_clusters=k, n_init='auto', random_state=0)
        clt.fit(pixels)
        dominant = clt.cluster_centers_[np.argmax(np.bincount(clt.labels_))]
        return tuple(map(int, dominant))

    @staticmethod
    def _is_ir_or_lowlight(crop_bgr: np.ndarray) -> bool:
        hsv      = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        mean_sat = float(hsv[:, :, 1].mean())
        mean_val = float(hsv[:, :, 2].mean())
        if mean_sat < CONFIG["colour_ir_saturation_thr"]:
            return True
        if mean_val < CONFIG["colour_min_brightness"]:
            return True
        return False

    @staticmethod
    def _white_balance(crop_bgr: np.ndarray) -> np.ndarray:
        b, g, r = cv2.split(crop_bgr.astype(np.float32))
        mean_b, mean_g, mean_r = b.mean(), g.mean(), r.mean()
        mean_gray = (mean_b + mean_g + mean_r) / 3.0
        eps = 1e-6
        b = np.clip(b * (mean_gray / (mean_b + eps)), 0, 255)
        g = np.clip(g * (mean_gray / (mean_g + eps)), 0, 255)
        r = np.clip(r * (mean_gray / (mean_r + eps)), 0, 255)
        return cv2.merge([b, g, r]).astype(np.uint8)

    def detect(self, person_crop_bgr: np.ndarray) -> Dict[str, str]:
        result = {"topwear": "Unknown", "bottomwear": "Unknown"}
        if person_crop_bgr is None or person_crop_bgr.size == 0:
            return result
        h, w = person_crop_bgr.shape[:2]
        rgb  = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2RGB)
        pose_result = self.pose.process(rgb)
        if not pose_result.pose_landmarks:
            return result

        lm  = pose_result.pose_landmarks.landmark
        thr = CONFIG["colour_conf_thr"]

        def lx(idx): return int(lm[idx].x * w)
        def ly(idx): return int(lm[idx].y * h)
        def vis(idx): return lm[idx].visibility > thr

        L_SH  = self.mp_pose.PoseLandmark.LEFT_SHOULDER
        R_SH  = self.mp_pose.PoseLandmark.RIGHT_SHOULDER
        L_HIP = self.mp_pose.PoseLandmark.LEFT_HIP
        R_HIP = self.mp_pose.PoseLandmark.RIGHT_HIP
        L_KN  = self.mp_pose.PoseLandmark.LEFT_KNEE
        R_KN  = self.mp_pose.PoseLandmark.RIGHT_KNEE

        if vis(L_SH) and vis(R_SH):
            top_y   = min(ly(L_SH), ly(R_SH))
            left_x  = min(lx(L_SH), lx(R_SH))
            right_x = max(lx(L_SH), lx(R_SH))
            bot_y   = max(ly(L_HIP), ly(R_HIP)) if (vis(L_HIP) and vis(R_HIP)) else h-1
            pad  = max(4, int(w * 0.05))
            crop = person_crop_bgr[
                max(0,top_y-pad):min(h,bot_y+pad),
                max(0,left_x-pad):min(w,right_x+pad)]
            if crop.size > 0 and not self._is_ir_or_lowlight(crop):
                crop = self._white_balance(crop)
                dom = self._dominant_colour(crop)
                if dom:
                    b, g, r = dom
                    result["topwear"] = self._get_colour_name(r, g, b)

        if all(vis(i) for i in [L_HIP, R_HIP, L_KN, R_KN]):
            top_y   = max(ly(L_HIP), ly(R_HIP))
            bot_y   = max(ly(L_KN),  ly(R_KN))
            left_x  = min(lx(L_HIP), lx(R_HIP))
            right_x = max(lx(L_HIP), lx(R_HIP))
            pad  = 10
            crop = person_crop_bgr[
                max(0,top_y-pad):min(h,bot_y+pad),
                max(0,left_x-pad):min(w,right_x+pad)]
            if crop.size > 0 and not self._is_ir_or_lowlight(crop):
                crop = self._white_balance(crop)
                dom = self._dominant_colour(crop)
                if dom:
                    b, g, r = dom
                    result["bottomwear"] = self._get_colour_name(r, g, b)

        return result