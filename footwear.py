import torch
import torch.nn as nn
import json
from torchvision import models, transforms
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, List
from config import CONFIG

class ShoeDetector:
    """
    M5 — ResNet-18 footwear brand classifier.
    Classes: ADIDAS, NEW_BALANCE, NIKE, PUMA, REEBOK
    """

    _transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model  = None
        self.labels: List[str] = list(CONFIG["shoe_brands"])
        self._load()

    def _load(self):
        json_path = CONFIG["shoe_json_path"]
        if Path(json_path).exists():
            with open(json_path) as f:
                idx2label = json.load(f)
            self.labels = [idx2label[str(i)] for i in range(len(idx2label))]
            CONFIG["shoe_brands"] = list(self.labels)
            print(f"[M5] Shoe brands: {self.labels}")
        n = len(self.labels)
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(512, n)
        path = CONFIG["shoe_model_path"]
        if Path(path).exists():
            try:
                state = torch.load(path, map_location=self.device, weights_only=True)
                try:
                    m.load_state_dict(state, strict=True)
                except Exception:
                    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, n))
                    m.load_state_dict(state, strict=True)
                print(f"[M5] Shoe model loaded from {path}")
            except Exception as e:
                print(f"[M5] Shoe load failed: {e} — predictions will be random.")
        else:
            print(f"[M5] Shoe weights not found at '{path}' — predictions will be random.")
        self.model = m.to(self.device).eval()

    @torch.no_grad()
    def detect(self, foot_crop_bgr: np.ndarray) -> Tuple[str, float]:
        if self.model is None or foot_crop_bgr is None or foot_crop_bgr.size == 0:
            return "Unknown", 0.0
        if foot_crop_bgr.shape[0] < 10 or foot_crop_bgr.shape[1] < 10:
            return "Unknown", 0.0
        try:
            t    = self._transform(foot_crop_bgr).unsqueeze(0).to(self.device)
            out  = self.model(t)
            prob = torch.softmax(out, dim=1).squeeze(0).cpu().numpy()
            conf = float(prob.max())
            if conf < 0.55:
                return "Unknown", 0.0
            idx = int(np.argmax(prob))
            return self.labels[idx], conf
        except Exception:
            return "Unknown", 0.0