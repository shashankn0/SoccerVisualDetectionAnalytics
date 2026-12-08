"""Single-view pitch registration with the locally installed PnLCalib release."""
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torchvision.transforms import Resize
import yaml

MODELS = Path(__file__).resolve().parent / "models"
SOURCE = MODELS / "PnLCalib"
WEIGHTS = (MODELS / "SV_kp", MODELS / "SV_lines")
STRIDE = 10


def available():
    return all(p.is_file() for p in (SOURCE / "inference.py", *WEIGHTS))


def ground_inverse(projection):
    # The ground plane Z=0 removes the third column of the world-to-image projection.
    ground = np.asarray(projection, dtype=float)[:, [0, 1, 3]]
    if not np.isfinite(ground).all() or np.linalg.matrix_rank(ground) < 3:
        return None
    return np.linalg.inv(ground)


def load_calibrator():
    for path in (SOURCE / "inference.py", *WEIGHTS):
        if not path.is_file():
            raise FileNotFoundError(f"Missing PnLCalib asset: {path}")
    sys.path.insert(0, str(SOURCE))
    spec = importlib.util.spec_from_file_location("pnl_upstream_inference", SOURCE / "inference.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    upstream.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    upstream.transform2 = Resize((540, 960))
    networks = []
    for weight, config, build in ((WEIGHTS[0], "hrnetv2_w48.yaml", upstream.get_cls_net),
                                  (WEIGHTS[1], "hrnetv2_w48_l.yaml", upstream.get_cls_net_l)):
        net = build(yaml.safe_load((SOURCE / "config" / config).read_text()))
        net.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"))
        networks.append(net.to(upstream.device).eval())

    def calibrate(image):
        height, width = image.shape[:2]
        cam = upstream.FramebyFrameCalib(iwidth=width, iheight=height, denormalize=True)
        try:
            params = upstream.inference(cam, image, *networks, 0.3434, 0.7867, True)
            return (ground_inverse(upstream.projection_from_cam_params(params)) if params else None), None
        except (cv2.error, np.linalg.LinAlgError, FloatingPointError) as exc:
            return None, type(exc).__name__

    return calibrate
