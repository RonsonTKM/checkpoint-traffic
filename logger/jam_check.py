"""
Jammed-lane check: is each queue lane (logger/lanes.py) empty, busy or packed?

Vehicle boxes fail on packed queues (headlights at night, cars touching), so instead of counting boxes this
reads the detector's own "vehicle-ness" maps: YOLOX's objectness x vehicle-class score on a fine grid
(every 8 px) plus its stride-8 feature map, averaged over each lane. A small model trained on frames
labelled by eye (analysis/jam_labels.csv) turns those lane features into a 0-1 "packed" score.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import yolox_detector as Y
from lanes import LANES

MODEL_PATH = Path(__file__).resolve().parent / "jam_model.json"
LEVELS = ["clear", "busy", "packed"]


def is_night(hour: float) -> bool:
    """Cameras switch to night look roughly 19:00-07:00 SGT (image brightness alone doesn't tell: floodlights)."""
    return hour < 7 or hour >= 19


def lane_key(camera_id: str, direction: str) -> str:
    return f"{camera_id}:{direction}"

FEAT_NODES = ["1031", "1043", "1044", "1069", "1070"]   # s8 cls feature, s8 obj, s8 cls, s16 obj, s16 cls
VEH = [2, 3, 5, 7]                                      # COCO car, motorcycle, bus, truck


def _feature_model(name: str = "yolox_m") -> Path:
    src = Y.CACHE / f"{name}.onnx"
    dst = Y.CACHE / f"{name}_feat.onnx"
    if dst.exists():
        return dst
    if not src.exists():
        Y.YoloxDetector(name)  # downloads the weights
    import onnx
    m = onnx.load(str(src))
    for n in FEAT_NODES:
        m.graph.output.append(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None))
    onnx.save(m, str(dst))
    return dst


class LaneFeatures:
    def __init__(self):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = Y.ort_threads()
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(_feature_model()), opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self._masks: dict = {}

    def maps(self, rgb: np.ndarray):
        """Stitch per-tile maps into full-image grids at stride 8: density (H/8, W/8) and features (192, H/8, W/8)."""
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        H, W = bgr.shape[:2]
        T = Y.TILE
        ys = [0] if H <= T else list(np.linspace(0, H - T, int(np.ceil((H - T) / 480)) + 1).astype(int))
        xs = [0] if W <= T else list(np.linspace(0, W - T, int(np.ceil((W - T) / 480)) + 1).astype(int))
        gh, gw = int(np.ceil(H / 8)), int(np.ceil(W / 8))
        dens = np.zeros((gh, gw), np.float32)
        feat = np.zeros((192, gh, gw), np.float32)
        cnt = np.zeros((gh, gw), np.float32)
        for y0 in ys:
            for x0 in xs:
                tile = bgr[y0:y0 + T, x0:x0 + T]
                pad = np.full((T, T, 3), 114, np.uint8)
                pad[:tile.shape[0], :tile.shape[1]] = tile
                outs = self.sess.run(FEAT_NODES, {self.inp: pad.transpose(2, 0, 1)[None].astype(np.float32)})
                f8, obj8, cls8, obj16, cls16 = (o[0] for o in outs)
                d8 = obj8[0] * cls8[VEH].max(0)                                   # 80x80
                d16 = np.kron(obj16[0] * cls16[VEH].max(0), np.ones((2, 2)))     # 40x40 -> 80x80
                d = np.maximum(d8, d16)
                th, tw = min(80, (tile.shape[0] + 7) // 8), min(80, (tile.shape[1] + 7) // 8)
                gy, gx = y0 // 8, x0 // 8
                th, tw = min(th, gh - gy), min(tw, gw - gx)
                dens[gy:gy + th, gx:gx + tw] = np.maximum(dens[gy:gy + th, gx:gx + tw], d[:th, :tw])
                feat[:, gy:gy + th, gx:gx + tw] += f8[:, :th, :tw]
                cnt[gy:gy + th, gx:gx + tw] += 1
        feat /= np.maximum(cnt, 1)
        return dens, feat

    def _mask(self, poly, gh, gw):
        key = (tuple(poly), gh, gw)
        if key not in self._masks:
            m = Image.new("L", (gw, gh), 0)
            ImageDraw.Draw(m).polygon([(x * gw, y * gh) for x, y in poly], fill=1)
            self._masks[key] = np.array(m, bool)
        return self._masks[key]

    def lanes(self, jpeg: bytes, camera_id: str, hour: float | None = None) -> dict[str, np.ndarray]:
        """Feature vector per queue lane of this camera. hour = SGT hour of the image (sets the night flag)."""
        lanes = LANES.get(camera_id)
        if not lanes:
            return {}
        im = Image.open(io.BytesIO(jpeg)).convert("RGB")
        rgb = np.array(im)
        dens, feat = self.maps(rgb)
        gray = np.array(im.convert("L").resize((dens.shape[1], dens.shape[0])), np.float32) / 255
        night = float(is_night(hour)) if hour is not None else 0.0
        out = {}
        for direction, poly in lanes.items():
            m = self._mask(poly, *dens.shape)
            if not m.any():
                continue
            d = dens[m]
            g = gray[m]
            hand = [d.mean(), np.percentile(d, 90), (d > 0.05).mean(), (d > 0.15).mean(), (d > 0.3).mean(),
                    g.mean(), g.std(), (g > 0.7).mean(), night]
            out[direction] = np.concatenate([np.array(hand, np.float32), feat[:, m].mean(1)])
        return out


HAND_NAMES = ["dens_mean", "dens_p90", "dens>0.05", "dens>0.15", "dens>0.3", "bright_mean", "bright_std",
              "bright>0.7", "night"]


class JamModel:
    """Numpy-only scorer for the trained lane model (logger/jam_model.json, written by analysis/train_jam.py)."""

    def __init__(self, path: Path = MODEL_PATH):
        import json
        m = json.loads(Path(path).read_text())
        self.keys = m["lane_keys"]
        self.mean = np.array(m["mean"], np.float32)
        self.scale = np.array(m["scale"], np.float32)
        self.coef = np.array(m["coef"], np.float32)
        self.intercept = np.array(m["intercept"], np.float32)
        self.info = {k: m[k] for k in ("trained_on", "cv") if k in m}
        self.features = LaneFeatures()

    def vector(self, camera_id: str, direction: str, lane_vec: np.ndarray) -> np.ndarray:
        oh = np.zeros(len(self.keys), np.float32)
        k = lane_key(camera_id, direction)
        if k in self.keys:
            oh[self.keys.index(k)] = 1
        return np.concatenate([lane_vec, oh])

    def proba(self, x: np.ndarray) -> np.ndarray:
        z = ((x - self.mean) / self.scale) @ self.coef.T + self.intercept
        z = np.exp(z - z.max())
        return z / z.sum()

    def score(self, jpeg: bytes, camera_id: str, hour: float) -> dict[str, dict]:
        """{direction: {"level": "clear"|"busy"|"packed", "p": [p_clear, p_busy, p_packed]}} for each queue lane."""
        out = {}
        for direction, v in self.features.lanes(jpeg, camera_id, hour).items():
            p = self.proba(self.vector(camera_id, direction, v))
            out[direction] = {"level": LEVELS[int(p.argmax())], "p": [round(float(x), 3) for x in p]}
        return out
