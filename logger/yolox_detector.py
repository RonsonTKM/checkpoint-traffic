"""
Tiled YOLOX vehicle detector (ONNX Runtime, CPU).

Why: LTA checkpoint cameras are 1920x1080 and vehicles in queues are small and packed.
Running a 640x640 model on overlapping native-resolution tiles finds far more of them
than one downscaled pass.

Model: YOLOX (Megvii, Apache-2.0 licence, OK for commercial use), COCO classes.
Weights are downloaded once from the official GitHub release and cached.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{name}.onnx"
CACHE = Path(os.environ.get("YOLOX_CACHE", Path.home() / ".cache" / "yolox"))


def ort_threads() -> int:
    """CPU threads for onnxruntime. os.cpu_count() can be badly wrong in containers (a proot host capped at
    1.25 CPU reports 64, and 64 threads thrash so a chunk never finishes), so: ORT_THREADS (or the older
    CT_CPU_COUNT) if set, else the cgroup CPU quota and the CPUs this process may run on, capped at 4."""
    for var in ("ORT_THREADS", "CT_CPU_COUNT"):
        v = os.environ.get(var, "").strip()
        if v.isdigit() and int(v) > 0:
            return int(v)
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    try:  # cgroup v2 quota, e.g. "125000 100000" = 1.25 CPU
        q, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if q != "max":
            n = min(n, max(1, round(int(q) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, min(n, 4))
COCO_VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # YOLOX uses 0-based COCO-80
TILE = 640


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ov = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        # also drop boxes mostly contained in the kept one (vehicles cut at tile edges)
        contain = inter / (np.minimum(areas[i], areas[order[1:]]) + 1e-9)
        order = order[1:][(ov < iou) & (contain < 0.8)]
    return keep


class YoloxDetector:
    def __init__(self, name: str = "yolox_m", score_threshold: float = 0.3):
        import onnxruntime as ort

        path = CACHE / f"{name}.onnx"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL.format(name=name), path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = ort_threads()
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.thr = score_threshold
        grids, strides = [], []
        for s in (8, 16, 32):
            n = TILE // s
            yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grids = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides).astype(np.float32)

    def _run(self, tile_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = tile_bgr.shape[:2]
        pad = np.full((TILE, TILE, 3), 114, dtype=np.uint8)
        pad[:h, :w] = tile_bgr
        x = pad.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.sess.run(None, {self.inp: x})[0][0]
        xy = (out[:, :2] + self.grids) * self.strides
        wh = np.exp(out[:, 2:4]) * self.strides
        cls = out[:, 5:].argmax(1)
        score = out[:, 4] * out[np.arange(len(out)), 5 + cls]
        m = (score >= self.thr) & np.isin(cls, list(COCO_VEHICLES))
        b = np.concatenate([xy[m] - wh[m] / 2, xy[m] + wh[m] / 2], 1)
        return b, score[m], cls[m]

    def detect_array(self, rgb: np.ndarray) -> list[tuple[str, float, float, list[float]]]:
        """rgb: HxWx3 uint8. Returns [(class, cx_norm, cy_norm, [x1,y1,x2,y2])]."""
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        H, W = bgr.shape[:2]
        ys = [0] if H <= TILE else list(np.linspace(0, H - TILE, int(np.ceil((H - TILE) / 480)) + 1).astype(int))
        xs = [0] if W <= TILE else list(np.linspace(0, W - TILE, int(np.ceil((W - TILE) / 480)) + 1).astype(int))
        B, S, C = [], [], []
        for y0 in ys:
            for x0 in xs:
                b, s, c = self._run(bgr[y0:y0 + TILE, x0:x0 + TILE])
                if len(b):
                    B.append(b + [x0, y0, x0, y0]); S.append(s); C.append(c)
        if not B:
            return []
        B, S, C = np.concatenate(B), np.concatenate(S), np.concatenate(C)
        B[:, [0, 2]] = B[:, [0, 2]].clip(0, W); B[:, [1, 3]] = B[:, [1, 3]].clip(0, H)
        keep = _nms(B, S, 0.45)
        return [(COCO_VEHICLES[int(C[i])], float((B[i, 0] + B[i, 2]) / 2 / W), float((B[i, 1] + B[i, 3]) / 2 / H),
                 [float(v) for v in B[i]]) for i in keep]
