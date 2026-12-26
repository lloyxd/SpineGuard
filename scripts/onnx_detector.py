"""Lightweight ONNXRuntime YOLOv11 detector with zero PyTorch dependency.

Supports both FP32/FP16 and INT8-quantized ONNX models exported by export_lite.py.
Uses exact Ultralytics letterbox preprocessing + OpenCV NMS so boxes match PyTorch.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_config import CLASS_NAMES


class OnnxYoloDetector:
    """Featherweight CPU/DirectML ONNXRuntime wrapper for SpineGuard YOLOv11."""

    def __init__(
        self,
        model_path: str | Path,
        threads: int = 4,
        providers: list[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = max(1, min(threads, os.cpu_count() or 4))
        opts.inter_op_num_threads = 1

        avail = ort.get_available_providers()
        if providers is None:
            # Prefer CPU by default so laptop dGPU stays asleep & cool during background monitoring
            providers = ["CPUExecutionProvider"]
        else:
            providers = [p for p in providers if p in avail] or ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers)
        self.provider = self.session.get_providers()[0]

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 416
        self.input_w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 416
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32
        self.output_name = self.session.get_outputs()[0].name

        meta = self.session.get_modelmeta().custom_metadata_map
        if "spineguard_classes" in meta:
            self.class_names: list[str] = json.loads(meta["spineguard_classes"])
        else:
            self.class_names = list(CLASS_NAMES)

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        h, w = img.shape[:2]
        r = min(self.input_h / h, self.input_w / w)
        new_w, new_h = int(round(w * r)), int(round(h * r))
        dw = (self.input_w - new_w) / 2.0
        dh = (self.input_h - new_h) / 2.0

        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return padded, r, (dw, dh)

    def predict(
        self,
        frame_bgr: np.ndarray,
        conf: float = 0.35,
        iou: float = 0.45,
    ) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        """Run detection on a BGR OpenCV frame and return [(label, conf, (x1,y1,x2,y2)), ...]."""
        orig_h, orig_w = frame_bgr.shape[:2]
        padded, ratio, (dw, dh) = self._letterbox(frame_bgr)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb, (2, 0, 1))[None].astype(np.float32) * (1.0 / 255.0)
        if self.input_dtype == np.float16:
            blob = blob.astype(np.float16)

        raw = self.session.run([self.output_name], {self.input_name: blob})[0]
        # YOLO11 ONNX output shape: (1, 4 + nc, num_preds)
        preds = np.squeeze(raw, axis=0)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T  # -> (num_preds, 4 + nc)

        if preds.size == 0:
            return []

        boxes_xywh = preds[:, :4].astype(np.float32)
        scores_mat = preds[:, 4:].astype(np.float32)
        cls_ids = np.argmax(scores_mat, axis=1)
        confs = scores_mat[np.arange(len(cls_ids)), cls_ids]

        mask = confs >= conf
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        cls_ids = cls_ids[mask]
        confs = confs[mask]

        # Convert center-xywh (letterbox space) -> xyxy (original frame space)
        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = np.clip((cx - bw / 2.0 - dw) / ratio, 0, orig_w - 1)
        y1 = np.clip((cy - bh / 2.0 - dh) / ratio, 0, orig_h - 1)
        x2 = np.clip((cx + bw / 2.0 - dw) / ratio, 0, orig_w - 1)
        y2 = np.clip((cy + bh / 2.0 - dh) / ratio, 0, orig_h - 1)

        # Class-aware NMS (offset boxes per class by 4096px)
        offsets = cls_ids.astype(np.float32) * 4096.0
        nms_boxes = np.stack([x1 + offsets, y1 + offsets, x2 - x1, y2 - y1], axis=1).tolist()
        keep = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), conf, iou)
        if len(keep) == 0:
            return []

        results: list[tuple[str, float, tuple[int, int, int, int]]] = []
        for idx in np.array(keep).flatten():
            cid = int(cls_ids[idx])
            lbl = self.class_names[cid] if cid < len(self.class_names) else str(cid)
            results.append(
                (
                    lbl,
                    float(confs[idx]),
                    (int(round(x1[idx])), int(round(y1[idx])), int(round(x2[idx])), int(round(y2[idx]))),
                )
            )
        return results
