# Vision Deck is distributed under the AGPL-3.0 license.
"""Shared local YOLO26 inference engine for the native desktop app."""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PACKAGE_ROOT = Path(__file__).resolve().parent
WORKTREE_ROOT = PACKAGE_ROOT.parent
TASKS: dict[str, dict[str, str]] = {
    "detect": {"label": "Detection", "weight": "yolo26m.pt"},
    "segment": {"label": "Instance Segmentation", "weight": "yolo26m-seg.pt"},
    "semantic": {"label": "Semantic Segmentation", "weight": "yolo26m-sem.pt"},
    "depth": {"label": "Depth Estimation", "weight": "yolo26m-depth.pt"},
    "classify": {"label": "Classification", "weight": "yolo26m-cls.pt"},
    "pose": {"label": "Pose", "weight": "yolo26m-pose.pt"},
    "obb": {"label": "Oriented Bounding Boxes", "weight": "yolo26m-obb.pt"},
    "track": {"label": "Object Tracking", "weight": "yolo26m.pt"},
}


@dataclass(frozen=True)
class Prediction:
    """A rendered local inference response."""

    frame: np.ndarray
    results: list[dict[str, Any]]
    latency_ms: float
    runtime: str


def mps_available() -> bool:
    """Return whether the Apple Metal backend can run inference."""
    return torch.backends.mps.is_built() and torch.backends.mps.is_available()


def resolve_weights_dir() -> Path:
    """Resolve weights from an explicit setting or the local YOLOv26 install."""
    configured = os.getenv("VISION_DECK_WEIGHTS_DIR")
    if configured:
        return Path(configured).expanduser().resolve()

    executable = Path(sys.executable).resolve()
    candidates = [
        executable.parent / "weights",
        executable.parent.parent / "Resources" / "weights",
        Path(getattr(sys, "_MEIPASS", PACKAGE_ROOT)) / "weights",
        WORKTREE_ROOT.parent / "YOLOv26" / "weights",
        PACKAGE_ROOT / "weights",
    ]
    if getattr(sys, "frozen", False):
        candidates.extend(parent / "YOLOv26" / "weights" for parent in executable.parents)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


class VisionEngine:
    """Caches local YOLO models and runs them on MPS or CoreML without network hops."""

    def __init__(self, weights_dir: Path | None = None) -> None:
        self.weights_dir = weights_dir or resolve_weights_dir()
        self._models: dict[tuple[str, str, str], YOLO] = {}
        self._model_lock = threading.Lock()

    @property
    def coreml_available(self) -> bool:
        """Return whether the exported CoreML detector is present."""
        return (self.weights_dir / "yolo26m.mlpackage").exists()

    def installed_tasks(self) -> dict[str, bool]:
        """Return model availability by task."""
        return {name: (self.weights_dir / config["weight"]).exists() for name, config in TASKS.items()}

    def _model_path(self, task: str, acceleration: str) -> tuple[Path, str]:
        if task not in TASKS:
            raise ValueError(f"Unsupported task: {task}")
        if acceleration == "coreml" and task == "detect" and self.coreml_available:
            return self.weights_dir / "yolo26m.mlpackage", "coreml"

        path = self.weights_dir / TASKS[task]["weight"]
        if not path.exists():
            raise FileNotFoundError(f"{path.name} is not installed in {self.weights_dir}")
        return path, "mps" if mps_available() else "cpu"

    def _get_model(self, task: str, acceleration: str) -> tuple[YOLO, str]:
        path, runtime = self._model_path(task, acceleration)
        key = (str(path), runtime, task)
        with self._model_lock:
            if key not in self._models:
                self._models[key] = YOLO(path, task="detect" if path.suffix == ".mlpackage" else None)
            return self._models[key], runtime

    @staticmethod
    def _summarize(result: Any, task: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        boxes = getattr(result, "boxes", None)
        if boxes is not None and len(boxes):
            for index, box in enumerate(boxes[:8]):
                class_id = int(box.cls[0])
                rows.append(
                    {
                        "id": f"{class_id}-{index}",
                        "label": str(result.names.get(class_id, class_id)),
                        "confidence": round(float(box.conf[0]), 3),
                    }
                )
        elif task == "classify" and getattr(result, "probs", None) is not None:
            class_id = int(result.probs.top1)
            rows.append(
                {
                    "id": str(class_id),
                    "label": str(result.names.get(class_id, class_id)),
                    "confidence": round(float(result.probs.top1conf), 3),
                }
            )
        elif task == "semantic":
            rows.append({"id": "semantic", "label": "semantic map", "confidence": 1.0})
        elif task == "depth":
            rows.append({"id": "depth", "label": "depth map", "confidence": 1.0})
        else:
            rows.append({"id": "ready", "label": "no objects above threshold", "confidence": 0.0})
        return rows

    def predict(self, frame: np.ndarray, task: str, acceleration: str = "mps", imgsz: int = 640) -> Prediction:
        """Run a frame locally and return an annotated BGR image with concise results."""
        if frame is None or frame.size == 0:
            raise ValueError("The supplied frame is empty or unsupported.")

        model, runtime = self._get_model(task, acceleration)
        started = time.perf_counter()
        predict_args: dict[str, Any] = {"source": frame, "imgsz": imgsz, "verbose": False, "conf": 0.25}
        if runtime == "mps":
            predict_args["device"] = "mps" if mps_available() else "cpu"
        results = model.track(persist=True, tracker="bytetrack.yaml", **predict_args) if task == "track" else model.predict(**predict_args)
        if runtime == "mps" and mps_available():
            torch.mps.synchronize()

        result = results[0]
        return Prediction(
            frame=result.plot(),
            results=self._summarize(result, task),
            latency_ms=(time.perf_counter() - started) * 1000,
            runtime="CoreML / Neural Engine" if runtime == "coreml" else runtime.upper(),
        )
