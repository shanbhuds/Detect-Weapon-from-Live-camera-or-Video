"""YOLO-based object detection built on top of OpenCV's DNN module.

This replaces ~10 near-duplicate copies of the same detection loop that used
to be scattered across the repository (``app.py``, ``app_6_10_22.py``,
``app_11_10_22.py``, ``weapon_detection.py``, ``st_app.py`` ...). Those
scripts shared the same set of bugs, all fixed here:

* Bounding boxes were scaled using a hard-coded ``width = height = 512``
  instead of the *actual* frame dimensions, which produced boxes in
  completely wrong locations for any frame that wasn't exactly 512x512.
* ``cv2.dnn.NMSBoxes`` return type differs across OpenCV versions (a list of
  Python ints vs. a ``(N, 1)`` numpy array); several scripts did
  ``if indexes == 0`` which is *always* ambiguous/false and never actually
  detected anything.
* No confidence/NMS thresholds were configurable, and models were reloaded
  from disk on every run with no validation, silently crashing with a cryptic
  OpenCV error if the weights file was missing.

:class:`YoloDetector` is deliberately model-agnostic: it works with any
Darknet-format YOLO network OpenCV's ``cv2.dnn`` can load. :class:`WeaponDetector`
and :class:`ObjectDetector` are thin, config-aware subclasses - the former
for the custom-trained single-class weapon model, the latter for a
general-purpose COCO model (person/car/truck/...) used to power the
zone-based use cases (illegal parking, restricted-area intrusion,
overcrowding, ...) in :mod:`weapon_detector.incidents`.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when the YOLO weights/config files can't be found or loaded."""


@dataclass(frozen=True)
class Detection:
    """A single detected object in a frame, in absolute pixel coordinates."""

    label: str
    confidence: float
    box: Tuple[int, int, int, int]  # x, y, w, h

    @property
    def x1y1x2y2(self) -> Tuple[int, int, int, int]:
        x, y, w, h = self.box
        return x, y, x + w, y + h

    @property
    def center(self) -> Tuple[int, int]:
        x, y, w, h = self.box
        return x + w // 2, y + h // 2


class YoloDetector:
    """Thin, robust wrapper around a Darknet YOLO model loaded via OpenCV."""

    def __init__(
        self,
        weights_path: str,
        config_path: str,
        classes: Sequence[str],
        input_size: int = 416,
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        use_cuda: bool = True,
    ) -> None:
        self.classes = list(classes)
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.net = self._load_network(weights_path, config_path, use_cuda)
        self.output_layers = self.net.getUnconnectedOutLayersNames()
        # cv2.dnn.Net is not thread-safe: calling setInput()/forward() on the
        # same Net concurrently (e.g. one shared model serving several
        # smart-camera worker threads in weapon_detector.cameras) corrupts
        # results in ways that don't raise until much later (garbage boxes,
        # wrong dtypes). Serialize inference with a lock instead.
        self._inference_lock = threading.Lock()
        rng = np.random.default_rng(42)
        self.colors = rng.integers(0, 255, size=(max(1, len(self.classes)), 3)).tolist()

    @staticmethod
    def _load_network(weights_path: str, config_path: str, use_cuda: bool):
        weights_file = Path(weights_path)
        config_file = Path(config_path)

        if not config_file.exists():
            raise ModelLoadError(f"YOLO config file not found: {config_file}.")
        if not weights_file.exists():
            raise ModelLoadError(
                f"YOLO weights file not found: {weights_file}.\n"
                "Weights are not committed to the repo because of their size. "
                "Run `python download_weights.py` first, or place your own "
                "trained `.weights` file at this path."
            )

        net = cv2.dnn.readNet(str(weights_file), str(config_file))

        cuda_available = False
        if use_cuda:
            try:
                # Most pip-installed `opencv-python` wheels are built without
                # CUDA support; setPreferableBackend() alone won't fail, but
                # net.forward() will raise later. getCudaEnabledDeviceCount()
                # tells us up-front whether CUDA is actually usable.
                cuda_available = cv2.cuda.getCudaEnabledDeviceCount() > 0
            except (AttributeError, cv2.error):
                cuda_available = False

        if cuda_available:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            logger.info("Using CUDA backend for inference (%s).", weights_file.name)
        else:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            if use_cuda:
                logger.info("CUDA not available in this OpenCV build; using CPU backend (%s).", weights_file.name)
            else:
                logger.info("Using CPU backend for inference (%s).", weights_file.name)

        return net

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run detection on a single BGR frame and return post-NMS detections."""
        if frame is None or frame.size == 0:
            return []

        height, width = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1 / 255.0,
            size=(self.input_size, self.input_size),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False,
        )
        with self._inference_lock:
            self.net.setInput(blob)
            outputs = self.net.forward(self.output_layers)

        boxes: List[List[int]] = []
        confidences: List[float] = []
        class_ids: List[int] = []

        for output in outputs:
            # Guard against NaN/Inf coming out of malformed/partially-trained
            # weights, which used to crash downstream int() casts silently.
            output = np.nan_to_num(output, copy=False, posinf=0.0, neginf=0.0)
            scores = output[:, 5:]
            best_class_ids = np.argmax(scores, axis=1)
            best_confidences = scores[np.arange(len(scores)), best_class_ids]

            keep = best_confidences > self.confidence_threshold
            for detection, class_id, confidence in zip(
                output[keep], best_class_ids[keep], best_confidences[keep]
            ):
                center_x, center_y, w, h = detection[0:4]
                # Coordinates from YOLO are normalized to [0, 1]; scale by the
                # *real* frame size (this was the main bug in the legacy code).
                center_x, w = center_x * width, w * width
                center_y, h = center_y * height, h * height

                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, int(w), int(h)])
                confidences.append(float(confidence))
                class_ids.append(int(class_id))

        detections: List[Detection] = []
        if boxes:
            indices = cv2.dnn.NMSBoxes(
                boxes, confidences, self.confidence_threshold, self.nms_threshold
            )
            for i in np.array(indices).flatten():
                label = self.classes[class_ids[i]] if class_ids[i] < len(self.classes) else "Unknown"
                detections.append(
                    Detection(label=label, confidence=confidences[i], box=tuple(boxes[i]))
                )

        return detections

    def detect_classes(self, frame: np.ndarray, wanted: Sequence[str]) -> List[Detection]:
        """Convenience wrapper: run detect() and keep only the given class labels."""
        wanted_set = set(wanted)
        return [d for d in self.detect(frame) if d.label in wanted_set]

    def color_for(self, label: str) -> Tuple[int, int, int]:
        try:
            idx = self.classes.index(label)
        except ValueError:
            idx = 0
        return tuple(self.colors[idx % len(self.colors)])


class WeaponDetector(YoloDetector):
    """YOLO detector configured for the custom-trained single-class weapon model."""

    @classmethod
    def from_config(cls, cfg) -> "WeaponDetector":
        return cls(
            weights_path=cfg.weights_path,
            config_path=cfg.config_path,
            classes=cfg.classes,
            input_size=cfg.input_size,
            confidence_threshold=cfg.confidence_threshold,
            nms_threshold=cfg.nms_threshold,
            use_cuda=cfg.use_cuda,
        )


class ObjectDetector(YoloDetector):
    """General-purpose COCO-class detector (person/car/truck/bus/...).

    Powers the zone-based use cases in :mod:`weapon_detector.incidents`
    (illegal parking, restricted-area intrusion/loitering, overcrowding,
    and any custom object+zone rule) - a completely separate model from the
    weapon detector, loaded independently so weapon detection keeps working
    even if this one is never configured or its weights aren't downloaded.
    """

    @classmethod
    def from_config(cls, cfg) -> "ObjectDetector":
        classes = cfg.object_classes or _load_class_names(cfg.object_classes_path)
        return cls(
            weights_path=cfg.object_weights_path,
            config_path=cfg.object_config_path,
            classes=classes,
            input_size=cfg.object_input_size,
            confidence_threshold=cfg.object_confidence_threshold,
            nms_threshold=cfg.object_nms_threshold,
            use_cuda=cfg.use_cuda,
        )


def _load_class_names(path: str) -> List[str]:
    names_file = Path(path)
    if not names_file.exists():
        raise ModelLoadError(
            f"Class names file not found: {names_file}.\n"
            "Run `python download_weights.py --object-detector` first, or "
            "point object_classes_path at your own class list."
        )
    with open(names_file, "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]
