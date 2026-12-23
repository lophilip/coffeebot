"""Webcam, local person detection, and where the Keurig is."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .config import MODELS, Settings

PERSON, CUP = 0, 41  # COCO class numbers
Box = tuple[float, float, float, float]  # left, top, right, bottom, each 0 to 1


@dataclass(frozen=True)
class Detection:
    label: int
    score: float
    box: Box


@dataclass(frozen=True)
class Sight:
    """What the camera saw in one frame."""
    frame: np.ndarray
    person: float          # best score, 0 if nobody
    near: bool             # someone is at the machine (or in view, if its position is unknown)
    cup: bool
    machine: Box | None


class Detector:
    """YOLOX-S through ONNX Runtime, on the CPU."""

    SIZE = 640

    def __init__(self, path: Path = MODELS / "yolox_s.onnx", threads: int = 2):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = self.SIZE // stride
            y, x = np.mgrid[:n, :n]
            grids.append(np.stack([x, y], -1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        self._grid, self._stride = np.concatenate(grids), np.concatenate(strides)

    def __call__(self, frame: np.ndarray, threshold: float = 0.45) -> list[Detection]:
        h, w = frame.shape[:2]
        scale = min(self.SIZE / h, self.SIZE / w)
        small = cv2.resize(frame, (round(w * scale), round(h * scale)))
        canvas = np.full((self.SIZE, self.SIZE, 3), 114, np.uint8)
        canvas[: small.shape[0], : small.shape[1]] = small
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        out = self._session.run(None, {"images": blob})[0][0]

        found = []
        for label in (PERSON, CUP):
            scores = out[:, 4] * out[:, 5 + label]
            keep = scores > threshold
            if not keep.any():
                continue
            centre = (out[keep, :2] + self._grid[keep]) * self._stride[keep]
            size = np.exp(out[keep, 2:4]) * self._stride[keep]
            corner = centre - size / 2
            boxes = np.concatenate([corner, size], 1)
            for i in np.array(cv2.dnn.NMSBoxes(boxes.tolist(), scores[keep].tolist(), threshold, 0.45)).flatten():
                x, y, bw, bh = boxes[i] / scale
                box = (max(x / w, 0.0), max(y / h, 0.0), min((x + bw) / w, 1.0), min((y + bh) / h, 1.0))
                found.append(Detection(label, float(scores[keep][i]), tuple(float(v) for v in box)))
        return found


def is_near(people: list[Box], machine: Box | None, min_height: float = 0.25) -> bool:
    """Is anyone within about one machine-width of the machine?

    Without a known position, anyone reasonably large in the picture counts.
    """
    if machine is None:
        return any(b[3] - b[1] >= min_height for b in people)
    dx, dy = machine[2] - machine[0], machine[3] - machine[1]
    left, top, right, bottom = machine[0] - dx, machine[1] - dy, machine[2] + dx, machine[3] + dy
    return any(b[0] < right and b[2] > left and b[1] < bottom and b[3] > top for b in people)


class Presence:
    """Turns flickering per-frame sightings into 'how long has this been going on'."""

    def __init__(self, grace: float):
        self.grace = grace
        self._since: float | None = None
        self._last = 0.0

    def update(self, seen: bool, now: float) -> None:
        if seen:
            if self._since is None:
                self._since = now
            self._last = now
        elif self._since is not None and now - self._last > self.grace:
            self._since = None

    def seconds(self) -> float:
        """From first to last sighting, so the grace period doesn't count as being there."""
        return 0.0 if self._since is None else self._last - self._since

    @property
    def active(self) -> bool:
        return self._since is not None


def to_jpeg(frame: np.ndarray, max_width: int = 1280) -> tuple[bytes, int, int]:
    """Encode for Claude. Returns the bytes and the size sent, which its pixel coordinates refer to."""
    h, w = frame.shape[:2]
    if w > max_width:
        h, w = round(h * max_width / w), max_width
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("couldn't encode the picture")
    return data.tobytes(), w, h


def crop_around(frame: np.ndarray, machine: Box | None) -> np.ndarray:
    """The area around the machine, so Claude sees detail and not the whole room."""
    if machine is None:
        return frame
    h, w = frame.shape[:2]
    cx, cy = (machine[0] + machine[2]) / 2 * w, (machine[1] + machine[3]) / 2 * h
    half = max((machine[2] - machine[0]) * w, (machine[3] - machine[1]) * h) * 2.5
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, w))
    y0, y1 = int(max(cy - half, 0)), int(min(cy + half, h))
    return frame[y0:y1, x0:x1]


class Camera(threading.Thread):
    """Reads the webcam and reports a Sight several times a second. Reconnects if unplugged."""

    def __init__(self, settings: Settings, on_sight: Callable[[Sight], None], on_problem: Callable[[str | None], None]):
        super().__init__(daemon=True, name="camera")
        self._s = settings
        self._on_sight, self._on_problem = on_sight, on_problem
        self._stop_event = threading.Event()
        self.paused = False
        self.machine: Box | None = None
        if r := settings.keurig_region:
            self.machine = (r[0], r[1], r[0] + r[2], r[1] + r[3])

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            detector = Detector()
        except Exception as e:
            self._on_problem(f"person detection failed to load: {e}")
            return
        while not self._stop_event.is_set():
            try:
                self._watch(detector)
            except Exception as e:
                self._on_problem(f"camera: {e}")
            self._stop_event.wait(5)

    def _watch(self, detector: Detector) -> None:
        source = int(self._s.camera) if self._s.camera.isdigit() else self._s.camera
        cap = cv2.VideoCapture(source)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"can't open {self._s.camera}, retrying")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._s.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._s.height)
            self._on_problem(None)
            due = 0.0
            while not self._stop_event.is_set():
                ok, frame = cap.read()  # read every frame so the driver's buffer never goes stale
                if not ok:
                    raise RuntimeError("stopped sending pictures, retrying")
                now = time.monotonic()
                if self.paused or now < due:
                    continue
                due = now + 1 / self._s.checks_per_second
                self._on_sight(self.look(detector, frame))
        finally:
            cap.release()

    def look(self, detector: Detector, frame: np.ndarray) -> Sight:
        seen = detector(frame)
        people = [d for d in seen if d.label == PERSON]
        return Sight(
            frame=frame,
            person=max((d.score for d in people), default=0.0),
            near=is_near([d.box for d in people], self.machine),
            cup=any(d.label == CUP for d in seen),
            machine=self.machine,
        )
