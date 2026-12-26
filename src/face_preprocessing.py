"""Thread-safe YuNet detection and five-point aligned face crops."""

from dataclasses import dataclass
from pathlib import Path
import threading

import cv2
import numpy as np
from PIL import Image

from src.backend.utils import project_root

PREPROCESSING_PIPELINE_ID = "yunet-aligned-5pt-v2"
ALIGNMENT_SIZE = 112
ALIGNMENT_MARGIN_SCALE = 0.9
YUNET_MODEL_PATH = (
    project_root() / "models" / "face_detection_yunet_2023mar.onnx"
)

_CANONICAL_LANDMARKS = np.asarray(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class FaceDetection:
    box: tuple[int, int, int, int]
    landmarks: tuple[tuple[float, float], ...] | None

    def __iter__(self):
        return iter(self.box)

    def __len__(self):
        return len(self.box)

    def __getitem__(self, index):
        return self.box[index]


class FacePreprocessor:
    """Detect faces and produce RGB crops shared by datasets and app inference."""

    def __init__(self):
        if not hasattr(cv2, "FaceDetectorYN_create"):
            raise RuntimeError(
                "OpenCV YuNet support is unavailable; install the configured "
                "opencv-python dependency."
            )
        if not YUNET_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"YuNet face-detector model is missing: {YUNET_MODEL_PATH}"
            )
        self.detector = cv2.FaceDetectorYN_create(
            str(YUNET_MODEL_PATH),
            "",
            (320, 320),
            0.6,
            0.3,
            5000,
            0,
        )
        self._detector_lock = threading.Lock()
        self._path_cache_lock = threading.Lock()
        self._path_boxes = {}

    def detect_faces(self, image):
        if image is None or image.size == 0:
            return []
        height, width = image.shape[:2]
        with self._detector_lock:
            self.detector.setInputSize((width, height))
            _, detections = self.detector.detect(image)
        if detections is None:
            return []

        faces = []
        for detection in detections:
            box = tuple(int(value) for value in detection[:4])
            raw_landmarks = np.asarray(detection[4:14], dtype=np.float32)
            landmarks = None
            if raw_landmarks.size == 10 and np.isfinite(raw_landmarks).all():
                landmarks = tuple(
                    (float(point[0]), float(point[1]))
                    for point in raw_landmarks.reshape(5, 2)
                )
            faces.append(FaceDetection(box=box, landmarks=landmarks))
        return faces

    @staticmethod
    def _align_face(image, landmarks, output_size):
        points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
        if points.shape != (5, 2) or not np.isfinite(points).all():
            return None

        scale = output_size / ALIGNMENT_SIZE * ALIGNMENT_MARGIN_SCALE
        offset = (output_size - ALIGNMENT_SIZE * scale) / 2
        target = _CANONICAL_LANDMARKS * scale + offset
        try:
            matrix, _ = cv2.estimateAffinePartial2D(
                points,
                target,
                method=cv2.LMEDS,
            )
            if (
                matrix is None
                or matrix.shape != (2, 3)
                or not np.isfinite(matrix).all()
                or abs(float(np.linalg.det(matrix[:, :2]))) < 1e-8
            ):
                return None
            aligned = cv2.warpAffine(
                image,
                matrix,
                (output_size, output_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        except cv2.error:
            return None
        if aligned is None or aligned.size == 0:
            return None
        return aligned

    @staticmethod
    def crop_face(image, box, landmarks=None, output_size=ALIGNMENT_SIZE):
        if isinstance(box, FaceDetection):
            landmarks = box.landmarks if landmarks is None else landmarks
            box = box.box

        if landmarks is not None:
            aligned = FacePreprocessor._align_face(
                image,
                landmarks,
                output_size,
            )
            if aligned is not None:
                rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
                return Image.fromarray(rgb)

        x, y, width, height = (int(value) for value in box)
        image_height, image_width = image.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError("A detected face has no usable pixels.")
        pad_x = max(1, round(width * (1 - ALIGNMENT_MARGIN_SCALE) / 2))
        pad_y = max(1, round(height * (1 - ALIGNMENT_MARGIN_SCALE) / 2))
        left = max(0, x - pad_x)
        top = max(0, y - pad_y)
        right = min(image_width, x + width + pad_x)
        bottom = min(image_height, y + height + pad_y)
        face = image[top:bottom, left:right]
        if face.size == 0:
            raise ValueError("A detected face has no usable pixels.")
        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def crop_lfw_path(self, path):
        path = Path(path)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"LFW image is not readable: {path}")
        cache_key = str(path.resolve())
        with self._path_cache_lock:
            detection = self._path_boxes.get(cache_key)
        if detection is None:
            boxes = self.detect_faces(image)
            if not boxes:
                raise ValueError(f"No face detected in LFW image: {path}")
            detection = max(
                boxes,
                key=lambda face: face.box[2] * face.box[3],
            )
            with self._path_cache_lock:
                detection = self._path_boxes.setdefault(cache_key, detection)
        return self.crop_face(image, detection)
