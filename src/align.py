"""YuNet five-point alignment for LFW training images and live inference."""

import sys
import threading
from pathlib import Path

import cv2
import numpy as np

ALIGNMENT_PIPELINE_ID = "yunet-five-point-aligned-v1"
ALIGNMENT_SIZE = 112
YUNET_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "face_detection_yunet_2023mar.onnx"
)
TEMPLATE = np.asarray(
    [
        [38.29, 51.70],
        [73.53, 51.50],
        [56.03, 71.74],
        [41.55, 92.37],
        [70.73, 92.20],
    ],
    dtype=np.float32,
)


class Aligner:
    def __init__(self):
        if not YUNET_PATH.is_file():
            raise FileNotFoundError(f"YuNet model is missing: {YUNET_PATH}")
        if hasattr(cv2, "FaceDetectorYN_create"):
            self.detector = cv2.FaceDetectorYN_create(
                str(YUNET_PATH),
                "",
                (320, 320),
                0.6,
                0.3,
                5000,
                0,
            )
        elif hasattr(cv2, "FaceDetectorYN"):
            self.detector = cv2.FaceDetectorYN.create(
                str(YUNET_PATH),
                "",
                (320, 320),
                0.6,
            )
        else:
            raise RuntimeError("The installed OpenCV build does not provide YuNet.")
        self._lock = threading.Lock()

    def _detect(self, image):
        height, width = image.shape[:2]
        with self._lock:
            self.detector.setInputSize((width, height))
            _, faces = self.detector.detect(image)
        return faces

    def detect_faces(self, image):
        """Return clipped YuNet boxes in the original image coordinates."""
        if image is None or image.size == 0:
            return []
        faces = self._detect(image)
        if faces is None:
            return []
        image_height, image_width = image.shape[:2]
        boxes = []
        for face in faces:
            x, y, width, height = (int(value) for value in face[:4])
            left = max(0, x)
            top = max(0, y)
            right = min(image_width, x + width)
            bottom = min(image_height, y + height)
            if right > left and bottom > top:
                boxes.append((left, top, right - left, bottom - top))
        return boxes

    def align(self, image, box=None):
        """Return a 112x112 BGR crop, or None when landmark alignment fails."""
        if image is None or image.size == 0:
            return None

        offset_x = 0
        offset_y = 0
        search_image = image
        if box is not None:
            x, y, width, height = (int(value) for value in box)
            if width <= 0 or height <= 0:
                return None
            padding = round(0.4 * max(width, height))
            image_height, image_width = image.shape[:2]
            left = max(0, x - padding)
            top = max(0, y - padding)
            right = min(image_width, x + width + padding)
            bottom = min(image_height, y + height + padding)
            search_image = image[top:bottom, left:right]
            offset_x, offset_y = left, top
        if search_image.size == 0:
            return None

        faces = self._detect(search_image)
        if faces is None:
            return None
        height, width = search_image.shape[:2]
        center = np.asarray([width / 2, height / 2], dtype=np.float32)
        face = min(
            faces,
            key=lambda detection: np.linalg.norm(
                detection[:2] + detection[2:4] / 2 - center
            ),
        )
        landmarks = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
        if offset_x or offset_y:
            landmarks += np.asarray([offset_x, offset_y], dtype=np.float32)
        try:
            matrix, _ = cv2.estimateAffinePartial2D(
                landmarks,
                TEMPLATE,
                method=cv2.LMEDS,
            )
            if matrix is None or not np.isfinite(matrix).all():
                return None
            aligned = cv2.warpAffine(
                image,
                matrix,
                (ALIGNMENT_SIZE, ALIGNMENT_SIZE),
                borderMode=cv2.BORDER_REPLICATE,
            )
        except cv2.error:
            return None
        return aligned if aligned is not None and aligned.size else None


def _fallback_center_crop(image):
    height, width = image.shape[:2]
    side = max(1, min(height * 3 // 5, width * 3 // 5))
    top = max(0, (height - side) // 2)
    left = max(0, (width - side) // 2)
    crop = image[top:top + side, left:left + side]
    if crop.size == 0:
        raise ValueError("Cannot create a fallback crop from an empty image.")
    return cv2.resize(crop, (ALIGNMENT_SIZE, ALIGNMENT_SIZE))


def main(source, target):
    source = Path(source)
    target = Path(target)
    aligner = Aligner()
    total = 0
    failed = 0
    for path in source.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image for alignment: {path}")
        face = aligner.align(image)
        if face is None:
            face = _fallback_center_crop(image)
            failed += 1
        output = target / path.relative_to(source)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), face):
            raise OSError(f"Cannot write aligned image: {output}")
        total += 1
    print(f"Aligned {total} images; {failed} used the center-crop fallback.")


if __name__ == "__main__":
    main(*sys.argv[1:3])
