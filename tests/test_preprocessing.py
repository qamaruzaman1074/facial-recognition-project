import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from src.face_preprocessing import (
    ALIGNMENT_SIZE,
    FaceDetection,
    FacePreprocessor,
)


class StubDetector:
    def __init__(self, detections=None):
        self.detections = detections
        self.active = 0
        self.maximum_active = 0

    def setInputSize(self, size):
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)

    def detect(self, image):
        time.sleep(0.005)
        self.active -= 1
        return None, self.detections


class FacePreprocessingTests(unittest.TestCase):
    def test_crop_clips_to_image_and_converts_bgr_to_rgb(self):
        image = np.zeros((4, 5, 3), dtype=np.uint8)
        image[:] = (10, 20, 30)

        cropped = FacePreprocessor.crop_face(image, (-1, 1, 3, 5))

        self.assertEqual(cropped.size, (3, 4))
        np.testing.assert_array_equal(
            np.asarray(cropped)[0, 0],
            np.asarray([30, 20, 10]),
        )

    def test_empty_crop_is_rejected(self):
        image = np.zeros((3, 3, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "no usable pixels"):
            FacePreprocessor.crop_face(image, (10, 10, 2, 2))

    def test_detect_faces_extracts_yunet_five_point_landmarks(self):
        landmarks = np.arange(10, dtype=np.float32)
        detector = StubDetector(np.asarray([[10, 20, 30, 40, *landmarks, 0.99]]))
        preprocessor = FacePreprocessor.__new__(FacePreprocessor)
        preprocessor.detector = detector
        preprocessor._detector_lock = threading.Lock()

        faces = preprocessor.detect_faces(np.zeros((100, 120, 3), dtype=np.uint8))

        self.assertEqual(len(faces), 1)
        self.assertIsInstance(faces[0], FaceDetection)
        self.assertEqual(faces[0].box, (10, 20, 30, 40))
        self.assertEqual(faces[0].landmarks[0], (0.0, 1.0))
        self.assertEqual(tuple(faces[0]), faces[0].box)

    def test_five_point_alignment_returns_canonical_size(self):
        image = np.zeros((160, 160, 3), dtype=np.uint8)
        landmarks = np.asarray(
            [
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041],
            ],
            dtype=np.float32,
        ) + np.asarray([20.0, 10.0], dtype=np.float32)

        aligned = FacePreprocessor.crop_face(
            image,
            (20, 10, 112, 112),
            landmarks=landmarks,
        )

        self.assertEqual(aligned.size, (ALIGNMENT_SIZE, ALIGNMENT_SIZE))

    def test_bad_landmarks_fall_back_to_padded_clipped_box(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        detection = FaceDetection(
            box=(20, 20, 40, 40),
            landmarks=((float("nan"), 0.0),) * 5,
        )

        crop = FacePreprocessor.crop_face(image, detection)

        self.assertEqual(crop.size, (44, 44))

    def test_failed_affine_estimation_uses_padded_box(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        landmarks = np.ones((5, 2), dtype=np.float32)
        with patch(
            "src.face_preprocessing.cv2.estimateAffinePartial2D",
            return_value=(None, None),
        ):
            crop = FacePreprocessor.crop_face(
                image,
                (20, 20, 40, 40),
                landmarks=landmarks,
            )

        self.assertEqual(crop.size, (44, 44))

    def test_yunet_input_size_and_detect_are_serialized(self):
        detection = np.asarray([[10, 20, 30, 40, *range(10), 0.99]])
        detector = StubDetector(detection)
        preprocessor = FacePreprocessor.__new__(FacePreprocessor)
        preprocessor.detector = detector
        preprocessor._detector_lock = threading.Lock()
        image = np.zeros((80, 90, 3), dtype=np.uint8)

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(preprocessor.detect_faces, [image] * 16))

        self.assertEqual(len(results), 16)
        self.assertEqual(detector.maximum_active, 1)


if __name__ == "__main__":
    unittest.main()
