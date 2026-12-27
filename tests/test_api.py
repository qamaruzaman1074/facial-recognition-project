import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.app import app, LFW_RAW_DIR
from src.backend.gallery import Gallery
from src.preprocessing import IMAGE_DIR, SPLITS_DIR


class StubApiGallery:
    def list_names(self):
        return ["Alice"]

    def get_embeddings(self, name):
        if name != "Alice":
            return None
        return np.asarray([[0.0, 0.0]], dtype=np.float32)


class ApiTests(unittest.TestCase):
    @staticmethod
    def blank_jpeg():
        encoded, image = cv2.imencode(
            ".jpg",
            np.zeros((240, 320, 3), dtype=np.uint8),
        )
        if not encoded:
            raise RuntimeError("Could not encode the webcam test image.")
        return image.tobytes()

    def test_home_serves_frontend(self):
        with TestClient(app) as client:
            response = client.get("/")
            styles = client.get("/frontend/css/styles.css")
        self.assertEqual(response.status_code, 200)
        self.assertIn("IDentix AI - Face Recognition Dashboard", response.text)
        self.assertEqual(styles.status_code, 200)

    def test_health_exposes_loaded_model_threshold(self):
        with TestClient(app) as client:
            response = client.get("/health")
            local_cors = client.get(
                "/health",
                headers={"Origin": "http://localhost:8000"},
            )
            unconfigured_cors = client.get(
                "/health",
                headers={"Origin": "https://not-configured.example"},
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["model_loaded"])
        self.assertIsInstance(body["recognition_threshold"], float)
        self.assertGreaterEqual(body["recognition_threshold"], 0.0)
        self.assertLessEqual(body["recognition_threshold"], 2.0)
        self.assertIn(
            local_cors.headers["access-control-allow-origin"],
            {"http://localhost:8000"},
        )
        self.assertNotIn("access-control-allow-origin", unconfigured_cors.headers)

    def test_threshold_setting_changes_recognized_unknown_decision(self):
        with TestClient(app) as client:
            original_threshold = client.get("/health").json()["recognition_threshold"]
            try:
                strict = client.put(
                    "/settings/threshold",
                    json={"recognition_threshold": 0.2},
                )
                strict_face = app.state.face_service.recognize_embedding(
                    np.asarray([0.25, 0.0], dtype=np.float32),
                    StubApiGallery(),
                )

                lenient = client.put(
                    "/settings/threshold",
                    json={"recognition_threshold": 0.3},
                )
                lenient_face = app.state.face_service.recognize_embedding(
                    np.asarray([0.25, 0.0], dtype=np.float32),
                    StubApiGallery(),
                )

                invalid = client.put(
                    "/settings/threshold",
                    json={"recognition_threshold": 2.1},
                )
            finally:
                client.put(
                    "/settings/threshold",
                    json={"recognition_threshold": original_threshold},
                )

        self.assertEqual(strict.status_code, 200)
        self.assertEqual(lenient.status_code, 200)
        self.assertEqual(strict_face["status"], "Unknown")
        self.assertEqual(lenient_face["status"], "Recognized")
        self.assertEqual(invalid.status_code, 400)

    def test_lfw_raw_fallback_image_can_be_served_and_enrolled(self):
        identity = "Al_Gore"
        raw_image = LFW_RAW_DIR / identity / f"{identity}_0001.jpg"
        self.assertTrue(raw_image.is_file())

        with tempfile.TemporaryDirectory() as gallery_dir:
            with TestClient(app) as client:
                original_gallery = app.state.gallery
                try:
                    test_gallery = Gallery(gallery_dir)
                    test_gallery.active_model_fingerprint = (
                        app.state.face_service.model_fingerprint
                    )
                    app.state.gallery = test_gallery

                    result = client.post(
                        f"/gallery/lfw/{identity}",
                        json={"image_numbers": [1]},
                    )
                    image = client.get(f"/lfw/images/{identity}/1")

                    self.assertEqual(result.status_code, 200, result.text)
                    self.assertEqual(result.json()["identity"], identity)
                    self.assertEqual(result.json()["added_images"], 1)
                    self.assertEqual(image.status_code, 200)
                    self.assertTrue(image.content.startswith(b"\xff\xd8"))
                finally:
                    app.state.gallery = original_gallery

    def test_gallery_stale_prune_endpoint_removes_only_old_model_embeddings(self):
        with tempfile.TemporaryDirectory() as gallery_dir:
            with TestClient(app) as client:
                original_gallery = app.state.gallery
                try:
                    gallery = Gallery(gallery_dir)
                    fingerprint = app.state.face_service.model_fingerprint
                    gallery.enroll(
                        "Active",
                        [1.0] * 128,
                        "active.jpg",
                        model_fingerprint=fingerprint,
                    )
                    gallery.enroll(
                        "Stale",
                        [0.0] * 128,
                        "stale.jpg",
                        model_fingerprint="old-model",
                    )
                    gallery.active_model_fingerprint = fingerprint
                    app.state.gallery = gallery

                    response = client.delete("/gallery/stale")

                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()["identities_removed"], 1)
                    self.assertEqual(gallery.list_names(), ["Active"])
                finally:
                    app.state.gallery = original_gallery

    def test_webcam_websocket_processes_binary_image_frames(self):
        frame = self.blank_jpeg()
        with TestClient(app) as client:
            with client.websocket_connect("/recognize/webcam?frame_skip=0") as websocket:
                websocket.send_bytes(frame)
                result = websocket.receive_json()

        self.assertEqual(result["detected_face_count"], 0)
        self.assertEqual(result["processed_frames"], 1)
        self.assertEqual(result["frame"], 1)
        self.assertGreater(result["fps"], 0)
        self.assertGreaterEqual(result["frame_processing_latency_ms"], 0)

    def test_webcam_websocket_reports_bad_frame_and_accepts_next_frame(self):
        frame = self.blank_jpeg()
        with TestClient(app) as client:
            with client.websocket_connect("/recognize/webcam?frame_skip=0") as websocket:
                websocket.send_bytes(b"not an image")
                error = websocket.receive_json()
                websocket.send_bytes(frame)
                result = websocket.receive_json()

        self.assertIn("not a readable image", error["error"])
        self.assertEqual(result["processed_frames"], 1)
        self.assertEqual(result["frame"], 1)

    def test_lfw_images_can_be_enrolled_and_recognized(self):
        people_train = pd.read_csv(SPLITS_DIR / "peopleTrain.csv")
        eligible = people_train[people_train["images"] >= 8].sort_values("name")
        self.assertFalse(eligible.empty, "Training split needs an identity with 8 images.")
        identity = eligible.iloc[0]["name"]
        image_path = LFW_RAW_DIR / identity / f"{identity}_0001.jpg"
        self.assertTrue(image_path.is_file())

        with tempfile.TemporaryDirectory() as gallery_dir:
            with TestClient(app) as client:
                original_gallery = app.state.gallery
                try:
                    test_gallery = Gallery(gallery_dir)
                    test_gallery.active_model_fingerprint = (
                        app.state.face_service.model_fingerprint
                    )
                    app.state.gallery = test_gallery

                    search = client.get(
                        "/lfw/identities",
                        params={"query": identity},
                    )
                    self.assertEqual(search.status_code, 200)
                    self.assertEqual(
                        search.json()["identities"][0]["identity"],
                        identity,
                    )

                    enrolled = client.post(
                        f"/gallery/lfw/{identity}",
                        json={"image_numbers": list(range(1, 8))},
                    )
                    self.assertEqual(enrolled.status_code, 200, enrolled.text)
                    self.assertEqual(enrolled.json()["embedding_count"], 7)

                    with image_path.open("rb") as image_file:
                        result = client.post(
                            "/recognize/image",
                            files={"file": (image_path.name, image_file, "image/jpeg")},
                        )
                    self.assertEqual(result.status_code, 200, result.text)
                    face = result.json()["faces"][0]
                    self.assertEqual(face["status"], "Recognized")
                    self.assertEqual(face["identity"], identity)
                    self.assertEqual(face["nearest_identity"], identity)
                    self.assertLessEqual(
                        face["distance"],
                        app.state.face_service.threshold,
                    )
                finally:
                    app.state.gallery = original_gallery


if __name__ == "__main__":
    unittest.main()
