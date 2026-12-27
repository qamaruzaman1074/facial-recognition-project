import time
import cv2
import numpy as np
import torch
from PIL import Image

from src.align import ALIGNMENT_PIPELINE_ID, Aligner
from src.checkpoint import load_checkpoint_bundle
from src.dataset import image_transform
from src.model import EmbeddingNetwork


class FaceService:
    def __init__(self, weights_path, config_path, device=None):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        state_dict, self.config, metadata = load_checkpoint_bundle(
            weights_path,
            config_path,
            expected_architecture=EmbeddingNetwork.ARCHITECTURE,
            expected_pipeline_id=ALIGNMENT_PIPELINE_ID,
            map_location=self.device,
        )
        required_fields = (
            "input_size",
            "normalization",
            "recognition_threshold",
        )
        missing_fields = [field for field in required_fields if field not in self.config]
        if missing_fields:
            raise ValueError(
                "Model configuration is missing required fields: "
                + ", ".join(missing_fields)
            )
        self.model_fingerprint = metadata["model_fingerprint"]
        self.model = EmbeddingNetwork(
            embedding_dim=self.config["embedding_dim"],
            architecture=self.config["architecture"],
        ).to(self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

        self.transform = image_transform(
            self.config["input_size"][0],
            normalization=self.config["normalization"],
        )
        self.threshold = float(self.config["recognition_threshold"])
        self.aligner = Aligner()

    def decode_image(self, image_bytes):
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The uploaded file is not a readable image.")
        return image

    def detect_faces(self, image):
        if image is None or image.size == 0:
            return []

        return self.aligner.detect_faces(image)

    def _face_crop(self, image, box):
        aligned = self.aligner.align(image, box)
        if aligned is None:
            x, y, width, height = (int(value) for value in box)
            image_height, image_width = image.shape[:2]
            left = max(0, x)
            top = max(0, y)
            right = min(image_width, x + width)
            bottom = min(image_height, y + height)
            face = image[top:bottom, left:right]
            if face.size == 0:
                raise ValueError("A detected face has no usable pixels.")
            aligned = cv2.resize(
                face,
                (self.config["input_size"][1], self.config["input_size"][0]),
            )
        return Image.fromarray(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))

    def preprocess_face(self, image, box):
        cropped = self._face_crop(image, box)
        return self.transform(cropped).unsqueeze(0)

    def embed_faces(self, image, boxes):
        if not boxes:
            return []

        crops = [
            self._face_crop(image, box)
            for box in boxes
        ]
        return self.embed_crops(crops)

    def embed_lfw_path(self, image_path):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"LFW image is not readable: {image_path}")
        boxes = self.detect_faces(image)
        if not boxes:
            raise ValueError(f"No face detected in LFW image: {image_path}")
        box = max(
            boxes,
            key=lambda detected: detected[2] * detected[3],
        )
        aligned = self._face_crop(image, box)
        return self.embed_crops([aligned])[0]

    def embed_crops(self, crops):
        tensors = [
            self.transform(crop)
            for crop in crops
        ]
        batch = torch.stack(tensors, dim=0).to(self.device)
        with torch.inference_mode():
            embeddings = self.model(batch).cpu().numpy()
        return embeddings

    def recognize_embedding(self, embedding, gallery):
        names = []
        for name in gallery.list_names():
            stored_embeddings = gallery.get_embeddings(name)
            if stored_embeddings is not None and len(stored_embeddings) > 0:
                names.append(name)
        if not names:
            return {
                "identity": "Unknown",
                "distance": None,
                "confidence": 0.0,
                "confidence_type": "distance-derived unknown-score",
                "calibrated_probability": False,
                "status": "Unknown",
                "alert": "No identities are enrolled for this model; re-enroll a face.",
            }

        nearest_name = None
        best_distance = float("inf")

        for name in names:
            stored_embeddings = gallery.get_embeddings(name)
            if stored_embeddings is None or len(stored_embeddings) == 0:
                continue
            distances = np.linalg.norm(stored_embeddings - embedding, axis=1)
            distance = float(np.min(distances))
            if distance < best_distance:
                best_distance = distance
                nearest_name = name

        if best_distance <= self.threshold:
            identity = nearest_name
            confidence = max(
                0.0,
                min(
                    100.0,
                    (1.0 - best_distance / max(self.threshold, 1e-12)) * 100.0,
                ),
            )
            confidence_type = "distance-derived recognized-match score"
            status = "Recognized"
        else:
            identity = "Unknown"
            confidence = max(
                0.0,
                min(
                    100.0,
                    ((best_distance - self.threshold) / (2.0 - self.threshold))
                    * 100.0,
                ),
            )
            confidence_type = "distance-derived unknown-score"
            status = "Unknown"

        return {
            "identity": identity,
            "nearest_identity": nearest_name,
            "distance": round(best_distance, 6),
            "confidence": round(confidence, 2),
            "confidence_type": confidence_type,
            "calibrated_probability": False,
            "status": status,
            "alert": "Unknown person detected." if status == "Unknown" else None,
        }

    def process_image(self, image_bytes, gallery):
        started = time.perf_counter()
        image = self.decode_image(image_bytes)
        boxes = self.detect_faces(image)
        embeddings = self.embed_faces(image, boxes)

        faces = []
        for box, embedding in zip(boxes, embeddings):
            result = self.recognize_embedding(embedding, gallery)
            faces.append({
                "box": {"x": box[0], "y": box[1], "width": box[2], "height": box[3]},
                **result,
            })

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "detected_face_count": len(boxes),
            "faces": faces,
            "processing_latency_ms": round(elapsed_ms, 2),
        }
