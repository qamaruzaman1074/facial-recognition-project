import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.dataset import IdentityBatchSampler, image_transform
from src.loss import triplet_loss
from src.mining import mine_triplets
from src.model import EmbeddingNetwork
from src.train import load_training_validation_splits, select_threshold


class ModelTests(unittest.TestCase):
    def test_embeddings_are_normalized(self):
        model = EmbeddingNetwork(embedding_dim=16).eval()
        with torch.inference_mode():
            embeddings = model(torch.rand(3, 3, 112, 112))
        self.assertEqual(tuple(embeddings.shape), (3, 16))
        torch.testing.assert_close(
            torch.linalg.vector_norm(embeddings, dim=1),
            torch.ones(3),
        )

    def test_triplet_loss_has_zero_and_positive_cases(self):
        anchor = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
        positive = torch.tensor([[0.1, 0.0], [0.8, 0.0]])
        negative = torch.tensor([[0.8, 0.0], [0.1, 0.0]])
        losses = triplet_loss(anchor, positive, negative, margin=0.2, reduction="none")
        self.assertAlmostEqual(float(losses[0]), 0.0)
        self.assertGreater(float(losses[1]), 0.0)

    def test_mining_modes_select_expected_negative_distances(self):
        embeddings = torch.tensor([
            [0.0, 0.0],
            [0.2, 0.0],
            [0.1, 0.0],
            [0.45, 0.0],
            [0.8, 0.0],
        ])
        labels = torch.tensor([0, 0, 1, 1, 1])
        anchor = 0

        hard = mine_triplets(embeddings, labels, margin=0.4, strategy="hard")
        semi_hard = mine_triplets(
            embeddings, labels, margin=0.4, strategy="semi-hard"
        )
        easy = mine_triplets(embeddings, labels, margin=0.4, strategy="easy")

        hard_negative = hard[hard[:, 0] == anchor][0, 2]
        semi_negative = semi_hard[semi_hard[:, 0] == anchor][0, 2]
        easy_negative = easy[easy[:, 0] == anchor][0, 2]
        distances = torch.cdist(embeddings, embeddings)
        self.assertLess(float(distances[anchor, hard_negative]), 0.2)
        self.assertGreater(float(distances[anchor, semi_negative]), 0.2)
        self.assertLess(float(distances[anchor, semi_negative]), 0.6)
        self.assertGreaterEqual(float(distances[anchor, easy_negative]), 0.6)
        self.assertLessEqual(
            float(distances[anchor, hard_negative]),
            float(distances[anchor, hard[hard[:, 0] == anchor][0, 1]]),
        )

    def test_threshold_uses_both_validation_classes(self):
        threshold, balanced_accuracy = select_threshold(
            [0.1, 0.2, 0.8, 0.9],
            [1, 1, 0, 0],
        )
        self.assertAlmostEqual(threshold, 0.2)
        self.assertEqual(balanced_accuracy, 1.0)

    def test_validation_threshold_tie_prefers_lower_false_accept_rate(self):
        threshold, balanced_accuracy = select_threshold(
            [0.1, 0.3, 0.2, 0.4],
            [1, 1, 0, 0],
        )

        self.assertAlmostEqual(threshold, 0.1)
        self.assertEqual(balanced_accuracy, 0.75)

    def test_image_transform_resizes_and_normalizes_to_configured_range(self):
        transform = image_transform(112)
        tensor = transform(Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)))

        self.assertEqual(tuple(tensor.shape), (3, 112, 112))
        torch.testing.assert_close(tensor, torch.full_like(tensor, -1.0))

    def test_sampler_falls_back_to_available_identity_images(self):
        class DatasetStub:
            indices_by_identity = {
                0: [0, 1],
                1: [2, 3],
                2: [4, 5, 6],
            }

            def __len__(self):
                return 7

        sampler = IdentityBatchSampler(
            DatasetStub(),
            identities_per_batch=2,
            images_per_identity=3,
            batches_per_epoch=1,
        )

        self.assertEqual(sampler.images_per_identity, 2)
        self.assertEqual(len(next(iter(sampler))), 4)

    def test_training_split_loader_does_not_require_devtest_files(self):
        with tempfile.TemporaryDirectory() as directory:
            split_dir = Path(directory)
            (split_dir / "peopleTrain.csv").write_text(
                "name,images\nTrainPerson,2\n",
                encoding="utf-8",
            )
            (split_dir / "peopleValidation.csv").write_text(
                "name,images\nValidationPerson,2\n",
                encoding="utf-8",
            )

            with patch("src.train.SPLITS_DIR", split_dir):
                training, validation = load_training_validation_splits()

        self.assertEqual(training.iloc[0]["name"], "TrainPerson")
        self.assertEqual(validation.iloc[0]["name"], "ValidationPerson")


if __name__ == "__main__":
    unittest.main()
