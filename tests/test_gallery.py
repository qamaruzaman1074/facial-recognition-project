import tempfile
import unittest

import numpy as np

from src.backend.gallery import Gallery


class GalleryTests(unittest.TestCase):
    def test_stale_embeddings_are_hidden_and_replaced_on_reenrollment(self):
        with tempfile.TemporaryDirectory() as directory:
            gallery = Gallery(directory)
            gallery.enroll("Qamar", np.asarray([1.0, 0.0]), "pic.jpeg")
            gallery.active_model_fingerprint = "new-model"

            self.assertIsNone(gallery.get_embeddings("Qamar"))

            gallery.enroll(
                "Qamar",
                np.asarray([0.0, 1.0]),
                "new-enrollment.jpeg",
                model_fingerprint="new-model",
            )

            np.testing.assert_array_equal(
                gallery.get_embeddings("Qamar"),
                np.asarray([[0.0, 1.0]], dtype=np.float32),
            )
            self.assertEqual(gallery.identity_summary()[0]["embedding_count"], 1)
            self.assertEqual(
                gallery.metadata["identities"]["Qamar"]["image_files"],
                ["new-enrollment.jpeg"],
            )

    def test_prune_stale_embeddings_preserves_active_model_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            gallery = Gallery(directory)
            gallery.enroll(
                "Current",
                np.asarray([1.0, 0.0]),
                "current.jpeg",
                model_fingerprint="active",
            )
            gallery.enroll(
                "Old",
                np.asarray([0.0, 1.0]),
                "old.jpeg",
                model_fingerprint="previous",
            )
            gallery.active_model_fingerprint = "active"

            result = gallery.prune_stale_embeddings("active")

            self.assertEqual(result["identities_removed"], 1)
            self.assertEqual(result["embeddings_removed"], 1)
            self.assertEqual(gallery.list_names(), ["Current"])
            np.testing.assert_array_equal(
                gallery.get_embeddings("Current"),
                np.asarray([[1.0, 0.0]], dtype=np.float32),
            )


if __name__ == "__main__":
    unittest.main()
