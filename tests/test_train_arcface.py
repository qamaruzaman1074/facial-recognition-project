import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.train_arcface import Faces, load_training_validation_people


class ArcFaceTrainingDataTests(unittest.TestCase):
    def test_training_split_loader_does_not_require_devtest_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            split_dir = Path(directory)
            (split_dir / "peopleTrain.csv").write_text(
                "name,images\nTrainOne,2\nTrainTwo,2\n",
                encoding="utf-8",
            )
            (split_dir / "peopleValidation.csv").write_text(
                "name,images\nValidationOne,2\n",
                encoding="utf-8",
            )

            with patch("src.train_arcface.SPLITS_DIR", split_dir):
                training, validation = load_training_validation_people()

        self.assertEqual(set(training["name"]), {"TrainOne", "TrainTwo"})
        self.assertEqual(set(validation["name"]), {"ValidationOne"})

    def test_face_dataset_includes_only_allowed_training_identities(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for identity in ("TrainOne", "TrainTwo", "ValidationOne"):
                identity_dir = root / identity
                identity_dir.mkdir()
                for index in range(2):
                    Image.new("RGB", (112, 112)).save(
                        identity_dir / f"{identity}_{index:04d}.jpg"
                    )

            dataset = Faces(
                root,
                allowed_identities={"TrainOne", "TrainTwo"},
                min_images=2,
            )

        self.assertEqual(dataset.classes, 2)
        self.assertEqual(len(dataset), 4)
        self.assertTrue(all(path.parent.name != "ValidationOne" for path, _ in dataset.samples))


if __name__ == "__main__":
    unittest.main()
