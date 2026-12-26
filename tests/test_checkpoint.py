import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.checkpoint import (
    create_checkpoint_bundle,
    load_checkpoint_bundle,
    save_checkpoint_bundle,
)
from src.evaluation import main as evaluate_model
from src.model import EmbeddingNetwork


def valid_config(pipeline_id="test-pipeline"):
    return {
        "architecture": EmbeddingNetwork.ARCHITECTURE,
        "embedding_dim": 2,
        "input_size": [112, 112],
        "normalization": {"mean": [0.5] * 3, "std": [0.5] * 3},
        "preprocessing": {"pipeline_id": pipeline_id},
        "epochs": 4,
        "best_epoch": 3,
        "best_validation_roc_auc": 0.75,
        "recognition_threshold": 0.6,
    }


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_round_trip_keeps_config_metadata_and_fingerprint_in_sync(self):
        state_dict = {
            "embedding.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "embedding.num_batches_tracked": torch.tensor(5, dtype=torch.int64),
        }
        config = valid_config()

        with tempfile.TemporaryDirectory() as directory:
            weights_path = Path(directory) / "best_model.pth"
            config_path = Path(directory) / "config.json"
            saved_metadata = save_checkpoint_bundle(
                weights_path,
                config_path,
                state_dict,
                config,
            )
            loaded_state, loaded_config, loaded_metadata = load_checkpoint_bundle(
                weights_path,
                config_path,
                expected_architecture=EmbeddingNetwork.ARCHITECTURE,
                expected_pipeline_id="test-pipeline",
            )

        self.assertEqual(saved_metadata, loaded_metadata)
        self.assertEqual(
            loaded_config["checkpoint_metadata"]["model_fingerprint"],
            loaded_config["model_fingerprint"],
        )
        torch.testing.assert_close(
            loaded_state["embedding.weight"],
            state_dict["embedding.weight"],
        )

    def test_saving_new_bundle_preserves_existing_model_and_config_files(self):
        state_dict = {"weight": torch.ones(2)}
        config = valid_config()

        with tempfile.TemporaryDirectory() as directory:
            weights_path = Path(directory) / "best_model.pth"
            config_path = Path(directory) / "config.json"
            weights_path.write_bytes(b"previous model file")
            config_path.write_text('{"previous": true}', encoding="utf-8")

            save_checkpoint_bundle(weights_path, config_path, state_dict, config)

            backups = list(Path(directory).glob("*.previous-*"))
            self.assertEqual(len(backups), 2)
            self.assertIn(b"previous model file", [
                path.read_bytes() for path in backups if path.suffix == ".pth"
            ])
            self.assertIn(
                '{"previous": true}',
                [
                    path.read_text(encoding="utf-8")
                    for path in backups
                    if path.suffix == ".json"
                ],
            )

    def test_loader_rejects_config_metadata_mismatch(self):
        state_dict = {"weight": torch.ones(2)}
        config = valid_config()
        payload = create_checkpoint_bundle(state_dict, config)
        config["recognition_threshold"] = 0.7

        with tempfile.TemporaryDirectory() as directory:
            weights_path = Path(directory) / "best_model.pth"
            config_path = Path(directory) / "config.json"
            torch.save(payload, weights_path)
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "recognition_threshold"):
                load_checkpoint_bundle(weights_path, config_path)

    def test_loader_rejects_changed_checkpoint_weights(self):
        state_dict = {"weight": torch.ones(2)}
        config = valid_config()
        payload = create_checkpoint_bundle(state_dict, config)
        payload["model_state_dict"]["weight"][0] = 2.0

        with tempfile.TemporaryDirectory() as directory:
            weights_path = Path(directory) / "best_model.pth"
            config_path = Path(directory) / "config.json"
            torch.save(payload, weights_path)
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "tensor fingerprint"):
                load_checkpoint_bundle(weights_path, config_path)

    def test_loader_rejects_legacy_raw_state_dict(self):
        with tempfile.TemporaryDirectory() as directory:
            weights_path = Path(directory) / "best_model.pth"
            config_path = Path(directory) / "config.json"
            torch.save({"weight": torch.ones(2)}, weights_path)
            config_path.write_text(json.dumps(valid_config()), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Retrain with the current"):
                load_checkpoint_bundle(weights_path, config_path)

    def test_evaluation_rejects_wrong_preprocessing_before_reading_devtest(self):
        config = valid_config(pipeline_id="old-pipeline")
        payload = create_checkpoint_bundle({"weight": torch.ones(2)}, config)

        with tempfile.TemporaryDirectory() as directory:
            weights_path = Path(directory) / "best_model.pth"
            config_path = Path(directory) / "config.json"
            torch.save(payload, weights_path)
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with (
                patch("src.evaluation.WEIGHTS_PATH", weights_path),
                patch("src.evaluation.CONFIG_PATH", config_path),
                patch("src.evaluation.load_lfw_verification_pairs") as load_test_pairs,
            ):
                with self.assertRaisesRegex(ValueError, "preprocessing pipeline"):
                    evaluate_model()
            load_test_pairs.assert_not_called()


if __name__ == "__main__":
    unittest.main()
