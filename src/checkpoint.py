"""Save and validate model weights together with their configuration metadata."""

import hashlib
import json
from pathlib import Path
import shutil

import torch

CHECKPOINT_FORMAT_VERSION = 1
CHECKPOINT_METADATA_FIELDS = (
    "checkpoint_format_version",
    "architecture",
    "embedding_dim",
    "input_size",
    "normalization",
    "preprocessing_pipeline_id",
    "epochs",
    "best_epoch",
    "best_validation_roc_auc",
    "recognition_threshold",
    "model_fingerprint",
)


def model_state_fingerprint(state_dict):
    """Hash tensor names, shapes, dtypes, and values deterministically."""
    digest = hashlib.sha256()
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint model_state_dict must be a non-empty mapping.")

    for name in sorted(state_dict):
        tensor = state_dict[name]
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("Checkpoint model_state_dict must contain named tensors.")
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def create_checkpoint_bundle(state_dict, config):
    """Attach the same run metadata to a checkpoint and its JSON config."""
    preprocessing = config.get("preprocessing")
    if not isinstance(preprocessing, dict) or not preprocessing.get("pipeline_id"):
        raise ValueError("Model configuration must include preprocessing.pipeline_id.")

    metadata = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": config["architecture"],
        "embedding_dim": int(config["embedding_dim"]),
        "input_size": list(config["input_size"]),
        "normalization": config["normalization"],
        "preprocessing_pipeline_id": preprocessing["pipeline_id"],
        "epochs": int(config["epochs"]),
        "best_epoch": int(config["best_epoch"]),
        "best_validation_roc_auc": float(config["best_validation_roc_auc"]),
        "recognition_threshold": float(config["recognition_threshold"]),
        "model_fingerprint": model_state_fingerprint(state_dict),
    }
    config["checkpoint_format_version"] = CHECKPOINT_FORMAT_VERSION
    config["model_fingerprint"] = metadata["model_fingerprint"]
    config["checkpoint_metadata"] = {
        key: metadata[key]
        for key in CHECKPOINT_METADATA_FIELDS
    }
    return {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": state_dict,
        "metadata": metadata,
    }


def _validate_checkpoint_metadata(payload, config, expected_architecture, expected_pipeline_id):
    if not isinstance(payload, dict) or payload.get(
        "checkpoint_format_version"
    ) != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "Checkpoint is not a supported metadata bundle. "
            "Retrain with the current training code."
        )
    state_dict = payload.get("model_state_dict")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint is missing its metadata.")
    if metadata.get("checkpoint_format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("Checkpoint metadata has an unsupported format version.")

    checkpoint_fingerprint = model_state_fingerprint(state_dict)
    if metadata.get("model_fingerprint") != checkpoint_fingerprint:
        raise ValueError("Checkpoint tensor fingerprint does not match its metadata.")

    config_metadata = config.get("checkpoint_metadata")
    if not isinstance(config_metadata, dict):
        raise ValueError("Model configuration is missing checkpoint_metadata.")
    missing_fields = [
        field
        for field in CHECKPOINT_METADATA_FIELDS
        if field not in metadata or field not in config_metadata
    ]
    if missing_fields:
        raise ValueError(
            "Checkpoint metadata is missing required fields: "
            + ", ".join(missing_fields)
        )
    if config_metadata != {
        key: metadata.get(key)
        for key in CHECKPOINT_METADATA_FIELDS
    }:
        raise ValueError("Checkpoint metadata does not match the model configuration.")

    expected_config_values = {
        "checkpoint_format_version": config.get("checkpoint_format_version"),
        "architecture": config.get("architecture"),
        "embedding_dim": config.get("embedding_dim"),
        "input_size": config.get("input_size"),
        "normalization": config.get("normalization"),
        "preprocessing_pipeline_id": config.get("preprocessing", {}).get("pipeline_id"),
        "epochs": config.get("epochs"),
        "best_epoch": config.get("best_epoch"),
        "best_validation_roc_auc": config.get("best_validation_roc_auc"),
        "recognition_threshold": config.get("recognition_threshold"),
        "model_fingerprint": config.get("model_fingerprint"),
    }
    for field, config_value in expected_config_values.items():
        if metadata.get(field) != config_value:
            raise ValueError(
                f"Checkpoint metadata field {field!r} does not match model configuration."
            )

    if expected_architecture is not None and metadata["architecture"] != expected_architecture:
        raise ValueError(
            "Checkpoint architecture does not match the current model implementation."
        )
    if expected_pipeline_id is not None and (
        metadata["preprocessing_pipeline_id"] != expected_pipeline_id
    ):
        raise ValueError(
            "Checkpoint preprocessing pipeline does not match the current pipeline."
        )
    return state_dict, metadata


def load_checkpoint_bundle(
    weights_path,
    config_path,
    expected_architecture=None,
    expected_pipeline_id=None,
    map_location="cpu",
):
    """Load a checkpoint only when its weights and config metadata agree."""
    weights_path = Path(weights_path)
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    payload = torch.load(
        weights_path,
        map_location=map_location,
        weights_only=True,
    )
    state_dict, metadata = _validate_checkpoint_metadata(
        payload,
        config,
        expected_architecture,
        expected_pipeline_id,
    )
    return state_dict, config, metadata


def save_checkpoint_bundle(weights_path, config_path, state_dict, config):
    """Write checkpoint and config temp files before replacing either artifact."""
    weights_path = Path(weights_path)
    config_path = Path(config_path)
    payload = create_checkpoint_bundle(state_dict, config)
    existing_digest = hashlib.sha256()
    existing_files = []
    for path in (weights_path, config_path):
        if path.is_file():
            existing_files.append(path)
            existing_digest.update(path.read_bytes())
    if existing_files:
        suffix = existing_digest.hexdigest()[:12]
        for path in existing_files:
            backup = path.with_name(f"{path.stem}.previous-{suffix}{path.suffix}")
            if not backup.exists():
                shutil.copy2(path, backup)

    temporary_weights = weights_path.with_name(weights_path.name + ".tmp")
    temporary_config = config_path.with_name(config_path.name + ".tmp")
    try:
        torch.save(payload, temporary_weights)
        with temporary_config.open("w", encoding="utf-8") as file:
            json.dump(config, file, indent=2)
        temporary_weights.replace(weights_path)
        temporary_config.replace(config_path)
    finally:
        temporary_weights.unlink(missing_ok=True)
        temporary_config.unlink(missing_ok=True)
    return payload["metadata"]
