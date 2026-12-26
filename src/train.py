"""Compatibility entry point and validation helpers for scratch ArcFace training."""

import pandas as pd
import torch

from src.preprocessing import SPLITS_DIR


def select_threshold(distances, labels):
    """Choose by validation balanced accuracy, then lower FAR and threshold."""
    if len(distances) != len(labels) or not distances:
        raise ValueError("Threshold selection requires equally sized non-empty inputs.")
    positives = sum(bool(label) for label in labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Threshold selection requires both match and mismatch pairs.")

    candidates = sorted({0.0, *(float(value) for value in distances)})
    best_rank = None
    best_threshold = None
    best_balanced_accuracy = None
    for threshold in candidates:
        predicted = [distance <= threshold for distance in distances]
        false_positives = sum(
            prediction and not bool(label)
            for prediction, label in zip(predicted, labels)
        )
        true_positive_rate = sum(
            prediction and bool(label)
            for prediction, label in zip(predicted, labels)
        ) / positives
        false_accept_rate = false_positives / negatives
        true_negative_rate = sum(
            not prediction and not bool(label)
            for prediction, label in zip(predicted, labels)
        ) / negatives
        balanced_accuracy = (true_positive_rate + true_negative_rate) / 2
        rank = (-balanced_accuracy, false_accept_rate, threshold)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_threshold = threshold
            best_balanced_accuracy = balanced_accuracy
    return best_threshold, best_balanced_accuracy


def load_training_validation_splits():
    """Read only the prepared development training and validation identities."""
    train_path = SPLITS_DIR / "peopleTrain.csv"
    validation_path = SPLITS_DIR / "peopleValidation.csv"
    missing = [path.name for path in (train_path, validation_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Prepared identity-wise training/validation splits are missing: "
            + ", ".join(missing)
        )
    train_people = pd.read_csv(train_path)
    validation_people = pd.read_csv(validation_path)
    for path, frame in (
        (train_path, train_people),
        (validation_path, validation_people),
    ):
        if not {"name", "images"} <= set(frame.columns):
            raise ValueError(f"{path.name} must contain name and images columns.")
        if frame["name"].duplicated().any():
            raise ValueError(f"{path.name} contains duplicate identities.")
    if set(train_people["name"]) & set(validation_people["name"]):
        raise ValueError("Training and validation identities must be disjoint.")
    return train_people, validation_people


def evaluate_pairs(model, loader, device):
    """Compute Euclidean distances for validation pairs."""
    model.eval()
    distances = []
    labels = []
    with torch.inference_mode():
        for first_images, second_images, same_person in loader:
            first_embeddings = model(first_images.to(device))
            second_embeddings = model(second_images.to(device))
            distances.extend(torch.linalg.vector_norm(
                first_embeddings - second_embeddings,
                dim=1,
            ).cpu().tolist())
            labels.extend(same_person.tolist())
    return distances, labels


def main(argv=None):
    from src.train_arcface import main as train_arcface

    return train_arcface(argv)


if __name__ == "__main__":
    main()
