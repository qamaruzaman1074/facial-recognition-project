"""Compare recognition thresholds using only the prepared validation split."""

import csv
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.checkpoint import load_checkpoint_bundle
from src.dataset import (
    VerificationPairDataset,
    image_transform,
)
from src.align import ALIGNMENT_PIPELINE_ID
from src.model import EmbeddingNetwork
from src.preprocessing import IMAGE_DIR, SPLITS_DIR
from src.train_arcface import validation_pairs

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
WEIGHTS_PATH = MODELS_DIR / "best_model.pth"
CONFIG_PATH = MODELS_DIR / "config.json"


def threshold_metrics(distances, labels, threshold):
    if not distances or len(distances) != len(labels):
        raise ValueError("Threshold metrics require equally sized non-empty inputs.")
    if not any(labels) or all(labels):
        raise ValueError("Threshold metrics require genuine and impostor pairs.")

    true_positive = sum(
        distance <= threshold and bool(label)
        for distance, label in zip(distances, labels)
    )
    false_positive = sum(
        distance <= threshold and not bool(label)
        for distance, label in zip(distances, labels)
    )
    false_negative = sum(
        distance > threshold and bool(label)
        for distance, label in zip(distances, labels)
    )
    true_negative = sum(
        distance > threshold and not bool(label)
        for distance, label in zip(distances, labels)
    )

    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    far = false_positive / max(1, false_positive + true_negative)
    frr = false_negative / max(1, false_negative + true_positive)
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    accuracy = (true_positive + true_negative) / len(labels)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy,
        "far": far,
        "frr": frr,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "balanced_accuracy": ((1 - far) + recall) / 2,
    }


def recommend_threshold(rows):
    if not rows:
        raise ValueError("At least one threshold result is required.")
    return min(
        rows,
        key=lambda row: (
            -row["balanced_accuracy"],
            row["far"],
            row["threshold"],
        ),
    )


def evaluate_validation_distances():
    if not WEIGHTS_PATH.is_file() or not CONFIG_PATH.is_file():
        raise FileNotFoundError("The trained checkpoint and configuration are required.")
    validation_path = SPLITS_DIR / "peopleValidation.csv"
    if not validation_path.is_file():
        raise FileNotFoundError(
            "The prepared peopleValidation.csv split is required; run training first."
        )

    state_dict, config, _ = load_checkpoint_bundle(
        WEIGHTS_PATH,
        CONFIG_PATH,
        expected_architecture=EmbeddingNetwork.ARCHITECTURE,
        expected_pipeline_id=ALIGNMENT_PIPELINE_ID,
    )

    validation_people = pd.read_csv(validation_path)
    pairs = validation_pairs(
        IMAGE_DIR,
        validation_people,
        seed=config.get("seed", 42),
    )
    dataset = VerificationPairDataset(
        pairs,
        image_transform(
            config["input_size"][0],
            normalization=config["normalization"],
        ),
    )
    loader = DataLoader(
        dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = EmbeddingNetwork(
        embedding_dim=config["embedding_dim"],
        architecture=config["architecture"],
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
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
    return distances, labels, float(config["recognition_threshold"])


def main():
    distances, labels, current_threshold = evaluate_validation_distances()
    candidates = sorted({0.0, current_threshold, *map(float, distances)})
    rows = [threshold_metrics(distances, labels, threshold) for threshold in candidates]
    recommended = recommend_threshold(rows)
    for row in rows:
        row["recommended"] = row["threshold"] == recommended["threshold"]

    report_path = RESULTS_DIR / "validation_threshold_comparison.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "threshold",
        "validation_pairs",
        "accuracy_percent",
        "far_percent",
        "frr_percent",
        "precision_percent",
        "recall_percent",
        "f1_score_percent",
        "balanced_accuracy_percent",
        "recommended",
    ]
    with report_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "threshold": f"{row['threshold']:.8f}",
                "validation_pairs": len(labels),
                "accuracy_percent": f"{row['accuracy'] * 100:.2f}",
                "far_percent": f"{row['far'] * 100:.2f}",
                "frr_percent": f"{row['frr'] * 100:.2f}",
                "precision_percent": f"{row['precision'] * 100:.2f}",
                "recall_percent": f"{row['recall'] * 100:.2f}",
                "f1_score_percent": f"{row['f1_score'] * 100:.2f}",
                "balanced_accuracy_percent": f"{row['balanced_accuracy'] * 100:.2f}",
                "recommended": row["recommended"],
            })

    current = next(row for row in rows if row["threshold"] == current_threshold)
    print(f"Validation pairs: {len(labels)}")
    print(
        f"Current threshold {current_threshold:.6f}: "
        f"accuracy={current['accuracy']:.4f}, FAR={current['far']:.4f}, "
        f"FRR={current['frr']:.4f}, F1={current['f1_score']:.4f}, "
        f"balanced_accuracy={current['balanced_accuracy']:.4f}"
    )
    print(
        "Recommended by validation balanced accuracy "
        "(ties: lower FAR, then lower threshold): "
        f"{recommended['threshold']:.6f}; "
        f"accuracy={recommended['accuracy']:.4f}, "
        f"FAR={recommended['far']:.4f}, FRR={recommended['frr']:.4f}, "
        f"precision={recommended['precision']:.4f}, "
        f"recall={recommended['recall']:.4f}, "
        f"F1={recommended['f1_score']:.4f}"
    )
    print(f"Validation-only report: {report_path}")


if __name__ == "__main__":
    main()