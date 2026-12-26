"""Train the scratch ResNet-18 embedding model with an ArcFace classifier."""

import argparse
import copy
import itertools
import random
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.align import ALIGNMENT_PIPELINE_ID
from src.checkpoint import load_checkpoint_bundle, save_checkpoint_bundle
from src.dataset import VerificationPairDataset, image_path, image_transform
from src.model import EmbeddingNetwork
from src.preprocessing import SPLITS_DIR
from src.train import evaluate_pairs, select_threshold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PIXEL_NORMALIZATION = {
    "mean": [0.0, 0.0, 0.0],
    "std": [1.0, 1.0, 1.0],
}


class ArcFace(nn.Module):
    """Trainable identity classifier with an additive angular margin."""

    def __init__(self, embedding_dim, identity_count, scale=30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(identity_count, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale

    def forward(self, embeddings, labels, margin):
        cosine = F.linear(embeddings.float(), F.normalize(self.weight, dim=1))
        angles = torch.acos(cosine.clamp(-1 + 1e-6, 1 - 1e-6))
        targets = F.one_hot(labels, cosine.shape[1]).to(dtype=cosine.dtype)
        return F.cross_entropy(
            self.scale * torch.cos(angles + margin * targets),
            labels,
        )


class Faces(Dataset):
    """Load aligned training images belonging only to peopleTrain identities."""

    def __init__(self, root, allowed_identities, min_images, image_size=112):
        self.transform = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomAffine(
                degrees=8,
                translate=(0.05, 0.05),
                scale=(0.9, 1.1),
            ),
            T.ColorJitter(0.3, 0.3, 0.2),
            T.RandomApply([T.GaussianBlur(3)], p=0.2),
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])
        self.samples = []
        self.classes = 0
        allowed_identities = set(allowed_identities)
        for folder in sorted(Path(root).iterdir()):
            if not folder.is_dir() or folder.name not in allowed_identities:
                continue
            files = sorted(
                path
                for path in folder.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if len(files) < min_images:
                continue
            self.samples.extend((path, self.classes) for path in files)
            self.classes += 1
        if self.classes < 2:
            raise ValueError(
                "Training data must contain at least two peopleTrain identities "
                f"with {min_images} or more aligned images."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label


def load_training_validation_people():
    """Load only development training and validation identity lists."""
    train_path = SPLITS_DIR / "peopleTrain.csv"
    validation_path = SPLITS_DIR / "peopleValidation.csv"
    missing = [path.name for path in (train_path, validation_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Prepared identity-wise splits are missing: "
            + ", ".join(missing)
            + ". Run python -m src.preprocessing after alignment."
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


def validation_pairs(root, people, seed=42, max_positive_pairs=10):
    """Build deterministic balanced pairs using validation identities only."""
    rng = random.Random(seed)
    images = {
        name: [
            image_path(root, name, number)
            for number in range(1, int(count) + 1)
        ]
        for name, count in zip(people["name"], people["images"])
    }
    positive_pairs = []
    eligible_names = []
    for name, files in images.items():
        if files:
            eligible_names.append(name)
        combinations = list(itertools.combinations(files, 2))
        positive_pairs.extend(
            rng.sample(combinations, min(max_positive_pairs, len(combinations)))
        )
    if len(eligible_names) < 2 or not positive_pairs:
        raise ValueError("Validation requires at least one genuine pair and two identities.")

    negative_pairs = []
    for _ in positive_pairs:
        first_name, second_name = rng.sample(eligible_names, 2)
        negative_pairs.append((
            rng.choice(images[first_name]),
            rng.choice(images[second_name]),
        ))
    return (
        [(first, second, 1) for first, second in positive_pairs]
        + [(first, second, 0) for first, second in negative_pairs]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Aligned LFW image root")
    parser.add_argument("--val-data", required=True, help="Aligned LFW image root")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--min-images", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 2 or args.lr <= 0 or args.min_images < 1:
        raise ValueError("Epochs, batch size, learning rate, and min-images must be valid.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    train_people, validation_people = load_training_validation_people()
    training_identities = set(train_people["name"])
    validation_identities = set(validation_people["name"])
    if training_identities & validation_identities:
        raise ValueError("Training and validation identities must be disjoint.")

    data = Faces(args.data, training_identities, args.min_images)
    loader = DataLoader(
        data,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
    )
    if len(loader) == 0:
        raise ValueError(
            "Training set is smaller than one full batch; lower --batch-size."
        )
    pairs = DataLoader(
        VerificationPairDataset(
            validation_pairs(args.val_data, validation_people, seed=args.seed),
            image_transform(112, normalization=PIXEL_NORMALIZATION),
        ),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    print(
        f"Device: {device}; training images: {len(data)}; "
        f"training identities: {data.classes}; validation identities: "
        f"{len(validation_identities)}. DevTest files are not read."
    )

    model = EmbeddingNetwork(128).to(device)
    head = ArcFace(128, data.classes).to(device)
    optimizer = torch.optim.SGD(
        [*model.parameters(), *head.parameters()],
        lr=args.lr,
        momentum=0.9,
        weight_decay=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(loader),
    )

    best_auc = float("-inf")
    best_epoch = 0
    best_threshold = None
    best_balanced_accuracy = None
    best_state = None
    history = []
    for epoch in range(args.epochs):
        model.train()
        head.train()
        margin = args.margin * min(1.0, epoch / max(1, args.epochs // 3))
        loss_total = 0.0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = head(model(images), labels, margin)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            loss_total += loss.item()

        distances, pair_labels = evaluate_pairs(model, pairs, device)
        validation_auc = roc_auc_score(pair_labels, [-distance for distance in distances])
        validation_threshold, validation_balanced_accuracy = select_threshold(
            distances,
            pair_labels,
        )
        validation_accuracy = sum(
            (distance <= validation_threshold) == bool(label)
            for distance, label in zip(distances, pair_labels)
        ) / len(pair_labels)
        learning_rate = optimizer.param_groups[0]["lr"]
        epoch_loss = loss_total / len(loader)
        history.append({
            "epoch": epoch + 1,
            "training_loss": epoch_loss,
            "validation_roc_auc": validation_auc,
            "validation_accuracy": validation_accuracy,
            "validation_balanced_accuracy": validation_balanced_accuracy,
            "learning_rate": learning_rate,
        })
        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"loss={epoch_loss:.4f}, validation_auc={validation_auc:.4f}, "
            f"validation_accuracy={validation_accuracy:.4f}, "
            f"learning_rate={learning_rate:.6g}"
        )

        if validation_auc > best_auc:
            best_auc = validation_auc
            best_epoch = epoch + 1
            best_threshold = validation_threshold
            best_balanced_accuracy = validation_balanced_accuracy
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

    if best_state is None or best_threshold is None:
        raise RuntimeError("Training completed without a validation-selected checkpoint.")

    config = {
        "architecture": EmbeddingNetwork.ARCHITECTURE,
        "embedding_dim": 128,
        "input_size": [112, 112],
        "normalization": PIXEL_NORMALIZATION,
        "preprocessing": {
            "pipeline_id": ALIGNMENT_PIPELINE_ID,
            "detector": "OpenCV YuNet",
            "alignment": "five-point similarity transform to 112x112 template",
            "aligned_image_root": str(Path(args.data)),
            "pixel_scaling": "model maps [0, 1] input to [-1, 1]",
        },
        "color_mode": "RGB",
        "pixel_range": [0.0, 1.0],
        "embedding_normalization": "L2",
        "distance_metric": "euclidean",
        "recognition_threshold": best_threshold,
        "same_person_if_distance_at_most": best_threshold,
        "threshold_selection": {
            "method": "maximum identity-disjoint validation balanced accuracy",
            "tie_break": "lower FAR, then lower threshold",
            "data": "peopleValidation.csv pairs only",
            "independent_test_used": False,
        },
        "validation_pair_balanced_accuracy": best_balanced_accuracy,
        "epochs": len(history),
        "best_epoch": best_epoch,
        "best_validation_roc_auc": best_auc,
        "training_split": "peopleTrain.csv identities only",
        "validation_split": "peopleValidation.csv identities only",
        "test_split": "untouched; not read during training",
        "validation_fraction": 0.1,
        "split_random_state": 42,
        "seed": args.seed,
        "optimizer": "SGD with momentum",
        "learning_rate": args.lr,
        "arcface_margin": args.margin,
        "batch_size": args.batch_size,
        "min_images_per_identity": args.min_images,
        "history": history,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_checkpoint_bundle(
        MODELS_DIR / "best_model.pth",
        MODELS_DIR / "config.json",
        best_state,
        config,
    )

    reloaded_state, _, loaded_metadata = load_checkpoint_bundle(
        MODELS_DIR / "best_model.pth",
        MODELS_DIR / "config.json",
        expected_architecture=EmbeddingNetwork.ARCHITECTURE,
        expected_pipeline_id=ALIGNMENT_PIPELINE_ID,
        map_location=device,
    )
    model.load_state_dict(reloaded_state, strict=True)
    print(
        f"Best epoch: {best_epoch}; validation ROC-AUC: {best_auc:.4f}; "
        f"validation threshold: {best_threshold:.6f}; "
        f"fingerprint: {loaded_metadata['model_fingerprint']}"
    )


if __name__ == "__main__":
    main()
