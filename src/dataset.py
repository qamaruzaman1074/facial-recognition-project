"""LFW image datasets, identity-aware batches, and verification-pair loading."""

import math
import random
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import (
    ColorJitter,
    Compose,
    Normalize,
    RandomAffine,
    RandomGrayscale,
    RandomHorizontalFlip,
    Resize,
    ToTensor,
)

DEFAULT_IMAGE_SIZE = 112
DEFAULT_NORMALIZATION = {
    "mean": [0.5, 0.5, 0.5],
    "std": [0.5, 0.5, 0.5],
}


def image_path(image_root, person, number):
    return Path(image_root) / person / f"{person}_{int(number):04d}.jpg"


def image_transform(
    image_size=DEFAULT_IMAGE_SIZE,
    training=False,
    normalization=None,
):
    normalization = (
        DEFAULT_NORMALIZATION
        if normalization is None
        else normalization
    )
    if not {"mean", "std"} <= set(normalization):
        raise ValueError("Image normalization must define mean and std.")
    mean = tuple(float(value) for value in normalization["mean"])
    std = tuple(float(value) for value in normalization["std"])
    if (
        image_size <= 0
        or len(mean) != 3
        or len(std) != 3
        or any(not math.isfinite(value) for value in mean + std)
        or any(value <= 0 for value in std)
    ):
        raise ValueError(
            "Image size must be positive; normalization requires three finite "
            "means and positive standard deviations."
        )

    transforms = [Resize((image_size, image_size))]
    if training:
        transforms.extend((
            RandomHorizontalFlip(p=0.5),
            RandomAffine(
                degrees=5,
                translate=(0.03, 0.03),
                scale=(0.95, 1.05),
            ),
            ColorJitter(brightness=0.12, contrast=0.12),
            RandomGrayscale(p=0.05),
        ))
    transforms.extend((
        ToTensor(),
        Normalize(mean=mean, std=std),
    ))
    return Compose(transforms)


class LFWImageDataset(Dataset):
    """Load individual face images with identity labels."""

    def __init__(self, people, image_root, transform, face_preprocessor=None):
        self.image_root = Path(image_root)
        self.transform = transform
        self.face_preprocessor = face_preprocessor
        self.people = []
        self.samples = []
        self.indices_by_identity = {}

        for person, image_count in zip(people["name"], people["images"]):
            image_count = int(image_count)
            if image_count < 2:
                continue
            label = len(self.people)
            self.people.append(person)
            self.indices_by_identity[label] = []
            for number in range(1, image_count + 1):
                path = image_path(self.image_root, person, number)
                if not path.is_file():
                    raise FileNotFoundError(f"LFW image listed in metadata is missing: {path}")
                index = len(self.samples)
                self.samples.append((path, label))
                self.indices_by_identity[label].append(index)

        if len(self.people) < 2:
            raise ValueError("At least two identities with two images are required.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        if self.face_preprocessor is None:
            with Image.open(path) as image:
                image = image.convert("RGB")
        else:
            image = self.face_preprocessor.crop_lfw_path(path)
        tensor = self.transform(image)
        return tensor, label


class IdentityBatchSampler(Sampler):
    """Build batches with multiple images from each of several identities."""

    def __init__(
        self,
        dataset,
        identities_per_batch=16,
        images_per_identity=3,
        batches_per_epoch=None,
        seed=42,
    ):
        if identities_per_batch < 2 or images_per_identity < 2:
            raise ValueError("Batches require at least two identities and two images each.")
        available = dataset.indices_by_identity
        effective_images_per_identity = images_per_identity
        while effective_images_per_identity >= 2:
            identity_indices = {
                label: indices
                for label, indices in available.items()
                if len(indices) >= effective_images_per_identity
            }
            if len(identity_indices) >= identities_per_batch:
                break
            effective_images_per_identity -= 1
        if effective_images_per_identity < 2:
            raise ValueError(
                f"Need at least {identities_per_batch} identities with two images each."
            )
        self.identity_indices = identity_indices
        self.identities_per_batch = identities_per_batch
        self.images_per_identity = effective_images_per_identity
        self.requested_images_per_identity = images_per_identity
        self.seed = seed
        self.epoch = 0
        if len(self.identity_indices) < identities_per_batch:
            raise ValueError(
                f"Need at least {identities_per_batch} identities with "
                f"{images_per_identity} images each."
            )
        self.batches_per_epoch = batches_per_epoch or max(
            1,
            len(dataset) // (identities_per_batch * images_per_identity),
        )

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.batches_per_epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        identity_labels = list(self.identity_indices)
        for _ in range(self.batches_per_epoch):
            selected = rng.sample(identity_labels, self.identities_per_batch)
            batch = []
            for label in selected:
                batch.extend(rng.sample(
                    self.identity_indices[label],
                    self.images_per_identity,
                ))
            yield batch


class VerificationPairDataset(Dataset):
    """Load same-person and different-person verification pairs."""

    def __init__(self, pairs, transform, face_preprocessor=None):
        self.pairs = pairs
        self.transform = transform
        self.face_preprocessor = face_preprocessor

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        first_path, second_path, same_person = self.pairs[index]
        if self.face_preprocessor is None:
            with Image.open(first_path) as first_image:
                first_image = first_image.convert("RGB")
            with Image.open(second_path) as second_image:
                second_image = second_image.convert("RGB")
        else:
            first_image = self.face_preprocessor.crop_lfw_path(first_path)
            second_image = self.face_preprocessor.crop_lfw_path(second_path)
        first = self.transform(first_image)
        second = self.transform(second_image)
        return first, second, int(same_person)


def load_lfw_verification_pairs(image_root, splits_dir, split="DevTest"):
    """Read official LFW match and mismatch pair CSVs."""
    splits_dir = Path(splits_dir)
    match_path = splits_dir / f"matchpairs{split}.csv"
    mismatch_path = splits_dir / f"mismatchpairs{split}.csv"
    for path in (match_path, mismatch_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required LFW verification file is missing: {path}")

    pairs = []
    identities = set()
    matches = pd.read_csv(match_path)
    mismatches = pd.read_csv(mismatch_path)
    for row in matches.itertuples(index=False):
        name, first_number, second_number = row
        pairs.append((
            image_path(image_root, name, first_number),
            image_path(image_root, name, second_number),
            1,
        ))
        identities.add(name)
    for row in mismatches.itertuples(index=False):
        first_name, first_number, second_name, second_number = row
        pairs.append((
            image_path(image_root, first_name, first_number),
            image_path(image_root, second_name, second_number),
            0,
        ))
        identities.update((first_name, second_name))

    if not pairs:
        raise ValueError(f"No verification pairs were found for {split}.")
    missing = [str(path) for first, second, _ in pairs for path in (first, second)
               if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Verification pair image is missing: {missing[0]}")
    return pairs, identities


def create_identity_verification_pairs(people, image_root):
    """Create balanced positive/negative pairs from a held-out identity split."""
    eligible = [
        person for person, count in zip(people["name"], people["images"])
        if int(count) >= 2
    ]
    if len(eligible) < 2:
        raise ValueError("Validation needs at least two identities with two images.")

    pairs = []
    for index, person in enumerate(eligible):
        next_person = eligible[(index + 1) % len(eligible)]
        pairs.append((
            image_path(image_root, person, 1),
            image_path(image_root, person, 2),
            1,
        ))
        pairs.append((
            image_path(image_root, person, 1),
            image_path(image_root, next_person, 1),
            0,
        ))
    return pairs
