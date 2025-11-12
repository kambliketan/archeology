"""Data utilities for the BritishMuseum-white image classification dataset."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from datasets import DatasetDict, load_dataset
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DatasetArtifacts:
    train_loader: DataLoader
    val_loader: DataLoader
    label_names: List[str]


def _build_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.1)),
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.1)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return train_transform, eval_transform


class HFImageClassificationDataset(Dataset):
    """Thin wrapper to apply torchvision transforms to Hugging Face image data."""

    def __init__(self, split, transform: transforms.Compose):
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, idx: int):
        sample = self.split[idx]
        image = sample["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")
        image = self.transform(image)
        label = int(sample["label"])
        return image, label


def normalize_label_value(value) -> str:
    if value is None:
        return "Unknown"
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else "Unknown"
    return str(value)


def _prepare_label_column(
    dataset: DatasetDict, label_column: str, top_k_labels: Optional[int] = None
) -> Tuple[DatasetDict, List[str]]:
    if "train" not in dataset:
        raise ValueError("Dataset must contain a 'train' split.")
    if label_column not in dataset["train"].column_names:
        raise ValueError(f"Dataset is missing the '{label_column}' column.")

    def _normalize(batch):
        return {label_column: [normalize_label_value(v) for v in batch[label_column]]}

    dataset = dataset.map(_normalize, batched=True, desc=f"Normalizing '{label_column}' labels")

    if top_k_labels is not None and top_k_labels <= 0:
        top_k_labels = None

    if top_k_labels is not None:
        counts = Counter(dataset["train"][label_column])
        top_labels = [label for label, _ in counts.most_common(top_k_labels)]
        label_set = set(top_labels)

        def _keep(example, *, _label_set=label_set):
            return example[label_column] in _label_set

        dataset = dataset.filter(_keep, desc=f"Filtering to top {len(top_labels)} '{label_column}' labels")

    dataset = dataset.class_encode_column(label_column)
    dataset = dataset.rename_column(label_column, "label")

    label_info = dataset["train"].features["label"]
    label_names = list(label_info.names)
    return dataset, label_names


def _ensure_validation_split(dataset: DatasetDict, val_split: float, seed: int) -> DatasetDict:
    if "validation" in dataset:
        return dataset

    if "train" not in dataset:
        raise ValueError("Dataset must contain a 'train' split.")

    split_dict = dataset["train"].train_test_split(
        test_size=val_split,
        seed=seed,
        stratify_by_column="label",
    )
    dataset["train"] = split_dict["train"]
    dataset["validation"] = split_dict["test"]
    return dataset


def prepare_dataloaders(
    dataset_name: str = "ArtifactClfDurham/BritishMuseum-white",
    image_size: int = 224,
    batch_size: int = 32,
    val_split: float = 0.15,
    seed: int = 42,
    num_workers: int = 4,
    cache_dir: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    label_column: str = "Culture",
    top_k_labels: Optional[int] = None,
) -> DatasetArtifacts:
    if not 0 < val_split < 1:
        raise ValueError("val_split must be between 0 and 1.")

    dataset = load_dataset(dataset_name, cache_dir=cache_dir)
    dataset, label_names = _prepare_label_column(dataset, label_column, top_k_labels=top_k_labels)
    dataset = _ensure_validation_split(dataset, val_split, seed)

    if max_train_samples is not None:
        max_train = min(max_train_samples, len(dataset["train"]))
        dataset["train"] = dataset["train"].select(range(max_train))
    if max_val_samples is not None:
        max_val = min(max_val_samples, len(dataset["validation"]))
        dataset["validation"] = dataset["validation"].select(range(max_val))

    train_transform, eval_transform = _build_transforms(image_size)

    train_ds = HFImageClassificationDataset(dataset["train"], train_transform)
    val_ds = HFImageClassificationDataset(dataset["validation"], eval_transform)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return DatasetArtifacts(train_loader=train_loader, val_loader=val_loader, label_names=label_names)
