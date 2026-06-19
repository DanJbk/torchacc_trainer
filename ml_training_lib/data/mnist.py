from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


@dataclass
class MNISTDatasets:
    train: Dataset
    eval: Dataset


class SegmentationMNISTDataset(Dataset):
    def __init__(self, base_dataset: Dataset, threshold: float = 0.5) -> None:
        self.base_dataset = base_dataset
        self.threshold = threshold

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        image, _ = self.base_dataset[idx]
        mask = (image > self.threshold).float()
        return image, mask


class DiffusionMNISTDataset(Dataset):
    def __init__(self, base_dataset: Dataset) -> None:
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        image, _ = self.base_dataset[idx]
        return image


def _base_mnist(root: Path, train: bool):
    return datasets.MNIST(
        root=str(root),
        train=train,
        download=True,
        transform=transforms.ToTensor(),
    )


def get_mnist_classification_dataset(data_root: str = "./datasets") -> MNISTDatasets:
    root = Path(data_root)
    return MNISTDatasets(
        train=_base_mnist(root=root, train=True),
        eval=_base_mnist(root=root, train=False),
    )


def get_mnist_segmentation_datasets(data_root: str = "./datasets") -> MNISTDatasets:
    root = Path(data_root)
    train_base = _base_mnist(root=root, train=True)
    eval_base = _base_mnist(root=root, train=False)
    return MNISTDatasets(
        train=SegmentationMNISTDataset(train_base),
        eval=SegmentationMNISTDataset(eval_base),
    )


def get_mnist_diffusion_datasets(data_root: str = "./datasets") -> MNISTDatasets:
    root = Path(data_root)
    train_base = _base_mnist(root=root, train=True)
    eval_base = _base_mnist(root=root, train=False)
    return MNISTDatasets(
        train=DiffusionMNISTDataset(train_base),
        eval=DiffusionMNISTDataset(eval_base),
    )
