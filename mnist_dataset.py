# mnist_dataset.py

from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class MnistDataset(Dataset):
    """
    Loads colored MNIST images recursively from a directory
    (handles per-digit subfolders like dataset/training/0, /1, ...).
    No labels are returned since DCGAN training is unsupervised.
    """

    def __init__(
        self,
        split: str,
        im_path: str,
        im_size: int,
        im_channels: int,
        im_ext: str = "png",
    ):
        self.split = split
        self.im_size = im_size
        self.im_channels = im_channels

        root = Path(im_path)

        self.image_paths = sorted(
            root.rglob(f"*.{im_ext}")
        )

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"No .{im_ext} images found under {root}"
            )

        print(
            f"[{split}] Found {len(self.image_paths)} images in {root}"
        )

        mean = [0.5] * im_channels
        std = [0.5] * im_channels

        self.transform = transforms.Compose([
            transforms.Resize((im_size, im_size)),
            transforms.ToTensor(),          # [0, 1]
            transforms.Normalize(mean, std),  # -> [-1, 1]
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        path = self.image_paths[index]

        image = Image.open(path)

        if self.im_channels == 3:
            image = image.convert("RGB")
        else:
            image = image.convert("L")

        image = self.transform(image)

        return image
