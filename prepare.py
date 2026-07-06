# prepare.py
# Run once to build the colored MNIST dataset.
#
# For each digit (0-9), MNIST images are split roughly equally into
# 4 colors: red, blue, green, yellow. Background stays black,
# digit strokes are colored (grayscale intensity is preserved as
# brightness within the chosen color channel(s)).
#
# Output layout:
#   dataset/training/<digit>/<color>/*.png
#   dataset/testing/<digit>/<color>/*.png
#   dataset/train_latent/red/*.png   (2 images per digit, from testing)
#   dataset/train_latent/blue/*.png  (2 images per digit, from testing)
#   dataset/test_latent/*.png        (5 red images, from testing, disjoint from train_latent)

import random
import shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image
from torchvision.datasets import MNIST


COLORS = ["red", "blue", "green", "yellow"]

# channel multipliers: which RGB channels get the grayscale intensity
COLOR_CHANNELS = {
    "red": (1, 0, 0),
    "blue": (0, 0, 1),
    "green": (0, 1, 0),
    "yellow": (1, 1, 0),
}

RANDOM_SEED = 42


def colorize(gray_arr: np.ndarray, color: str) -> np.ndarray:
    """
    gray_arr: HxW uint8 array (MNIST digit, white digit on black bg)
    Returns HxWx3 uint8 array: colored digit on black background.
    """
    r_mult, g_mult, b_mult = COLOR_CHANNELS[color]

    h, w = gray_arr.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)

    out[:, :, 0] = gray_arr * r_mult
    out[:, :, 1] = gray_arr * g_mult
    out[:, :, 2] = gray_arr * b_mult

    return out


def assign_colors_equally(n_items: int, colors=COLORS, seed=RANDOM_SEED):
    """
    Returns a shuffled list of length n_items with colors distributed
    as equally as possible.
    """
    rng = random.Random(seed)

    base = n_items // len(colors)
    remainder = n_items % len(colors)

    assignment = []
    for i, color in enumerate(colors):
        count = base + (1 if i < remainder else 0)
        assignment.extend([color] * count)

    rng.shuffle(assignment)

    return assignment


def process_split(mnist_dataset, split_name, out_root):
    """
    Groups images by digit, assigns colors equally within each digit,
    colorizes, and saves to out_root/<digit>/<color>/idx.png
    """
    by_digit = defaultdict(list)

    for idx, (image, label) in enumerate(mnist_dataset):
        by_digit[label].append((idx, image))

    for digit, items in sorted(by_digit.items()):
        color_assignment = assign_colors_equally(len(items))

        digit_dir = out_root / str(digit)

        for color in COLORS:
            (digit_dir / color).mkdir(parents=True, exist_ok=True)

        for (idx, image), color in zip(items, color_assignment):
            gray_arr = np.array(image)  # HxW uint8
            colored_arr = colorize(gray_arr, color)

            out_image = Image.fromarray(colored_arr, mode="RGB")
            out_path = digit_dir / color / f"{split_name}_{digit}_{idx:05d}.png"
            out_image.save(out_path)

        print(f"[{split_name}] digit {digit}: {len(items)} images colored")


def sample_latent_sets(testing_root, dataset_root, per_digit_count=2, num_test_latent=5):
    """
    Builds train_latent/red, train_latent/blue (per_digit_count images
    per digit each) and test_latent (num_test_latent red images),
    all sampled from the testing split, kept disjoint from each other.
    """
    rng = random.Random(RANDOM_SEED + 1)

    train_latent_red = dataset_root / "train_latent" / "red"
    train_latent_blue = dataset_root / "train_latent" / "blue"
    test_latent = dataset_root / "test_latent"

    for d in [train_latent_red, train_latent_blue, test_latent]:
        d.mkdir(parents=True, exist_ok=True)

    used_paths = set()

    # train_latent: red + blue, per_digit_count images per digit
    for digit in range(10):
        for color, dest in [("red", train_latent_red), ("blue", train_latent_blue)]:
            src_dir = testing_root / str(digit) / color
            candidates = sorted(src_dir.glob("*.png"))
            rng.shuffle(candidates)

            chosen = candidates[:per_digit_count]

            for path in chosen:
                shutil.copy(path, dest / path.name)
                used_paths.add(path)

    # test_latent: extra red images, disjoint from train_latent/red
    red_all_paths = []
    for digit in range(10):
        src_dir = testing_root / str(digit) / "red"
        red_all_paths.extend(sorted(src_dir.glob("*.png")))

    remaining = [p for p in red_all_paths if p not in used_paths]
    rng.shuffle(remaining)

    chosen_test = remaining[:num_test_latent]

    for path in chosen_test:
        shutil.copy(path, test_latent / path.name)

    print(f"train_latent/red: {len(list(train_latent_red.glob('*.png')))} images")
    print(f"train_latent/blue: {len(list(train_latent_blue.glob('*.png')))} images")
    print(f"test_latent: {len(list(test_latent.glob('*.png')))} images")


def main():
    dataset_root = Path("dataset")
    training_root = dataset_root / "training"
    testing_root = dataset_root / "testing"

    training_root.mkdir(parents=True, exist_ok=True)
    testing_root.mkdir(parents=True, exist_ok=True)

    print("Downloading MNIST...")
    train_mnist = MNIST(root="mnist_raw", train=True, download=True)
    test_mnist = MNIST(root="mnist_raw", train=False, download=True)

    print("Processing training split...")
    process_split(train_mnist, "train", training_root)

    print("Processing testing split...")
    process_split(test_mnist, "test", testing_root)

    print("Sampling train_latent / test_latent...")
    sample_latent_sets(testing_root, dataset_root)

    print("Done.")


if __name__ == "__main__":
    main()
