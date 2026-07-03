# inversion.py

from pathlib import Path
import argparse
import yaml

import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms

from dcgan import Generator


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_config(config_path: str):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_generator(dataset_cfg, model_cfg, ckpt_path):
    generator = Generator(
        latent_dim=model_cfg["latent_dim"],
        im_size=dataset_cfg["im_size"],
        im_channels=dataset_cfg["im_channels"],
        conv_channels=model_cfg["generator_channels"],
        kernels=model_cfg["generator_kernels"],
        strides=model_cfg["generator_strides"],
        paddings=model_cfg["generator_paddings"],
        output_paddings=model_cfg["generator_output_paddings"],
    ).to(DEVICE)

    generator.load_state_dict(
        torch.load(ckpt_path, map_location=DEVICE)
    )

    generator.eval()

    for param in generator.parameters():
        param.requires_grad_(False)

    return generator


def load_image(path, im_size, im_channels):
    mean = [0.5] * im_channels
    std = [0.5] * im_channels

    transform = transforms.Compose([
        transforms.Resize((im_size, im_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    image = Image.open(path)
    image = image.convert("RGB") if im_channels == 3 else image.convert("L")

    return transform(image)


def invert_image(
    generator,
    target_image,
    latent_dim,
    num_steps=500,
    lr=0.05,
):
    """
    Freeze generator, optimize a random z so that G(z)
    reconstructs target_image (pixel-wise MSE loss).
    """

    target_image = target_image.unsqueeze(0).to(DEVICE)

    z = torch.randn(
        1, latent_dim, device=DEVICE, requires_grad=True
    )

    optimizer = torch.optim.Adam([z], lr=lr)
    criterion = nn.MSELoss()

    for step in range(num_steps):
        optimizer.zero_grad()

        fake_image = generator(z)

        loss = criterion(fake_image, target_image)

        loss.backward()
        optimizer.step()

    return z.detach(), loss.item()


def invert_folder(
    generator,
    folder_path,
    im_size,
    im_channels,
    latent_dim,
    num_steps,
    lr,
    im_ext="png",
):
    folder = Path(folder_path)
    image_paths = sorted(folder.glob(f"*.{im_ext}"))

    if len(image_paths) == 0:
        raise RuntimeError(f"No .{im_ext} images found in {folder}")

    zs = []

    for path in image_paths:
        target_image = load_image(path, im_size, im_channels)

        z, final_loss = invert_image(
            generator,
            target_image,
            latent_dim,
            num_steps=num_steps,
            lr=lr,
        )

        print(f"  {path.name}: final MSE = {final_loss:.5f}")

        zs.append(z)

    zs = torch.cat(zs, dim=0)  # [N, latent_dim]

    return zs


def main(config_path, num_steps, lr):

    config = load_config(config_path)

    dataset_cfg = config["dataset_params"]
    model_cfg = config["model_params"]

    generator = load_generator(
        dataset_cfg,
        model_cfg,
        ckpt_path="generator.pt",
    )

    latent_dim = model_cfg["latent_dim"]
    im_size = dataset_cfg["im_size"]
    im_channels = dataset_cfg["im_channels"]
    im_ext = dataset_cfg["im_ext"]

    print("Inverting red images...")
    red_zs = invert_folder(
        generator,
        folder_path="dataset/train_latent/red",
        im_size=im_size,
        im_channels=im_channels,
        latent_dim=latent_dim,
        num_steps=num_steps,
        lr=lr,
        im_ext=im_ext,
    )

    print("Inverting blue images...")
    blue_zs = invert_folder(
        generator,
        folder_path="dataset/train_latent/blue",
        im_size=im_size,
        im_channels=im_channels,
        latent_dim=latent_dim,
        num_steps=num_steps,
        lr=lr,
        im_ext=im_ext,
    )

    z_red_mean = red_zs.mean(dim=0)
    z_blue_mean = blue_zs.mean(dim=0)

    color_direction = z_blue_mean - z_red_mean

    torch.save(
        {
            "red_zs": red_zs,
            "blue_zs": blue_zs,
            "z_red_mean": z_red_mean,
            "z_blue_mean": z_blue_mean,
            "color_direction": color_direction,
        },
        "color_direction.pt",
    )

    print("Saved color_direction.pt")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="mnist_colored.yaml",
    )

    parser.add_argument(
        "--num_steps",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.05,
    )

    args = parser.parse_args()

    main(args.config, args.num_steps, args.lr)
