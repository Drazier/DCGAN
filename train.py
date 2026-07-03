# train.py

from pathlib import Path
import argparse
import yaml

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm

from dcgan import Generator, Discriminator
from mnist_dataset import MnistDataset


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_config(config_path: str):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def save_samples(
    generator,
    train_cfg,
    model_cfg,
    sample_dir,
    step,
):
    generator.eval()

    with torch.inference_mode():

        z = torch.randn(
            train_cfg["num_samples"],
            model_cfg["latent_dim"],
            device=DEVICE,
        )

        fake_images = generator(z)

        fake_images = (fake_images + 1) / 2

        grid = make_grid(
            fake_images,
            nrow=train_cfg["num_grid_rows"],
        )

        image = to_pil_image(grid.cpu())

        image.save(sample_dir / f"{step:06d}.png")

    generator.train()


def save_checkpoint(
    generator,
    discriminator,
    ckpt_dir,
):
    torch.save(
        generator.state_dict(),
        ckpt_dir / "generator.pt",
    )

    torch.save(
        discriminator.state_dict(),
        ckpt_dir / "discriminator.pt",
    )


def load_checkpoint(
    generator,
    discriminator,
    ckpt_dir,
):
    gen_ckpt = ckpt_dir / "generator.pt"
    disc_ckpt = ckpt_dir / "discriminator.pt"

    if gen_ckpt.exists() and disc_ckpt.exists():

        print("Loading checkpoints...")

        generator.load_state_dict(
            torch.load(
                gen_ckpt,
                map_location=DEVICE,
            )
        )

        discriminator.load_state_dict(
            torch.load(
                disc_ckpt,
                map_location=DEVICE,
            )
        )


def build_models(
    dataset_cfg,
    model_cfg,
):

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

    discriminator = Discriminator(
        im_size=dataset_cfg["im_size"],
        im_channels=dataset_cfg["im_channels"],
        conv_channels=model_cfg["discriminator_channels"],
        kernels=model_cfg["discriminator_kernels"],
        strides=model_cfg["discriminator_strides"],
        paddings=model_cfg["discriminator_paddings"],
    ).to(DEVICE)

    return generator, discriminator


def train(config_path):

    config = load_config(config_path)

    dataset_cfg = config["dataset_params"]
    model_cfg = config["model_params"]
    train_cfg = config["train_params"]

    output_dir = Path(".")
    sample_dir = output_dir / "samples"

    sample_dir.mkdir(parents=True, exist_ok=True)

    dataset = MnistDataset(
        split="train",
        im_path=dataset_cfg["im_path"],
        im_size=dataset_cfg["im_size"],
        im_channels=dataset_cfg["im_channels"],
        im_ext=dataset_cfg["im_ext"],
    )

    dataloader = DataLoader(
        dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    generator, discriminator = build_models(
        dataset_cfg,
        model_cfg,
    )

    load_checkpoint(
        generator,
        discriminator,
        output_dir,
    )

    optimizer_g = Adam(
        generator.parameters(),
        lr=train_cfg["lr"],
        betas=(0.5, 0.999),
    )

    optimizer_d = Adam(
        discriminator.parameters(),
        lr=train_cfg["lr"],
        betas=(0.5, 0.999),
    )

    criterion = nn.BCEWithLogitsLoss()

    global_step = 0

    for epoch in range(train_cfg["num_epochs"]):

        generator.train()
        discriminator.train()

        g_losses = []
        d_losses = []

        progress = tqdm(
            dataloader,
            desc=f"Epoch {epoch+1}",
        )

        for real_images in progress:

            real_images = real_images.to(
                DEVICE,
                non_blocking=True,
            )

            batch_size = real_images.size(0)

            real_labels = torch.ones(
                batch_size,
                device=DEVICE,
            )

            fake_labels = torch.zeros(
                batch_size,
                device=DEVICE,
            )

            # ------------------
            # Train Discriminator
            # ------------------

            optimizer_d.zero_grad(
                set_to_none=True
            )

            z = torch.randn(
                batch_size,
                model_cfg["latent_dim"],
                device=DEVICE,
            )

            fake_images = generator(z)

            real_pred = discriminator(
                real_images
            )

            fake_pred = discriminator(
                fake_images.detach()
            )

            d_real_loss = criterion(
                real_pred,
                real_labels,
            )

            d_fake_loss = criterion(
                fake_pred,
                fake_labels,
            )

            d_loss = (
                d_real_loss + d_fake_loss
            ) * 0.5

            d_loss.backward()

            optimizer_d.step()

            # ------------------
            # Train Generator
            # ------------------

            optimizer_g.zero_grad(
                set_to_none=True
            )

            z = torch.randn(
                batch_size,
                model_cfg["latent_dim"],
                device=DEVICE,
            )

            fake_images = generator(z)

            fake_pred = discriminator(
                fake_images
            )

            g_loss = criterion(
                fake_pred,
                real_labels,
            )

            g_loss.backward()

            optimizer_g.step()

            g_losses.append(
                g_loss.item()
            )

            d_losses.append(
                d_loss.item()
            )

            if (
                global_step
                % train_cfg["save_sample_steps"]
                == 0
            ):
                save_samples(
                    generator,
                    train_cfg,
                    model_cfg,
                    sample_dir,
                    global_step,
                )

            global_step += 1

            progress.set_postfix(
                g_loss=f"{g_loss.item():.4f}",
                d_loss=f"{d_loss.item():.4f}",
            )

        print(
            f"Epoch {epoch+1} | "
            f"G: {sum(g_losses)/len(g_losses):.4f} | "
            f"D: {sum(d_losses)/len(d_losses):.4f}"
        )

        save_checkpoint(
            generator,
            discriminator,
            output_dir,
        )

    print("Training complete.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="mnist_colored.yaml",
    )

    args = parser.parse_args()

    train(args.config)
