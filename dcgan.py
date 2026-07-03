# dcgan.py

import torch
import torch.nn as nn


def weights_init(module):
    """
    DCGAN weight initialization
    """
    classname = module.__class__.__name__

    if "Conv" in classname:
        nn.init.normal_(module.weight.data, 0.0, 0.02)

    elif "BatchNorm" in classname:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0)


class Generator(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        im_size: int,
        im_channels: int,
        conv_channels,
        kernels,
        strides,
        paddings,
        output_paddings,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.im_size = im_size
        self.im_channels = im_channels

        channels = [latent_dim] + conv_channels + [im_channels]

        layers = []

        for i in range(len(channels) - 1):
            is_last = i == len(channels) - 2

            layers.append(
                nn.ConvTranspose2d(
                    channels[i],
                    channels[i + 1],
                    kernel_size=kernels[i],
                    stride=strides[i],
                    padding=paddings[i],
                    output_padding=output_paddings[i],
                    bias=False,
                )
            )

            if not is_last:
                layers.extend([
                    nn.BatchNorm2d(channels[i + 1]),
                    nn.ReLU(inplace=True),
                ])
            else:
                layers.append(nn.Tanh())

        self.net = nn.Sequential(*layers)

        self.apply(weights_init)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = z.view(z.size(0), self.latent_dim, 1, 1)
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(
        self,
        im_size: int,
        im_channels: int,
        conv_channels,
        kernels,
        strides,
        paddings,
    ):
        super().__init__()

        self.im_size = im_size
        self.im_channels = im_channels

        channels = [im_channels] + conv_channels + [1]

        layers = []

        for i in range(len(channels) - 1):
            is_first = i == 0
            is_last = i == len(channels) - 2

            layers.append(
                nn.Conv2d(
                    channels[i],
                    channels[i + 1],
                    kernel_size=kernels[i],
                    stride=strides[i],
                    padding=paddings[i],
                    bias=is_first,
                )
            )

            if not is_last:
                if not is_first:
                    layers.append(nn.BatchNorm2d(channels[i + 1]))

                layers.append(
                    nn.LeakyReLU(0.2, inplace=True)
                )

        self.net = nn.Sequential(*layers)

        self.apply(weights_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten()
