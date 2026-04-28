"""Ghost-style blocks and saliency attention without custom nn.Module subclasses."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def ghost_module(
    in_channels,
    out_channels,
    kernel_size=3,
    ratio=2,
    dw_size=3,
    stride=1,
    relu=True,
):
    """Returns (primary_module, cheap_module); combine with forward_ghost_concat."""
    init_channels = math.ceil(out_channels / ratio)
    new_channels = init_channels * (ratio - 1)

    primary_conv = nn.Sequential(
        nn.Conv2d(
            in_channels, init_channels, kernel_size, stride, kernel_size // 2, bias=False
        ),
        nn.BatchNorm2d(init_channels),
        nn.ReLU(inplace=True) if relu else nn.Sequential(),
    )
    cheap_operation = nn.Sequential(
        nn.Conv2d(
            init_channels,
            new_channels,
            dw_size,
            1,
            dw_size // 2,
            groups=init_channels,
            bias=False,
        ),
        nn.BatchNorm2d(new_channels),
        nn.ReLU(inplace=True) if relu else nn.Sequential(),
    )
    return primary_conv, cheap_operation


def forward_ghost_concat(x, primary, cheap):
    x1 = primary(x)
    x2 = cheap(x1)
    return torch.cat([x1, x2], dim=1)


def build_saliency_attention_conv(in_channels: int) -> nn.Sequential:
    """1x1 conv stack producing a spatial mask."""
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels // 2, kernel_size=1),
        nn.ReLU(),
        nn.Conv2d(in_channels // 2, 1, kernel_size=1),
        nn.Sigmoid(),
    )


def apply_saliency_attention(x, conv_stack: nn.Sequential):
    mask = conv_stack(x)
    return x * mask, mask


def _main() -> None:
    primary, cheap = ghost_module(16, 32)
    x = torch.randn(2, 16, 32, 32)
    y = forward_ghost_concat(x, primary, cheap)
    print("ghost concat out:", tuple(y.shape))
    conv = build_saliency_attention_conv(32)
    z = torch.randn(2, 32, 16, 16)
    out, m = apply_saliency_attention(z, conv)
    print("saliency out:", tuple(out.shape), "mask:", tuple(m.shape))


if __name__ == "__main__":
    _main()
