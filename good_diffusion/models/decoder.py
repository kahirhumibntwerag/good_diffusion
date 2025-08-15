# https://github.com/mosaicml/diffusion/blob/main/diffusion/models/autoencoder.py#L126
import math
import torch
import torch.nn as nn
from typing import Dict, Tuple


from good_diffusion.layers.autoencoder_layers.layers import (
    Upsample,
    ResNetBlock,
    AttentionLayer,
)


class Decoder(nn.Module):
    """Decoder module for an autoencoder.

    Args:
        latent_channels (int): Number of latent channels. Default: `4`.
        output_channels (int): Number of output channels. Default: `3`.
        hidden_channels (int): Number of hidden channels. Default: `128`.
        channel_multipliers (Tuple[int, ...]): Multipliers for the number of channels in each block. Default: `(1, 2, 4, 8)`.
        num_residual_blocks (int): Number of residual blocks in each block. Default: `4`.
        use_conv_shortcut (bool): Whether to use a conv for the shortcut. Default: `False`.
        dropout (float): Dropout probability. Default: `0.0`.
        resample_with_conv (bool): Whether to use a conv for upsampling. Default: `True`.
        zero_init_last (bool): Whether to initialize the last conv layer to zero. Default: `False`.
        use_attention (bool): Whether to use attention layers. Default: `True`.
    """

    def __init__(
        self,
        latent_channels: int = 4,
        output_channels: int = 3,
        hidden_channels: int = 128,
        channel_multipliers: Tuple[int, ...] = (1, 2, 4, 8),
        num_residual_blocks: int = 4,
        use_conv_shortcut=False,
        dropout_probability: float = 0.0,
        resample_with_conv: bool = True,
        zero_init_last: bool = False,
        attn_type="vanilla",
        upsample_att=[],
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.output_channels = output_channels
        self.hidden_channels = hidden_channels
        self.channel_multipliers = channel_multipliers
        self.num_residual_blocks = num_residual_blocks
        self.use_conv_shortcut = use_conv_shortcut
        self.dropout_probability = dropout_probability
        self.resample_with_conv = resample_with_conv
        self.zero_init_last = zero_init_last

        # Input conv layer to get to the hidden dimensionality
        channels = self.hidden_channels * self.channel_multipliers[-1]
        self.conv_in = nn.Conv2d(
            self.latent_channels, channels, kernel_size=3, stride=1, padding=1
        )
        nn.init.kaiming_normal_(self.conv_in.weight, nonlinearity="linear")

        # Make the middle blocks
        self.blocks = nn.ModuleList()
        middle_block_1 = ResNetBlock(
            input_channels=channels,
            output_channels=channels,
            use_conv_shortcut=use_conv_shortcut,
            dropout_probability=dropout_probability,
            zero_init_last=zero_init_last,
        )
        self.blocks.append(middle_block_1)

        attention = AttentionLayer(
            input_channels=channels, attention_type=attn_type)
        self.blocks.append(attention)

        middle_block_2 = ResNetBlock(
            input_channels=channels,
            output_channels=channels,
            use_conv_shortcut=use_conv_shortcut,
            dropout_probability=dropout_probability,
            zero_init_last=zero_init_last,
        )
        self.blocks.append(middle_block_2)

        # construct the residual blocks
        block_channels = channels
        curr_upsample = 2 ** (len(self.channel_multipliers) - 1)

        for i, cm in enumerate(self.channel_multipliers[::-1]):
            block_channels = self.hidden_channels * cm
            for _ in range(self.num_residual_blocks + 1):  # Why the +1?
                block = ResNetBlock(
                    input_channels=channels,
                    output_channels=block_channels,
                    use_conv_shortcut=use_conv_shortcut,
                    dropout_probability=dropout_probability,
                    zero_init_last=zero_init_last,
                )
                self.blocks.append(block)
                channels = block_channels

                if curr_upsample in upsample_att:
                    attention = AttentionLayer(
                        input_channels=channels, attention_type=attn_type
                    )
                    self.blocks.append(attention)

            # Add the upsampling block at the end, but not the very end.
            if i < len(self.channel_multipliers) - 1:
                upsample = Upsample(
                    input_channels=block_channels,
                    resample_with_conv=self.resample_with_conv,
                )
                self.blocks.append(upsample)
                curr_upsample /= 2
        # Make the final layers for the output
        self.norm_out = nn.GroupNorm(
            num_groups=32, num_channels=block_channels, eps=1e-6, affine=True
        )
        self.conv_out = nn.Conv2d(
            block_channels, self.output_channels, kernel_size=3, stride=1, padding=1
        )
        nn.init.kaiming_normal_(self.conv_out.weight, nonlinearity="linear")
        # Output layer is immediately after a silu. Need to account for that in init.
        # Also want the output variance to mimic images with pixel values uniformly distributed in [-1, 1].
        # These two effects essentially cancel out.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward through the decoder."""
        h = self.conv_in(x)
        for block in self.blocks:
            h = block(h)
        h = self.norm_out(h)
        h = nn.functional.silu(h)
        h = self.conv_out(h)
        return h
