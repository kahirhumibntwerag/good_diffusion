# https://github.com/mosaicml/diffusion/blob/main/diffusion/models/autoencoder.py#L126
import math
import torch
import torch.nn as nn
from typing import Dict, Tuple


from good_diffusion.layers.autoencoder_layers.layers import (
    Downsample,
    ResNetBlock,
    AttentionLayer,
)


class Encoder(nn.Module):
    """Encoder module for an autoencoder.

    Args:
        input_channels (int): Number of input channels. Default: `3`.
        hidden_channels (int): Number of hidden channels. Default: `128`.
        latent_channels (int): Number of latent channels. Default: `4`.
        double_latent_channels (bool): Whether to double the latent channels. Default: `True`.
        channel_multipliers (Tuple[int, ...]): Multipliers for the number of channels in each block. Default: `(1, 2, 4, 8)`.
        num_residual_blocks (int): Number of residual blocks in each block. Default: `4`.
        use_conv_shortcut (bool): Whether to use a conv for the shortcut. Default: `False`.
        dropout (float): Dropout probability. Default: `0.0`.
        resample_with_conv (bool): Whether to use a conv for downsampling. Default: `True`.
        zero_init_last (bool): Whether to initialize the last conv layer to zero. Default: `False`.
        use_attention (bool): Whether to use attention layers. Default: `True`.
    """

    def __init__(
        self,
        input_channels: int = 3,
        hidden_channels: int = 128,
        latent_channels: int = 4,
        double_latent_channels: bool = True,
        channel_multipliers: Tuple[int, ...] = (1, 2, 4, 8),
        num_residual_blocks: int = 4,
        use_conv_shortcut: bool = False,
        dropout_probability: float = 0.0,
        resample_with_conv: bool = True,
        zero_init_last: bool = False,
        attn_type="vanilla",
        downsample_att=[],
    ):
        super().__init__()
        self.input_channels = input_channels
        self.latent_channels = latent_channels
        self.double_latent_channels = double_latent_channels

        self.hidden_channels = hidden_channels
        self.channel_multipliers = channel_multipliers
        self.num_residual_blocks = num_residual_blocks
        self.use_conv_shortcut = use_conv_shortcut
        self.dropout_probability = dropout_probability
        self.resample_with_conv = resample_with_conv
        self.zero_init_last = zero_init_last

        # Inital conv layer to get to the hidden dimensionality
        self.conv_in = nn.Conv2d(
            input_channels, hidden_channels, kernel_size=3, padding=1
        )
        nn.init.kaiming_normal_(self.conv_in.weight, nonlinearity="linear")

        # construct the residual blocks
        self.blocks = nn.ModuleList()
        block_input_channels = self.hidden_channels
        block_output_channels = self.hidden_channels

        curr_downsample = 1
        for i, cm in enumerate(self.channel_multipliers):
            block_output_channels = cm * self.hidden_channels
            # Create the residual blocks
            for _ in range(self.num_residual_blocks):
                block = ResNetBlock(
                    input_channels=block_input_channels,
                    output_channels=block_output_channels,
                    use_conv_shortcut=use_conv_shortcut,
                    dropout_probability=dropout_probability,
                    zero_init_last=zero_init_last,
                )
                self.blocks.append(block)
                block_input_channels = block_output_channels

                if curr_downsample in downsample_att:
                    attention = AttentionLayer(
                        input_channels=block_output_channels, attention_type=attn_type
                    )
                    self.blocks.append(attention)

            # Add the downsampling block at the end, but not the very end.
            if i < len(self.channel_multipliers) - 1:
                down_block = Downsample(
                    input_channels=block_output_channels,
                    resample_with_conv=self.resample_with_conv,
                )
                self.blocks.append(down_block)
                curr_downsample *= 2
        # Make the middle blocks
        middle_block_1 = ResNetBlock(
            input_channels=block_output_channels,
            output_channels=block_output_channels,
            use_conv_shortcut=use_conv_shortcut,
            dropout_probability=dropout_probability,
            zero_init_last=zero_init_last,
        )
        self.blocks.append(middle_block_1)

        attention = AttentionLayer(
            input_channels=block_output_channels, attention_type=attn_type
        )
        self.blocks.append(attention)

        middle_block_2 = ResNetBlock(
            input_channels=block_output_channels,
            output_channels=block_output_channels,
            use_conv_shortcut=use_conv_shortcut,
            dropout_probability=dropout_probability,
            zero_init_last=zero_init_last,
        )
        self.blocks.append(middle_block_2)

        # Make the final layers for the output
        self.norm_out = nn.GroupNorm(
            num_groups=32, num_channels=block_output_channels, eps=1e-6, affine=True
        )
        output_channels = (
            2 * self.latent_channels
            if self.double_latent_channels
            else self.latent_channels
        )

        self.conv_out = nn.Conv2d(
            block_output_channels, output_channels, kernel_size=3, stride=1, padding=1
        )
        nn.init.kaiming_normal_(self.conv_out.weight, nonlinearity="linear")
        # Output layer is immediately after a silu. Need to account for that in init.
        self.conv_out.weight.data *= 1.6761

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward through the encoder."""
        h = self.conv_in(x)
        for block in self.blocks:
            h = block(h)
        h = self.norm_out(h)
        h = nn.functional.silu(h)
        h = self.conv_out(h)
        return h
