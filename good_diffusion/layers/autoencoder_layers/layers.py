# https://github.com/mosaicml/diffusion/blob/main/diffusion/models/layers.py#L228
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    import xformers.ops as xops
except ImportError:
    print("Could not import xformers, some models will not work")

try:
    from flash_attn import flash_attn_func
except ImportError:
    print("Could not import flash_attn, some models will not work")


def zero_module(module: torch.nn.Module) -> torch.nn.Module:
    """Zero out the parameters of a module and return it."""
    for p in module.parameters():
        p.detach().zero_()
    return module


class Conv2dWrapper(nn.Conv2d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x):
        return super().forward(x)


class ResNetBlock(nn.Module):
    """Basic ResNet block.

    Args:
        input_channels (int): Number of input channels.
        output_channels (int): Number of output channels.
        use_conv_shortcut (bool): Whether to use a conv on the shortcut. Default: `False`.
        dropout (float): Dropout probability. Defaults to 0.0.
        zero_init_last (bool): Whether to initialize the last conv layer to zero. Default: `False`.
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: Optional[int] = None,
        use_conv_shortcut: bool = False,
        dropout_probability: float = 0.0,
        zero_init_last: bool = False,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = (
            output_channels if output_channels is not None else input_channels
        )
        self.use_conv_shortcut = use_conv_shortcut
        self.dropout_probability = dropout_probability
        self.zero_init_last = zero_init_last

        self.norm1 = nn.GroupNorm(
            num_groups=32, num_channels=self.input_channels, eps=1e-6, affine=True
        )
        self.conv1 = nn.Conv2d(
            self.input_channels,
            self.output_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="linear")
        # Output layer is immediately after a silu. Need to account for that in init.
        self.conv1.weight.data *= 1.6761
        self.norm2 = nn.GroupNorm(
            num_groups=32, num_channels=self.output_channels, eps=1e-6, affine=True
        )
        self.dropout = nn.Dropout2d(p=self.dropout_probability)
        self.conv2 = nn.Conv2d(
            self.output_channels,
            self.output_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # Optionally use a conv on the shortcut, but only if the input and output channels are different
        if self.input_channels != self.output_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = nn.Conv2d(
                    self.input_channels,
                    self.output_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )
            else:
                self.conv_shortcut = nn.Conv2d(
                    self.input_channels,
                    self.output_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            nn.init.kaiming_normal_(
                self.conv_shortcut.weight, nonlinearity="linear")
        else:
            self.conv_shortcut = nn.Identity()

        # Init the final conv layer parameters to zero if desired. Otherwise, kaiming uniform
        if self.zero_init_last:
            self.residual_scale = 1.0
            self.conv2 = zero_module(self.conv2)
        else:
            self.residual_scale = 0.70711
            nn.init.kaiming_normal_(self.conv2.weight, nonlinearity="linear")
            # Output layer is immediately after a silu. Need to account for that in init.
            self.conv2.weight.data *= 1.6761 * self.residual_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward through the residual block."""
        shortcut = self.residual_scale * self.conv_shortcut(x)
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        return h + shortcut


class Downsample(nn.Module):
    """Downsampling layer that downsamples by a factor of 2.

    Args:
        input_channels (int): Number of input channels.
        resample_with_conv (bool): Whether to use a conv for downsampling.
    """

    def __init__(self, input_channels: int, resample_with_conv: bool):
        super().__init__()
        self.input_channels = input_channels
        self.resample_with_conv = resample_with_conv
        if self.resample_with_conv:
            self.conv = nn.Conv2d(
                self.input_channels,
                self.input_channels,
                kernel_size=3,
                stride=2,
                padding=0,
            )
            nn.init.kaiming_normal_(self.conv.weight, nonlinearity="linear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.resample_with_conv:
            # Need to do asymmetric padding to ensure the correct pixels are used in the downsampling conv
            # and ensure the correct output size is generated for even sizes.
            x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0)
            x = self.conv(x)
        else:
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
        return x


class Upsample(nn.Module):
    """Upsampling layer that upsamples by a factor of 2.

    Args:
        input_channels (int): Number of input channels.
        resample_with_conv (bool): Whether to use a conv for upsampling.
    """

    def __init__(self, input_channels: int, resample_with_conv: bool):
        super().__init__()
        self.input_channels = input_channels
        self.resample_with_conv = resample_with_conv
        if self.resample_with_conv:
            self.conv = nn.Conv2d(
                self.input_channels,
                self.input_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            )
            nn.init.kaiming_normal_(self.conv.weight, nonlinearity="linear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest", antialias=False)
        if self.resample_with_conv:
            x = self.conv(x)
        return x


class GradientScalingLayer(nn.Module):
    """Layer that scales the gradient by a multiplicative constant.

    By default, this constant is 1.0, so this layer acts as an identity function.

    To use, one must also register the backward hook:
    scaling_layer = GradientScalingLayer()
    scaling_layer.register_full_backward_hook(scaling_layer.backward_hook)

    And then set the scale via
    scaling_layer.set_scale(scale)
    """

    def __init__(self):
        super().__init__()
        self.scale: float = 1.0

    def set_scale(self, scale: float):
        self.scale = scale

    def forward(self, x):
        return x

    def backward_hook(self, module, grad_input, grad_output):
        return (self.scale * grad_input[0],)


class LinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x)
        q, k, v = rearrange(
            qkv, "b (qkv heads c) h w -> qkv b heads c (h w)", heads=self.heads, qkv=3
        )
        k = k.softmax(dim=-1)
        context = torch.einsum("bhdn,bhen->bhde", k, v)
        out = torch.einsum("bhde,bhdn->bhen", context, q)
        out = rearrange(
            out, "b heads c (h w) -> b (heads c) h w", heads=self.heads, h=h, w=w
        )
        return self.to_out(out)


class LinAttnBlock(LinearAttention):
    """to match AttnBlock usage"""

    def __init__(self, in_channels):
        super().__init__(dim=in_channels, heads=1, dim_head=in_channels)


class VanillaAttnBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = nn.GroupNorm(
            num_groups=32, num_channels=self.in_channels, eps=1e-6, affine=True
        )
        self.q = torch.nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )
        self.k = torch.nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )
        self.v = torch.nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )
        self.proj_out = torch.nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b, c, h, w = q.shape
        q = q.reshape(b, c, h * w)
        q = q.permute(0, 2, 1)  # b,hw,c
        k = k.reshape(b, c, h * w)  # b,c,hw
        w_ = torch.bmm(q, k)  # b,hw,hw    w[b,i,j]=sum_c q[b,i,c]k[b,c,j]
        w_ = w_ * (int(c) ** (-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        v = v.reshape(b, c, h * w)
        w_ = w_.permute(0, 2, 1)  # b,hw,hw (first hw of k, second of q)
        # b, c,hw (hw of q) h_[b,c,j] = sum_i v[b,c,i] w_[b,i,j]
        h_ = torch.bmm(v, w_)
        h_ = h_.reshape(b, c, h, w)

        h_ = self.proj_out(h_)

        return x + h_


class EfficientAttnBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = nn.GroupNorm(
            num_groups=32, num_channels=self.in_channels, eps=1e-6, affine=True
        )

        # Triple the output channels for q, k, v
        self.qkv = torch.nn.Conv2d(
            in_channels,
            3 * in_channels,  # Triple the channels
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.proj_out = torch.nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        qkv = self.qkv(h_)

        b, _c, h, w = qkv.shape
        qkv = qkv.reshape(b, 3 * self.in_channels, h *
                          w).permute(0, 2, 1).contiguous()
        q, k, v = torch.split(qkv, self.in_channels, dim=2)
        h_ = xops.memory_efficient_attention(q, k, v)

        h_ = self.proj_out(h_.permute(0, 2, 1).reshape(
            b, self.in_channels, h, w))
        return x + h_


class FlashAttnBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.in_channels = in_channels

        self.norm = nn.GroupNorm(
            num_groups=32, num_channels=self.in_channels, eps=1e-6, affine=True
        )
        # Triple the output channels for q, k, v
        self.qkv = torch.nn.Conv2d(
            in_channels,
            3 * in_channels,  # Triple the channels
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.proj_out = torch.nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        qkv = self.qkv(h_)

        b, _c, h, w = qkv.shape
        qkv = (
            qkv.reshape(b, 3 * self.in_channels, 1, h * w)
            .permute(0, 3, 2, 1)
            .contiguous()
        )
        q, k, v = torch.split(qkv, self.in_channels, dim=3)
        h_ = flash_attn_func(
            q,
            k,
            v,
        )

        h_ = self.proj_out(h_.permute(0, 3, 2, 1).reshape(
            b, self.in_channels, h, w))
        return x + h_


class AttentionLayer(nn.Module):
    def __init__(self, input_channels, attention_type="vanilla"):
        super().__init__()
        self.attn = make_attn(attn_type=attention_type)(input_channels)
        self.attn.apply(init_atten_block)

    def forward(self, x):
        return self.attn(x)


def init_atten_block(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.kaiming_normal_(m.weight, nonlinearity="linear")


def make_attn(attn_type="vanilla"):
    assert attn_type in [
        "vanilla",
        "linear",
        "none",
        "efficient_xformer",
        "efficient_flash",
    ], f"attn_type {attn_type} unknown"
    # print(
    #     f"making attention of type '{attn_type}' with {in_channels} in_channels")
    if attn_type == "vanilla":
        return VanillaAttnBlock
    elif attn_type == "none":
        return nn.Identity
    elif attn_type == "efficient_xformer":
        return EfficientAttnBlock
    elif attn_type == "efficient_flash":
        return FlashAttnBlock
    else:
        return LinAttnBlock
