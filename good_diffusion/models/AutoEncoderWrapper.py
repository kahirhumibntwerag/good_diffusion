import torch
from torch import nn
from typing import Dict, Tuple
import logging

# from good_diffusion.layers.autoencoder_layers.quantize import (
#     VectorQuantizer2 as VectorQuantizer,
# )

from good_diffusion.layers.autoencoder_layers.quantize_legacy import VectorQuantizer2 as VectorQuantizer

from good_diffusion.models.encoder import Encoder
from good_diffusion.models.decoder import Decoder


logger = logging.getLogger("good_diffusion")


class AutoEncoder(nn.Module):
    def __init__(
        self,
        autoencoder_type: str = "vae",  # VQ or VAE
        input_channels: int = 3,
        output_channels: int = 3,
        hidden_channels: int = 128,
        latent_channels: int = 4,
        coodbook_size: int = None,  # FOR VQ ONLY
        channel_multipliers: Tuple[int, ...] = (1, 2, 4, 4),
        num_residual_blocks: int = 2,
        use_conv_shortcut=False,
        dropout_probability: float = 0.0,
        resample_with_conv: bool = True,
        zero_init_last: bool = False,
        attn_type="vanilla",
        downsample_att=[],
        upsample_att=[],
    ):
        # add params to self by super
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.hidden_channels = hidden_channels
        self.latent_channels = latent_channels
        self.channel_multipliers = channel_multipliers
        self.num_residual_blocks = num_residual_blocks
        self.use_conv_shortcut = use_conv_shortcut
        self.dropout_probability = dropout_probability
        self.resample_with_conv = resample_with_conv
        self.zero_init_last = zero_init_last
        self.attn_type = attn_type
        self.downsample_att = downsample_att
        self.upsample_att = upsample_att

        self.autoencoder_type = autoencoder_type.lower()
        self.double_latent_channels = True if autoencoder_type == "vae" else False

        if autoencoder_type == "vq":
            self.double_latent_channels = False
            if coodbook_size is None:
                raise ValueError(
                    "cood_book_size must be specified when using VQ encoder"
                )
            self.coodbook_size = coodbook_size

        else:
            self.double_latent_channels = True

        self.encoder = Encoder(
            input_channels=self.input_channels,
            hidden_channels=self.hidden_channels,
            latent_channels=self.latent_channels,
            double_latent_channels=self.double_latent_channels,
            channel_multipliers=self.channel_multipliers,
            num_residual_blocks=self.num_residual_blocks,
            use_conv_shortcut=self.use_conv_shortcut,
            dropout_probability=self.dropout_probability,
            resample_with_conv=self.resample_with_conv,
            zero_init_last=self.zero_init_last,
            attn_type=self.attn_type,
            downsample_att=self.downsample_att,
        )

        channels = (
            2 * self.latent_channels
            if self.double_latent_channels
            else self.latent_channels
        )
        self.quant_conv = nn.Conv2d(
            channels, channels, kernel_size=1, stride=1, padding=0
        )
        # KL divergence is minimized when mean is 0.0 and log variance is 0.0
        # However, this corresponds to no information in the latent space.
        # So, init these such that latents are mean 0 and variance 1, with a rough snr of 1
        self.quant_conv.weight.data[: channels // 2] *= 0.707
        self.quant_conv.weight.data[channels // 2:] *= 0.707
        if self.quant_conv.bias is not None:
            self.quant_conv.bias.data[channels // 2:].fill_(-0.9431)

        if self.autoencoder_type == "vq":
            self.quantize = VectorQuantizer(
                n_e=self.coodbook_size,
                e_dim=self.latent_channels,
            )

        self.decoder = Decoder(
            latent_channels=self.latent_channels,
            output_channels=self.output_channels,
            hidden_channels=self.hidden_channels,
            channel_multipliers=self.channel_multipliers,
            num_residual_blocks=self.num_residual_blocks,
            use_conv_shortcut=self.use_conv_shortcut,
            dropout_probability=self.dropout_probability,
            resample_with_conv=self.resample_with_conv,
            zero_init_last=self.zero_init_last,
            attn_type=self.attn_type,
            upsample_att=self.upsample_att,
        )

        self.post_quant_conv = nn.Conv2d(
            self.latent_channels,
            self.latent_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        nn.init.kaiming_normal_(
            self.post_quant_conv.weight, nonlinearity="linear")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward through the autoencoder."""
        encoded = self.encode(x)
        # x_recon = self.decode(encoded["latents"])
        if self.autoencoder_type == "vq":
            x_recon = self.decode(encoded["latents_quant"])
        else:
            x_recon = self.decode(encoded["latents"])
        encoded.update(x_recon)
        return encoded

    def vae_sample(self, mean, log_var):
        # Reparameteriztion trick
        # z = mean + torch.exp(0.5 * log_var) * torch.randn_like(mean)
        z = mean + torch.exp(0.5 * log_var) * torch.randn_like(mean)
        return z

    def encode(self, x):
        h = self.encoder(x)
        moments = self.quant_conv(h)

        if self.autoencoder_type == "vq":
            z_q, loss, (perplexity, min_encodings, min_encoding_indices) = self.quantize(
                moments
            )
            return {
                "latents_quant": z_q,
                'quant_loss': loss,
                # "latents_quant": self.quantize(moments),
                "latents": moments,
            }
        elif self.autoencoder_type == "vae":
            mean, log_var = (
                moments[:, : self.latent_channels],
                moments[:, self.latent_channels:],
            )
            latent = self.vae_sample(mean, log_var)
            return {"mean": mean, "log_var": log_var, "latents": latent}
        else:
            raise ValueError(
                f"Unknown autoencoder type: {self.autoencoder_type}")

    def decode(self, z):
        if isinstance(z, list):
            z = z[0]
        post_quant = self.post_quant_conv(z)
        x_recon = self.decoder(post_quant)
        return {"x_recon": x_recon}

    def logging_parameters(self, learable=True):
        logger.info(
            f"| Encoder params {sum(p.numel() for p in self.encoder.parameters()) / 1e6} M"
        )
        logger.info(
            f"| Quant_conv params {sum(p.numel() for p in self.quant_conv.parameters()) / 1e3} K"
        )
        logger.info(
            f"| Decoder params {sum(p.numel() for p in self.decoder.parameters()) / 1e6} M"
        )
        logger.info(
            f"| Post_quant_conv params {sum(p.numel() for p in self.post_quant_conv.parameters()) / 1e3} K"
        )
        if self.autoencoder_type == "vq":
            logger.info(
                f"| Quantize params {sum(p.numel() for p in self.quantize.parameters()) / 1e3} K"
            )
        logger.info(
            f"| Total *learable* params {sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6} M"
        )
        logger.info(
            f"| Total params {sum(p.numel() for p in self.parameters()) / 1e6} M"
        )

    def apply_fsdp_and_gradient_ckpt(self, fsdp_wrapper=None, gc_wrapper=None):
        if fsdp_wrapper is not None:
            self.encoder = fsdp_wrapper(self.encoder)
            self.quant_conv = fsdp_wrapper(self.quant_conv)
            self.decoder = fsdp_wrapper(self.decoder)
            self.post_quant_conv = fsdp_wrapper(self.post_quant_conv)
            if self.autoencoder_type == "vq":
                self.quantize = fsdp_wrapper(self.quantize)
        if gc_wrapper is not None:
            gc_wrapper(self.encoder)
            gc_wrapper(self.quant_conv)
            gc_wrapper(self.decoder)
            gc_wrapper(self.post_quant_conv)
            if self.autoencoder_type == "vq":
                gc_wrapper(self.quantize)


if __name__ == "__main__":
    from omegaconf import OmegaConf

    autoencoder_config = OmegaConf.create(
        {
            "input_channels": 10,
            "output_channels": 10,
            "hidden_channels": 64,
            "latent_channels": 64,
            "coodbook_size": 1024,
            "channel_multipliers": (1, 1, 2, 2, 4, 4),
            "num_residual_blocks": 2,
            "dropout_probability": 0.0,
            "resample_with_conv": True,
            "downsample_att": [8, 16, 32],
            "upsample_att": [8, 16, 32],
            # "attn_type": 'efficient_flash'
            "attn_type": 'vanilla'
        }
    )

    autoencoder = AutoEncoder(autoencoder_type='vq',
                              **autoencoder_config)
    autoencoder.logging_parameters()
    randn_input = torch.randn(2, 10, 1024, 1024)
    print("randn_input:", randn_input.shape)
    reconsturciton = autoencoder(randn_input)['x_recon']
    # print(f"{reconsturciton['x_recon']}")

    # encoded = autoencoder.encode(randn_input)
    # mean, log_var = encoded["mean"], encoded["log_var"]
    # print("mean:", mean.shape, "log_var:", log_var.shape)
    # z = autoencoder.sample(mean, log_var)
    # x_recon = autoencoder.decode(z)["x_recon"]
    # print("z:", z.shape, "x_recon:", x_recon.shape)
