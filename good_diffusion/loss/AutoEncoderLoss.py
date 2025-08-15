import torch
from torch import nn
import torch.nn.functional as F
from einops import repeat
import logging
from good_diffusion.layers.taming.lpips import LPIPS
from good_diffusion.layers.autoencoder_layers.discriminator_layer import (
    GradientScalingLayer,
)

from good_diffusion.layers.utils import LogVar
from good_diffusion.loss.patch_loss_forward import patch_perceptual_loss, patch_discriminator_forward


logger = logging.getLogger("good_diffusion")


def adopt_weight(weight, global_step, threshold=0, value=0.0):
    if global_step < threshold:
        weight = value
    return weight


class AutoEncoderLoss(nn.Module):
    def __init__(
        self,
        # === Schuduler
        disc_start_iter=0,
        g_start_iter=0,
        disc_factor=1.0,
        disc_init_factor=0.0,
        g_factor=1.0,
        g_init_factor=0.0,
        # ===== Weighits
        l1_weight=1.0,
        l2_weight=0.0,
        disc_weight=1.0,
        perceptual_weight=0.0,
        perceptual_loss="lpips",
        last_layer=None,
        # ===== VQ-Loss
        codebook_weight=1.0,
        quant_loss_beta=0.25,
        # ===== KL-loss
        learn_log_var: bool = True,
        log_var_init: float = 0.0,
        kl_weight: float = 1.0,
        # ===== Discriminator
        discriminator='dino',
        discriminator_cfg={},
        disc_conditional=False,
        patch_forward_rule=None,
    ):
        super().__init__()
        assert perceptual_loss in ["lpips", "clips", "dists"]

        # FOR VQ
        self.codebook_weight = codebook_weight
        self.quant_loss_beta = quant_loss_beta
        # FOR KL
        self.kl_weight = kl_weight

        self.log_var = LogVar(log_var_init=log_var_init,
                              leanable=learn_log_var)

        self.perceptual_weight = perceptual_weight

        if self.perceptual_weight > 0 and perceptual_loss == "lpips":
            logger.info(f"{self.__class__.__name__}: Running with LPIPS.")
            self.perceptual_loss = LPIPS().eval()
            for param in self.perceptual_loss.parameters():
                param.requires_grad = False
            for param in self.perceptual_loss.net.parameters():
                param.requires_grad = False
        else:
            self.perceptual_loss = nn.Identity()

        assert discriminator in ['dino', 'vanilla']
        if discriminator == 'dino':
            from good_diffusion.layers.stylegan_layers.ProjectedDiscriminator import ProjectedDiscriminator
            self.discriminator = ProjectedDiscriminator(**discriminator_cfg)

            for param in self.discriminator.dino.parameters():
                param.requires_grad = False
            for param in self.discriminator.heads.parameters():
                param.requires_grad = True

        elif discriminator == 'vanilla':
            from good_diffusion.layers.autoencoder_layers.discriminator_layer import NlayerDiscriminator
            self.discriminator = NlayerDiscriminator(**discriminator_cfg)

        self.scale_gradients = GradientScalingLayer()

        self.discriminator_iter_start = disc_start_iter
        self.disc_factor = disc_factor
        self.curr_disc_factor = 0.0
        self.disc_init_factor = disc_init_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional
        self.g_factor = g_factor
        self.g_init_factor = g_init_factor
        self.g_start_iter = g_start_iter

        self.l1_weight = l1_weight
        self.l2_weight = l2_weight

        self.patch_forward_rule = patch_forward_rule

    def forward_discriminator(self, inputs, cond=None):
        # if inputs.shape[1] == 1:
        #     inputs = inputs.repeat(1, 3, 1, 1)
        # elif inputs.shape[1] == 3:
        #     pass
        # else:
        #     raise RuntimeError("Input shape is not valid", inputs.shape)

        inputs = inputs.clamp(-1.0, 1.0).contiguous()
        with torch.autocast(device_type=inputs.device.type):
            if cond is None:
                assert not self.disc_conditional
                # logits = self.discriminator(inputs[:, :3, :, :])
                logits = patch_discriminator_forward(
                    self.discriminator, inputs, rule=self.patch_forward_rule)
            else:
                assert self.disc_conditional
                # logits = self.discriminator(torch.cat((inputs, cond), dim=1))
                logits = patch_discriminator_forward(
                    self.discriminator, torch.cat((inputs, cond), dim=1), rule=self.patch_forward_rule)
        return logits

    def forward(
        self,
        inputs,
        outputs,
        optimizer_idx,
        global_step,
        last_layer=None,
        cond=None,
        split="train",
    ):
        # now the Generator part
        if optimizer_idx == 0:
            l1_loss = torch.nn.functional.l1_loss(
                outputs["x_recon"], inputs, reduction="none"
            )

            l2_loss = torch.nn.functional.mse_loss(
                outputs["x_recon"], inputs, reduction="none")

            num_output_elements = l1_loss[0].numel()

            if self.perceptual_weight > 0:
                ipt_img = inputs.clamp(-1.0, 1.0).contiguous()
                rec_img = outputs["x_recon"].clamp(-1.0, 1.0).contiguous()
                # p_loss = self.perceptual_loss(ipt_img, rec_img)
                p_loss = patch_perceptual_loss(
                    self.perceptual_loss, ipt_img, rec_img, rule=self.patch_forward_rule)

            else:
                p_loss = torch.tensor(0.0, requires_grad=True).type_as(inputs)

            rec_loss = self.l1_weight * l1_loss + self.l2_weight * \
                l2_loss + self.perceptual_weight * p_loss

            nll_loss = rec_loss / self.log_var.exp() + self.log_var.value()
            nll_loss = torch.mean(nll_loss)

            # generator update
            logits_fake = self.forward_discriminator(outputs["x_recon"], cond)

            g_loss = -logits_fake.mean() / inputs.shape[0]

            d_weight = torch.tensor(1.0).type_as(inputs)
            nll_grads_norm = torch.tensor(0.0).type_as(inputs)
            g_grads_norm = torch.tensor(0.0).type_as(inputs)

            # Update the VQ loss if the model is VQ
            if "latents_quant" in outputs and "log_var" not in outputs:
                codebook_loss = outputs['quant_loss'][0] + \
                    self.quant_loss_beta * outputs['quant_loss'][1]
                kl_div_loss = torch.tensor(0.0).type_as(inputs)
                dimensionality_weight = 1
            # Update the VAE loss if the model is VAE
            elif "latents_quant" not in outputs and "log_var" in outputs:
                codebook_loss = torch.tensor(0.0).type_as(inputs)
                mean = outputs["mean"]
                log_var = outputs["log_var"]
                kl_div_loss = -0.5 * \
                    (1 + log_var - mean.pow(2) - log_var.exp())
                num_latent_elements = mean[0].numel()
                dimensionality_weight = num_latent_elements / num_output_elements
                kl_div_loss = kl_div_loss * dimensionality_weight

            g_factor = adopt_weight(
                self.g_factor,
                global_step,
                threshold=self.g_start_iter,
                value=self.g_init_factor,
            )

            loss = (
                nll_loss
                + d_weight * g_factor * g_loss
                + self.codebook_weight * codebook_loss.mean()
                + kl_div_loss.mean() * self.kl_weight
            )

            log = {
                "{}/total_loss".format(split): loss.clone().detach().mean(),
                "{}/l1_loss".format(split): l1_loss.detach().mean(),
                "{}/l2_loss".format(split): l2_loss.detach().mean(),
                "{}/p_loss".format(split): p_loss.detach().mean(),
                "{}/rec_loss".format(split): rec_loss.detach().mean(),
                "{}/output_variance".format(split): self.log_var.exp().detach().mean(),
                "{}/nll_loss".format(split): nll_loss.detach().mean(),
                "{}/quant_loss".format(split): codebook_loss.detach().mean(),
                "{}/kl_loss".format(split): kl_div_loss.detach().mean(),
                "{}/weighted_kl_loss".format(split): (self.kl_weight * kl_div_loss)
                .detach()
                .mean(),
                "{}/d_weight".format(split): d_weight.detach(),
                "{}/g_factor".format(split): torch.tensor(g_factor).type_as(inputs),
                "{}/nll_grads_norm".format(split): nll_grads_norm.detach().mean(),
                "{}/g_grads_norm".format(split): g_grads_norm.detach().mean(),
                "{}/g_loss".format(split): g_loss.detach().mean(),
            }
            return loss, log

        if optimizer_idx == 1:
            # second pass for discriminator update

            logits_real = self.forward_discriminator(
                inputs.detach().requires_grad_(False))
            logits_fake = self.forward_discriminator(
                outputs["x_recon"].detach().requires_grad_(False))

            disc_factor = adopt_weight(
                self.disc_factor,
                global_step,
                threshold=self.discriminator_iter_start,
                value=self.disc_init_factor,
            )
            self.curr_disc_factor = disc_factor

            # New Implementation
            # real_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            #     logits_real, torch.ones_like(logits_real)
            # )
            # fake_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            #     logits_fake, torch.zeros_like(logits_fake)
            # )

            # Original Implementation
            real_loss = (F.relu(torch.ones_like(logits_real) -
                                logits_real)).mean()/inputs.shape[0]
            fake_loss = (F.relu(torch.ones_like(logits_fake) +
                                logits_fake)).mean()/inputs.shape[0]

            d_loss = 0.5 * (real_loss + fake_loss)
            d_loss = disc_factor * d_loss

            log = {
                "{}/disc_factor".format(split): torch.tensor(disc_factor).type_as(
                    inputs
                ),
                "{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                "{}/logits_real".format(split): logits_real.detach().mean(),
                "{}/logits_fake".format(split): logits_fake.detach().mean(),
                "{}/real_loss".format(split): real_loss.detach().mean(),
                "{}/fake_loss".format(split): fake_loss.detach().mean(),
            }
            return d_loss, log

    def logging_parameters(self, learable=True):
        logger.info(
            f"| Perceptual params {sum(p.numel() for p in self.perceptual_loss.parameters()) / 1e6} M"
        )
        logger.info(
            f"| Discriminator params {sum(p.numel() for p in self.discriminator.parameters()) / 1e6} M"
        )

        logger.info(
            f"| Total *learable* Loss params {sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6} M"
        )
        logger.info(
            f"| Total Loss params {sum(p.numel() for p in self.parameters()) / 1e6} M"
        )

    def apply_fsdp_and_gradient_ckpt(self, fsdp_wrapper=None, gc_wrapper=None):
        if fsdp_wrapper is not None:
            self.perceptual_loss = fsdp_wrapper(self.perceptual_loss)
            self.discriminator = fsdp_wrapper(self.discriminator)
            self.scale_gradients = fsdp_wrapper(self.scale_gradients)
            self.log_var = fsdp_wrapper(self.log_var)

            UserWarning(
                "There are some bugs to enable AMP & SpectralNorm runs together !"
            )
        if gc_wrapper is not None:
            gc_wrapper(self.perceptual_loss)
            gc_wrapper(self.discriminator)
            gc_wrapper(self.scale_gradients)
