import torch
from torch import nn
import torch.nn.functional as F
from einops import repeat
import logging
from good_diffusion.layers.taming.lpips import LPIPS
from good_diffusion.layers.autoencoder_layers.discriminator_layer import (
    NlayerDiscriminator,
    GradientScalingLayer,
)
from good_diffusion.layers.utils import LogVar


logger = logging.getLogger("good_diffusion")


def adopt_weight(weight, global_step, threshold=0, value=0.0):
    if global_step < threshold:
        weight = value
    return weight


class AutoEncoderLoss(nn.Module):
    def __init__(
        self,
        # === Schuduler
        disc_start=0,
        g_start=0,
        disc_factor=1.0,
        disc_init_factor=0.0,
        g_factor=1.0,
        g_init_factor=0.0,
        # ===== Weighits
        disc_weight=1.0,
        perceptual_weight=1.0,
        use_adaptive_weight=True,
        last_layer=None,
        # ===== VQ-Loss
        codebook_weight=1.0,
        quant_loss_beta=1.0,
        # ===== KL-loss
        learn_log_var: bool = True,
        log_var_init: float = 0.0,
        kl_weight: float = 1.0,
        # ===== Discriminator
        disc_num_layers=3,
        disc_in_channels=3,
        disc_conditional=False,
        disc_ndf=64,
        perceptual_loss="lpips",
    ):
        super().__init__()
        assert perceptual_loss in ["lpips", "clips", "dists"]

        # FOR VQ
        self.codebook_weight = codebook_weight
        self.quant_loss_beta = quant_loss_beta
        # FOR KL
        self.kl_weight = kl_weight
        # if learn_log_var:
        #     self.log_var = nn.Parameter(torch.zeros(size=()))
        # else:
        #     self.log_var = torch.zeros(size=())
        # self.log_var.data.fill_(log_var_init)

        self.log_var = LogVar(log_var_init=log_var_init, leanable=learn_log_var)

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

        self.discriminator = NlayerDiscriminator(
            input_channels=disc_in_channels,
            num_layers=disc_num_layers,
            num_filters=disc_ndf,
        )
        self.scale_gradients = GradientScalingLayer()

        self.discriminator_iter_start = disc_start

        self.disc_factor = disc_factor
        self.curr_disc_factor = 0.0
        self.disc_init_factor = disc_init_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional
        self.use_adaptive_weight = use_adaptive_weight
        self.g_factor = g_factor
        self.g_init_factor = g_init_factor
        self.g_start = g_start

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """
        This function does not work with FSDP
        """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(
                nll_loss,
                last_layer,
                grad_outputs=torch.ones_like(nll_loss),
                retain_graph=True,
            )[0]
            g_grads = torch.autograd.grad(
                g_loss,
                last_layer,
                grad_outputs=torch.ones_like(g_loss),
                retain_graph=True,
            )[0]
        else:
            raise RuntimeError("last_layer is None")

        nll_grads = torch.norm(nll_grads)
        g_grads = torch.norm(g_grads)
        d_weight = nll_grads / (g_grads + 1e-4)
        # d_weight = nll_grads / g_grads
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight, nll_grads, g_grads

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
            num_output_elements = l1_loss[0].numel()

            if self.perceptual_weight > 0:
                ipt_img = inputs.clamp(-1.0, 1.0).contiguous()
                rec_img = outputs["x_recon"].clamp(-1.0, 1.0).contiguous()
                p_loss = self.perceptual_loss(ipt_img, rec_img)
            else:
                p_loss = torch.tensor(0.0, requires_grad=True).type_as(inputs)

            rec_loss = l1_loss + self.perceptual_weight * p_loss

            nll_loss = rec_loss / self.log_var.exp() + self.log_var.value()
            nll_loss = torch.mean(nll_loss)

            # generator update
            if cond is None:
                assert not self.disc_conditional
                # Original Implementation
                logits_fake = self.discriminator(outputs["x_recon"].contiguous())

            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(
                    torch.cat((outputs["x_recon"].contiguous(), cond), dim=1)
                )
            # New implemenattion
            # g_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            #     logits_fake, torch.ones_like(logits_fake)
            # )
            g_loss = -logits_fake.mean()

            if self.g_factor > 0.0 and self.use_adaptive_weight:
                try:
                    (
                        d_weight,
                        nll_grads_norm,
                        g_grads_norm,
                    ) = self.calculate_adaptive_weight(
                        nll_loss, g_loss, last_layer=last_layer
                    )
                except RuntimeError:
                    d_weight = torch.tensor(1.0).type_as(inputs)
                    nll_grads_norm = torch.tensor(0.0, requires_grad=True).type_as(
                        inputs
                    )
                    g_grads_norm = torch.tensor(0.0, requires_grad=True).type_as(inputs)
            else:
                d_weight = torch.tensor(1.0).type_as(inputs)
                nll_grads_norm = torch.tensor(0.0).type_as(inputs)
                g_grads_norm = torch.tensor(0.0).type_as(inputs)

            # Update the VQ loss if the model is VQ
            if "latents_quant" in outputs and "log_var" not in outputs:
                # codebook_loss = torch.mean(
                #     (outputs["latents_quant"].detach() - outputs["latents"]) ** 2
                # ) + self.quant_loss_beta * torch.mean(
                #     (outputs["latents_quant"] - outputs["latents"].detach()) ** 2
                # )
                codebook_loss = outputs['quant_loss'][0] + self.quant_loss_beta * outputs['quant_loss'][1]
                kl_div_loss = torch.tensor(0.0).type_as(inputs)
                dimensionality_weight = 1
            # Update the VAE loss if the model is VAE
            elif "latents_quant" not in outputs and "log_var" in outputs:
                codebook_loss = torch.tensor(0.0).type_as(inputs)
                mean = outputs["mean"]
                log_var = outputs["log_var"]
                kl_div_loss = -0.5 * (1 + log_var - mean.pow(2) - log_var.exp())
                num_latent_elements = mean[0].numel()
                dimensionality_weight = num_latent_elements / num_output_elements
                kl_div_loss = kl_div_loss * dimensionality_weight

            g_factor = adopt_weight(
                self.g_factor,
                global_step,
                threshold=self.g_start,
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
            if cond is None:
                logits_real = self.discriminator(inputs.contiguous().detach())
                logits_fake = self.discriminator(
                    outputs["x_recon"].contiguous().detach()
                )
            else:
                logits_real = self.discriminator(
                    torch.cat((inputs.contiguous().detach(), cond), dim=1)
                )
                logits_fake = self.discriminator(
                    torch.cat((outputs["x_recon"].contiguous().detach(), cond), dim=1)
                )

            disc_factor = adopt_weight(
                self.disc_factor,
                global_step,
                threshold=self.discriminator_iter_start,
                value=self.disc_init_factor,
            )
            self.curr_disc_factor = disc_factor

            # New Implementation
            real_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits_real, torch.ones_like(logits_real)
            )
            fake_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits_fake, torch.zeros_like(logits_fake)
            )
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

        if gc_wrapper is not None:
            gc_wrapper(self.perceptual_loss)
            gc_wrapper(self.discriminator)
            gc_wrapper(self.scale_gradients)
