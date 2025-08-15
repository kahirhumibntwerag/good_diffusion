from functools import partial
import logging

import torch
from torch import nn

from good_diffusion.models.cond_encoder import get_cond_encoder_cls_by_name


# return encoder_arch(cfg, encoder_type=encoder_type, cond_stage_trainable=cond_stage_trainable, model_params=cfg.model.params)


class CondEncoderArch(nn.Module):
    def __init__(self, cfg, encoder_type, cond_stage_trainable=False, model_params={}):
        super().__init__()
        self.cfg = cfg
        self.encoder_type = encoder_type
        self.encoder = get_cond_encoder_cls_by_name(encoder_type)(**model_params)
        self.cond_stage_trainable = cond_stage_trainable
        self.model_params = model_params

        if not self.cond_stage_trainable:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, inputs):
        return self.encoder(inputs)

