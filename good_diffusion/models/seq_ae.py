
from good_diffusion.models.decoder import Decoder
from good_diffusion.models.encoder import Encoder
import torch.nn as nn
from good_diffusion.models.AutoEncoderWrapper import AutoEncoder
import torch
from torch import nn
from typing import Dict, Tuple
import logging


class SequentialAutoEncoder(AutoEncoder):
    def __init__(self,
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
        super(SequentialAutoEncoder, self).__init__(
            autoencoder_type=autoencoder_type,
            input_channels=input_channels,
            output_channels=output_channels,
            hidden_channels=hidden_channels,
            latent_channels=latent_channels,
            coodbook_size=coodbook_size,
            channel_multipliers=channel_multipliers,
            num_residual_blocks=num_residual_blocks,
            use_conv_shortcut=use_conv_shortcut,
            dropout_probability=dropout_probability,
            resample_with_conv=resample_with_conv,
            zero_init_last=zero_init_last,
            attn_type=attn_type,
            downsample_att=downsample_att,
            upsample_att=upsample_att,
        )
        sequnce_model = []

        sequnce_model += [self.encoder.conv_in]
        # for i in self.encoder.blocks:
        for _ in self.encoder.blocks:
            sequnce_model += [_]
        sequnce_model += [self.encoder.norm_out]
        sequnce_model += [nn.SiLU()]
        sequnce_model += [self.encoder.conv_out]

        # # ==== post encoder ====

        sequnce_model += [self.quant_conv]
        sequnce_model += [self.post_quant_conv]

        # === decoder

        sequnce_model += [self.decoder.conv_in]
        for _ in self.decoder.blocks:
            sequnce_model += [_]
        sequnce_model += [self.decoder.norm_out]
        sequnce_model += [nn.SiLU()]
        sequnce_model += [self.decoder.conv_out]

        self.models = nn.Sequential(*sequnce_model)

    def forward(self, x):
        return self.models(x)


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
            "attn_type": 'efficient_flash'
            # "attn_type": 'vanilla'
        }
    )

    autoencoder = SequentialAutoEncoder(
        autoencoder_type='vq', **autoencoder_config)
    # print(autoencoder.models)
    # randn_input = torch.randn(2, 10, 256, 256)
    # randn_input = torch.randn(10, 10, 1024, 1024)
    # memory = 30*1024*1024*1024
    # print("randn_input:", randn_input.shape)
    # reconsturciton = autoencoder(randn_input)
    # print("reconsturciton:", reconsturciton.shape)

    randn_input = torch.randn(2, 10, 1024, 1024).to(torch.bfloat16)
    memory = 10*1024*1024*1024
    import rotor

    device = 'cuda'

    autoencoder = autoencoder.to(torch.bfloat16)
    autoencoder = autoencoder.to(device)
    randn_input = randn_input.to(device)
    # with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    #     chk = rotor.Checkpointable(autoencoder.models, randn_input, memory)
    # print(chk.all_values)
    # print(chk.sequence)

    # output = autoencoder(randn_input)

    # from flopth import flopth
    # with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    #     flops, params = flopth(autoencoder, inputs=(randn_input,))
    #     print(flops, params)

    from calflops import calculate_flops

    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        flops, macs, params = calculate_flops(model=autoencoder,
                                              input_shape=(1, 10, 1024, 1024),
                                              output_as_string=True,
                                              print_detailed=True,
                                              print_results=True)
        print("%s FLOPs:%s  MACs:%s  Params:%s \n" %
              ('test', flops, macs, params))

# output_precision=4)


'''

[CF_0, Fn_1, CF_2, Fn_3, Fn_4, Fn_5, Fn_6, CF_7, Fn_8, Fn_9, Fn_10, Fn_11, Fn_12, Fn_13, Fn_14, Fe_15, CF_16, Fe_17, CF_18, Fe_19, Fe_20, Fe_21, Fe_22, Fe_23, Fe_24, Fe_25, CF_26, Fn_27, Fn_28, Fn_29, Fn_30, Fn_31, Fn_32, Fe_33, Fe_34, Fe_35, Fe_36, Fe_37, Fe_38, Fe_39, Fe_40, Fe_41, Fe_42, Fe_43, CF_44, Fe_45, Fe_46, Fe_47, CF_48, Fn_49, Fn_50, Fn_51, CF_52, Fn_53, Fn_54, Fn_55, CF_56, Fn_57, Fn_58, Fn_59, Fn_60, Fn_61, Fn_62, Fn_63, CF_64, Fn_65, CF_66, CF_67, Fe_68, Fe_69, Fe_70, L, B_70, B_69, B_68, Fe_67, B_67, Fe_66, B_66, Fe_64, Fe_65, B_65, B_64, Fe_56, Fe_57, Fe_58, Fe_59, Fe_60, Fe_61, Fe_62,
    Fe_63, B_63, B_62, B_61, B_60, B_59, B_58, B_57, B_56, Fe_52, Fe_53, Fe_54, Fe_55, B_55, B_54, B_53, B_52, Fe_48, Fe_49, Fe_50, Fe_51, B_51, B_50, B_49, B_48, B_47, B_46, B_45, Fe_44, B_44, B_43, B_42, B_41, B_40, B_39, B_38, B_37, B_36, B_35, B_34, B_33, Fe_26, Fe_27, Fe_28, Fe_29, Fe_30, Fe_31, Fe_32, B_32, B_31, B_30, B_29, B_28, B_27, B_26, B_25, B_24, B_23, B_22, B_21, B_20, B_19, Fe_18, B_18, B_17, Fe_16, B_16, B_15, Fe_7, Fe_8, Fe_9, Fe_10, Fe_11, Fe_12, Fe_13, Fe_14, B_14, B_13, B_12, B_11, B_10, B_9, B_8, B_7, Fe_2, Fe_3, Fe_4, Fe_5, Fe_6, B_6, B_5, B_4, B_3, B_2, Fe_0, Fe_1, B_1, B_0]
(ldm_env) [wang55@jwlogin23 good_diffusion]$

'''

'''
# 1x10x1024x1024  791.558G FLOPS 

'''
