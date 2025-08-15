import torch
from torch import nn
from good_diffusion.layers.diffusionmodules.openaimodel import UNetModel


class DiffusionWrapper(nn.Module):
    def __init__(self, unet_config):
        super().__init__()

        self.conditioning_key = unet_config.pop("conditioning_key", None)
        self.diffusion_model = UNetModel(**unet_config)
        assert self.conditioning_key in [
            None, "concat", "crossattn", "hybrid", "adm"]

    # def forward(self, x, t, c_concat: list = None, c_crossattn: list = None):
    def forward(self, x, t, c_concat: list = None):
        if not isinstance(c_concat, list):
            c_concat = [c_concat]

        if len(t.shape) > 0 and x.shape[0] == t.shape[0]:
            pass
        else:
            # t is a number, repeat it to match the batch size of x
            _t = t
            t = torch.full((x.shape[0],), t, device=x.device)
            # print(_t, t.shape, t)
        # print(x.shape, t.shape,)
        # import warnings
        # warnings.warn(f" Need to check is t is ok : !!!!!!!!!!!!!!!!!!")

        if self.conditioning_key is None:
            out = self.diffusion_model(x, t)
        elif self.conditioning_key == "concat":
            for cond_idx in range(len(c_concat)):
                if len(x.shape) == 5 and len(c_concat[cond_idx].shape) == 5:
                    if x.shape[2] != c_concat[cond_idx].shape[2]:
                        c_concat[cond_idx] = c_concat[cond_idx].repeat(
                            1, 1, x.shape[2], 1, 1)
            xc = torch.cat([x] + c_concat, dim=1)
            out = self.diffusion_model(xc, t)
        elif self.conditioning_key == "crossattn":
            if len(c_concat) > 1:
                c_concat = torch.cat(c_concat, 1)
            out = self.diffusion_model(x, t, context=c_concat)
        # below, not tested yet.
        # elif self.conditioning_key == "hybrid":
        #     xc = torch.cat([x] + c_concat, dim=1)
        #     cc = torch.cat(c_concat, 1)
        #     out = self.diffusion_model(xc, t, context=cc)
        # elif self.conditioning_key == "adm":
        #     cc = c_concat[0]
        #     out = self.diffusion_model(x, t, y=cc)
        else:
            raise NotImplementedError()

        return out
