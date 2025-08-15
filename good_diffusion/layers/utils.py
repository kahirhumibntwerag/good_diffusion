from torch import nn
import torch

# class BlockChunk(nn.ModuleList):
#     def forward(self, x):
#         for b in self:
#             x = b(x)
#         return x


class BlockChunk(nn.Module):
    def forward(self, x):
        return self(x)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
    elif classname.find("GroupNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0)
        nn.init.constant_(m.bias.data, 0)


class LogVar(nn.Module):
    def __init__(self, log_var_init=0.0, leanable=True):
        super(LogVar, self).__init__()
        self.log_var = nn.Parameter(torch.zeros(size=()))
        self.log_var.data.fill_(log_var_init)

        self.log_var.requires_grad = leanable

    def value(self):
        return self.log_var

    def exp(self):
        return torch.exp(self.value())
