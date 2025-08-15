from torch import nn
import torch
from einops import rearrange


class VectorQuantizer2(nn.Module):
    """
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """

    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(
        self,
        n_e,
        e_dim,
    ):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

    def forward(self, z):
        b, c, h, w = z.shape
        min_encoding_indices = self.get_codebook_indices(z)
        z_q = self.embedding(min_encoding_indices).view(b, h, w, c)

        

        # reshape back to match original input shape
        z_q = rearrange(z_q, "b h w c -> b c h w").contiguous()
        
        # preserve gradients
        # z_q = z + (z_q - z).detach()

        return z_q

    def get_codebook_entry(self, indices, shape):
        if len(indices.shape) != 2:
            indices = indices.flatten(1)  # b, h, w

        # get quantized latent vectors
        z_q = self.embedding(indices)

        if shape is not None:
            z_q = z_q.view(shape)
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous()

        return z_q

    def get_codebook_indices(self, z, keep_shape=False):
        b, c, h, w = z.shape
        z = rearrange(z, "b c h w -> b h w c").contiguous()
        z_flattened = z.view(-1, self.e_dim).detach()

        # check if z requreis grad

        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z

        d = (
            torch.sum(z_flattened**2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight**2, dim=1)
            - 2
            * torch.einsum(
                "bd,dn->bn", z_flattened, rearrange(
                    self.embedding.weight, "n d -> d n")
            )
        )

        min_encoding_indices = torch.argmin(d, dim=1)
        if keep_shape:
            return min_encoding_indices.reshape(b, h, w)

        return min_encoding_indices
