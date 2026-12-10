"""Fixed cosine target dictionary used by the final Elliptic comparison."""
import torch


class CosineTensorBasis(torch.nn.Module):
    """K^2 unnormalized cos(m*pi*x)cos(n*pi*y), m,n=0,...,K-1."""
    def __init__(self, max_mode=5):
        super().__init__()
        if max_mode < 1:
            raise ValueError('Positive number of modes required')
        self.max_mode = max_mode
        self.register_buffer('modes', torch.tensor(
            [(m, n) for m in range(max_mode) for n in range(max_mode)],
            dtype=torch.get_default_dtype()))

    @property
    def output_dim(self):
        return self.max_mode ** 2

    def forward(self, xy):
        modes = self.modes.to(dtype=xy.dtype, device=xy.device)
        return (torch.cos(torch.pi * xy[:, 0:1] * modes[:, 0]) *
                torch.cos(torch.pi * xy[:, 1:2] * modes[:, 1]))


def cosine_metadata(size):
    return dict(basis_family='cosine', native_basis_family='cosine',
                native_basis_size=size, native_basis_dimension=size*size,
                target_representation='fixed_cosine_basis',
                basis_formula='cos(m*pi*x)*cos(n*pi*y)',
                modes_per_axis=list(range(size)), normalization='none',
                constant_mode_regularization='Same ridge as every other coefficient; unchanged alpha')
