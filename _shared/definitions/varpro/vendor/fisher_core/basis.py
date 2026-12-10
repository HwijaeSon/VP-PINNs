from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import sparse

Tensor = torch.Tensor


class PositivePartitionRBF2D(nn.Module):
    """Positive partition-of-unity Gaussian RBF basis on [0,1]^2.

    Every basis function is nonnegative and the basis sums to one. Therefore

        r(x,y) = r_floor + Phi(x,y) c,  c >= 0,

    satisfies r(x,y) >= r_floor throughout the domain.
    """

    def __init__(
        self,
        n_x: int = 12,
        n_y: int = 12,
        width_scale: float = 1.35,
    ) -> None:
        super().__init__()
        if n_x < 2 or n_y < 2:
            raise ValueError("n_x and n_y must be at least 2")
        if width_scale <= 0:
            raise ValueError("width_scale must be positive")

        gx = torch.linspace(0.0, 1.0, n_x)
        gy = torch.linspace(0.0, 1.0, n_y)
        xx, yy = torch.meshgrid(gx, gy, indexing="xy")
        centers = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
        self.register_buffer("centers", centers)

        self.n_x = n_x
        self.n_y = n_y
        self.sigma_x = width_scale / (n_x - 1)
        self.sigma_y = width_scale / (n_y - 1)

    @property
    def output_dim(self) -> int:
        return self.n_x * self.n_y

    def forward(self, xy: Tensor) -> Tensor:
        centers = self.centers.to(device=xy.device, dtype=xy.dtype)
        dx = xy[:, 0:1] - centers[:, 0].reshape(1, -1)
        dy = xy[:, 1:2] - centers[:, 1].reshape(1, -1)
        raw = torch.exp(
            -0.5 * ((dx / self.sigma_x).square() + (dy / self.sigma_y).square())
        )
        return raw / raw.sum(dim=1, keepdim=True).clamp_min(1.0e-12)

    def numpy(self, xy: np.ndarray) -> np.ndarray:
        xy_t = torch.as_tensor(xy, dtype=torch.float64)
        with torch.no_grad():
            return self(xy_t).cpu().numpy()


def make_truth_coefficients(basis: PositivePartitionRBF2D) -> np.ndarray:
    """Create a smooth nonnegative coefficient vector for an in-span truth."""
    c = basis.centers.detach().cpu().numpy()
    x = c[:, 0]
    y = c[:, 1]
    coeff = (
        0.55
        + 2.2 * np.exp(-((x - 0.30) ** 2 + (y - 0.34) ** 2) / 0.030)
        + 1.7 * np.exp(-((x - 0.73) ** 2 + (y - 0.67) ** 2) / 0.045)
        + 0.8 * np.exp(-((x - 0.55) ** 2 + (y - 0.24) ** 2) / 0.020)
    )
    return coeff.astype(np.float64)


def build_first_difference_matrix(n_x: int, n_y: int) -> sparse.csr_matrix:
    """First differences on the 2-D coefficient lattice.

    The regularizer ||L c||^2 suppresses oscillation without shrinking the
    spatial mean toward the positivity floor.
    """
    rows = []
    cols = []
    vals = []
    row = 0

    def idx(ix: int, iy: int) -> int:
        return iy * n_x + ix

    for iy in range(n_y):
        for ix in range(n_x - 1):
            rows.extend([row, row])
            cols.extend([idx(ix + 1, iy), idx(ix, iy)])
            vals.extend([1.0, -1.0])
            row += 1

    for iy in range(n_y - 1):
        for ix in range(n_x):
            rows.extend([row, row])
            cols.extend([idx(ix, iy + 1), idx(ix, iy)])
            vals.extend([1.0, -1.0])
            row += 1

    return sparse.csr_matrix((vals, (rows, cols)), shape=(row, n_x * n_y))
