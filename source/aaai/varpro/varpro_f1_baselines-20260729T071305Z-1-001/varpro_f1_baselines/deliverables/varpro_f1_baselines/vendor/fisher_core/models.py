from __future__ import annotations

from typing import Iterable, Tuple

import torch
import torch.nn as nn

Tensor = torch.Tensor


class StateMLP(nn.Module):
    """Bounded state network u_theta(t,x,y) in (0,1)."""

    def __init__(self, dims: Tuple[int, ...], t_final: float = 1.0) -> None:
        super().__init__()
        if dims[0] != 3 or dims[-1] != 1:
            raise ValueError("StateMLP expects dimensions beginning with 3 and ending with 1")
        self.t_final = float(t_final)
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )
        self.activation = nn.Tanh()
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        # Fisher--KPP solutions begin near zero; avoid an initial 0.5 output.
        nn.init.constant_(self.layers[-1].bias, -2.0)

    def _normalize(self, txy: Tensor) -> Tensor:
        t = 2.0 * txy[:, 0:1] / self.t_final - 1.0
        x = 2.0 * txy[:, 1:2] - 1.0
        y = 2.0 * txy[:, 2:3] - 1.0
        return torch.cat([t, x, y], dim=1)

    def forward(self, txy: Tensor) -> Tensor:
        z = self._normalize(txy)
        for layer in self.layers[:-1]:
            z = self.activation(layer(z))
        return torch.sigmoid(self.layers[-1](z))


def state_derivatives(model: nn.Module, txy: Tensor):
    txy = txy.requires_grad_(True)
    u = model(txy)
    grad_u = torch.autograd.grad(
        u,
        txy,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True,
    )[0]
    u_t = grad_u[:, 0:1]
    u_x = grad_u[:, 1:2]
    u_y = grad_u[:, 2:3]

    grad_ux = torch.autograd.grad(
        u_x,
        txy,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True,
        retain_graph=True,
    )[0]
    grad_uy = torch.autograd.grad(
        u_y,
        txy,
        grad_outputs=torch.ones_like(u_y),
        create_graph=True,
        retain_graph=True,
    )[0]
    u_xx = grad_ux[:, 1:2]
    u_yy = grad_uy[:, 2:3]
    return u, u_t, u_x, u_y, u_xx, u_yy
