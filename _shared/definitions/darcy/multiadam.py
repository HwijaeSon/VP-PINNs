# Native benchmark definitions. Training entry points are excluded.
from __future__ import annotations

from dataclasses import asdict, dataclass

from pathlib import Path

from typing import Dict, Optional, Tuple

import json

import math

import random

import matplotlib.pyplot as plt

import numpy as np

import torch

import torch.nn as nn

from tqdm.auto import trange

Tensor = torch.Tensor

@dataclass
class DarcyMultiAdamConfig:
    """
    Settings intentionally matched to vp_darcy(42).ipynb.

    Fair-comparison design:
      - Same manufactured Darcy problem
      - Same hard Dirichlet state network
      - Same RBF permeability basis and true coefficients
      - Same PDE/observation samples, network width, epochs, and loss weights
      - VP difference only:
          VP: permeability coefficients solved by NNLS every epoch
          Here: permeability coefficients optimized jointly by projected Adam
      - MultiAdam is applied only to the state-network parameters because
        both PDE and observation losses depend on u.
      - The permeability coefficients receive only the PDE gradient, so
        ordinary Adam is the meaningful optimizer for them.
    """

    seed: int = 42
    device: str = "cuda:3" if torch.cuda.is_available() else "cpu"
    dtype: str = "float32"

    hidden_dims: Tuple[int, ...] = (2, 64, 64, 64, 64, 1)
    epochs: int = 400_000

    # Matched to VP state-network Adam learning rate.
    lr_u: float = 1.0e-3
    # Joint optimization learning rate for nonnegative RBF coefficients.
    lr_coeff: float = 1.0e-3
    multiadam_betas: Tuple[float, float] = (0.99, 0.99)
    coeff_adam_betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1.0e-8

    n_pde: int = 4096
    n_obs: int = 256
    observation_noise: float = 0.0

    n_basis_x: int = 12
    n_basis_y: int = 12
    rbf_width_scale: float = 1.5
    kappa_floor: float = 0.5

    weight_pde: float = 1.0
    weight_obs: float = 100.0

    log_every: int = 100
    print_every: int = 10_000
    plot_every: int = 10_000
    checkpoint_every: int = 5_000
    eval_grid_size: int = 101
    output_dir: str = "multiadam_darcy_vp_matched"

    smoke_test: bool = False

    def apply_smoke_test(self) -> "DarcyMultiAdamConfig":
        if not self.smoke_test:
            return self
        self.device = "cpu"
        self.hidden_dims = (2, 16, 16, 1)
        self.epochs = 3
        self.n_pde = 128
        self.n_obs = 32
        self.n_basis_x = 4
        self.n_basis_y = 4
        self.eval_grid_size = 31
        self.log_every = 1
        self.print_every = 1
        self.plot_every = 0
        self.checkpoint_every = 0
        return self

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def torch_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(f"Unsupported dtype: {name}")

def scalar(value: Tensor) -> float:
    return float(value.detach().cpu())

def relative_l2(pred: Tensor, true: Tensor) -> Tensor:
    denominator = torch.linalg.vector_norm(true).clamp_min(1.0e-12)
    return torch.linalg.vector_norm(pred - true) / denominator

def grad_scalar(y: Tensor, x: Tensor) -> Tensor:
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]

class MLP(nn.Module):
    def __init__(self, dims: Tuple[int, ...]):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )
        self.activation = nn.Tanh()
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)

class HardDirichletState(nn.Module):
    def __init__(self, dims: Tuple[int, ...]):
        super().__init__()
        self.net = MLP(dims)

    def forward(self, xy: Tensor) -> Tensor:
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        envelope = x * (1.0 - x) * y * (1.0 - y)
        return envelope * self.net(xy)

class PositivePartitionRBF2D(nn.Module):
    def __init__(
        self,
        n_x: int = 12,
        n_y: int = 12,
        width_scale: float = 1.5,
    ) -> None:
        super().__init__()
        if n_x < 2 or n_y < 2:
            raise ValueError("n_x and n_y must be at least 2")
        if width_scale <= 0:
            raise ValueError("width_scale must be positive")

        gx = torch.linspace(0.0, 1.0, n_x)
        gy = torch.linspace(0.0, 1.0, n_y)
        xx, yy = torch.meshgrid(gx, gy, indexing="ij")
        centers = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
        self.register_buffer("centers", centers)

        self.n_x = n_x
        self.n_y = n_y
        self.sigma_x = width_scale / (n_x - 1)
        self.sigma_y = width_scale / (n_y - 1)

    @property
    def output_dim(self) -> int:
        return self.n_x * self.n_y

    def forward_with_grad(self, xy: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        centers = self.centers.to(device=xy.device, dtype=xy.dtype)
        dx = xy[:, 0:1] - centers[:, 0].reshape(1, -1)
        dy = xy[:, 1:2] - centers[:, 1].reshape(1, -1)

        raw = torch.exp(
            -0.5 * ((dx / self.sigma_x).square() + (dy / self.sigma_y).square())
        )
        raw_x = -(dx / self.sigma_x**2) * raw
        raw_y = -(dy / self.sigma_y**2) * raw

        denominator = raw.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
        denominator_x = raw_x.sum(dim=1, keepdim=True)
        denominator_y = raw_y.sum(dim=1, keepdim=True)

        phi = raw / denominator
        phi_x = (raw_x * denominator - raw * denominator_x) / denominator.square()
        phi_y = (raw_y * denominator - raw * denominator_y) / denominator.square()
        return phi, phi_x, phi_y

    def forward(self, xy: Tensor) -> Tensor:
        return self.forward_with_grad(xy)[0]

def make_true_coefficients(
    basis: PositivePartitionRBF2D,
    device: str,
    dtype: torch.dtype,
) -> Tensor:
    centers = basis.centers.to(device=device, dtype=dtype)
    x = centers[:, 0:1]
    y = centers[:, 1:2]
    return (
        0.6
        + 2.4 * torch.exp(-((x - 0.32).square() + (y - 0.35).square()) / 0.035)
        + 1.5 * torch.exp(-((x - 0.75).square() + (y - 0.68).square()) / 0.050)
    )

def exact_state(xy: Tensor) -> Tensor:
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(math.pi * x) * torch.sin(math.pi * y)

def exact_state_derivatives(xy: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    u = torch.sin(math.pi * x) * torch.sin(math.pi * y)
    u_x = math.pi * torch.cos(math.pi * x) * torch.sin(math.pi * y)
    u_y = math.pi * torch.sin(math.pi * x) * torch.cos(math.pi * y)
    lap_u = -2.0 * math.pi**2 * u
    return u, u_x, u_y, lap_u

def exact_permeability_and_grad(
    xy: Tensor,
    basis: PositivePartitionRBF2D,
    coeff_true: Tensor,
    kappa_floor: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    phi, phi_x, phi_y = basis.forward_with_grad(xy)
    kappa = kappa_floor + phi @ coeff_true
    kappa_x = phi_x @ coeff_true
    kappa_y = phi_y @ coeff_true
    return kappa, kappa_x, kappa_y

def exact_forcing(
    xy: Tensor,
    basis: PositivePartitionRBF2D,
    coeff_true: Tensor,
    kappa_floor: float,
) -> Tensor:
    _, u_x, u_y, lap_u = exact_state_derivatives(xy)
    kappa, kappa_x, kappa_y = exact_permeability_and_grad(
        xy, basis, coeff_true, kappa_floor
    )
    # PDE convention matched to VP:
    #     -div(kappa grad u) = source
    return -(kappa * lap_u + kappa_x * u_x + kappa_y * u_y)

def state_derivatives(
    model: nn.Module,
    xy: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    u = model(xy)
    grad_u = grad_scalar(u, xy)
    u_x = grad_u[:, 0:1]
    u_y = grad_u[:, 1:2]
    grad_ux = grad_scalar(u_x, xy)
    grad_uy = grad_scalar(u_y, xy)
    u_xx = grad_ux[:, 0:1]
    u_yy = grad_uy[:, 1:2]
    lap_u = u_xx + u_yy
    return u, u_x, u_y, lap_u

def permeability_and_grad(
    xy: Tensor,
    basis: PositivePartitionRBF2D,
    coeff: Tensor,
    kappa_floor: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    phi, phi_x, phi_y = basis.forward_with_grad(xy)
    kappa = kappa_floor + phi @ coeff
    kappa_x = phi_x @ coeff
    kappa_y = phi_y @ coeff
    return kappa, kappa_x, kappa_y

def darcy_residual(
    model: nn.Module,
    xy: Tensor,
    source: Tensor,
    basis: PositivePartitionRBF2D,
    coeff: Tensor,
    kappa_floor: float,
) -> Tensor:
    _, u_x, u_y, lap_u = state_derivatives(model, xy)
    kappa, kappa_x, kappa_y = permeability_and_grad(
        xy, basis, coeff, kappa_floor
    )
    # -div(kappa grad u) = source
    # equivalent residual: div(kappa grad u) + source = 0
    return kappa * lap_u + kappa_x * u_x + kappa_y * u_y + source

def sample_training_data(
    config: DarcyMultiAdamConfig,
    basis: PositivePartitionRBF2D,
    coeff_true: Tensor,
    dtype: torch.dtype,
) -> Dict[str, Tensor]:
    eps = 1.0e-4
    xy_pde = eps + (1.0 - 2.0 * eps) * torch.rand(
        config.n_pde, 2, device=config.device, dtype=dtype
    )
    xy_obs = torch.rand(
        config.n_obs, 2, device=config.device, dtype=dtype
    )
    u_obs = exact_state(xy_obs)

    if config.observation_noise > 0:
        scale = u_obs.std().clamp_min(1.0e-12)
        u_obs = u_obs + (
            config.observation_noise * scale * torch.randn_like(u_obs)
        )

    source_pde = exact_forcing(
        xy_pde, basis, coeff_true, config.kappa_floor
    ).detach()

    return {
        "xy_pde": xy_pde.detach(),
        "source_pde": source_pde,
        "xy_obs": xy_obs.detach(),
        "u_obs": u_obs.detach(),
    }

class MultiAdam:
    """Algorithm 2 of Yao et al. for a fixed list of loss groups."""

    def __init__(
        self,
        params,
        n_groups: int,
        lr: float = 1.0e-3,
        betas: Tuple[float, float] = (0.99, 0.99),
        eps: float = 1.0e-8,
    ) -> None:
        self.params = list(params)
        if not self.params:
            raise ValueError("MultiAdam received no parameters")
        if n_groups < 1:
            raise ValueError("n_groups must be positive")

        self.n_groups = n_groups
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.step_count = 0

        self.first_moment = [
            [torch.zeros_like(parameter) for parameter in self.params]
            for _ in range(n_groups)
        ]
        self.second_moment = [
            [torch.zeros_like(parameter) for parameter in self.params]
            for _ in range(n_groups)
        ]

    @torch.no_grad()
    def _apply_updates(self, updates) -> None:
        for parameter, update in zip(self.params, updates):
            parameter.add_(update, alpha=-self.lr / self.n_groups)

    def step(self, losses) -> None:
        if len(losses) != self.n_groups:
            raise ValueError(
                f"Expected {self.n_groups} losses, received {len(losses)}"
            )

        group_gradients = []
        for index, loss in enumerate(losses):
            gradients = torch.autograd.grad(
                loss,
                self.params,
                retain_graph=index < self.n_groups - 1,
                create_graph=False,
                allow_unused=True,
            )
            group_gradients.append(
                [
                    torch.zeros_like(parameter) if gradient is None else gradient
                    for parameter, gradient in zip(self.params, gradients)
                ]
            )

        self.step_count += 1
        bias_correction1 = 1.0 - self.beta1**self.step_count
        bias_correction2 = 1.0 - self.beta2**self.step_count

        updates = [torch.zeros_like(parameter) for parameter in self.params]
        with torch.no_grad():
            for group_index, gradients in enumerate(group_gradients):
                for parameter_index, gradient in enumerate(gradients):
                    first = self.first_moment[group_index][parameter_index]
                    second = self.second_moment[group_index][parameter_index]

                    first.mul_(self.beta1).add_(
                        gradient, alpha=1.0 - self.beta1
                    )
                    second.mul_(self.beta2).addcmul_(
                        gradient, gradient, value=1.0 - self.beta2
                    )

                    first_hat = first / bias_correction1
                    second_hat = second / bias_correction2
                    updates[parameter_index].add_(
                        first_hat / (second_hat.sqrt() + self.eps)
                    )

            self._apply_updates(updates)

    def state_dict(self) -> Dict:
        return {
            "step_count": self.step_count,
            "lr": self.lr,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "n_groups": self.n_groups,
            "first_moment": self.first_moment,
            "second_moment": self.second_moment,
        }

@torch.no_grad()
def evaluate(
    model: nn.Module,
    basis: PositivePartitionRBF2D,
    coeff: Tensor,
    coeff_true: Tensor,
    config: DarcyMultiAdamConfig,
) -> Dict[str, Tensor]:
    n = config.eval_grid_size
    axis = torch.linspace(
        0.0, 1.0, n, device=config.device, dtype=coeff.dtype
    )
    xx, yy = torch.meshgrid(axis, axis, indexing="ij")
    xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)

    u_pred = model(xy)
    u_true = exact_state(xy)
    phi = basis(xy)
    kappa_pred = config.kappa_floor + phi @ coeff
    kappa_true = config.kappa_floor + phi @ coeff_true

    return {
        "axis": axis.cpu(),
        "u_pred": u_pred.reshape(n, n).cpu(),
        "u_true": u_true.reshape(n, n).cpu(),
        "kappa_pred": kappa_pred.reshape(n, n).cpu(),
        "kappa_true": kappa_true.reshape(n, n).cpu(),
        "rel_u": relative_l2(u_pred, u_true).cpu(),
        "rel_kappa": relative_l2(kappa_pred, kappa_true).cpu(),
    }

def plot_progress(
    metrics: Dict[str, Tensor],
    epoch: int,
    save_path: Path,
) -> None:
    u_true = metrics["u_true"].numpy()
    u_pred = metrics["u_pred"].numpy()
    kappa_true = metrics["kappa_true"].numpy()
    kappa_pred = metrics["kappa_pred"].numpy()

    fig, axes = plt.subplots(
        2, 3, figsize=(13, 8), constrained_layout=True
    )
    panels = [
        (u_true, "u exact"),
        (u_pred, "u prediction"),
        (np.abs(u_pred - u_true), "|u error|"),
        (kappa_true, "permeability exact"),
        (kappa_pred, "permeability prediction"),
        (np.abs(kappa_pred - kappa_true), "|permeability error|"),
    ]

    for axis, (field, title) in zip(axes.ravel(), panels):
        image = axis.imshow(
            field.T,
            origin="lower",
            extent=(0, 1, 0, 1),
            aspect="equal",
        )
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"MultiAdam Darcy | epoch {epoch} | "
        f"L2 u={float(metrics['rel_u']):.3e}, "
        f"L2 kappa={float(metrics['rel_kappa']):.3e}"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180)
    plt.show()

def train(config: DarcyMultiAdamConfig):
    config.apply_smoke_test()
    set_seed(config.seed)
    dtype = torch_dtype(config.dtype)
    device = torch.device(config.device)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(asdict(config), file, indent=2)

    basis = PositivePartitionRBF2D(
        n_x=config.n_basis_x,
        n_y=config.n_basis_y,
        width_scale=config.rbf_width_scale,
    ).to(device=device, dtype=dtype)

    coeff_true = make_true_coefficients(
        basis, config.device, dtype
    ).detach()
    data = sample_training_data(config, basis, coeff_true, dtype)

    model = HardDirichletState(
        config.hidden_dims
    ).to(device=device, dtype=dtype)

    # Direct nonnegative RBF coefficients, matched to VP's feasible set.
    coeff = nn.Parameter(
        torch.zeros(
            basis.output_dim, 1, device=device, dtype=dtype
        )
    )

    optimizer_u = MultiAdam(
        model.parameters(),
        n_groups=2,
        lr=config.lr_u,
        betas=config.multiadam_betas,
        eps=config.eps,
    )
    optimizer_coeff = torch.optim.Adam(
        [coeff],
        lr=config.lr_coeff,
        betas=config.coeff_adam_betas,
        eps=config.eps,
    )

    logs = {
        "epoch": [],
        "loss": [],
        "loss_pde": [],
        "loss_obs": [],
        "rel_u": [],
        "rel_kappa": [],
        "coeff_min": [],
        "coeff_max": [],
    }

    progress = trange(config.epochs, desc="Darcy MultiAdam matched to VP")
    for epoch in progress:
        optimizer_coeff.zero_grad(set_to_none=True)

        xy_pde = (
            data["xy_pde"]
            .detach()
            .clone()
            .requires_grad_(True)
        )
        residual = darcy_residual(
            model=model,
            xy=xy_pde,
            source=data["source_pde"],
            basis=basis,
            coeff=coeff,
            kappa_floor=config.kappa_floor,
        )
        loss_pde = torch.mean(residual.square())

        u_obs_pred = model(data["xy_obs"])
        loss_obs = torch.mean(
            (u_obs_pred - data["u_obs"]).square()
        )

        weighted_pde = config.weight_pde * loss_pde
        weighted_obs = config.weight_obs * loss_obs
        total_loss = weighted_pde + weighted_obs

        # coeff only appears in the PDE term. Compute its gradient before
        # MultiAdam mutates the state-network parameters.
        coeff_gradient = torch.autograd.grad(
            weighted_pde,
            coeff,
            retain_graph=True,
            create_graph=False,
        )[0]
        coeff.grad = coeff_gradient

        # State network receives two separately normalized loss groups.
        optimizer_u.step([weighted_pde, weighted_obs])

        optimizer_coeff.step()
        # Projected Adam keeps the coefficient vector in the same
        # nonnegative feasible set used by VP-NNLS.
        with torch.no_grad():
            coeff.clamp_(min=0.0)

        should_log = (
            (epoch + 1) % config.log_every == 0
            or epoch == 0
            or epoch + 1 == config.epochs
        )
        if should_log:
            metrics = evaluate(
                model, basis, coeff.detach(), coeff_true, config
            )
            logs["epoch"].append(epoch + 1)
            logs["loss"].append(scalar(total_loss))
            logs["loss_pde"].append(scalar(loss_pde))
            logs["loss_obs"].append(scalar(loss_obs))
            logs["rel_u"].append(float(metrics["rel_u"]))
            logs["rel_kappa"].append(float(metrics["rel_kappa"]))
            logs["coeff_min"].append(scalar(coeff.min()))
            logs["coeff_max"].append(scalar(coeff.max()))

            with (output_dir / "logs.json").open(
                "w", encoding="utf-8"
            ) as file:
                json.dump(logs, file, indent=2)

            if (
                (epoch + 1) % config.print_every == 0
                or epoch == 0
                or epoch + 1 == config.epochs
            ):
                progress.set_postfix(
                    loss=f"{logs['loss'][-1]:.2e}",
                    L2_u=f"{logs['rel_u'][-1]:.2e}",
                    L2_kappa=f"{logs['rel_kappa'][-1]:.2e}",
                )

        if (
            config.plot_every > 0
            and (
                (epoch + 1) % config.plot_every == 0
                or epoch + 1 == config.epochs
            )
        ):
            metrics = evaluate(
                model, basis, coeff.detach(), coeff_true, config
            )
            plot_progress(
                metrics,
                epoch + 1,
                output_dir / f"progress_{epoch + 1:07d}.png",
            )

        if (
            config.checkpoint_every > 0
            and (epoch + 1) % config.checkpoint_every == 0
        ):
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "coeff": coeff.detach().cpu(),
                    "coeff_true": coeff_true.detach().cpu(),
                    "optimizer_u": optimizer_u.state_dict(),
                    "optimizer_coeff": optimizer_coeff.state_dict(),
                    "config": asdict(config),
                },
                output_dir / f"checkpoint_{epoch + 1:07d}.pt",
            )

    print(
        f"[MultiAdam-Darcy] Final relative L2: "
        f"u={logs['rel_u'][-1]:.4e}, "
        f"kappa={logs['rel_kappa'][-1]:.4e}"
    )

    torch.save(
        {
            "model": model.state_dict(),
            "coeff": coeff.detach().cpu(),
            "coeff_true": coeff_true.detach().cpu(),
            "config": asdict(config),
        },
        output_dir / "final_model.pt",
    )
    return logs, model, basis, coeff.detach(), coeff_true
