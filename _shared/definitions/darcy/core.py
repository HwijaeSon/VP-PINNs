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

from scipy.optimize import nnls

import torch

import torch.nn as nn

from tqdm.auto import trange

Tensor = torch.Tensor

@dataclass
class DarcyVPConfig:
    seed: int = 42
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype: str = "float32"

    hidden_dims: Tuple[int, ...] = (2, 64, 64, 64, 64, 1)
    epochs: int = 400000
    learning_rate: float = 1.0e-3

    n_pde: int = 4096
    n_obs: int = 256
    observation_noise: float = 0.0

    n_basis_x: int = 12
    n_basis_y: int = 12
    rbf_width_scale: float = 1.5
    kappa_floor: float = 0.5

    weight_pde: float = 1.0
    weight_obs: float = 100.0
    ridge: float = 0.0
    nnls_maxiter: Optional[int] = None

    log_every: int = 100
    print_every: int = 10_000
    plot_every: int = 10_000
    checkpoint_every: int = 5_000
    eval_grid_size: int = 101
    output_dir: str = "vp_darcy(42)"

    smoke_test: bool = False

    def apply_smoke_test(self) -> "DarcyVPConfig":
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
        self.plot_every = 10_000
        self.checkpoint_every = 10_000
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
    return torch.linalg.vector_norm(pred - true) / torch.linalg.vector_norm(true).clamp_min(1e-12)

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

        denom = raw.sum(dim=1, keepdim=True).clamp_min(1e-12)
        denom_x = raw_x.sum(dim=1, keepdim=True)
        denom_y = raw_y.sum(dim=1, keepdim=True)

        phi = raw / denom
        phi_x = (raw_x * denom - raw * denom_x) / denom.square()
        phi_y = (raw_y * denom - raw * denom_y) / denom.square()
        return phi, phi_x, phi_y

    def forward(self, xy: Tensor) -> Tensor:
        return self.forward_with_grad(xy)[0]

def make_true_coefficients(basis: PositivePartitionRBF2D, device: str, dtype: torch.dtype) -> Tensor:
    centers = basis.centers.to(device=device, dtype=dtype)
    x = centers[:, 0:1]
    y = centers[:, 1:2]
    coeff = (
        0.6
        + 2.4 * torch.exp(-((x - 0.32).square() + (y - 0.35).square()) / 0.035)
        + 1.5 * torch.exp(-((x - 0.75).square() + (y - 0.68).square()) / 0.050)
    )
    return coeff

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
    return -(kappa * lap_u + kappa_x * u_x + kappa_y * u_y)

def state_derivatives(model: nn.Module, xy: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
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

def build_darcy_projection_system(
    xy: Tensor,
    u_x: Tensor,
    u_y: Tensor,
    lap_u: Tensor,
    source: Tensor,
    basis: PositivePartitionRBF2D,
    kappa_floor: float,
    weight_pde: float,
) -> Tuple[Tensor, Tensor]:

    phi, phi_x, phi_y = basis.forward_with_grad(xy)
    A = phi * lap_u + phi_x * u_x + phi_y * u_y
    d = -kappa_floor * lap_u - source

    scale = math.sqrt(weight_pde / xy.shape[0])
    return scale * A, scale * d

def solve_nnls_cpu(
    A: Tensor,
    d: Tensor,
    ridge: float = 0.0,
    maxiter: Optional[int] = None,
) -> Tensor:
    A_np = A.detach().cpu().double().numpy()
    d_np = d.detach().cpu().double().numpy().reshape(-1)
    q = A_np.shape[1]

    if ridge > 0:
        A_np = np.vstack([A_np, math.sqrt(ridge) * np.eye(q)])
        d_np = np.concatenate([d_np, np.zeros(q, dtype=np.float64)])

    if maxiter is None:
        maxiter = 20 * q
    coeff_np, _ = nnls(A_np, d_np, maxiter=maxiter)
    return torch.as_tensor(coeff_np, device=A.device, dtype=A.dtype).reshape(q, 1)

def nnls_kkt_residual(A: Tensor, d: Tensor, coeff: Tensor, ridge: float) -> Tensor:
    gradient = A.transpose(0, 1) @ (A @ coeff - d)
    if ridge > 0:
        gradient = gradient + ridge * coeff

    primal_violation = torch.relu(-coeff).amax()
    dual_violation = torch.relu(-gradient).amax()
    complementarity = torch.abs(coeff * gradient).amax()
    return torch.maximum(primal_violation, torch.maximum(dual_violation, complementarity))

def sample_training_data(
    config: DarcyVPConfig,
    basis: PositivePartitionRBF2D,
    coeff_true: Tensor,
    dtype: torch.dtype,
) -> Dict[str, Tensor]:
    device = config.device

    eps = 1.0e-4
    xy_pde = eps + (1.0 - 2.0 * eps) * torch.rand(
        config.n_pde, 2, device=device, dtype=dtype
    )
    xy_obs = torch.rand(config.n_obs, 2, device=device, dtype=dtype)
    u_obs = exact_state(xy_obs)

    if config.observation_noise > 0:
        scale = u_obs.std().clamp_min(1e-12)
        u_obs = u_obs + config.observation_noise * scale * torch.randn_like(u_obs)

    source_pde = exact_forcing(
        xy_pde, basis, coeff_true, config.kappa_floor
    ).detach()
    return {
        "xy_pde": xy_pde.detach(),
        "source_pde": source_pde,
        "xy_obs": xy_obs.detach(),
        "u_obs": u_obs.detach(),
    }

@torch.no_grad()
def evaluate(
    model: nn.Module,
    basis: PositivePartitionRBF2D,
    coeff: Tensor,
    coeff_true: Tensor,
    config: DarcyVPConfig,
) -> Dict[str, Tensor]:
    n = config.eval_grid_size
    axis = torch.linspace(0.0, 1.0, n, device=config.device, dtype=coeff.dtype)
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

def plot_progress(metrics: Dict[str, Tensor], epoch: int, save_path: Path) -> None:
    u_true = metrics["u_true"].numpy()
    u_pred = metrics["u_pred"].numpy()
    k_true = metrics["kappa_true"].numpy()
    k_pred = metrics["kappa_pred"].numpy()

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    panels = [
        (u_true, "u exact"),
        (u_pred, "u prediction"),
        (np.abs(u_pred - u_true), "|u error|"),
        (k_true, "permeability exact"),
        (k_pred, "permeability prediction"),
        (np.abs(k_pred - k_true), "|permeability error|"),
    ]
    for ax, (field, title) in zip(axes.ravel(), panels):
        image = ax.imshow(field.T, origin="lower", extent=(0, 1, 0, 1), aspect="equal")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"VP-NNLS Darcy | epoch {epoch} | "
        f"rel u={float(metrics['rel_u']):.3e}, "
        f"rel kappa={float(metrics['rel_kappa']):.3e}"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180)
    plt.show()

def train(config: DarcyVPConfig):
    config.apply_smoke_test()
    set_seed(config.seed)
    dtype = torch_dtype(config.dtype)
    device = torch.device(config.device)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)

    basis = PositivePartitionRBF2D(
        n_x=config.n_basis_x,
        n_y=config.n_basis_y,
        width_scale=config.rbf_width_scale,
    ).to(device=device, dtype=dtype)
    coeff_true = make_true_coefficients(basis, config.device, dtype).detach()
    data = sample_training_data(config, basis, coeff_true, dtype)

    model = HardDirichletState(config.hidden_dims).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    coeff = torch.zeros(basis.output_dim, 1, device=device, dtype=dtype)

    logs = {
        "epoch": [],
        "loss": [],
        "loss_pde": [],
        "loss_obs": [],
        "rel_u": [],
        "rel_kappa": [],
        "kkt": [],
        "coeff_min": [],
        "coeff_max": [],
    }

    progress = trange(config.epochs, desc="Darcy VP-NNLS")
    for epoch in progress:
        optimizer.zero_grad(set_to_none=True)

        xy_pde = data["xy_pde"].detach().clone().requires_grad_(True)
        _, u_x, u_y, lap_u = state_derivatives(model, xy_pde)
        A, d = build_darcy_projection_system(
            xy=xy_pde,
            u_x=u_x,
            u_y=u_y,
            lap_u=lap_u,
            source=data["source_pde"],
            basis=basis,
            kappa_floor=config.kappa_floor,
            weight_pde=config.weight_pde,
        )

        with torch.no_grad():
            coeff = solve_nnls_cpu(
                A.detach(),
                d.detach(),
                ridge=config.ridge,
                maxiter=config.nnls_maxiter,
            )

        residual_scaled = A @ coeff.detach() - d
        loss_pde_weighted = residual_scaled.square().sum()
        loss_pde = loss_pde_weighted / config.weight_pde

        u_obs_pred = model(data["xy_obs"])
        loss_obs = torch.mean((u_obs_pred - data["u_obs"]) ** 2)
        loss = loss_pde_weighted + config.weight_obs * loss_obs
        loss.backward()
        optimizer.step()

        should_log = (epoch + 1) % config.log_every == 0 or epoch == 0 or epoch + 1 == config.epochs
        if should_log:
            kkt = nnls_kkt_residual(A.detach(), d.detach(), coeff, config.ridge)
            metrics = evaluate(model, basis, coeff, coeff_true, config)
            logs["epoch"].append(epoch + 1)
            logs["loss"].append(scalar(loss))
            logs["loss_pde"].append(scalar(loss_pde))
            logs["loss_obs"].append(scalar(loss_obs))
            logs["rel_u"].append(float(metrics["rel_u"]))
            logs["rel_kappa"].append(float(metrics["rel_kappa"]))
            logs["kkt"].append(scalar(kkt))
            logs["coeff_min"].append(scalar(coeff.min()))
            logs["coeff_max"].append(scalar(coeff.max()))

            with open(output_dir / "logs.json", "w", encoding="utf-8") as f:
                json.dump(logs, f, indent=2)

            if (epoch + 1) % config.print_every == 0 or epoch == 0 or epoch + 1 == config.epochs:
                progress.set_postfix(
                    loss=f"{logs['loss'][-1]:.2e}",
                    u=f"{logs['rel_u'][-1]:.2e}",
                    kappa=f"{logs['rel_kappa'][-1]:.2e}",
                    kkt=f"{logs['kkt'][-1]:.1e}",
                )

        if config.plot_every > 0 and ((epoch + 1) % config.plot_every == 0 or epoch + 1 == config.epochs):
            metrics = evaluate(model, basis, coeff, coeff_true, config)
            plot_progress(metrics, epoch + 1, output_dir / f"progress_{epoch + 1:07d}.png")

        if config.checkpoint_every > 0 and (epoch + 1) % config.checkpoint_every == 0:
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "coeff": coeff.detach().cpu(),
                    "coeff_true": coeff_true.detach().cpu(),
                    "optimizer": optimizer.state_dict(),
                    "config": asdict(config),
                },
                output_dir / f"checkpoint_{epoch + 1:07d}.pt",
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
    return logs, model, basis, coeff, coeff_true
