# Native benchmark definitions. Training entry points are excluded.
from __future__ import annotations

from dataclasses import asdict, dataclass

from pathlib import Path

from typing import Callable, Dict, List, Optional, Tuple

import json

import math

import random

import time

import matplotlib.pyplot as plt

import numpy as np

import torch

import torch.nn as nn

from tqdm.auto import trange

Tensor = torch.Tensor

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

@dataclass
class DarcyConfig:
    seed: int = 42
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype: str = "float32"

    hidden_dims: Tuple[int, ...] = (2, 64, 64, 64, 64, 1)
    lr_u: float = 1.0e-3

    n_pde: int = 4096
    n_obs: int = 256
    observation_noise: float = 0.0

    n_basis_x: int = 12
    n_basis_y: int = 12
    rbf_width_scale: float = 1.5
    kappa_floor: float = 0.5

    weight_pde: float = 1.0
    weight_obs: float = 100.0

    eval_grid_size: int = 101
    log_every: int = 1
    output_dir: str = "bpn_darcy_vp_matched_l2"

@dataclass
class BPNConfig:
    # 5,000 + 7,900 × 50 = 400,000 state-network updates.
    warmup_epochs: int = 5_000
    finetune_epochs: int = 50
    outer_iters: int = 7_900

    lr_c: float = 1.0e-2
    outer_optimizer: str = "adam"

    linear_solver: str = "broyden"
    broyden_iters: int = 16
    broyden_rank: int = 16
    broyden_step: float = 1.0
    broyden_tol: float = 1.0e-6

    inner_tikhonov: float = 0.0
    damping: float = 1.0e-2
    alpha_c: float = 0.0
    clip_hypergrad: Optional[float] = 1.0e2

    # Match VP-NNLS feasible set.
    project_nonnegative: bool = True
    c_init_value: float = 0.0

    log_every: int = 1
    print_every: int = 500

CONFIG = DarcyConfig()

BPN = BPNConfig()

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

def relative_l2(pred: Tensor, true: Tensor, eps: float = 1.0e-12) -> float:
    numerator = torch.linalg.vector_norm(pred - true)
    denominator = torch.linalg.vector_norm(true).clamp_min(eps)
    return float((numerator / denominator).detach().cpu())

def grad_scalar(y: Tensor, x: Tensor) -> Tensor:
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]

def flatten(tensors) -> Tensor:
    return torch.cat([tensor.reshape(-1) for tensor in tensors])

class MLP(nn.Module):
    def __init__(self, dims: Tuple[int, ...]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1])
            for i in range(len(dims) - 1)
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
    def __init__(self, dims: Tuple[int, ...]) -> None:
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

    def forward_with_grad(
        self,
        xy: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        centers = self.centers.to(device=xy.device, dtype=xy.dtype)
        dx = xy[:, 0:1] - centers[:, 0].reshape(1, -1)
        dy = xy[:, 1:2] - centers[:, 1].reshape(1, -1)

        raw = torch.exp(
            -0.5 * (
                (dx / self.sigma_x).square()
                + (dy / self.sigma_y).square()
            )
        )
        raw_x = -(dx / self.sigma_x**2) * raw
        raw_y = -(dy / self.sigma_y**2) * raw

        denominator = raw.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
        denominator_x = raw_x.sum(dim=1, keepdim=True)
        denominator_y = raw_y.sum(dim=1, keepdim=True)

        phi = raw / denominator
        phi_x = (
            raw_x * denominator - raw * denominator_x
        ) / denominator.square()
        phi_y = (
            raw_y * denominator - raw * denominator_y
        ) / denominator.square()
        return phi, phi_x, phi_y

    def forward(self, xy: Tensor) -> Tensor:
        return self.forward_with_grad(xy)[0]

def make_true_coefficients(
    basis: PositivePartitionRBF2D,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    centers = basis.centers.to(device=device, dtype=dtype)
    x = centers[:, 0:1]
    y = centers[:, 1:2]

    return (
        0.6
        + 2.4 * torch.exp(
            -((x - 0.32).square() + (y - 0.35).square()) / 0.035
        )
        + 1.5 * torch.exp(
            -((x - 0.75).square() + (y - 0.68).square()) / 0.050
        )
    )

def exact_state(xy: Tensor) -> Tensor:
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(math.pi * x) * torch.sin(math.pi * y)

def exact_state_derivatives(
    xy: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    x = xy[:, 0:1]
    y = xy[:, 1:2]

    u = torch.sin(math.pi * x) * torch.sin(math.pi * y)
    u_x = math.pi * torch.cos(math.pi * x) * torch.sin(math.pi * y)
    u_y = math.pi * torch.sin(math.pi * x) * torch.cos(math.pi * y)
    lap_u = -2.0 * math.pi**2 * u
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

def exact_forcing(
    xy: Tensor,
    basis: PositivePartitionRBF2D,
    coeff_true: Tensor,
    kappa_floor: float,
) -> Tensor:
    _, u_x, u_y, lap_u = exact_state_derivatives(xy)
    kappa, kappa_x, kappa_y = permeability_and_grad(
        xy,
        basis,
        coeff_true,
        kappa_floor,
    )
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
    return u, u_x, u_y, u_xx + u_yy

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
        xy,
        basis,
        coeff,
        kappa_floor,
    )
    return -(kappa * lap_u + kappa_x * u_x + kappa_y * u_y) - source

def setup(
    config: DarcyConfig,
) -> Tuple[
    Dict[str, Tensor],
    PositivePartitionRBF2D,
    HardDirichletState,
    Tensor,
]:
    set_seed(config.seed)
    device = torch.device(config.device)
    dtype = torch_dtype(config.dtype)

    basis = PositivePartitionRBF2D(
        n_x=config.n_basis_x,
        n_y=config.n_basis_y,
        width_scale=config.rbf_width_scale,
    ).to(device=device, dtype=dtype)

    coeff_true = make_true_coefficients(basis, device, dtype).detach()

    eps = 1.0e-4
    xy_pde = eps + (1.0 - 2.0 * eps) * torch.rand(
        config.n_pde,
        2,
        device=device,
        dtype=dtype,
    )
    source_pde = exact_forcing(
        xy_pde,
        basis,
        coeff_true,
        config.kappa_floor,
    ).detach()

    xy_obs = torch.rand(
        config.n_obs,
        2,
        device=device,
        dtype=dtype,
    )
    u_obs = exact_state(xy_obs)
    if config.observation_noise > 0.0:
        u_obs = u_obs + config.observation_noise * torch.std(u_obs) * torch.randn_like(u_obs)

    grid = torch.linspace(
        0.0,
        1.0,
        config.eval_grid_size,
        device=device,
        dtype=dtype,
    )
    xx, yy = torch.meshgrid(grid, grid, indexing="ij")
    xy_eval = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)

    u_true_eval = exact_state(xy_eval)
    kappa_true_eval = permeability_and_grad(
        xy_eval,
        basis,
        coeff_true,
        config.kappa_floor,
    )[0]

    model = HardDirichletState(config.hidden_dims).to(
        device=device,
        dtype=dtype,
    )

    data = {
        "xy_pde": xy_pde,
        "source_pde": source_pde,
        "xy_obs": xy_obs,
        "u_obs": u_obs.detach(),
        "xy_eval": xy_eval,
        "u_true_eval": u_true_eval.detach(),
        "kappa_true_eval": kappa_true_eval.detach(),
    }
    return data, basis, model, coeff_true

def inner_objective(
    model: nn.Module,
    data: Dict[str, Tensor],
    basis: PositivePartitionRBF2D,
    coeff: Tensor,
    config: DarcyConfig,
    tikhonov: float = 0.0,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    xy_pde = data["xy_pde"].detach().clone().requires_grad_(True)
    residual = darcy_residual(
        model,
        xy_pde,
        data["source_pde"],
        basis,
        coeff,
        config.kappa_floor,
    )
    loss_pde = 0.5 * torch.mean(residual.square())
    total = config.weight_pde * loss_pde

    if tikhonov > 0.0:
        total = total + 0.5 * tikhonov * sum(
            parameter.square().sum()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

    return total, {"pde": loss_pde}

def outer_objective(
    model: nn.Module,
    data: Dict[str, Tensor],
    coeff: Tensor,
    config: DarcyConfig,
    alpha_c: float,
) -> Tuple[Tensor, Tensor]:
    loss_obs = 0.5 * torch.mean(
        (model(data["xy_obs"]) - data["u_obs"]).square()
    )
    total = (
        config.weight_obs * loss_obs
        + 0.5 * alpha_c * coeff.square().sum()
    )
    return total, loss_obs

@torch.no_grad()
def evaluate(
    model: nn.Module,
    basis: PositivePartitionRBF2D,
    coeff: Tensor,
    data: Dict[str, Tensor],
    config: DarcyConfig,
) -> Dict[str, float]:
    u_pred = model(data["xy_eval"])
    kappa_pred = (
        config.kappa_floor
        + basis(data["xy_eval"]) @ coeff
    )

    return {
        "rel_u": relative_l2(u_pred, data["u_true_eval"]),
        "rel_kappa": relative_l2(
            kappa_pred,
            data["kappa_true_eval"],
        ),
        "kappa_min": float(kappa_pred.min().cpu()),
        "coeff_min": float(coeff.min().cpu()),
        "coeff_max": float(coeff.max().cpu()),
    }

def broyden_solve(
    matvec: Callable[[Tensor], Tensor],
    rhs: Tensor,
    max_iter: int = 16,
    rank: int = 16,
    step: float = 1.0,
    tol: float = 1.0e-6,
) -> Dict[str, object]:
    z = torch.zeros_like(rhs)
    residual = matvec(z) - rhs

    h_rhs = matvec(rhs)
    denominator = torch.dot(rhs, h_rhs)
    if denominator.abs() > 1.0e-30:
        gamma = (
            torch.dot(rhs, rhs) / denominator
        ).item()
    else:
        gamma = 1.0

    if not (gamma > 0.0) or not math.isfinite(gamma):
        scale = (
            torch.linalg.vector_norm(h_rhs).item()
            / (torch.linalg.vector_norm(rhs).item() + 1.0e-30)
        )
        gamma = 1.0 / (scale + 1.0e-30)

    us: List[Tensor] = []
    vs: List[Tensor] = []
    residuals = [torch.linalg.vector_norm(residual).item()]
    rhs_norm = torch.linalg.vector_norm(rhs).item() + 1.0e-30

    def apply_inverse(vector: Tensor) -> Tensor:
        output = gamma * vector
        for u, v in zip(us, vs):
            output = output + u * torch.dot(v, vector)
        return output

    def apply_inverse_transpose(vector: Tensor) -> Tensor:
        output = gamma * vector
        for u, v in zip(us, vs):
            output = output + v * torch.dot(u, vector)
        return output

    for _ in range(max_iter):
        if residuals[-1] / rhs_norm < tol:
            break

        z_new = z - step * apply_inverse(residual)
        residual_new = matvec(z_new) - rhs

        delta_z = z_new - z
        delta_residual = residual_new - residual
        inverse_delta_residual = apply_inverse(delta_residual)
        denominator = torch.dot(
            delta_z,
            inverse_delta_residual,
        )

        if (
            torch.isfinite(denominator)
            and denominator.abs() > 1.0e-30
        ):
            us.append(
                (
                    delta_z - inverse_delta_residual
                ) / denominator
            )
            vs.append(
                apply_inverse_transpose(delta_z)
            )
            if len(us) > rank:
                us.pop(0)
                vs.pop(0)

        z = z_new
        residual = residual_new
        residuals.append(
            torch.linalg.vector_norm(residual).item()
        )

    return {
        "z": z,
        "residuals": residuals,
        "iters": len(residuals) - 1,
        "gamma": gamma,
    }

def hypergradient(
    model: nn.Module,
    data: Dict[str, Tensor],
    basis: PositivePartitionRBF2D,
    coeff: Tensor,
    config: DarcyConfig,
    bpn: BPNConfig,
) -> Tuple[Tensor, Dict[str, object]]:
    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    coeff_variable = (
        coeff.detach()
        .clone()
        .requires_grad_(True)
    )

    outer, _ = outer_objective(
        model,
        data,
        coeff_variable,
        config,
        bpn.alpha_c,
    )
    grad_theta_outer = flatten(
        torch.autograd.grad(outer, parameters)
    )

    inner, _ = inner_objective(
        model,
        data,
        basis,
        coeff_variable,
        config,
        bpn.inner_tikhonov,
    )
    grad_theta_inner = flatten(
        torch.autograd.grad(
            inner,
            parameters,
            create_graph=True,
        )
    )

    def matvec(vector: Tensor) -> Tensor:
        hessian_vector = torch.autograd.grad(
            grad_theta_inner,
            parameters,
            grad_outputs=vector,
            retain_graph=True,
        )
        return (
            flatten(hessian_vector)
            + bpn.damping * vector
        )

    solver_info = broyden_solve(
        matvec,
        grad_theta_outer,
        max_iter=bpn.broyden_iters,
        rank=bpn.broyden_rank,
        step=bpn.broyden_step,
        tol=bpn.broyden_tol,
    )
    z = solver_info["z"].detach()

    mixed_transpose_z = torch.autograd.grad(
        torch.dot(grad_theta_inner, z),
        coeff_variable,
    )[0]

    hyper = (
        bpn.alpha_c * coeff_variable.detach()
        - mixed_transpose_z.detach()
    )

    raw_norm = torch.linalg.vector_norm(hyper).item()
    if (
        bpn.clip_hypergrad is not None
        and raw_norm > bpn.clip_hypergrad
    ):
        hyper = hyper * (
            bpn.clip_hypergrad / raw_norm
        )

    diagnostics = {
        "raw_hypergrad_norm": raw_norm,
        "linear_residual": solver_info["residuals"][-1],
        "linear_iters": solver_info["iters"],
        "broyden_gamma": solver_info["gamma"],
    }
    return hyper, diagnostics

def train_inner(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    data: Dict[str, Tensor],
    basis: PositivePartitionRBF2D,
    coeff: Tensor,
    config: DarcyConfig,
    epochs: int,
    tikhonov: float,
    desc: Optional[str] = None,
) -> Dict[str, float]:
    coeff_constant = coeff.detach()
    last = {}

    iterator = (
        trange(epochs, desc=desc, unit="ep", leave=False)
        if desc
        else range(epochs)
    )

    for _ in iterator:
        optimizer.zero_grad(set_to_none=True)
        energy, components = inner_objective(
            model,
            data,
            basis,
            coeff_constant,
            config,
            tikhonov,
        )
        energy.backward()
        optimizer.step()

        last = {
            "energy": float(energy.detach()),
            "pde": float(components["pde"].detach()),
        }

    return last

def train_bpn(
    config: DarcyConfig,
    bpn: BPNConfig,
    verbose: bool = True,
):
    data, basis, model, coeff_true = setup(config)
    optimizer_u = torch.optim.Adam(
        model.parameters(),
        lr=config.lr_u,
    )

    coeff_initial = torch.full(
        (basis.output_dim, 1),
        bpn.c_init_value,
        device=torch.device(config.device),
        dtype=torch_dtype(config.dtype),
    )
    coeff = nn.Parameter(coeff_initial)

    if bpn.outer_optimizer == "adam":
        optimizer_c = torch.optim.Adam(
            [coeff],
            lr=bpn.lr_c,
        )
    elif bpn.outer_optimizer == "sgd":
        optimizer_c = torch.optim.SGD(
            [coeff],
            lr=bpn.lr_c,
        )
    else:
        raise ValueError(
            "outer_optimizer must be 'adam' or 'sgd'"
        )

    logs = {
        "state_updates": [],
        "outer_iter": [],
        "wall_time": [],
        "loss_pde": [],
        "loss_obs": [],
        "rel_u": [],
        "rel_kappa": [],
        "kappa_min": [],
        "coeff_min": [],
        "coeff_max": [],
        "hypergrad_norm": [],
        "linear_residual": [],
        "broyden_gamma": [],
    }

    start = time.time()
    train_inner(
        model,
        optimizer_u,
        data,
        basis,
        coeff,
        config,
        bpn.warmup_epochs,
        bpn.inner_tikhonov,
        desc="BPN warmup" if verbose else None,
    )
    state_updates = bpn.warmup_epochs

    outer_bar = trange(
        bpn.outer_iters,
        desc="Darcy BPN",
        unit="outer",
        disable=not verbose,
    )

    for outer_iteration in outer_bar:
        hyper, diagnostics = hypergradient(
            model,
            data,
            basis,
            coeff,
            config,
            bpn,
        )

        optimizer_c.zero_grad(set_to_none=True)
        coeff.grad = hyper.clone()
        optimizer_c.step()

        if bpn.project_nonnegative:
            with torch.no_grad():
                coeff.clamp_(min=0.0)

        last_inner = train_inner(
            model,
            optimizer_u,
            data,
            basis,
            coeff,
            config,
            bpn.finetune_epochs,
            bpn.inner_tikhonov,
        )
        state_updates += bpn.finetune_epochs

        should_log = (
            outer_iteration % bpn.log_every == 0
            or outer_iteration + 1 == bpn.outer_iters
        )
        if should_log:
            with torch.no_grad():
                _, loss_obs = outer_objective(
                    model,
                    data,
                    coeff,
                    config,
                    bpn.alpha_c,
                )
                metrics = evaluate(
                    model,
                    basis,
                    coeff,
                    data,
                    config,
                )

            logs["state_updates"].append(state_updates)
            logs["outer_iter"].append(outer_iteration + 1)
            logs["wall_time"].append(time.time() - start)
            logs["loss_pde"].append(last_inner["pde"])
            logs["loss_obs"].append(float(loss_obs))
            logs["rel_u"].append(metrics["rel_u"])
            logs["rel_kappa"].append(metrics["rel_kappa"])
            logs["kappa_min"].append(metrics["kappa_min"])
            logs["coeff_min"].append(metrics["coeff_min"])
            logs["coeff_max"].append(metrics["coeff_max"])
            logs["hypergrad_norm"].append(
                diagnostics["raw_hypergrad_norm"]
            )
            logs["linear_residual"].append(
                diagnostics["linear_residual"]
            )
            logs["broyden_gamma"].append(
                diagnostics["broyden_gamma"]
            )

        if verbose and logs["rel_u"]:
            outer_bar.set_postfix(
                u_rel_l2=f"{logs['rel_u'][-1]:.2e}",
                kappa_rel_l2=f"{logs['rel_kappa'][-1]:.2e}",
                kappa_min=f"{logs['kappa_min'][-1]:.2f}",
                dJdc=f"{logs['hypergrad_norm'][-1]:.1e}",
            )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "problem": asdict(config),
                "bpn": asdict(bpn),
            },
            file,
            indent=2,
        )

    torch.save(
        {
            "model": model.state_dict(),
            "coeff": coeff.detach().cpu(),
            "coeff_true": coeff_true.detach().cpu(),
            "problem_config": asdict(config),
            "bpn_config": asdict(bpn),
            "logs": logs,
        },
        output_dir / "final_model.pt",
    )

    print(
        "[BPN-Darcy] Final relative L2: "
        f"u={logs['rel_u'][-1]:.4e}, "
        f"kappa={logs['rel_kappa'][-1]:.4e}"
    )
    return logs, model, basis, coeff.detach(), coeff_true, data

def plot_final_result(
    model: nn.Module,
    basis: PositivePartitionRBF2D,
    coeff: Tensor,
    data: Dict[str, Tensor],
    config: DarcyConfig,
) -> None:
    with torch.no_grad():
        u_pred = model(data["xy_eval"])
        kappa_pred = (
            config.kappa_floor
            + basis(data["xy_eval"]) @ coeff
        )

    n = config.eval_grid_size
    fields = [
        data["u_true_eval"].reshape(n, n).cpu().numpy(),
        u_pred.reshape(n, n).cpu().numpy(),
        torch.abs(
            u_pred - data["u_true_eval"]
        ).reshape(n, n).cpu().numpy(),
        data["kappa_true_eval"].reshape(n, n).cpu().numpy(),
        kappa_pred.reshape(n, n).cpu().numpy(),
        torch.abs(
            kappa_pred - data["kappa_true_eval"]
        ).reshape(n, n).cpu().numpy(),
    ]
    titles = [
        "u exact",
        "u prediction",
        "|u error|",
        "permeability exact",
        "permeability prediction",
        "|permeability error|",
    ]

    metrics = evaluate(
        model,
        basis,
        coeff,
        data,
        config,
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 8),
        constrained_layout=True,
    )
    for axis, field, title in zip(
        axes.ravel(),
        fields,
        titles,
    ):
        image = axis.imshow(
            field.T,
            origin="lower",
            extent=(0, 1, 0, 1),
            aspect="equal",
        )
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        fig.colorbar(
            image,
            ax=axis,
            fraction=0.046,
            pad=0.04,
        )

    fig.suptitle(
        "BPN Darcy | "
        f"relative L2 u={metrics['rel_u']:.3e}, "
        f"relative L2 kappa={metrics['rel_kappa']:.3e}"
    )
    plt.show()
