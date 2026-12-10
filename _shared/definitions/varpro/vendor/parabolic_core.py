"""Variable-projection PINNs for the parabolic inverse-source benchmark.

The benchmark is
    u_t - u_xx - u_yy = f(x,y) g(t),
    u(0,x,y)=0,  u|_{boundary}=0,
with observation u(T,x,y).  The exact fields used by the uploaded notebooks are
    u = sin(pi t) sin(pi x) sin(pi y),
    f = sin(pi x) sin(pi y),
    g = pi cos(pi t) + 2 pi^2 sin(pi t).

Two source dictionaries are supported:
1. Tensor-product sine basis.
2. Extreme-learning-machine (ELM) random features with a linear readout.

For either dictionary, the source is f_c(x,y)=Phi(x,y)c.  The VP method solves
for c exactly (ridge least squares) at every state-network step.  A matched
vanilla baseline optimizes the same c with Adam.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import json
import math
import random

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm.auto import trange

Tensor = torch.Tensor


@dataclass
class VPConfig:
    seed: int = 42
    nt: int = 50
    nx: int = 50
    ny: int = 50
    t_final: float = 4.0 / 3.0

    hidden_dims_u: Tuple[int, ...] = (3, 20, 20, 20, 20, 1)
    epochs: int = 50_000
    lr_u: float = 1.0e-4
    lr_source_vanilla: float = 1.0e-4

    n_pde: int = 2048
    n_ic: int = 512
    n_bc: int = 1024
    use_full_observation: bool = True
    n_obs: int = 1024

    weight_pde: float = 1.0
    weight_ic: float = 50.0
    weight_bc: float = 50.0
    weight_obs: float = 50.0

    ridge: float = 1.0e-6
    log_every: int = 25
    print_every: int = 500
    plot_every: int = 5000
    checkpoint_every: int = 5000
    grad_clip_u: Optional[float] = None
    grad_clip_source: Optional[float] = None

    output_dir: str = "vp_pinn_results"
    dtype: str = "float32"
    smoke_test: bool = False

    def apply_smoke_test(self) -> "VPConfig":
        if not self.smoke_test:
            return self
        self.nt = self.nx = self.ny = 8
        self.hidden_dims_u = (3, 10, 10, 1)
        self.epochs = 5
        self.n_pde = 64
        self.n_ic = 24
        self.n_bc = 32
        self.n_obs = 32
        self.log_every = 1
        self.print_every = 1
        self.plot_every = 10_000
        self.checkpoint_every = 10_000
        return self


class MLP(nn.Module):
    def __init__(self, hidden_dims: Tuple[int, ...]):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(hidden_dims[i], hidden_dims[i + 1])
            for i in range(len(hidden_dims) - 1)
        )
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.act = nn.Tanh()

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
        return self.layers[-1](x)


class SineTensorBasis(nn.Module):
    """phi_mn(x,y)=sin(m*pi*x) sin(n*pi*y), 1<=m,n<=max_mode."""

    def __init__(self, max_mode: int = 5):
        super().__init__()
        if max_mode < 1:
            raise ValueError("max_mode must be at least 1")
        modes = torch.tensor(
            [(m, n) for m in range(1, max_mode + 1) for n in range(1, max_mode + 1)],
            dtype=torch.get_default_dtype(),
        )
        self.register_buffer("modes", modes)
        self.max_mode = max_mode

    @property
    def output_dim(self) -> int:
        return self.max_mode ** 2

    def forward(self, xy: Tensor) -> Tensor:
        m = self.modes[:, 0].to(dtype=xy.dtype, device=xy.device)
        n = self.modes[:, 1].to(dtype=xy.dtype, device=xy.device)
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        return torch.sin(torch.pi * x * m) * torch.sin(torch.pi * y * n)


class FixedELMFeatures(nn.Module):
    """Frozen random tanh features with an analytically fitted linear readout.

    The hidden weights and biases are sampled once and registered as buffers.
    Setting boundary_envelope=True multiplies the dictionary by
    16 x(1-x)y(1-y), imposing f=0 on the spatial boundary.
    """

    def __init__(
        self,
        width: int = 128,
        seed: int = 2026,
        input_scale: float = 1.5,
        include_bias_feature: bool = True,
        boundary_envelope: bool = False,
    ):
        super().__init__()
        if width < 1:
            raise ValueError("width must be positive")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        weight = input_scale * torch.randn(width, 2, generator=generator)
        bias = math.pi * (2.0 * torch.rand(width, generator=generator) - 1.0)
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self.width = width
        self.include_bias_feature = include_bias_feature
        self.boundary_envelope = boundary_envelope

    @property
    def output_dim(self) -> int:
        return self.width + int(self.include_bias_feature)

    def forward(self, xy: Tensor) -> Tensor:
        # Map [0,1]^2 to [-1,1]^2 before random projection.
        xy_scaled = 2.0 * xy - 1.0
        weight = self.weight.to(dtype=xy.dtype, device=xy.device)
        bias = self.bias.to(dtype=xy.dtype, device=xy.device)
        features = torch.tanh(xy_scaled @ weight.T + bias)
        features = features / math.sqrt(self.width)
        if self.include_bias_feature:
            features = torch.cat([torch.ones_like(features[:, :1]), features], dim=1)
        if self.boundary_envelope:
            x = xy[:, 0:1]
            y = xy[:, 1:2]
            envelope = 16.0 * x * (1.0 - x) * y * (1.0 - y)
            features = envelope * features
        return features


def exact_solution_u(t: Tensor, x: Tensor, y: Tensor) -> Tensor:
    return torch.sin(torch.pi * t) * torch.sin(torch.pi * x) * torch.sin(torch.pi * y)


def exact_solution_f(x: Tensor, y: Tensor) -> Tensor:
    return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)


def exact_solution_g(t: Tensor) -> Tensor:
    return torch.pi * torch.cos(torch.pi * t) + 2.0 * torch.pi**2 * torch.sin(torch.pi * t)


def derivative(y: Tensor, x: Tensor) -> Tensor:
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]


def state_operator(model_u: nn.Module, txy: Tensor) -> Tuple[Tensor, Tensor]:
    """Return u_theta and d_theta=u_t-u_xx-u_yy."""
    u = model_u(txy)
    grad_u = derivative(u, txy)
    u_t = grad_u[:, 0:1]
    u_x = grad_u[:, 1:2]
    u_y = grad_u[:, 2:3]
    u_xx = derivative(u_x, txy)[:, 1:2]
    u_yy = derivative(u_y, txy)[:, 2:3]
    return u, u_t - u_xx - u_yy


def make_problem_data(config: VPConfig, device: torch.device) -> Dict[str, Tensor]:
    t = torch.linspace(0.0, config.t_final, config.nt, device=device)
    x = torch.linspace(0.0, 1.0, config.nx, device=device)
    y = torch.linspace(0.0, 1.0, config.ny, device=device)
    T, X, Y = torch.meshgrid(t, x, y, indexing="ij")
    all_txy = torch.stack([T, X, Y], dim=-1).reshape(-1, 3).detach()

    ic_mask = all_txy[:, 0] == 0.0
    obs_mask = all_txy[:, 0] == config.t_final
    bc_mask = (
        (all_txy[:, 1] == 0.0)
        | (all_txy[:, 1] == 1.0)
        | (all_txy[:, 2] == 0.0)
        | (all_txy[:, 2] == 1.0)
    )
    # PDE collocation is restricted to the spatial interior.  Initial and
    # boundary conditions are handled by separate losses.
    pde_mask = (~bc_mask) & (~ic_mask)

    u_exact_all = exact_solution_u(all_txy[:, 0], all_txy[:, 1], all_txy[:, 2]).reshape(-1, 1)
    obs_txy = all_txy[obs_mask]
    u_obs = exact_solution_u(obs_txy[:, 0], obs_txy[:, 1], obs_txy[:, 2]).reshape(-1, 1)
    xy_eval = torch.stack([X[0].reshape(-1), Y[0].reshape(-1)], dim=1)
    f_exact_xy = exact_solution_f(xy_eval[:, 0], xy_eval[:, 1]).reshape(-1, 1)

    return {
        "all_txy": all_txy,
        "pde_pool": all_txy[pde_mask],
        "ic_pool": all_txy[ic_mask],
        "bc_pool": all_txy[bc_mask],
        "obs_pool": obs_txy,
        "u_obs_full": u_obs,
        "u_exact_all": u_exact_all,
        "xy_eval": xy_eval,
        "f_exact_xy": f_exact_xy,
    }


def fixed_subsample(pool: Tensor, size: int, generator: torch.Generator) -> Tensor:
    if size >= len(pool):
        return pool.detach().clone()
    indices = torch.randperm(len(pool), generator=generator, device=pool.device)[:size]
    return pool[indices].detach().clone()


def build_training_sets(config: VPConfig, data: Dict[str, Tensor], device: torch.device) -> Dict[str, Tensor]:
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed + 101)
    pde = fixed_subsample(data["pde_pool"], config.n_pde, generator)
    ic = fixed_subsample(data["ic_pool"], config.n_ic, generator)
    bc = fixed_subsample(data["bc_pool"], config.n_bc, generator)
    if config.use_full_observation:
        obs = data["obs_pool"].detach().clone()
    else:
        obs = fixed_subsample(data["obs_pool"], config.n_obs, generator)
    u_obs = exact_solution_u(obs[:, 0], obs[:, 1], obs[:, 2]).reshape(-1, 1)
    return {"pde": pde, "ic": ic, "bc": bc, "obs": obs, "u_obs": u_obs}


class RidgeProjector:
    """Pre-factorized ridge least-squares solver for a fixed design matrix.

    Objective:
        0.5 * mean(||d - A c||^2) + 0.5 * ridge * ||c||^2.
    """

    def __init__(self, design: Tensor, ridge: float):
        if design.ndim != 2:
            raise ValueError("design must be a matrix")
        self.design = design.detach()
        self.ridge = float(ridge)
        self.n = design.shape[0]
        self.q = design.shape[1]
        eye = torch.eye(self.q, dtype=design.dtype, device=design.device)
        self.gram = self.design.T @ self.design / self.n + self.ridge * eye
        # Cholesky is preferable; fall back to generic solve if numerical issues arise.
        try:
            self.cholesky = torch.linalg.cholesky(self.gram)
        except RuntimeError:
            self.cholesky = None

    def solve(self, target: Tensor) -> Tensor:
        rhs = self.design.T @ target / self.n
        if self.cholesky is not None:
            return torch.cholesky_solve(rhs, self.cholesky)
        return torch.linalg.solve(self.gram, rhs)

    def objective(self, target: Tensor, coeff: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        residual = target - self.design @ coeff
        data_term = 0.5 * torch.mean(residual**2)
        ridge_term = 0.5 * self.ridge * torch.sum(coeff**2)
        return data_term + ridge_term, data_term, ridge_term


def source_design(feature_map: nn.Module, txy: Tensor) -> Tensor:
    phi = feature_map(txy[:, 1:3])
    g = exact_solution_g(txy[:, 0]).reshape(-1, 1)
    return g * phi


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def fresh_logs() -> Dict[str, list]:
    return {
        "epoch": [],
        "loss_total": [],
        "loss_pde_profile": [],
        "loss_pde_data": [],
        "loss_source_ridge": [],
        "loss_ic": [],
        "loss_bc": [],
        "loss_obs": [],
        "err_u": [],
        "err_u_final": [],
        "err_f": [],
        "coeff_norm": [],
        "source_optimality": [],
    }


@torch.no_grad()
def evaluate(
    model_u: nn.Module,
    feature_map: nn.Module,
    coeff: Tensor,
    data: Dict[str, Tensor],
    config: VPConfig,
) -> Dict[str, Tensor | float]:
    model_u.eval()
    u_pred = model_u(data["all_txy"])
    f_pred = feature_map(data["xy_eval"]) @ coeff
    err_u = torch.mean((u_pred - data["u_exact_all"]) ** 2).item()
    err_u_final = torch.mean(
        (u_pred[-config.nx * config.ny :] - data["u_exact_all"][-config.nx * config.ny :]) ** 2
    ).item()
    err_f = torch.mean((f_pred - data["f_exact_xy"]) ** 2).item()
    model_u.train()
    return {
        "err_u": err_u,
        "err_u_final": err_u_final,
        "err_f": err_f,
        "u_pred": u_pred,
        "f_pred": f_pred,
    }


def plot_progress(
    method_name: str,
    model_u: nn.Module,
    feature_map: nn.Module,
    coeff: Tensor,
    data: Dict[str, Tensor],
    logs: Dict[str, list],
    config: VPConfig,
    epoch: int,
) -> None:
    result = evaluate(model_u, feature_map, coeff, data, config)
    u_final = result["u_pred"][-config.nx * config.ny :].reshape(config.nx, config.ny).cpu().numpy()
    u_true = data["u_exact_all"][-config.nx * config.ny :].reshape(config.nx, config.ny).cpu().numpy()
    f_pred = result["f_pred"].reshape(config.nx, config.ny).cpu().numpy()
    f_true = data["f_exact_xy"].reshape(config.nx, config.ny).cpu().numpy()

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(f"{method_name} | epoch {epoch}")
    im = axes[0, 0].pcolor(u_final)
    plt.colorbar(im, ax=axes[0, 0])
    axes[0, 0].set_title("u prediction at final time")
    im = axes[0, 1].pcolor(np.abs(u_final - u_true))
    plt.colorbar(im, ax=axes[0, 1])
    axes[0, 1].set_title(f"|u(T) error|, MSE={result['err_u_final']:.3e}")
    axes[0, 2].semilogy(logs["epoch"], logs["err_u"], label="u all-time MSE")
    axes[0, 2].semilogy(logs["epoch"], logs["err_f"], label="f MSE")
    axes[0, 2].legend()
    axes[0, 2].set_title("reconstruction errors")

    im = axes[1, 0].pcolor(f_pred)
    plt.colorbar(im, ax=axes[1, 0])
    axes[1, 0].set_title("f prediction")
    im = axes[1, 1].pcolor(np.abs(f_pred - f_true))
    plt.colorbar(im, ax=axes[1, 1])
    axes[1, 1].set_title(f"|f error|, MSE={result['err_f']:.3e}")
    axes[1, 2].semilogy(logs["epoch"], logs["loss_pde_profile"], label="profiled PDE")
    axes[1, 2].semilogy(logs["epoch"], logs["loss_obs"], label="observation")
    axes[1, 2].semilogy(logs["epoch"], logs["source_optimality"], label="||grad_c A||")
    axes[1, 2].legend()
    axes[1, 2].set_title("optimization diagnostics")
    plt.tight_layout()
    plt.show()


def save_logs(logs: Dict[str, list], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(logs, fp, indent=2)


def train_vp_or_vanilla(
    config: VPConfig,
    feature_map: nn.Module,
    method: str,
    run_name: str,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, list], nn.Module, Tensor, Dict[str, Tensor]]:
    """Train either exact VP or the matched vanilla coefficient baseline.

    method='vp': coefficient is replaced by the exact ridge minimizer every step.
    method='vanilla': the same coefficient vector is optimized by Adam.
    """
    if method not in {"vp", "vanilla"}:
        raise ValueError("method must be 'vp' or 'vanilla'")
    config = config.apply_smoke_test()
    set_seed(config.seed)
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if config.dtype == "float64" else torch.float32
    torch.set_default_dtype(dtype)

    output_dir = Path(config.output_dir) / run_name / method
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as fp:
        json.dump(asdict(config), fp, indent=2)

    data = make_problem_data(config, device)
    train = build_training_sets(config, data, device)
    feature_map = feature_map.to(device=device, dtype=dtype)
    feature_map.eval()
    for parameter in feature_map.parameters():
        parameter.requires_grad_(False)

    model_u = MLP(config.hidden_dims_u).to(device=device, dtype=dtype)
    optimizer_u = torch.optim.Adam(model_u.parameters(), lr=config.lr_u)

    design = source_design(feature_map, train["pde"]).detach()
    projector = RidgeProjector(design, config.ridge)
    coeff = torch.zeros(feature_map.output_dim, 1, device=device, dtype=dtype)
    source_parameter: Optional[nn.Parameter] = None
    optimizer_source = None
    if method == "vanilla":
        source_parameter = nn.Parameter(coeff.clone())
        optimizer_source = torch.optim.Adam([source_parameter], lr=config.lr_source_vanilla)

    logs = fresh_logs()
    pbar = trange(config.epochs, desc=f"{run_name}:{method}")
    latest_coeff = coeff

    for epoch in pbar:
        optimizer_u.zero_grad(set_to_none=True)
        if optimizer_source is not None:
            optimizer_source.zero_grad(set_to_none=True)

        pde_txy = train["pde"].detach().clone().requires_grad_(True)
        _, d_theta = state_operator(model_u, pde_txy)

        if method == "vp":
            # Exact coefficient minimizer.  Detaching is the exact envelope-gradient
            # implementation because grad_c A(theta,c*)=0.
            with torch.no_grad():
                latest_coeff = projector.solve(d_theta.detach())
            coeff_used = latest_coeff.detach()
        else:
            assert source_parameter is not None
            coeff_used = source_parameter
            latest_coeff = source_parameter.detach()

        loss_pde_profile, loss_pde_data, loss_ridge = projector.objective(d_theta, coeff_used)
        u_ic = model_u(train["ic"])
        u_bc = model_u(train["bc"])
        u_obs_pred = model_u(train["obs"])
        loss_ic = 0.5 * torch.mean(u_ic**2)
        loss_bc = 0.5 * torch.mean(u_bc**2)
        loss_obs = 0.5 * torch.mean((u_obs_pred - train["u_obs"]) ** 2)

        loss_total = (
            config.weight_pde * loss_pde_profile
            + config.weight_ic * loss_ic
            + config.weight_bc * loss_bc
            + config.weight_obs * loss_obs
        )
        loss_total.backward()
        if config.grad_clip_u is not None:
            torch.nn.utils.clip_grad_norm_(model_u.parameters(), config.grad_clip_u)
        if source_parameter is not None and config.grad_clip_source is not None:
            torch.nn.utils.clip_grad_norm_([source_parameter], config.grad_clip_source)
        optimizer_u.step()
        if optimizer_source is not None:
            optimizer_source.step()
            latest_coeff = source_parameter.detach()

        if epoch % config.log_every == 0 or epoch == config.epochs - 1:
            with torch.no_grad():
                # Coefficient first-order optimality for the current d_theta.
                source_gradient = (
                    design.T @ (design @ latest_coeff - d_theta.detach()) / design.shape[0]
                    + config.ridge * latest_coeff
                )
                source_optimality = torch.linalg.vector_norm(source_gradient).item()
                result = evaluate(model_u, feature_map, latest_coeff, data, config)

            logs["epoch"].append(epoch)
            logs["loss_total"].append(loss_total.item())
            logs["loss_pde_profile"].append(loss_pde_profile.item())
            logs["loss_pde_data"].append(loss_pde_data.item())
            logs["loss_source_ridge"].append(loss_ridge.item())
            logs["loss_ic"].append(loss_ic.item())
            logs["loss_bc"].append(loss_bc.item())
            logs["loss_obs"].append(loss_obs.item())
            logs["err_u"].append(float(result["err_u"]))
            logs["err_u_final"].append(float(result["err_u_final"]))
            logs["err_f"].append(float(result["err_f"]))
            logs["coeff_norm"].append(torch.linalg.vector_norm(latest_coeff).item())
            logs["source_optimality"].append(source_optimality)

        if epoch % config.print_every == 0 or epoch == config.epochs - 1:
            pbar.set_postfix(
                loss=f"{loss_total.item():.3e}",
                f_mse=f"{logs['err_f'][-1]:.3e}" if logs["err_f"] else "-",
                c_opt=f"{logs['source_optimality'][-1]:.2e}" if logs["source_optimality"] else "-",
            )
        if config.plot_every > 0 and epoch > 0 and epoch % config.plot_every == 0:
            plot_progress(run_name + " " + method.upper(), model_u, feature_map, latest_coeff, data, logs, config, epoch)
        if config.checkpoint_every > 0 and epoch > 0 and epoch % config.checkpoint_every == 0:
            torch.save(model_u.state_dict(), output_dir / f"model_u_{epoch}.pth")
            torch.save(latest_coeff.cpu(), output_dir / f"source_coeff_{epoch}.pt")
            save_logs(logs, output_dir / "logs.json")

    torch.save(model_u.state_dict(), output_dir / "model_u_final.pth")
    torch.save(latest_coeff.cpu(), output_dir / "source_coeff_final.pt")
    save_logs(logs, output_dir / "logs.json")
    return logs, model_u, latest_coeff, data


def compare_logs(logs_vp: Dict[str, list], logs_vanilla: Dict[str, list], title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].semilogy(logs_vp["epoch"], logs_vp["err_f"], label="VP")
    axes[0].semilogy(logs_vanilla["epoch"], logs_vanilla["err_f"], label="vanilla")
    axes[0].set_title("source MSE")
    axes[1].semilogy(logs_vp["epoch"], logs_vp["loss_total"], label="VP")
    axes[1].semilogy(logs_vanilla["epoch"], logs_vanilla["loss_total"], label="vanilla")
    axes[1].set_title("total objective")
    axes[2].semilogy(logs_vp["epoch"], logs_vp["source_optimality"], label="VP")
    axes[2].semilogy(logs_vanilla["epoch"], logs_vanilla["source_optimality"], label="vanilla")
    axes[2].set_title(r"source optimality $\|\nabla_c A\|$")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(True, which="both", alpha=0.25)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()
