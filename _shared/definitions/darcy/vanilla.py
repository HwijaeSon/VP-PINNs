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

import torch.nn.functional as F

from tqdm.auto import trange

Tensor = torch.Tensor

@dataclass
class BaselineConfig:
    seed: int = 42
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype: str = "float32"

    method: str = "vanilla"
    kappa_mode: str = "nn"

    hidden_dims_u: Tuple[int, ...] = (2, 64, 64, 64, 64, 1)
    hidden_dims_k: Tuple[int, ...] = (2, 64, 64, 64, 64, 1)
    epochs: int = 400_000
    learning_rate: float = 1.0e-3

    n_pde: int = 4096
    n_obs: int = 256
    observation_noise: float = 0.0
    n_basis_x: int = 12
    n_basis_y: int = 12
    rbf_width_scale: float = 1.5
    kappa_floor: float = 0.5

    weight_obs_100: float = 100.0
    k_outer: int = 20
    mu_init: float = 0.1
    beta: float = 1.2

    log_every: int = 100
    grad_log_every: int = 100
    print_every: int = 2000
    plot_every: int = 20_000
    eval_grid_size: int = 101
    output_dir: str = "vp_setting_baselines"

    smoke_test: bool = False

    def apply_smoke_test(self) -> "BaselineConfig":
        if not self.smoke_test:
            return self
        self.device = "cpu"
        self.hidden_dims_u = (2, 16, 16, 1)
        self.hidden_dims_k = (2, 16, 16, 1)
        self.epochs = 60
        self.n_pde = 128
        self.n_obs = 32
        self.n_basis_x = 4
        self.n_basis_y = 4
        self.eval_grid_size = 31
        self.k_outer = 3
        self.log_every = 1
        self.grad_log_every = 5
        self.print_every = 10
        self.plot_every = 10_000
        return self

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def torch_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float64": torch.float64}[name]

def scalar(value: Tensor) -> float:
    return float(value.detach().cpu())

def relative_l2(pred: Tensor, true: Tensor) -> Tensor:
    return torch.linalg.vector_norm(pred - true) / torch.linalg.vector_norm(true).clamp_min(1e-12)

def grad_scalar(y: Tensor, x: Tensor) -> Tensor:
    return torch.autograd.grad(
        y, x, grad_outputs=torch.ones_like(y),
        create_graph=True, retain_graph=True,
    )[0]

def compute_grad_norm(loss_val: Tensor, *modules: nn.Module) -> float:
    total_sq = 0.0
    for m in modules:
        params = [p for p in m.parameters() if p.requires_grad]
        if not params:
            continue
        grads = torch.autograd.grad(loss_val, params, retain_graph=True,
                                    create_graph=False, allow_unused=True)
        for g in grads:
            if g is not None:
                total_sq += g.detach().norm(2).item() ** 2
    return total_sq ** 0.5

class MLP(nn.Module):
    def __init__(self, dims: Tuple[int, ...]):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1))
        self.activation = nn.Tanh()
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)

class HardDirichletState(nn.Module):
    """u_theta(x,y)=x(1-x)y(1-y) N_theta(x,y)  →  u=0 on boundary."""
    def __init__(self, dims: Tuple[int, ...]):
        super().__init__()
        self.net = MLP(dims)

    def forward(self, xy: Tensor) -> Tensor:
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        envelope = x * (1.0 - x) * y * (1.0 - y)
        return envelope * self.net(xy)

class PositivePartitionRBF2D(nn.Module):
    def __init__(self, n_x: int = 12, n_y: int = 12, width_scale: float = 1.5):
        super().__init__()
        gx = torch.linspace(0.0, 1.0, n_x)
        gy = torch.linspace(0.0, 1.0, n_y)
        xx, yy = torch.meshgrid(gx, gy, indexing="ij")
        centers = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
        self.register_buffer("centers", centers)
        self.n_x, self.n_y = n_x, n_y
        self.sigma_x = width_scale / (n_x - 1)
        self.sigma_y = width_scale / (n_y - 1)

    @property
    def output_dim(self) -> int:
        return self.n_x * self.n_y

    def forward_with_grad(self, xy: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        centers = self.centers.to(device=xy.device, dtype=xy.dtype)
        dx = xy[:, 0:1] - centers[:, 0].reshape(1, -1)
        dy = xy[:, 1:2] - centers[:, 1].reshape(1, -1)
        raw = torch.exp(-0.5 * ((dx / self.sigma_x).square() + (dy / self.sigma_y).square()))
        raw_x = -(dx / self.sigma_x ** 2) * raw
        raw_y = -(dy / self.sigma_y ** 2) * raw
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
    coeff = (0.6
             + 2.4 * torch.exp(-((x - 0.32).square() + (y - 0.35).square()) / 0.035)
             + 1.5 * torch.exp(-((x - 0.75).square() + (y - 0.68).square()) / 0.050))
    return coeff

def exact_state(xy: Tensor) -> Tensor:
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(math.pi * x) * torch.sin(math.pi * y)

def exact_state_derivatives(xy: Tensor):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    u = torch.sin(math.pi * x) * torch.sin(math.pi * y)
    u_x = math.pi * torch.cos(math.pi * x) * torch.sin(math.pi * y)
    u_y = math.pi * torch.sin(math.pi * x) * torch.cos(math.pi * y)
    lap_u = -2.0 * math.pi ** 2 * u
    return u, u_x, u_y, lap_u

def exact_permeability_and_grad(xy, basis, coeff_true, kappa_floor):
    phi, phi_x, phi_y = basis.forward_with_grad(xy)
    kappa = kappa_floor + phi @ coeff_true
    kappa_x = phi_x @ coeff_true
    kappa_y = phi_y @ coeff_true
    return kappa, kappa_x, kappa_y

def exact_forcing(xy, basis, coeff_true, kappa_floor):
    _, u_x, u_y, lap_u = exact_state_derivatives(xy)
    kappa, kappa_x, kappa_y = exact_permeability_and_grad(xy, basis, coeff_true, kappa_floor)
    return -(kappa * lap_u + kappa_x * u_x + kappa_y * u_y)

def sample_training_data(config: BaselineConfig, basis, coeff_true, dtype) -> Dict[str, Tensor]:
    device = config.device
    eps = 1.0e-4
    xy_pde = eps + (1.0 - 2.0 * eps) * torch.rand(config.n_pde, 2, device=device, dtype=dtype)
    xy_obs = torch.rand(config.n_obs, 2, device=device, dtype=dtype)
    u_obs = exact_state(xy_obs)
    if config.observation_noise > 0:
        scale = u_obs.std().clamp_min(1e-12)
        u_obs = u_obs + config.observation_noise * scale * torch.randn_like(u_obs)
    source_pde = exact_forcing(xy_pde, basis, coeff_true, config.kappa_floor).detach()
    return {
        "xy_pde": xy_pde.detach(),
        "source_pde": source_pde,
        "xy_obs": xy_obs.detach(),
        "u_obs": u_obs.detach(),
    }

class KappaField(nn.Module):
    def __init__(self, mode, dims, basis: PositivePartitionRBF2D, kappa_floor: float):
        super().__init__()
        self.mode = mode
        self.kappa_floor = kappa_floor
        self.basis = basis
        if mode == "nn":
            self.net = MLP(dims)
        elif mode == "rbf":
            self.raw_c = nn.Parameter(torch.zeros(basis.output_dim))
        else:
            raise ValueError(mode)

    def value_and_grad(self, xy: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        if self.mode == "nn":
            m = self.net(xy)
            kappa = torch.exp(m)
            grad_m = grad_scalar(m, xy)
            m_x = grad_m[:, 0:1]
            m_y = grad_m[:, 1:2]
            kappa_x = kappa * m_x
            kappa_y = kappa * m_y
            return kappa, kappa_x, kappa_y
        phi, phi_x, phi_y = self.basis.forward_with_grad(xy)
        c = F.softplus(self.raw_c).reshape(-1, 1)
        kappa = self.kappa_floor + phi @ c
        kappa_x = phi_x @ c
        kappa_y = phi_y @ c
        return kappa, kappa_x, kappa_y

    @torch.no_grad()
    def value_only(self, xy: Tensor) -> Tensor:
        if self.mode == "nn":
            return torch.exp(self.net(xy))
        c = F.softplus(self.raw_c).reshape(-1, 1)
        return self.kappa_floor + self.basis(xy) @ c

def state_derivatives(model: nn.Module, xy: Tensor):
    u = model(xy)
    grad_u = grad_scalar(u, xy)
    u_x = grad_u[:, 0:1]
    u_y = grad_u[:, 1:2]
    u_xx = grad_scalar(u_x, xy)[:, 0:1]
    u_yy = grad_scalar(u_y, xy)[:, 1:2]
    return u, u_x, u_y, (u_xx + u_yy)

def darcy_residual(model_u, kappa_field: KappaField, xy: Tensor, source: Tensor):
    u, u_x, u_y, lap_u = state_derivatives(model_u, xy)
    kappa, kappa_x, kappa_y = kappa_field.value_and_grad(xy)
    r = -(kappa * lap_u + kappa_x * u_x + kappa_y * u_y) - source
    return r

@torch.no_grad()
def evaluate(model_u, kappa_field, coeff_true, basis, config) -> Dict[str, float]:
    n = config.eval_grid_size
    axis = torch.linspace(0.0, 1.0, n, device=config.device, dtype=coeff_true.dtype)
    xx, yy = torch.meshgrid(axis, axis, indexing="ij")
    xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)

    u_pred = model_u(xy)
    u_true = exact_state(xy)
    kappa_pred = kappa_field.value_only(xy)
    kappa_true = config.kappa_floor + basis(xy) @ coeff_true

    return {
        "rel_u": float(relative_l2(u_pred, u_true)),
        "rel_kappa": float(relative_l2(kappa_pred, kappa_true)),
        "err_u": float(((u_pred - u_true) ** 2).mean()),
        "err_k": float(((kappa_pred - kappa_true) ** 2).mean()),
        "_fields": (u_pred.reshape(n, n).cpu().numpy(),
                    u_true.reshape(n, n).cpu().numpy(),
                    kappa_pred.reshape(n, n).cpu().numpy(),
                    kappa_true.reshape(n, n).cpu().numpy()),
    }

def plot_progress(metrics, epoch, save_path):
    u_pred, u_true, k_pred, k_true = metrics["_fields"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    panels = [(u_true, "u exact"), (u_pred, "u pred"), (np.abs(u_pred - u_true), "|u err|"),
              (k_true, "kappa exact"), (k_pred, "kappa pred"), (np.abs(k_pred - k_true), "|kappa err|")]
    for ax, (field, title) in zip(axes.ravel(), panels):
        im = ax.imshow(field.T, origin="lower", extent=(0, 1, 0, 1), aspect="equal")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"epoch {epoch} | rel_u={metrics['rel_u']:.2e} "
                 f"rel_kappa={metrics['rel_kappa']:.2e} err_k(MSE)={metrics['err_k']:.2e}")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

def fresh_logs():
    return {k: [] for k in
            ("epoch", "loss", "loss_pde", "loss_obs",
             "rel_u", "rel_kappa", "err_u", "err_k",
             "grad_log_epochs", "gn_ge_u", "gn_ge_k", "gn_obs_u",
             "mu", "lambda_mean", "round_boundaries")}

def log_step(logs, config, epoch, loss, loss_pde, loss_obs,
             model_u, kappa_field, coeff_true, basis, r, obs_res,
             mu=None, lambda_obs=None):
    should_log = (epoch + 1) % config.log_every == 0 or epoch == 0 or epoch + 1 == config.epochs
    if not should_log:
        return
    m = evaluate(model_u, kappa_field, coeff_true, basis, config)
    logs["epoch"].append(epoch + 1)
    logs["loss"].append(scalar(loss))
    logs["loss_pde"].append(scalar(loss_pde))
    logs["loss_obs"].append(scalar(loss_obs))
    logs["rel_u"].append(m["rel_u"])
    logs["rel_kappa"].append(m["rel_kappa"])
    logs["err_u"].append(m["err_u"])
    logs["err_k"].append(m["err_k"])
    if mu is not None:
        logs["mu"].append(float(mu))

    if epoch % config.grad_log_every == 0:
        loss_ge = (r ** 2).mean()
        loss_ob = (obs_res ** 2).mean()
        logs["gn_ge_u"].append(compute_grad_norm(loss_ge, model_u))
        logs["gn_ge_k"].append(compute_grad_norm(loss_ge, kappa_field))
        logs["gn_obs_u"].append(compute_grad_norm(loss_ob, model_u))
        logs["grad_log_epochs"].append(epoch)

def save_run(logs, model_u, kappa_field, save_dir, tag):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model_u.state_dict(), save_dir / f"{tag}_u.pth")
    torch.save(kappa_field.state_dict(), save_dir / f"{tag}_k.pth")
    with open(save_dir / f"{tag}_logs.json", "w") as fp:
        json.dump({k: v for k, v in logs.items()}, fp)

def build_models(config, basis):
    dtype = torch_dtype(config.dtype)
    device = torch.device(config.device)
    set_seed(config.seed)
    model_u = HardDirichletState(config.hidden_dims_u).to(device=device, dtype=dtype)
    kappa_field = KappaField(config.kappa_mode, config.hidden_dims_k, basis, config.kappa_floor
                             ).to(device=device, dtype=dtype)
    opt_u = torch.optim.Adam(model_u.parameters(), lr=config.learning_rate)
    opt_k = torch.optim.Adam(kappa_field.parameters(), lr=config.learning_rate)
    return model_u, kappa_field, opt_u, opt_k

def train_weighted(config: BaselineConfig, basis, coeff_true, data, w_obs: float, tag: str):
    model_u, kappa_field, opt_u, opt_k = build_models(config, basis)
    logs = fresh_logs()
    save_dir = Path(config.output_dir) / f"seed_{config.seed}" / config.kappa_mode / tag

    xy_pde_fixed = data["xy_pde"]
    xy_obs = data["xy_obs"]
    u_obs = data["u_obs"]
    source = data["source_pde"]

    pbar = trange(config.epochs, desc=f"{tag}(seed{config.seed},{config.kappa_mode})")
    for epoch in pbar:
        opt_u.zero_grad(set_to_none=True)
        opt_k.zero_grad(set_to_none=True)

        xy = xy_pde_fixed.detach().clone().requires_grad_(True)
        r = darcy_residual(model_u, kappa_field, xy, source)
        loss_pde = (r ** 2).mean()

        obs_res = model_u(xy_obs) - u_obs
        loss_obs = (obs_res ** 2).mean()

        loss = loss_pde + w_obs * loss_obs
        log_step(logs, config, epoch, loss, loss_pde, loss_obs,
                 model_u, kappa_field, coeff_true, basis, r, obs_res)
        loss.backward()
        opt_u.step()
        opt_k.step()

        if epoch % config.print_every == 0 and epoch > 0 and logs["err_k"]:
            pbar.set_postfix(rel_k=f"{logs['rel_kappa'][-1]:.2e}",
                             err_k=f"{logs['err_k'][-1]:.2e}",
                             rel_u=f"{logs['rel_u'][-1]:.2e}")
        if config.plot_every > 0 and (epoch + 1) % config.plot_every == 0:
            plot_progress(evaluate(model_u, kappa_field, coeff_true, basis, config),
                          epoch + 1, save_dir / f"progress_{epoch + 1:07d}.png")

    save_run(logs, model_u, kappa_field, save_dir, tag)
    print(f"[{tag}] 저장 완료: {save_dir}")
    return logs

def train_hpinn(config: BaselineConfig, basis, coeff_true, data, tag: str = "hpinn"):
    model_u, kappa_field, opt_u, opt_k = build_models(config, basis)
    logs = fresh_logs()
    save_dir = Path(config.output_dir) / f"seed_{config.seed}" / config.kappa_mode / tag

    xy_pde_fixed = data["xy_pde"]
    xy_obs = data["xy_obs"]
    u_obs = data["u_obs"]
    source = data["source_pde"]

    lambda_obs = torch.zeros_like(u_obs)
    mu = config.mu_init
    epoch_inner = config.epochs // config.k_outer
    global_epoch = 0

    for k in range(config.k_outer):
        if k > 0:
            mu_prev = mu
            mu = config.beta * mu
            with torch.no_grad():
                obs_prev = model_u(xy_obs) - u_obs
                lambda_obs = (lambda_obs + 2.0 * mu_prev * obs_prev).detach()
        logs["round_boundaries"].append(global_epoch)
        logs["lambda_mean"].append(float(lambda_obs.abs().mean()))

        pbar = trange(epoch_inner, desc=f"{tag} k={k} (seed{config.seed},{config.kappa_mode})")
        for _ in pbar:
            opt_u.zero_grad(set_to_none=True)
            opt_k.zero_grad(set_to_none=True)

            xy = xy_pde_fixed.detach().clone().requires_grad_(True)
            r = darcy_residual(model_u, kappa_field, xy, source)
            loss_pde = (r ** 2).mean()

            obs_res = model_u(xy_obs) - u_obs
            loss_obs = (obs_res ** 2).mean()
            lagrangian = (lambda_obs * obs_res).mean()

            loss = mu * loss_pde + mu * loss_obs + lagrangian
            log_step(logs, config, global_epoch, loss, loss_pde, loss_obs,
                     model_u, kappa_field, coeff_true, basis, r, obs_res, mu=mu)
            loss.backward()
            opt_u.step()
            opt_k.step()

            if global_epoch % config.print_every == 0 and global_epoch > 0 and logs["err_k"]:
                pbar.set_postfix(rel_k=f"{logs['rel_kappa'][-1]:.2e}",
                                 err_k=f"{logs['err_k'][-1]:.2e}", mu=f"{mu:.3f}")
            global_epoch += 1

        if config.plot_every > 0:
            plot_progress(evaluate(model_u, kappa_field, coeff_true, basis, config),
                          global_epoch, save_dir / f"progress_round{k:02d}.png")

    save_run(logs, model_u, kappa_field, save_dir, tag)
    print(f"[{tag}] 저장 완료: {save_dir}")
    return logs

def run_one(config: BaselineConfig):
    config.apply_smoke_test()
    dtype = torch_dtype(config.dtype)

    basis = PositivePartitionRBF2D(config.n_basis_x, config.n_basis_y,
                                   config.rbf_width_scale).to(device=config.device, dtype=dtype)
    coeff_true = make_true_coefficients(basis, config.device, dtype).detach()

    set_seed(config.seed)
    data = sample_training_data(config, basis, coeff_true, dtype)

    Path(config.output_dir, f"seed_{config.seed}", config.kappa_mode).mkdir(parents=True, exist_ok=True)

    if config.method == "vanilla":
        return train_weighted(config, basis, coeff_true, data, w_obs=1.0, tag="vanilla")
    if config.method == "100vanilla":
        return train_weighted(config, basis, coeff_true, data, w_obs=config.weight_obs_100, tag="100vanilla")
    if config.method == "hpinn":
        return train_hpinn(config, basis, coeff_true, data)
    raise ValueError(config.method)
