# Native benchmark definitions. Training entry points are excluded.
from __future__ import annotations

import os

from dataclasses import dataclass, asdict

from pathlib import Path

from typing import Dict, List, Optional, Sequence, Tuple

import json, random, time

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

import matplotlib

import matplotlib.pyplot as plt

from tqdm.auto import trange

def initial_condition_numpy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (
        0.035
        + 0.26 * np.exp(-((x - 0.24) ** 2 + (y - 0.30) ** 2) / 0.018)
        + 0.10 * np.exp(-((x - 0.72) ** 2 + (y - 0.75) ** 2) / 0.028)
    )

@dataclass
class DataConfig:
    seed: int = 1234
    nx: int = 65
    ny: int = 65
    t_final: float = 1.0
    dt: float = 2.0e-3
    n_saved_times: int = 101
    diffusion: float = 1.0e-2
    n_observations: int = 1200
    observation_noise: float = 0.01
    n_basis_x: int = 12
    n_basis_y: int = 12
    rbf_width_scale: float = 1.35
    reaction_floor: float = 0.5
    output_path: str = "outputs/data/fisher_kpp_data.npz"

def _rbf_centers(n_x: int, n_y: int) -> np.ndarray:
    gx = np.linspace(0.0, 1.0, n_x)
    gy = np.linspace(0.0, 1.0, n_y)
    xx, yy = np.meshgrid(gx, gy, indexing="xy")
    return np.column_stack([xx.reshape(-1), yy.reshape(-1)])

def _positive_partition_rbf_numpy(
    xy: np.ndarray,
    n_x: int,
    n_y: int,
    width_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    centers = _rbf_centers(n_x, n_y)
    sigma_x = width_scale / (n_x - 1)
    sigma_y = width_scale / (n_y - 1)
    dx = xy[:, 0:1] - centers[None, :, 0]
    dy = xy[:, 1:2] - centers[None, :, 1]
    raw = np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))
    phi = raw / np.maximum(raw.sum(axis=1, keepdims=True), 1.0e-12)
    return phi, centers

def _truth_coefficients(centers: np.ndarray) -> np.ndarray:
    x, y = centers[:, 0], centers[:, 1]
    coeff = (
        0.55
        + 2.2 * np.exp(-((x - 0.30) ** 2 + (y - 0.34) ** 2) / 0.030)
        + 1.7 * np.exp(-((x - 0.73) ** 2 + (y - 0.67) ** 2) / 0.045)
        + 0.8 * np.exp(-((x - 0.55) ** 2 + (y - 0.24) ** 2) / 0.020)
    )
    return coeff.astype(np.float64)

def _neumann_laplacian_1d(n: int, h: float) -> sparse.csr_matrix:
    main = -2.0 * np.ones(n)
    off = np.ones(n - 1)
    mat = sparse.diags([off, main, off], [-1, 0, 1], format="lil")
    mat[0, 0], mat[0, 1] = -2.0, 2.0
    mat[-1, -1], mat[-1, -2] = -2.0, 2.0
    return (mat.tocsr() / h**2).astype(np.float64)

def generate_dataset(config: DataConfig) -> Path:
    """Generate and save the Fisher-KPP reference dataset."""
    output = Path(config.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    n_steps_float = config.t_final / config.dt
    n_steps = int(round(n_steps_float))
    if not np.isclose(n_steps * config.dt, config.t_final):
        raise ValueError("t_final must be divisible by dt")

    save_steps = np.linspace(0, n_steps, config.n_saved_times, dtype=int)
    if len(np.unique(save_steps)) != config.n_saved_times:
        raise ValueError("n_saved_times exceeds available time steps")

    x = np.linspace(0.0, 1.0, config.nx)
    y = np.linspace(0.0, 1.0, config.ny)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    xy = np.column_stack([xx.reshape(-1), yy.reshape(-1)])

    phi, centers = _positive_partition_rbf_numpy(
        xy, config.n_basis_x, config.n_basis_y, config.rbf_width_scale
    )
    c_true = _truth_coefficients(centers)
    r_true_flat = config.reaction_floor + phi @ c_true
    r_true = r_true_flat.reshape(config.ny, config.nx)

    dx, dy = x[1] - x[0], y[1] - y[0]
    lx = _neumann_laplacian_1d(config.nx, dx)
    ly = _neumann_laplacian_1d(config.ny, dy)
    lap = (
        sparse.kron(sparse.eye(config.ny), lx)
        + sparse.kron(ly, sparse.eye(config.nx))
    )
    identity = sparse.eye(config.nx * config.ny, format="csc")
    implicit_matrix = (
        identity - config.dt * config.diffusion * lap
    ).tocsc()
    implicit_solve = factorized(implicit_matrix)

    u = initial_condition_numpy(xx, yy).reshape(-1).astype(np.float64)
    snapshots = np.empty(
        (config.n_saved_times, config.ny, config.nx), dtype=np.float64
    )
    snapshots[0] = u.reshape(config.ny, config.nx)

    next_save = 1
    for step in range(1, n_steps + 1):
        reaction = r_true_flat * u * (1.0 - u)
        u = implicit_solve(u + config.dt * reaction)
        if not np.all(np.isfinite(u)):
            raise FloatingPointError(f"Non-finite solution at step {step}")
        if next_save < config.n_saved_times and step == save_steps[next_save]:
            snapshots[next_save] = u.reshape(config.ny, config.nx)
            next_save += 1

    times = save_steps.astype(np.float64) * config.dt

    rng = np.random.default_rng(config.seed)
    nt, ny, nx = snapshots.shape
    candidate_count = (nt - 1) * ny * nx
    if config.n_observations > candidate_count:
        raise ValueError("n_observations exceeds available space-time points")

    flat_ids = rng.choice(
        candidate_count, size=config.n_observations, replace=False
    )
    local_t = flat_ids // (ny * nx)
    spatial = flat_ids % (ny * nx)
    iy, ix = spatial // nx, spatial % nx
    it = local_t + 1

    clean = snapshots[it, iy, ix]
    noise_std = config.observation_noise * np.std(clean)
    noisy = clean + noise_std * rng.standard_normal(clean.shape)

    arrays = {
        "x": x,
        "y": y,
        "t": times,
        "u": snapshots,
        "r_true": r_true,
        "c_true": c_true,
        "basis_centers": centers,
        "obs_t": times[it],
        "obs_x": x[ix],
        "obs_y": y[iy],
        "obs_u_clean": clean,
        "obs_u": noisy,
        "noise_std": np.asarray(noise_std, dtype=np.float64),
        "config_json": np.asarray(json.dumps(asdict(config))),
    }
    np.savez_compressed(output, **arrays)
    print(f"[data] generated: {output.resolve()}")
    return output

def load_dataset(path) -> Dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        generate_dataset(DataConfig(output_path=str(path)))
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}

class StateMLP(nn.Module):
    """Bounded state network u_theta(t,x,y) in (0,1).  (from fisher_models.py)"""
    def __init__(self, dims: Tuple[int, ...], t_final: float = 1.0) -> None:
        super().__init__()
        if dims[0] != 3 or dims[-1] != 1:
            raise ValueError("StateMLP expects dims beginning with 3 and ending with 1")
        self.t_final = float(t_final)
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1))
        self.activation = nn.Tanh()
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.layers[-1].bias, -2.0)   # Fisher-KPP starts near 0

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
    """(from fisher_models.py) returns u, u_t, u_x, u_y, u_xx, u_yy."""
    txy = txy.requires_grad_(True)
    u = model(txy)
    grad_u = torch.autograd.grad(u, txy, grad_outputs=torch.ones_like(u),
                                 create_graph=True, retain_graph=True)[0]
    u_t, u_x, u_y = grad_u[:, 0:1], grad_u[:, 1:2], grad_u[:, 2:3]
    grad_ux = torch.autograd.grad(u_x, txy, grad_outputs=torch.ones_like(u_x),
                                  create_graph=True, retain_graph=True)[0]
    grad_uy = torch.autograd.grad(u_y, txy, grad_outputs=torch.ones_like(u_y),
                                  create_graph=True, retain_graph=True)[0]
    u_xx, u_yy = grad_ux[:, 1:2], grad_uy[:, 2:3]
    return u, u_t, u_x, u_y, u_xx, u_yy

from scipy.interpolate import RegularGridInterpolator

from scipy import sparse

from scipy.sparse.linalg import factorized

Tensor = torch.Tensor

@dataclass
class Config:
    seed: int = 1234
    data_path: str = "outputs/data/fisher_kpp_data.npz"   # from generate_dataset(DataConfig)

    # state network (same as fisher TrainConfig.hidden_dims); r network mirrors it in (x,y)
    hidden_dims_u: Tuple[int, ...] = (3, 64, 64, 64, 64, 1)
    hidden_dims_r: Tuple[int, ...] = (2, 64, 64, 64, 64, 1)

    reaction_floor: float = 0.5          # r = reaction_floor + softplus(net)  (>= floor)
    initial_reaction: float = 1.0        # bias init so r starts near this value

    # training sets (same counts as fisher TrainConfig)
    n_pde: int = 4096
    n_ic: int = 1024
    n_bc: int = 1024
    max_observations: int = 1200

    # loss weights (same as fisher TrainConfig)
    weight_pde: float = 1.0
    weight_obs: float = 20.0
    weight_ic: float = 10.0
    weight_bc: float = 1.0

    epochs: int = 400_000
    optimizer_u: str = "multiadam"       # "multiadam" | "adam"
    group_mode: str = "3group"           # "3group" | "4group"
    lr_u: float = 1.0e-3                 # MultiAdam paper default is 1e-3; Adam control uses this too
    betas: Tuple[float, float] = (0.99, 0.99)
    eps: float = 1.0e-8
    lr_r: float = 1.0e-3                 # separate Adam on the reaction network

    eval_grid_size: int = 81
    log_every: int = 100
    print_every: int = 500
    plot_every: int = 5000
    checkpoint_every: int = 5000
    output_dir: str = "fisher_multiadam_results_44"
    run_name: str = "nn_source"
    dtype: str = "float32"
    device: str = "cuda"
    smoke_test: bool = False

    def apply_smoke_test(self) -> "Config":
        if not self.smoke_test:
            return self
        self.hidden_dims_u = (3, 16, 16, 1)
        self.hidden_dims_r = (2, 16, 16, 1)
        self.epochs = 60
        self.n_pde, self.n_ic, self.n_bc, self.max_observations = 128, 64, 64, 64
        self.eval_grid_size = 21
        self.log_every, self.print_every = 5, 20
        self.plot_every, self.checkpoint_every = 40, 40
        return self

def set_seed(seed: int) -> None:
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)

class ReactionMLP(nn.Module):
    """Positive reaction coefficient, r >= reaction_floor."""
    def __init__(self, dims: Sequence[int], reaction_floor: float,
                 initial_reaction: float):
        super().__init__()
        self.floor = float(reaction_floor)
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1))
        self.act = nn.Tanh()
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        # bias the last layer so softplus(bias) ~ initial_reaction - floor at init
        target = max(initial_reaction - reaction_floor, 1e-3)
        nn.init.constant_(self.layers[-1].bias, float(np.log(np.expm1(target))))

    def _normalize(self, xy: Tensor) -> Tensor:
        return 2.0 * xy - 1.0                       # [0,1] -> [-1,1]

    def forward(self, xy: Tensor) -> Tensor:
        z = self._normalize(xy)
        for layer in self.layers[:-1]:
            z = self.act(layer(z))
        return self.floor + F.softplus(self.layers[-1](z))

class MultiAdam:
    def __init__(self, params: Sequence[nn.Parameter], n_groups: int,
                 lr: float = 1e-3, betas: Tuple[float, float] = (0.99, 0.99),
                 eps: float = 1e-8):
        self.p: List[nn.Parameter] = [p for p in params if p.requires_grad]
        if not self.p:
            raise ValueError("MultiAdam received no trainable parameters")
        self.n, self.lr, self.eps = n_groups, lr, eps
        self.b1, self.b2 = betas
        self.t = 0
        self.m = [[torch.zeros_like(p) for p in self.p] for _ in range(n_groups)]
        self.v = [[torch.zeros_like(p) for p in self.p] for _ in range(n_groups)]
        dev = self.p[0].device
        self._gn_sq = torch.zeros(n_groups, device=dev)
        self._un_sq = torch.zeros(n_groups, device=dev)

    def compute_grads(self, group_losses: Sequence[Tensor]) -> List[List[Tensor]]:
        assert len(group_losses) == self.n
        out = []
        for loss in group_losses:
            g = torch.autograd.grad(loss, self.p, retain_graph=True,
                                    create_graph=False, allow_unused=True)
            out.append([gi if gi is not None else torch.zeros_like(p)
                        for gi, p in zip(g, self.p)])
        return out

    @torch.no_grad()
    def apply_grads(self, grads: List[List[Tensor]]) -> None:
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        upd = [torch.zeros_like(p) for p in self.p]
        dev = self.p[0].device
        gn_sq = torch.zeros(self.n, device=dev)     # on GPU: no per-step sync
        un_sq = torch.zeros(self.n, device=dev)
        for i in range(self.n):
            for k, g in enumerate(grads[i]):
                gn_sq[i] += g.pow(2).sum()
                self.m[i][k].mul_(self.b1).add_(g, alpha=1.0 - self.b1)
                self.v[i][k].mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
                u_i = (self.m[i][k] / bc1) / ((self.v[i][k] / bc2).sqrt() + self.eps)
                un_sq[i] += u_i.pow(2).sum()
                upd[k].add_(u_i)
        for k, p in enumerate(self.p):
            p.add_(upd[k], alpha=-self.lr / self.n)
        self._gn_sq, self._un_sq = gn_sq, un_sq

    def group_norms(self) -> Tuple[List[float], List[float]]:
        return self._gn_sq.sqrt().tolist(), self._un_sq.sqrt().tolist()

    def step(self, group_losses: Sequence[Tensor]) -> None:
        self.apply_grads(self.compute_grads(group_losses))

    def state(self) -> dict:
        return {"t": self.t,
                "m": [[b.detach().cpu() for b in grp] for grp in self.m],
                "v": [[b.detach().cpu() for b in grp] for grp in self.v]}

    def load(self, sd: dict) -> None:
        self.t = sd["t"]
        for i in range(self.n):
            for k in range(len(self.p)):
                self.m[i][k].copy_(sd["m"][i][k].to(self.p[k].device))
                self.v[i][k].copy_(sd["v"][i][k].to(self.p[k].device))

class FisherProblem:
    def __init__(self, config: Config, device, dtype):
        self.cfg = config
        self.device, self.dtype = device, dtype
        self.data = load_dataset(config.data_path)
        self.t_final = float(self.data["t"][-1])
        self.diffusion = self._read_diffusion()
        self._build_points()
        self._build_eval()

    def _t(self, a): return torch.as_tensor(a, device=self.device, dtype=self.dtype)

    def _read_diffusion(self) -> float:
        raw = self.data.get("config_json")
        if raw is None:
            return 1.0e-2
        return float(json.loads(str(raw.item()))["diffusion"])

    def _build_points(self):
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + 100)     # same stream as fisher
        T = self.t_final

        pde = np.column_stack([rng.uniform(0, T, cfg.n_pde),
                               rng.uniform(0, 1, cfg.n_pde),
                               rng.uniform(0, 1, cfg.n_pde)])

        ic_x = rng.uniform(0, 1, cfg.n_ic); ic_y = rng.uniform(0, 1, cfg.n_ic)
        ic = np.column_stack([np.zeros(cfg.n_ic), ic_x, ic_y])
        ic_u = initial_condition_numpy(ic_x, ic_y).reshape(-1, 1)

        n_side = max(1, cfg.n_bc // 4)
        t_side = rng.uniform(0, T, 4 * n_side); z_side = rng.uniform(0, 1, 4 * n_side)
        bc = np.concatenate([
            np.column_stack([t_side[:n_side], np.zeros(n_side), z_side[:n_side]]),
            np.column_stack([t_side[n_side:2*n_side], np.ones(n_side), z_side[n_side:2*n_side]]),
            np.column_stack([t_side[2*n_side:3*n_side], z_side[2*n_side:3*n_side], np.zeros(n_side)]),
            np.column_stack([t_side[3*n_side:4*n_side], z_side[3*n_side:4*n_side], np.ones(n_side)]),
        ])
        bc_axis = np.concatenate([np.ones(2 * n_side, dtype=np.int64),
                                  2 * np.ones(2 * n_side, dtype=np.int64)])

        n_obs = min(cfg.max_observations, len(self.data["obs_u"]))
        obs_ids = rng.choice(len(self.data["obs_u"]), size=n_obs, replace=False)
        obs = np.column_stack([self.data["obs_t"][obs_ids],
                               self.data["obs_x"][obs_ids],
                               self.data["obs_y"][obs_ids]])
        obs_u = self.data["obs_u"][obs_ids].reshape(-1, 1)

        self.pts = {
            "pde": self._t(pde),
            "ic": self._t(ic), "ic_u": self._t(ic_u),
            "bc": self._t(bc),
            "bc_axis": torch.as_tensor(bc_axis, device=self.device),
            "obs": self._t(obs), "obs_u": self._t(obs_u),
        }

    def _build_eval(self):
        n = self.cfg.eval_grid_size
        x = np.linspace(0, 1, n); y = np.linspace(0, 1, n)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        xy = np.column_stack([xx.reshape(-1), yy.reshape(-1)])
        interp = RegularGridInterpolator((self.data["y"], self.data["x"]),
                                         self.data["r_true"],
                                         bounds_error=False, fill_value=None)
        r_true = interp(np.column_stack([xy[:, 1], xy[:, 0]])).reshape(-1, 1)
        self.eval_xy = self._t(xy)
        self.r_true_eval = self._t(r_true)
        self.eval_n = n

        # final-time state truth on the FD grid
        t_val = float(self.data["t"][-1])
        xg, yg = np.meshgrid(self.data["x"], self.data["y"], indexing="xy")
        txy = np.column_stack([np.full(xg.size, t_val), xg.reshape(-1), yg.reshape(-1)])
        self.state_eval_txy = self._t(txy)
        self.state_true_eval = self._t(self.data["u"][-1].reshape(-1, 1))
        self.state_shape = self.data["u"][-1].shape          # (ny, nx)

def pde_residual(model_u, model_r, problem: FisherProblem) -> Tensor:
    pde = problem.pts["pde"].detach().clone().requires_grad_(True)
    u, u_t, _, _, u_xx, u_yy = state_derivatives(model_u, pde)
    growth = u * (1.0 - u)
    r = model_r(pde[:, 1:3])                                  # r_phi(x,y)
    return u_t - problem.diffusion * (u_xx + u_yy) - r * growth

def bc_normal_derivative(model_u, problem: FisherProblem) -> Tensor:
    bc = problem.pts["bc"].detach().clone().requires_grad_(True)
    bc_u = model_u(bc)
    grad_bc = torch.autograd.grad(bc_u, bc, grad_outputs=torch.ones_like(bc_u),
                                  create_graph=True, retain_graph=True)[0]
    axis = problem.pts["bc_axis"]
    return torch.where((axis == 1).reshape(-1, 1), grad_bc[:, 1:2], grad_bc[:, 2:3])

def compute_losses(model_u, model_r, problem: FisherProblem
                   ) -> Dict[str, Tensor]:
    res = pde_residual(model_u, model_r, problem)
    obs_pred = model_u(problem.pts["obs"])
    ic_pred = model_u(problem.pts["ic"])
    nd = bc_normal_derivative(model_u, problem)
    return {
        "pde": torch.mean(res.square()),
        "obs": F.mse_loss(obs_pred, problem.pts["obs_u"]),
        "ic": F.mse_loss(ic_pred, problem.pts["ic_u"]),
        "bc": torch.mean(nd.square()),
    }

@torch.no_grad()
def relative_l2(pred: Tensor, exact: Tensor) -> float:
    return float(torch.linalg.vector_norm(pred - exact)
                 / (torch.linalg.vector_norm(exact) + 1e-30))

@torch.no_grad()
def full_metrics(model_u, model_r, problem: FisherProblem) -> Dict[str, float]:
    model_u.eval(); model_r.eval()
    r_pred = model_r(problem.eval_xy)
    u_pred = model_u(problem.state_eval_txy)
    out = {
        "reaction_rel_l2": relative_l2(r_pred, problem.r_true_eval),
        "state_final_rel_l2": relative_l2(u_pred, problem.state_true_eval),
        "reaction_mse": float(torch.mean((r_pred - problem.r_true_eval) ** 2)),
        "r_std": float(r_pred.std()),                # collapse watch (r -> const)
    }
    model_u.train(); model_r.train()
    return out

@torch.no_grad()
def _fields(model_u, model_r, problem):
    model_u.eval(); model_r.eval()
    n = problem.eval_n
    r_pred = model_r(problem.eval_xy).reshape(n, n).cpu().numpy()
    r_true = problem.r_true_eval.reshape(n, n).cpu().numpy()
    ny, nx = problem.state_shape
    u_pred = model_u(problem.state_eval_txy).reshape(ny, nx).cpu().numpy()
    u_true = problem.state_true_eval.reshape(ny, nx).cpu().numpy()
    model_u.train(); model_r.train()
    return r_pred, r_true, u_pred, u_true

def plot_progress(model_u, model_r, problem, logs, config, epoch, group_names,
                  tag, save_path=None, show=False):
    r_pred, r_true, u_pred, u_true = _fields(model_u, model_r, problem)
    ep = logs["epoch"]
    vmin = min(r_pred.min(), r_true.min()); vmax = max(r_pred.max(), r_true.max())

    fig, axes = plt.subplots(3, 4, figsize=(21, 14))
    fig.suptitle(f"{tag} | epoch {epoch} | L2_r={logs['reaction_rel_l2'][-1]:.3e}  "
                 f"L2_u={logs['state_final_rel_l2'][-1]:.3e} | "
                 f"r_std={logs['r_std'][-1]:.2e}",
                 fontsize=14, fontweight="bold")

    # row 0 : reaction coefficient
    im = axes[0, 0].imshow(r_pred, origin="lower", extent=[0,1,0,1], vmin=vmin, vmax=vmax)
    plt.colorbar(im, ax=axes[0, 0]); axes[0, 0].set_title("r predicted")
    im = axes[0, 1].imshow(r_true, origin="lower", extent=[0,1,0,1], vmin=vmin, vmax=vmax)
    plt.colorbar(im, ax=axes[0, 1]); axes[0, 1].set_title("r truth")
    d = np.abs(r_pred - r_true)
    im = axes[0, 2].imshow(d, origin="lower", extent=[0,1,0,1], cmap="hot")
    plt.colorbar(im, ax=axes[0, 2]); axes[0, 2].set_title(f"|r err| max={d.max():.2e}")
    ax = axes[0, 3]
    ax.semilogy(ep, logs["reaction_rel_l2"], label="r", color="tomato")
    ax.semilogy(ep, logs["state_final_rel_l2"], label="u(T)", color="steelblue")
    ax.axhline(1.0, color="gray", ls="--", lw=.8)
    ax.legend(fontsize=8); ax.set_xlabel("epoch"); ax.set_title("relative L2")

    # row 1 : final-time state
    im = axes[1, 0].imshow(u_pred, origin="lower", extent=[0,1,0,1])
    plt.colorbar(im, ax=axes[1, 0]); axes[1, 0].set_title("u(T) predicted")
    im = axes[1, 1].imshow(u_true, origin="lower", extent=[0,1,0,1])
    plt.colorbar(im, ax=axes[1, 1]); axes[1, 1].set_title("u(T) truth (FD)")
    d = np.abs(u_pred - u_true)
    im = axes[1, 2].imshow(d, origin="lower", extent=[0,1,0,1], cmap="hot")
    plt.colorbar(im, ax=axes[1, 2]); axes[1, 2].set_title(f"|u err| max={d.max():.2e}")
    ax = axes[1, 3]
    ax.semilogy(ep, logs["reaction_mse"], label="r MSE", color="tomato")
    ax.legend(fontsize=8); ax.set_xlabel("epoch")
    ax.set_title(f"reaction MSE  (total {logs['train_time_s'][-1]:.0f}s)")

    # row 2 : optimization diagnostics
    ax = axes[2, 0]
    for key, lab in [("loss_pde","PDE"),("loss_ic","IC"),("loss_bc","BC"),("loss_obs","obs")]:
        ax.semilogy(ep, logs[key], label=lab)
    ax.legend(fontsize=8); ax.set_xlabel("epoch"); ax.set_title("individual losses")

    ax = axes[2, 1]
    if logs["group_grad_norm"] and logs["group_grad_norm"][0]:
        for gi, gname in enumerate(group_names):
            ax.semilogy(ep, [v[gi] for v in logs["group_grad_norm"]], label=gname)
        ax.legend(fontsize=8)
    ax.set_xlabel("epoch"); ax.set_title("raw gradient norm per group (u-params)")

    ax = axes[2, 2]
    if logs["group_update_norm"] and logs["group_update_norm"][0]:
        w = np.array(logs["group_update_norm"])
        w = w / (w.sum(axis=1, keepdims=True) + 1e-30)
        for gi, gname in enumerate(group_names):
            ax.plot(ep, w[:, gi], label=gname)
        ax.set_ylim(0, 1); ax.legend(fontsize=8)
    ax.set_xlabel("epoch"); ax.set_title("MultiAdam implied weight")

    ax = axes[2, 3]
    ax.semilogy(ep, logs["r_std"], label="std(r)")
    ax.legend(fontsize=8); ax.set_xlabel("epoch")
    ax.set_title("collapse watch (std -> 0 = constant field)")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.show() if show else plt.close(fig)

GROUP_SPECS = {"3group": ["PDE", "IC+BC", "obs"],
               "4group": ["PDE", "IC", "BC", "obs"]}

def _fresh_logs() -> Dict[str, list]:
    return {k: [] for k in
            ("epoch", "loss_total", "loss_pde", "loss_ic", "loss_bc", "loss_obs",
             "reaction_rel_l2", "state_final_rel_l2", "reaction_mse", "r_std",
             "group_grad_norm", "group_update_norm", "train_time_s")}

def train(config: Config, show_plots: bool = False, resume: bool = True,
          require_gpu: bool = True):
    assert config.group_mode in GROUP_SPECS
    assert config.optimizer_u in {"multiadam", "adam"}
    group_names = GROUP_SPECS[config.group_mode]
    n_groups = len(group_names)

    config = config.apply_smoke_test()
    set_seed(config.seed)

    device = torch.device(config.device if torch.cuda.is_available()
                          or "cpu" in config.device else "cpu")
    if device.type == "cuda":
        try:
            torch.zeros(1, device=device)
        except RuntimeError as e:
            raise RuntimeError(f"cannot use {device}: {e} (check CUDA_VISIBLE_DEVICES, "
                               "set before importing torch)") from e
    if require_gpu and device.type == "cpu" and not config.smoke_test:
        raise RuntimeError("CUDA unavailable -> would run on CPU. "
                           "Pass require_gpu=False to allow it.")
    dtype = torch.float64 if config.dtype == "float64" else torch.float32
    torch.set_default_dtype(dtype)

    net_sig = (f"u{'-'.join(map(str, config.hidden_dims_u))}"
               f"_r{'-'.join(map(str, config.hidden_dims_r))}")
    tag = (f"{'smoke_' if config.smoke_test else ''}"
           f"{config.optimizer_u}_{config.group_mode}"
           f"_lru{config.lr_u:g}_lrr{config.lr_r:g}_{net_sig}")
    out_dir = Path(config.output_dir) / config.run_name / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as fp:
        json.dump({**asdict(config), "device": str(device)}, fp, indent=2, default=str)
    print(f"[{tag}] device={device} epochs={config.epochs} groups={group_names}")

    problem = FisherProblem(config, device, dtype)
    print(f"[{tag}] diffusion={problem.diffusion} t_final={problem.t_final} "
          f"obs={len(problem.pts['obs_u'])} r_true range "
          f"[{problem.r_true_eval.min():.3f},{problem.r_true_eval.max():.3f}]")

    model_u = StateMLP(config.hidden_dims_u, problem.t_final).to(device=device, dtype=dtype)
    model_r = ReactionMLP(config.hidden_dims_r, config.reaction_floor,
                          config.initial_reaction).to(device=device, dtype=dtype)
    params_u, params_r = list(model_u.parameters()), list(model_r.parameters())

    if config.optimizer_u == "multiadam":
        opt_u = MultiAdam(params_u, n_groups=n_groups, lr=config.lr_u,
                          betas=config.betas, eps=config.eps)
    else:
        opt_u = torch.optim.Adam(params_u, lr=config.lr_u)
    opt_r = torch.optim.Adam(params_r, lr=config.lr_r)

    w_pde, w_ic = config.weight_pde, config.weight_ic
    w_bc, w_obs = config.weight_bc, config.weight_obs

    logs = _fresh_logs()
    best = {"reaction_rel_l2": float("inf"), "epoch": -1}
    elapsed, start_epoch = 0.0, 0

    cfg_sig = {"hidden_dims_u": list(config.hidden_dims_u),
               "hidden_dims_r": list(config.hidden_dims_r),
               "n_pde": config.n_pde, "n_ic": config.n_ic, "n_bc": config.n_bc,
               "group_mode": config.group_mode, "optimizer_u": config.optimizer_u,
               "lr_u": config.lr_u, "lr_r": config.lr_r, "seed": config.seed,
               "data_path": config.data_path}

    ckpt_path = out_dir / "checkpoint.pth"
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        if ck.get("cfg_sig") != cfg_sig:
            print(f"[{tag}] checkpoint config mismatch -> starting fresh.")
        else:
            model_u.load_state_dict(ck["model_u"]); model_r.load_state_dict(ck["model_r"])
            opt_r.load_state_dict(ck["opt_r"])
            opt_u.load(ck["opt_u"]) if config.optimizer_u == "multiadam" \
                else opt_u.load_state_dict(ck["opt_u"])
            logs, elapsed, best = ck["logs"], ck["elapsed"], ck["best"]
            start_epoch = ck["epoch"] + 1
            if start_epoch >= config.epochs:
                print(f"[{tag}] already finished."); return logs, model_u, model_r, problem
            print(f"[{tag}] resuming from epoch {start_epoch}")

    pbar = trange(start_epoch, config.epochs, desc=tag)
    for epoch in pbar:
        t0 = time.perf_counter()                        # ---- timed region ----

        L = compute_losses(model_u, model_r, problem)
        if config.group_mode == "3group":
            group_losses = [w_pde * L["pde"],
                            w_ic * L["ic"] + w_bc * L["bc"],
                            w_obs * L["obs"]]
        else:
            group_losses = [w_pde * L["pde"], w_ic * L["ic"],
                            w_bc * L["bc"], w_obs * L["obs"]]
        loss_total = sum(group_losses)

        # 1) all gradients before modifying any parameter
        grads_r = torch.autograd.grad(w_pde * L["pde"], params_r,
                                      retain_graph=True, allow_unused=True)
        grads_u = (opt_u.compute_grads(group_losses)
                   if config.optimizer_u == "multiadam"
                   else torch.autograd.grad(loss_total, params_u,
                                            retain_graph=True, allow_unused=True))

        # 2) apply both optimizers
        opt_r.zero_grad(set_to_none=False)
        for p, g in zip(params_r, grads_r):
            p.grad = g.clone() if g is not None else torch.zeros_like(p)
        opt_r.step()

        if config.optimizer_u == "multiadam":
            opt_u.apply_grads(grads_u)
        else:
            opt_u.zero_grad(set_to_none=False)
            for p, g in zip(params_u, grads_u):
                p.grad = g.clone() if g is not None else torch.zeros_like(p)
            opt_u.step()

        elapsed += time.perf_counter() - t0             # ---- end timed region ----

        if epoch % config.log_every == 0 or epoch == config.epochs - 1:
            m = full_metrics(model_u, model_r, problem)
            logs["epoch"].append(epoch)
            logs["loss_total"].append(float(loss_total))
            logs["loss_pde"].append(float(L["pde"]))
            logs["loss_ic"].append(float(L["ic"]))
            logs["loss_bc"].append(float(L["bc"]))
            logs["loss_obs"].append(float(L["obs"]))
            for k in ("reaction_rel_l2", "state_final_rel_l2", "reaction_mse", "r_std"):
                logs[k].append(m[k])
            if config.optimizer_u == "multiadam":
                gn, un = opt_u.group_norms()
                logs["group_grad_norm"].append(gn)
                logs["group_update_norm"].append(un)
            else:
                logs["group_grad_norm"].append([])
                logs["group_update_norm"].append([])
            logs["train_time_s"].append(elapsed)

            if not (np.isfinite(m["reaction_rel_l2"]) and np.isfinite(float(loss_total))):
                print(f"\n[{tag}] non-finite at epoch {epoch}; aborting."); break

            if m["reaction_rel_l2"] < best["reaction_rel_l2"]:
                best = {"reaction_rel_l2": m["reaction_rel_l2"],
                        "state_final_rel_l2": m["state_final_rel_l2"], "epoch": epoch}
                torch.save({"epoch": epoch, "model_u": model_u.state_dict(),
                            "model_r": model_r.state_dict(), "metrics": m},
                           out_dir / "best_checkpoint.pth")

        if epoch % config.print_every == 0 or epoch == config.epochs - 1:
            pbar.set_postfix(loss=f"{float(loss_total):.2e}",
                             L2_r=f"{logs['reaction_rel_l2'][-1]:.2e}",
                             L2_u=f"{logs['state_final_rel_l2'][-1]:.2e}",
                             t=f"{elapsed:.0f}s")

        if config.plot_every > 0 and epoch > 0 and epoch % config.plot_every == 0:
            plot_progress(model_u, model_r, problem, logs, config, epoch,
                          group_names, tag,
                          save_path=out_dir / f"progress_{epoch}.png", show=show_plots)

        if config.checkpoint_every > 0 and epoch > 0 \
                and epoch % config.checkpoint_every == 0:
            torch.save({"epoch": epoch, "model_u": model_u.state_dict(),
                        "model_r": model_r.state_dict(),
                        "opt_u": opt_u.state() if config.optimizer_u == "multiadam"
                                 else opt_u.state_dict(),
                        "opt_r": opt_r.state_dict(), "logs": logs,
                        "elapsed": elapsed, "best": best, "cfg_sig": cfg_sig}, ckpt_path)

    plot_progress(model_u, model_r, problem, logs, config, logs["epoch"][-1],
                  group_names, tag, save_path=out_dir / "progress_final.png", show=show_plots)
    with (out_dir / "logs.json").open("w", encoding="utf-8") as fp:
        json.dump(logs, fp, indent=2)
    n_run = logs["epoch"][-1] + 1
    summary = {"tag": tag,
               "final": {k: logs[k][-1] for k in
                         ("reaction_rel_l2", "state_final_rel_l2", "reaction_mse", "r_std")},
               "best": best, "total_train_time_s": elapsed,
               "epochs_run": n_run, "sec_per_epoch": elapsed / max(1, n_run)}
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    print(f"[{tag}] final L2_r={logs['reaction_rel_l2'][-1]:.4e} "
          f"L2_u={logs['state_final_rel_l2'][-1]:.4e} | "
          f"best L2_r={best['reaction_rel_l2']:.4e} @{best['epoch']} | "
          f"{elapsed:.1f}s ({summary['sec_per_epoch']*1e3:.2f} ms/ep)")
    return logs, model_u, model_r, problem
