# Native benchmark definitions. Training entry points are excluded.
import warnings

from dataclasses import dataclass

from typing import Callable, Dict, List, Optional, Tuple

import copy

import math

import random

import time

import matplotlib.pyplot as plt

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

try:
    from tqdm.auto import trange
except ImportError:
    def trange(*args, **kwargs):
        for key in ("desc", "leave", "unit", "disable"):
            kwargs.pop(key, None)
        return range(*args, **kwargs)

try:
    from IPython.display import display
    _HAS_IPYTHON = True
except ImportError:
    _HAS_IPYTHON = False

Tensor = torch.Tensor

DEVICE = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")

@dataclass
class Config:
    seed: int = 42
    nx: int = 65
    ny: int = 65
    t_final: float = 1.0
    dt: float = 2.0e-3
    n_saved_times: int = 101
    diffusion: float = 1.0e-2
    reaction_floor: float = 0.5

    n_basis: int = 8                   # per side; q = n_basis^2
    rbf_width_scale: float = 1.35

    hidden_dims_u: Tuple[int, ...] = (3, 64, 64, 64, 64, 1)   # (t, x, y) -> u
    lr_u: float = 1.0e-3

    n_pde: int = 4096
    n_ic: int = 1024
    n_bc: int = 1024
    n_obs: int = 1200
    obs_noise: float = 0.01

    weight_pde: float = 1.0
    weight_obs: float = 1.0
    weight_ic: float = 1.0
    weight_bc: float = 1.0

    ridge: float = 1.0e-5
    log_every: int = 25
    grad_clip_u: Optional[float] = None
    grad_clip_source: Optional[float] = None

    dtype: str = "float32"

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def initial_condition(x: Tensor, y: Tensor) -> Tensor:
    return (0.035
            + 0.26 * torch.exp(-((x - 0.24) ** 2 + (y - 0.30) ** 2) / 0.018)
            + 0.10 * torch.exp(-((x - 0.72) ** 2 + (y - 0.75) ** 2) / 0.028))

class PositivePartitionRBF2D(nn.Module):
    """Nonnegative partition-of-unity Gaussian RBF basis: phi_l >= 0, sum_l phi_l = 1.

    Because it is a partition of unity, r = r_floor + Phi c satisfies r >= r_floor whenever
    c >= 0 -- positivity of the reaction rate is structural, not enforced.
    """

    def __init__(self, n_x: int = 8, n_y: int = 8, width_scale: float = 1.35):
        super().__init__()
        gx = torch.linspace(0.0, 1.0, n_x)
        gy = torch.linspace(0.0, 1.0, n_y)
        xx, yy = torch.meshgrid(gx, gy, indexing="xy")
        self.register_buffer("centers", torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1))
        self.sigma_x = width_scale / (n_x - 1)
        self.sigma_y = width_scale / (n_y - 1)
        self.n_x, self.n_y = n_x, n_y

    @property
    def output_dim(self) -> int:
        return self.n_x * self.n_y

    def forward(self, xy: Tensor) -> Tensor:
        centers = self.centers.to(device=xy.device, dtype=xy.dtype)
        dx = xy[:, 0:1] - centers[:, 0].reshape(1, -1)
        dy = xy[:, 1:2] - centers[:, 1].reshape(1, -1)
        raw = torch.exp(-0.5 * ((dx / self.sigma_x).square() + (dy / self.sigma_y).square()))
        return raw / raw.sum(dim=1, keepdim=True).clamp_min(1.0e-12)

def make_truth_coefficients(basis: PositivePartitionRBF2D) -> Tensor:
    c = basis.centers.detach().cpu().numpy()
    x, y = c[:, 0], c[:, 1]
    coeff = (0.55
             + 2.2 * np.exp(-((x - 0.30) ** 2 + (y - 0.34) ** 2) / 0.030)
             + 1.7 * np.exp(-((x - 0.73) ** 2 + (y - 0.67) ** 2) / 0.045)
             + 0.8 * np.exp(-((x - 0.55) ** 2 + (y - 0.24) ** 2) / 0.020))
    return torch.tensor(coeff, dtype=torch.get_default_dtype()).reshape(-1, 1)

class MLP(nn.Module):
    def __init__(self, hidden_dims: Tuple[int, ...]):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(hidden_dims[i], hidden_dims[i + 1]) for i in range(len(hidden_dims) - 1)
        )
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.act = nn.Tanh()

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
        return self.layers[-1](x)

def derivative(y: Tensor, x: Tensor) -> Tensor:
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                               create_graph=True, retain_graph=True)[0]

def state_design(model_u: nn.Module, feature_map: nn.Module, config: Config,
                 txy: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Return (u, base, A) where the PDE residual is  base - A c.

        base = u_t - D lap u - r_floor u(1-u),
        A_il = phi_l * u (1 - u),

    so that u_t - D lap u - (r_floor + Phi c) u(1-u) = base - A c.  Linear in c.
    """
    u = model_u(txy)
    grad_u = derivative(u, txy)
    u_t = grad_u[:, 0:1]
    u_xx = derivative(grad_u[:, 1:2], txy)[:, 1:2]
    u_yy = derivative(grad_u[:, 2:3], txy)[:, 2:3]
    reaction_shape = u * (1.0 - u)
    base = u_t - config.diffusion * (u_xx + u_yy) - config.reaction_floor * reaction_shape
    phi = feature_map(txy[:, 1:3])
    return u, base, phi * reaction_shape

def _neumann_laplacian_1d(n: int, h: float):
    from scipy import sparse
    main = -2.0 * np.ones(n)
    off = np.ones(n - 1)
    lap = sparse.diags([off, main, off], [-1, 0, 1], format="lil")
    lap[0, 1] = 2.0                      # Neumann (mirror)
    lap[-1, -2] = 2.0
    return (lap / h**2).tocsr()

def make_problem_data(config: Config, device: torch.device) -> Dict[str, Tensor]:
    from scipy import sparse
    from scipy.sparse.linalg import factorized

    dtype = torch.float64 if config.dtype == "float64" else torch.float32
    nx, ny = config.nx, config.ny
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    xy = np.column_stack([xx.reshape(-1), yy.reshape(-1)])

    basis = PositivePartitionRBF2D(config.n_basis, config.n_basis, config.rbf_width_scale)
    c_true = make_truth_coefficients(basis)
    with torch.no_grad():
        phi = basis(torch.tensor(xy, dtype=torch.float64))
        r_true = (config.reaction_floor + (phi @ c_true.double()).reshape(-1)).numpy()

    dx, dy = x[1] - x[0], y[1] - y[0]
    lx = _neumann_laplacian_1d(nx, dx)
    ly = _neumann_laplacian_1d(ny, dy)
    lap = sparse.kron(sparse.eye(ny), lx) + sparse.kron(ly, sparse.eye(nx))
    identity = sparse.eye(nx * ny, format="csc")
    implicit = (identity - config.dt * config.diffusion * lap).tocsc()
    solve = factorized(implicit)

    n_steps = int(round(config.t_final / config.dt))
    save_steps = np.linspace(0, n_steps, config.n_saved_times, dtype=int)
    u = initial_condition(torch.tensor(xx), torch.tensor(yy)).reshape(-1).numpy().astype(np.float64)
    snapshots = np.empty((config.n_saved_times, ny * nx))
    snapshots[0] = u
    nxt = 1
    for step in range(1, n_steps + 1):
        u = solve(u + config.dt * r_true * u * (1.0 - u))
        if nxt < config.n_saved_times and step == save_steps[nxt]:
            snapshots[nxt] = u
            nxt += 1
    times = save_steps.astype(np.float64) * config.dt

    # Space-time grid tensors.
    T, X, Y = np.meshgrid(times, x, y, indexing="ij")
    all_txy = torch.tensor(np.stack([T.reshape(-1), X.reshape(-1), Y.reshape(-1)], axis=1),
                           dtype=dtype, device=device)
    u_all = torch.tensor(snapshots.reshape(-1, 1), dtype=dtype, device=device)

    return {
        "all_txy": all_txy,
        "u_exact_all": u_all,
        "times": torch.tensor(times, dtype=dtype, device=device),
        "xy_grid": torch.tensor(xy, dtype=dtype, device=device),
        "r_exact_xy": torch.tensor(r_true.reshape(-1, 1), dtype=dtype, device=device),
        "c_true": c_true.to(device=device, dtype=dtype),
        "grid_shape": (ny, nx),
        "nt": config.n_saved_times,
    }

def _subsample(pool: Tensor, size: int, generator: torch.Generator) -> Tensor:
    if size >= len(pool):
        return pool.detach().clone()
    idx = torch.randperm(len(pool), generator=generator, device=pool.device)[:size]
    return pool[idx].detach().clone()

def build_training_sets(config: Config, data: Dict[str, Tensor],
                        device: torch.device) -> Dict[str, Tensor]:
    generator = torch.Generator(device=device).manual_seed(config.seed + 101)
    all_txy = data["all_txy"]
    tail = config.nx * config.ny
    is_ic = all_txy[:, 0] == 0.0
    on_bc = ((all_txy[:, 1] == 0.0) | (all_txy[:, 1] == 1.0)
             | (all_txy[:, 2] == 0.0) | (all_txy[:, 2] == 1.0))
    interior_after_ic = (~is_ic) & (~on_bc)

    pde = _subsample(all_txy[~is_ic], config.n_pde, generator)
    ic = _subsample(all_txy[is_ic], config.n_ic, generator)
    bc = _subsample(all_txy[on_bc & (~is_ic)], config.n_bc, generator)

    obs_pool_mask = ~is_ic
    obs_idx = torch.randperm(int(obs_pool_mask.sum()), generator=generator,
                             device=device)[:config.n_obs]
    obs_xy = all_txy[obs_pool_mask][obs_idx]
    u_clean = data["u_exact_all"][obs_pool_mask][obs_idx]
    noise = config.obs_noise * u_clean.std() * torch.randn(
        u_clean.shape, generator=torch.Generator(device=device).manual_seed(config.seed + 202),
        device=device, dtype=u_clean.dtype)

    ic_u = initial_condition(ic[:, 1:2], ic[:, 2:3])
    return {
        "pde": pde,
        "ic": ic, "ic_u": ic_u,
        "bc": bc,
        "obs": obs_xy, "u_obs": u_clean + noise,
    }

def ridge_solve(design: Tensor, base: Tensor, ridge: float) -> Tensor:
    """min_c 0.5*mean(||base - A c||^2) + 0.5*ridge*||c||^2.

    A depends on theta (through u(1-u)), so the Gram factor is rebuilt every step, exactly
    as in the Darcy benchmark.
    """
    n, q = design.shape
    gram = design.T @ design / n + ridge * torch.eye(q, dtype=design.dtype, device=design.device)
    target = design.T @ base / n
    try:
        return torch.cholesky_solve(target, torch.linalg.cholesky(gram))
    except RuntimeError:
        return torch.linalg.solve(gram, target)

def reaction_from_coeff(feature_map, coeff, config, xy) -> Tensor:
    return config.reaction_floor + feature_map(xy) @ coeff

def rel_l2(pred: Tensor, true: Tensor, eps: float = 1.0e-12) -> float:
    """Discrete relative L2 error: ||pred-true||_2 / ||true||_2."""
    numerator = torch.linalg.vector_norm(pred - true)
    denominator = torch.linalg.vector_norm(true).clamp_min(eps)
    return (numerator / denominator).item()

def fresh_logs() -> Dict[str, list]:
    return {k: [] for k in [
        "epoch", "wall_time", "loss_total", "loss_pde", "loss_ic", "loss_bc", "loss_obs",
        "err_u", "err_r", "r_min", "coeff_norm", "source_optimality",
    ]}

@torch.no_grad()
def evaluate(model_u, feature_map, coeff, data, config) -> Dict[str, object]:
    model_u.eval()
    u_pred = model_u(data["all_txy"])
    r_pred = reaction_from_coeff(feature_map, coeff, config, data["xy_grid"])
    out = {
        "mse_u": torch.mean((u_pred - data["u_exact_all"]) ** 2).item(),
        "mse_r": torch.mean((r_pred - data["r_exact_xy"]) ** 2).item(),
        "err_u": rel_l2(u_pred, data['u_exact_all']),
        "err_r": rel_l2(r_pred,data["r_exact_xy"]),
        "r_min": r_pred.min().item(),
        "u_pred": u_pred,
        "r_pred": r_pred,
    }
    model_u.train()
    return out

def setup(config: Config, feature_map: nn.Module, device: torch.device):
    set_seed(config.seed)
    dtype = torch.float64 if config.dtype == "float64" else torch.float32
    torch.set_default_dtype(dtype)
    data = make_problem_data(config, device)
    train = build_training_sets(config, data, device)
    feature_map = feature_map.to(device=device, dtype=dtype).eval()
    for p in feature_map.parameters():
        p.requires_grad_(False)
    model_u = MLP(config.hidden_dims_u).to(device=device, dtype=dtype)
    return data, train, feature_map, model_u, dtype

def dictionary_reference(feature_map, data, config, ridge: float = 0.0) -> Tuple[Tensor, float]:
    """Best coefficients for r and the error floor.  ~0 here since the truth is in span."""
    with torch.no_grad():
        Phi = feature_map(data["xy_grid"])
        target = data["r_exact_xy"] - config.reaction_floor
        gram = Phi.T @ Phi / Phi.shape[0] + ridge * torch.eye(
            Phi.shape[1], dtype=Phi.dtype, device=Phi.device)
        c_ref = torch.linalg.solve(gram, Phi.T @ target / Phi.shape[0])
        r_hat = config.reaction_floor + Phi @ c_ref
        floor = (torch.linalg.vector_norm(r_hat - data["r_exact_xy"])
                 / torch.linalg.vector_norm(data["r_exact_xy"])).item()
    return c_ref, floor

class LiveMonitor:
    def __init__(self, panels=None, show_field=True, figsize=None, enabled=True):
        self.panels = panels or [
            ("err_r", "reaction relative $L^2$", True),
            ("err_u", "state relative $L^2$", True),
            ("loss_obs", "observation loss", True),
        ]
        self.show_field = show_field
        self.enabled = bool(enabled) and _HAS_IPYTHON
        self.n = len(self.panels) + (2 if show_field else 0)
        self.figsize = figsize or (4.0 * self.n, 3.4)
        self.fig = None
        self.handle = None

    def _ensure_figure(self):
        if self.fig is None:
            self.fig, axes = plt.subplots(1, self.n, figsize=self.figsize)
            self.axes = np.atleast_1d(axes)
            plt.close(self.fig)

    def update(self, logs, xkey="epoch", coeff=None, feature_map=None,
               data=None, config=None, title=None):
        if not self.enabled or not logs.get(xkey):
            return
        self._ensure_figure()
        xs = logs[xkey]
        for ax, (key, name, logscale) in zip(self.axes, self.panels):
            ax.clear()
            ys = logs.get(key, [])
            if ys:
                (ax.semilogy if logscale else ax.plot)(xs[: len(ys)], ys)
            ax.set_title(name, fontsize=10)
            ax.set_xlabel(xkey)
            ax.grid(True, which="both", alpha=0.25)

        if self.show_field and coeff is not None:
            shape = data["grid_shape"]
            with torch.no_grad():
                r_pred = reaction_from_coeff(feature_map, coeff, config,
                                             data["xy_grid"]).reshape(shape).cpu().numpy()
            r_true = data["r_exact_xy"].reshape(shape).cpu().numpy()
            for ax, (field, name) in zip(self.axes[-2:],
                                         [(r_true, "true $r$"), (r_pred, "recovered $r$")]):
                ax.clear()
                ax.pcolormesh(field, vmin=r_true.min(), vmax=r_true.max())
                ax.set_title(name, fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

        if title:
            self.fig.suptitle(title, fontsize=11)
        self.fig.tight_layout()
        if self.handle is None:
            self.handle = display(self.fig, display_id=True)
        else:
            self.handle.update(self.fig)

@dataclass
class BPNConfig:
    warmup_epochs: int = 5000
    finetune_epochs: int = 64
    outer_iters: int = 5000
    lr_c: float = 5.0e-2
    outer_optimizer: str = "adam"

    linear_solver: str = "broyden"
    broyden_iters: int = 16
    broyden_rank: int = 16
    broyden_step: float = 1.0
    broyden_tol: float = 1.0e-6
    neumann_terms: int = 16
    neumann_alpha: float = 1.0e-2

    inner_tikhonov: float = 0.0
    damping: float = 1.0e-2
    alpha_c: float = 1.0e-5
    clip_hypergrad: Optional[float] = 1.0e2
    c_init_const: float = 1.0
    polish_iters: int = 0

    log_every: int = 1
    print_every: int = 25

def flatten(tensors) -> Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])

def broyden_solve(matvec: Callable[[Tensor], Tensor], rhs: Tensor, max_iter: int = 16,
                  rank: int = 16, step: float = 1.0, tol: float = 1.0e-6) -> Dict[str, object]:
    z = torch.zeros_like(rhs)
    g = matvec(z) - rhs
    Hr = matvec(rhs)
    denominator = torch.dot(rhs, Hr)
    gamma = (torch.dot(rhs, rhs) / denominator).item() if denominator.abs() > 1e-30 else 1.0
    if not (gamma > 0.0) or not math.isfinite(gamma):
        scale = torch.linalg.vector_norm(Hr).item() / (torch.linalg.vector_norm(rhs).item() + 1e-30)
        gamma = 1.0 / (scale + 1e-30)

    us: List[Tensor] = []
    vs: List[Tensor] = []
    residuals = [torch.linalg.vector_norm(g).item()]
    rhs_norm = torch.linalg.vector_norm(rhs).item() + 1e-30

    def apply_B(vec: Tensor) -> Tensor:
        out = gamma * vec
        for u, v in zip(us, vs):
            out = out + u * torch.dot(v, vec)
        return out

    def apply_BT(vec: Tensor) -> Tensor:
        out = gamma * vec
        for u, v in zip(us, vs):
            out = out + v * torch.dot(u, vec)
        return out

    for _ in range(max_iter):
        if residuals[-1] / rhs_norm < tol:
            break
        z_new = z - step * apply_B(g)
        g_new = matvec(z_new) - rhs
        dz, dg = z_new - z, g_new - g
        Bdg = apply_B(dg)
        denom = torch.dot(dz, Bdg)
        if torch.isfinite(denom) and denom.abs() > 1e-30:
            us.append((dz - Bdg) / denom)
            vs.append(apply_BT(dz))
            if len(us) > rank:
                us.pop(0)
                vs.pop(0)
        z, g = z_new, g_new
        residuals.append(torch.linalg.vector_norm(g).item())

    return {"z": z, "residuals": residuals, "iters": len(residuals) - 1, "gamma": gamma}

def neumann_solve(matvec, rhs, terms: int = 16, alpha: float = 1.0e-2) -> Dict[str, object]:
    v = rhs.clone()
    z = alpha * rhs.clone()
    for _ in range(terms):
        v = v - alpha * matvec(v)
        z = z + alpha * v
    return {"z": z, "residuals": [torch.linalg.vector_norm(matvec(z) - rhs).item()],
            "iters": terms}

def identity_solve(matvec, rhs, **_) -> Dict[str, object]:
    return {"z": rhs.clone(),
            "residuals": [torch.linalg.vector_norm(matvec(rhs) - rhs).item()], "iters": 0}

def exact_solve(matvec, rhs) -> Dict[str, object]:
    columns = []
    basis = torch.zeros_like(rhs)
    for i in range(rhs.numel()):
        basis.zero_()
        basis[i] = 1.0
        columns.append(matvec(basis).clone())
    hessian = torch.stack(columns, dim=1)
    z = torch.linalg.solve(hessian, rhs.unsqueeze(1)).squeeze(1)
    return {"z": z, "hessian": hessian, "residuals": [0.0], "iters": 1}

def _neumann_bc_residual(model_u: nn.Module, bc_txy: Tensor) -> Tensor:
    """Return the zero-flux boundary residual ∂u/∂n on the square boundary."""
    points = bc_txy.detach().clone().requires_grad_(True)
    u = model_u(points)
    grad_u = derivative(u, points)

    x = points[:, 1:2]
    y = points[:, 2:3]

    on_x_boundary = torch.isclose(x, torch.zeros_like(x)) | torch.isclose(
        x, torch.ones_like(x)
    )
    on_y_boundary = torch.isclose(y, torch.zeros_like(y)) | torch.isclose(
        y, torch.ones_like(y)
    )

    residual_x = torch.where(
        on_x_boundary,
        grad_u[:, 1:2],
        torch.zeros_like(u),
    )
    residual_y = torch.where(
        on_y_boundary,
        grad_u[:, 2:3],
        torch.zeros_like(u),
    )
    return residual_x + residual_y

def inner_objective(model_u, train, feature_map, coeff, config: Config,
                    tikhonov: float = 0.0) -> Tuple[Tensor, Dict[str, Tensor]]:
    """E(theta, c) = PDE residual + IC + BC + (mu/2)||theta||^2.  Observation loss is outer."""
    pde_txy = train["pde"].detach().clone().requires_grad_(True)
    _, base, design = state_design(model_u, feature_map, config, pde_txy)
    loss_pde = 0.5 * torch.mean((base - design @ coeff) ** 2)
    loss_ic = 0.5 * torch.mean((model_u(train["ic"]) - train["ic_u"]) ** 2)
    loss_bc = 0.5 * torch.mean(_neumann_bc_residual(model_u, train["bc"]) ** 2)
    total = (config.weight_pde * loss_pde + config.weight_ic * loss_ic
             + config.weight_bc * loss_bc)
    if tikhonov > 0.0:
        total = total + 0.5 * tikhonov * sum(
            (p**2).sum() for p in model_u.parameters() if p.requires_grad)
    return total, {"pde": loss_pde, "ic": loss_ic, "bc": loss_bc}

def outer_objective(model_u, train, coeff, config: Config,
                    alpha_c: float) -> Tuple[Tensor, Tensor]:
    loss_obs = 0.5 * torch.mean((model_u(train["obs"]) - train["u_obs"]) ** 2)
    return config.weight_obs * loss_obs + 0.5 * alpha_c * torch.sum(coeff**2), loss_obs

def hypergradient(model_u, train, feature_map, coeff, config: Config, bpn: BPNConfig,
                  solver: Optional[str] = None,
                  return_diagnostics: bool = False) -> Tuple[Tensor, Dict[str, object]]:
    solver = solver or bpn.linear_solver
    params = [p for p in model_u.parameters() if p.requires_grad]
    coeff = coeff.detach().clone().requires_grad_(True)

    obj_outer, _ = outer_objective(model_u, train, coeff, config, bpn.alpha_c)
    grad_theta_J = flatten(torch.autograd.grad(obj_outer, params))

    energy, _ = inner_objective(model_u, train, feature_map, coeff, config, bpn.inner_tikhonov)
    grad_theta_E = flatten(torch.autograd.grad(energy, params, create_graph=True))

    def matvec(vector: Tensor) -> Tensor:
        hv = torch.autograd.grad(grad_theta_E, params, grad_outputs=vector, retain_graph=True)
        return flatten(hv) + bpn.damping * vector

    if solver == "broyden":
        info = broyden_solve(matvec, grad_theta_J, bpn.broyden_iters, bpn.broyden_rank,
                             bpn.broyden_step, bpn.broyden_tol)
    elif solver == "neumann":
        info = neumann_solve(matvec, grad_theta_J, bpn.neumann_terms, bpn.neumann_alpha)
    elif solver == "identity":
        info = identity_solve(matvec, grad_theta_J)
    elif solver == "exact":
        info = exact_solve(matvec, grad_theta_J)
    else:
        raise ValueError(f"unknown linear_solver: {solver}")
    z = info["z"].detach()

    mt_z = torch.autograd.grad(torch.dot(grad_theta_E, z), coeff)[0]
    hyper = bpn.alpha_c * coeff.detach() - mt_z.detach()

    raw_norm = torch.linalg.vector_norm(hyper).item()
    if bpn.clip_hypergrad is not None and raw_norm > bpn.clip_hypergrad:
        hyper = hyper * (bpn.clip_hypergrad / raw_norm)

    diagnostics: Dict[str, object] = {
        "solver": solver,
        "linear_residuals": info["residuals"],
        "linear_iters": info["iters"],
        "grad_theta_J_norm": torch.linalg.vector_norm(grad_theta_J).item(),
        "z_norm": torch.linalg.vector_norm(z).item(),
        "raw_hypergrad_norm": raw_norm,
        "gamma": info.get("gamma", float("nan")),
    }
    if return_diagnostics and "hessian" in info:
        diagnostics["hessian"] = info["hessian"]
    return hyper.reshape(-1, 1), diagnostics

def train_inner(model_u, optimizer_u, train, feature_map, coeff, config: Config,
                epochs: int, tikhonov: float = 0.0,
                desc: Optional[str] = None, polish_iters: int = 0) -> Dict[str, float]:
    coeff_const = coeff.detach()
    last: Dict[str, float] = {}
    loop = trange(epochs, desc=desc, unit="ep", leave=False) if desc else range(epochs)
    for _ in loop:
        optimizer_u.zero_grad(set_to_none=True)
        energy, parts = inner_objective(model_u, train, feature_map, coeff_const,
                                        config, tikhonov)
        energy.backward()
        if config.grad_clip_u is not None:
            torch.nn.utils.clip_grad_norm_(model_u.parameters(), config.grad_clip_u)
        optimizer_u.step()
        last = {"energy": energy.item(), "pde": parts["pde"].item(),
                "ic": parts["ic"].item(), "bc": parts["bc"].item()}

    if polish_iters > 0:
        params = [p for p in model_u.parameters() if p.requires_grad]
        lbfgs = torch.optim.LBFGS(params, max_iter=polish_iters, history_size=50,
                                  tolerance_grad=1e-12, tolerance_change=1e-14,
                                  line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            e, _ = inner_objective(model_u, train, feature_map, coeff_const, config, tikhonov)
            e.backward()
            return e

        lbfgs.step(closure)
        energy, parts = inner_objective(model_u, train, feature_map, coeff_const,
                                        config, tikhonov)
        last = {"energy": energy.item(), "pde": parts["pde"].item(),
                "ic": parts["ic"].item(), "bc": parts["bc"].item()}
    return last

def train_bpn(config: Config, bpn: BPNConfig, feature_map: nn.Module,
              device: Optional[torch.device] = None, verbose: bool = True,
              monitor: Optional[LiveMonitor] = None, plot_every: int = 10):
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data, train, feature_map, model_u, dtype = setup(config, feature_map, device)

    optimizer_u = torch.optim.Adam(model_u.parameters(), lr=config.lr_u)
    coeff0 = bpn.c_init_const * torch.ones(feature_map.output_dim, 1, device=device, dtype=dtype)
    coeff_param = nn.Parameter(coeff0)
    optimizer_c = (torch.optim.Adam([coeff_param], lr=bpn.lr_c)
                   if bpn.outer_optimizer == "adam"
                   else torch.optim.SGD([coeff_param], lr=bpn.lr_c))

    logs = fresh_logs()
    for key in ("outer_iter", "hypergrad_norm", "linear_residual", "inner_grad_norm",
                "broyden_gamma", "coeff_vec"):
        logs[key] = []

    start = time.time()
    train_inner(model_u, optimizer_u, train, feature_map, coeff_param, config,
                bpn.warmup_epochs, bpn.inner_tikhonov,
                desc="warmup" if verbose else None, polish_iters=bpn.polish_iters)
    inner_steps = bpn.warmup_epochs

    bar = trange(bpn.outer_iters, desc="bpn outer", unit="it", disable=not verbose)
    for outer in bar:
        hyper, diagnostics = hypergradient(model_u, train, feature_map, coeff_param,
                                           config, bpn)
        optimizer_c.zero_grad(set_to_none=True)
        coeff_param.grad = hyper.clone()
        if config.grad_clip_source is not None:
            torch.nn.utils.clip_grad_norm_([coeff_param], config.grad_clip_source)
        optimizer_c.step()

        last = train_inner(model_u, optimizer_u, train, feature_map, coeff_param, config,
                           bpn.finetune_epochs, bpn.inner_tikhonov,
                           polish_iters=bpn.polish_iters)
        inner_steps += bpn.finetune_epochs

        if outer % bpn.log_every == 0 or outer == bpn.outer_iters - 1:
            coeff_now = coeff_param.detach()
            energy_now, _ = inner_objective(model_u, train, feature_map, coeff_now,
                                            config, bpn.inner_tikhonov)
            grads_now = torch.autograd.grad(
                energy_now, [q for q in model_u.parameters() if q.requires_grad])
            inner_grad_norm = torch.linalg.vector_norm(
                torch.cat([q.reshape(-1) for q in grads_now])).item()

            pde_txy = train["pde"].detach().clone().requires_grad_(True)
            _, base, design = state_design(model_u, feature_map, config, pde_txy)
            with torch.no_grad():
                D, b = design.detach(), base.detach()
                grad_c = (D.T @ (D @ coeff_now - b) / D.shape[0] + config.ridge * coeff_now)
                obj_outer, loss_obs = outer_objective(model_u, train, coeff_now, config,
                                                      bpn.alpha_c)
                result = evaluate(model_u, feature_map, coeff_now, data, config)
            for k, v in [("epoch", inner_steps), ("outer_iter", outer),
                         ("wall_time", time.time() - start),
                         ("loss_total", last["energy"] + obj_outer.item()),
                         ("loss_pde", last["pde"]), ("loss_ic", last["ic"]),
                         ("loss_bc", last["bc"]), ("loss_obs", loss_obs.item()),
                         ("err_u", result["err_u"]), ("err_r", result["err_r"]),
                         ("r_min", result["r_min"]),
                         ("coeff_norm", torch.linalg.vector_norm(coeff_now).item()),
                         ("source_optimality", torch.linalg.vector_norm(grad_c).item()),
                         ("hypergrad_norm", diagnostics["raw_hypergrad_norm"]),
                         ("linear_residual", diagnostics["linear_residuals"][-1]),
                         ("inner_grad_norm", inner_grad_norm),
                         ("broyden_gamma", diagnostics["gamma"]),
                         ("coeff_vec", coeff_now.flatten().tolist())]:
                logs[k].append(v)

        if verbose and logs["err_r"]:
            bar.set_postfix(r_rel_l2=f"{logs['err_r'][-1]:.2e}",
                            u_rel_l2=f"{logs['err_u'][-1]:.2e}",
                            rmin=f"{logs['r_min'][-1]:.2f}",
                            dJdc=f"{logs['hypergrad_norm'][-1]:.1e}",
                            gradE=f"{logs['inner_grad_norm'][-1]:.1e}")
        if monitor is not None and outer % plot_every == 0:
            monitor.update(logs, "epoch", coeff_param.detach(), feature_map, data, config,
                           title=f"bpn -- outer {outer}")

    if monitor is not None:
        monitor.update(logs, "epoch", coeff_param.detach(), feature_map, data, config,
                       title="bpn -- done")
    return logs, model_u, coeff_param.detach(), data

CONFIG = Config(
    seed=42,
    nx=65,
    ny=65,
    t_final=1.0,
    dt=2.0e-3,
    n_saved_times=101,
    diffusion=1.0e-2,
    reaction_floor=0.5,
    n_basis=8,
    rbf_width_scale=1.35,
    hidden_dims_u=(3, 64, 64, 64, 64, 1),
    lr_u=1.0e-3,
    n_pde=4096,
    n_ic=1024,
    n_bc=1024,
    n_obs=1200,
    obs_noise=1.0e-2,
    weight_pde=1.0,
    weight_obs=1.0,
    weight_ic=1.0,
    weight_bc=1.0,
    ridge=1.0e-5,
    dtype="float32",
    log_every=100,
)

BPN = BPNConfig(
    warmup_epochs=5_000,
    finetune_epochs=50,
    outer_iters=7_900,
    outer_optimizer="adam",
    lr_c=5.0e-2,
    inner_tikhonov=0.0,
    damping=1.0e-2,
    alpha_c=1.0e-5,
    clip_hypergrad=1.0e2,
    polish_iters=0,
    c_init_const=1.0,
    broyden_iters=16,
    broyden_rank=16,
    print_every=10**9,
)

FEATURES = lambda: PositivePartitionRBF2D(8, 8, 1.35)

import json

import time

from pathlib import Path

from dataclasses import asdict, is_dataclass

import torch

def save_bpn_run(logs, model_u, coeff, data, config, bpn,
                 out_dir="runs", tag=None):
    """train_bpn 결과 저장. tag 없으면 타임스탬프로 폴더 생성."""
    tag = tag or time.strftime("bpn_%Y%m%d_%H%M%S")
    out = Path(out_dir) / tag
    out.mkdir(parents=True, exist_ok=True)

    # 1) 모델 가중치
    torch.save(model_u.state_dict(), out / "model_u.pt")

    # 2) 계수 / 데이터 / 로그 (텐서 포함 가능 → torch.save)
    torch.save({
        "coeff": coeff.detach().cpu(),
        "data": data,
        "logs": logs,
    }, out / "bundle.pt")

    # 3) 재현용 설정 (dataclass면 dict로)
    cfg = asdict(config) if is_dataclass(config) else vars(config)
    bpncfg = asdict(bpn) if is_dataclass(bpn) else vars(bpn)
    with open(out / "config.json", "w") as f:
        json.dump({"config": cfg, "bpn": bpncfg}, f, indent=2, default=str)

    # 4) 로그만 따로 JSON으로 (그래프/엑셀에서 바로 보기 편하게)
    #    coeff_vec 같은 중첩 리스트도 그대로 들어감
    try:
        with open(out / "logs.json", "w") as f:
            json.dump(logs, f, default=str)
    except TypeError:
        pass  # 텐서가 섞여 있으면 bundle.pt 쪽에 이미 저장됨

    print(f"saved -> {out.resolve()}")
    return out

def load_bpn_run(run_dir, model_u, map_location="cpu"):
    """저장한 run 복원. model_u는 같은 구조로 미리 만들어서 넘겨줘야 함."""
    run = Path(run_dir)
    model_u.load_state_dict(torch.load(run / "model_u.pt", map_location=map_location))
    model_u.eval()

    bundle = torch.load(run / "bundle.pt", map_location=map_location, weights_only=False)
    with open(run / "config.json") as f:
        cfgs = json.load(f)

    return {
        "logs": bundle["logs"],
        "coeff": bundle["coeff"],
        "data": bundle["data"],
        "config": cfgs["config"],
        "bpn": cfgs["bpn"],
        "model_u": model_u,
    }
