# Native benchmark definitions. Training entry points are excluded.
import warnings

from dataclasses import dataclass, asdict, field

from pathlib import Path

from typing import Callable, Dict, List, Optional, Tuple

import copy

import json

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
except ImportError:                                    # tqdm is optional
    def trange(*args, **kwargs):
        kwargs.pop("desc", None); kwargs.pop("leave", None); kwargs.pop("unit", None)
        return range(*args, **kwargs)

try:
    from IPython.display import display
    _HAS_IPYTHON = True
except ImportError:
    _HAS_IPYTHON = False

Tensor = torch.Tensor

@dataclass
class Config:
    seed: int = 42
    nt: int = 50
    nx: int = 50
    ny: int = 50
    t_final: float = 4.0 / 3.0

    hidden_dims_u: Tuple[int, ...] = (3, 20, 20, 20, 20, 1)
    lr_u: float = 1.0e-4

    n_pde: int = 2048
    n_ic: int = 512
    n_bc: int = 1024
    use_full_observation: bool = True
    n_obs: int = 1024

    weight_pde: float = 1.0
    weight_ic: float = 50.0
    weight_bc: float = 50.0
    weight_obs: float = 50.0

    ridge: float = 1.0e-6           # matched coefficient regularization reference
    log_every: int = 50
    grad_clip_u: Optional[float] = None
    grad_clip_source: Optional[float] = None

    dtype: str = "float32"
    output_dir: str = "bpn_results"

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def exact_u(t: Tensor, x: Tensor, y: Tensor) -> Tensor:
    return torch.sin(torch.pi * t) * torch.sin(torch.pi * x) * torch.sin(torch.pi * y)

def exact_f(x: Tensor, y: Tensor) -> Tensor:
    return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)

def exact_g(t: Tensor) -> Tensor:
    return torch.pi * torch.cos(torch.pi * t) + 2.0 * torch.pi**2 * torch.sin(torch.pi * t)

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

class SineTensorBasis(nn.Module):
    """phi_mn(x,y) = sin(m pi x) sin(n pi y), 1 <= m,n <= max_mode."""

    def __init__(self, max_mode: int = 5):
        super().__init__()
        modes = torch.tensor(
            [(m, n) for m in range(1, max_mode + 1) for n in range(1, max_mode + 1)],
            dtype=torch.get_default_dtype(),
        )
        self.register_buffer("modes", modes)
        self.max_mode = max_mode

    @property
    def output_dim(self) -> int:
        return self.max_mode**2

    def forward(self, xy: Tensor) -> Tensor:
        m = self.modes[:, 0].to(dtype=xy.dtype, device=xy.device)
        n = self.modes[:, 1].to(dtype=xy.dtype, device=xy.device)
        return torch.sin(torch.pi * xy[:, 0:1] * m) * torch.sin(torch.pi * xy[:, 1:2] * n)

class FixedELMFeatures(nn.Module):
    """Frozen random tanh features with a linear readout."""

    def __init__(self, width: int = 128, seed: int = 2026, input_scale: float = 1.5,
                 include_bias_feature: bool = True, boundary_envelope: bool = False):
        super().__init__()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.register_buffer("weight", input_scale * torch.randn(width, 2, generator=generator))
        self.register_buffer("bias", math.pi * (2.0 * torch.rand(width, generator=generator) - 1.0))
        self.width = width
        self.include_bias_feature = include_bias_feature
        self.boundary_envelope = boundary_envelope

    @property
    def output_dim(self) -> int:
        return self.width + int(self.include_bias_feature)

    def forward(self, xy: Tensor) -> Tensor:
        weight = self.weight.to(dtype=xy.dtype, device=xy.device)
        bias = self.bias.to(dtype=xy.dtype, device=xy.device)
        features = torch.tanh((2.0 * xy - 1.0) @ weight.T + bias) / math.sqrt(self.width)
        if self.include_bias_feature:
            features = torch.cat([torch.ones_like(features[:, :1]), features], dim=1)
        if self.boundary_envelope:
            envelope = 16.0 * xy[:, 0:1] * (1 - xy[:, 0:1]) * xy[:, 1:2] * (1 - xy[:, 1:2])
            features = envelope * features
        return features

def derivative(y: Tensor, x: Tensor) -> Tensor:
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                               create_graph=True, retain_graph=True)[0]

def state_operator(model_u: nn.Module, txy: Tensor) -> Tuple[Tensor, Tensor]:
    """Return u_theta and d_theta = u_t - u_xx - u_yy."""
    u = model_u(txy)
    grad_u = derivative(u, txy)
    u_xx = derivative(grad_u[:, 1:2], txy)[:, 1:2]
    u_yy = derivative(grad_u[:, 2:3], txy)[:, 2:3]
    return u, grad_u[:, 0:1] - u_xx - u_yy

def make_problem_data(config: Config, device: torch.device) -> Dict[str, Tensor]:
    t = torch.linspace(0.0, config.t_final, config.nt, device=device)
    x = torch.linspace(0.0, 1.0, config.nx, device=device)
    y = torch.linspace(0.0, 1.0, config.ny, device=device)
    T, X, Y = torch.meshgrid(t, x, y, indexing="ij")
    all_txy = torch.stack([T, X, Y], dim=-1).reshape(-1, 3).detach()

    ic_mask = all_txy[:, 0] == 0.0
    obs_mask = all_txy[:, 0] == config.t_final
    bc_mask = ((all_txy[:, 1] == 0.0) | (all_txy[:, 1] == 1.0)
               | (all_txy[:, 2] == 0.0) | (all_txy[:, 2] == 1.0))
    pde_mask = (~bc_mask) & (~ic_mask)

    xy_eval = torch.stack([X[0].reshape(-1), Y[0].reshape(-1)], dim=1)
    return {
        "all_txy": all_txy,
        "pde_pool": all_txy[pde_mask],
        "ic_pool": all_txy[ic_mask],
        "bc_pool": all_txy[bc_mask],
        "obs_pool": all_txy[obs_mask],
        "u_exact_all": exact_u(all_txy[:, 0], all_txy[:, 1], all_txy[:, 2]).reshape(-1, 1),
        "xy_eval": xy_eval,
        "f_exact_xy": exact_f(xy_eval[:, 0], xy_eval[:, 1]).reshape(-1, 1),
    }

def _subsample(pool: Tensor, size: int, generator: torch.Generator) -> Tensor:
    if size >= len(pool):
        return pool.detach().clone()
    idx = torch.randperm(len(pool), generator=generator, device=pool.device)[:size]
    return pool[idx].detach().clone()

def build_training_sets(config: Config, data: Dict[str, Tensor], device: torch.device) -> Dict[str, Tensor]:
    generator = torch.Generator(device=device).manual_seed(config.seed + 101)
    obs = (data["obs_pool"].detach().clone() if config.use_full_observation
           else _subsample(data["obs_pool"], config.n_obs, generator))
    return {
        "pde": _subsample(data["pde_pool"], config.n_pde, generator),
        "ic": _subsample(data["ic_pool"], config.n_ic, generator),
        "bc": _subsample(data["bc_pool"], config.n_bc, generator),
        "obs": obs,
        "u_obs": exact_u(obs[:, 0], obs[:, 1], obs[:, 2]).reshape(-1, 1),
    }

def source_design(feature_map: nn.Module, txy: Tensor) -> Tensor:
    """A_{il} = g(t_i) phi_l(x_i, y_i)."""
    return exact_g(txy[:, 0]).reshape(-1, 1) * feature_map(txy[:, 1:3])

def fresh_logs() -> Dict[str, list]:
    return {k: [] for k in [
        "epoch", "wall_time", "loss_total", "loss_pde", "loss_ic", "loss_bc", "loss_obs",
        "err_u", "err_f", "coeff_norm", "source_optimality",
    ]}

def rel_l2(pred: Tensor, true: Tensor, eps: float = 1.0e-12) -> float:
    """Discrete relative L2 error: ||pred-true||_2 / ||true||_2."""
    numerator = torch.linalg.vector_norm(pred - true)
    denominator = torch.linalg.vector_norm(true).clamp_min(eps)
    return (numerator / denominator).item()

@torch.no_grad()
def evaluate(model_u, feature_map, coeff, data, config) -> Dict[str, object]:
    model_u.eval()
    u_pred = model_u(data["all_txy"])
    f_pred = feature_map(data["xy_eval"]) @ coeff
    tail = config.nx * config.ny
    out = {

        "err_u": rel_l2(u_pred, data["u_exact_all"]),
        "err_f": rel_l2(f_pred, data["f_exact_xy"]),

        "u_pred": u_pred,
        "f_pred": f_pred,
    }
    model_u.train()
    return out

def setup(config: Config, feature_map: nn.Module, device: torch.device):
    """Shared preamble: seeds, dtype, data, network, design matrix."""
    set_seed(config.seed)
    dtype = torch.float64 if config.dtype == "float64" else torch.float32
    torch.set_default_dtype(dtype)
    data = make_problem_data(config, device)
    train = build_training_sets(config, data, device)
    feature_map = feature_map.to(device=device, dtype=dtype).eval()
    for p in feature_map.parameters():
        p.requires_grad_(False)
    model_u = MLP(config.hidden_dims_u).to(device=device, dtype=dtype)
    design = source_design(feature_map, train["pde"]).detach()
    return data, train, feature_map, model_u, design, dtype

class LiveMonitor:
    """In-place live plots during training.

    Uses `display(..., display_id=True)` and `handle.update(fig)` rather than
    `clear_output()`, so the figure refreshes without wiping the tqdm bar above it.

    panels : list of (log_key, title, use_log_scale)
    show_field : also draw the recovered source next to the truth
    """

    def __init__(self, panels=None, show_field=True, figsize=None, enabled=True):
        self.panels = panels or [
            ("err_f", "source relative $L^2$", True),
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
            plt.close(self.fig)          # suppress the automatic inline render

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
            with torch.no_grad():
                f_pred = (feature_map(data["xy_eval"]) @ coeff)
                f_pred = f_pred.reshape(config.nx, config.ny).cpu().numpy()
            f_true = data["f_exact_xy"].reshape(config.nx, config.ny).cpu().numpy()
            for ax, (field, name) in zip(self.axes[-2:],
                                         [(f_true, "true $f$"), (f_pred, "recovered $f$")]):
                ax.clear()
                ax.pcolormesh(field, vmin=f_true.min(), vmax=f_true.max())
                ax.set_title(name, fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

        if title:
            self.fig.suptitle(title, fontsize=11)
        self.fig.tight_layout()
        if self.handle is None:
            self.handle = display(self.fig, display_id=True)
        else:
            self.handle.update(self.fig)

    def close(self):
        """Render the final figure permanently in the output cell."""
        if self.fig is not None and self.enabled:
            display(self.fig)

@dataclass
class BPNConfig:
    """Outer-loop settings.  Problem settings still come from Config."""

    warmup_epochs: int = 5000       # N_w in Algorithm 1
    finetune_epochs: int = 1580       # N_f in Algorithm 1
    outer_iters: int = 250
    lr_c: float = 5.0e-2
    outer_optimizer: str = "adam"   # "adam" or "sgd"

    linear_solver: str = "broyden"  # broyden | neumann | identity | exact
    broyden_iters: int = 16
    broyden_rank: int = 16
    broyden_step: float = 1.0
    broyden_tol: float = 1.0e-6
    neumann_terms: int = 16
    neumann_alpha: float = 1.0e-2

    # mu: 0.5*mu*||theta||^2 added to the INNER objective.  KEEP THIS AT 0 FOR TRAINING.
    # A tanh MLP driven to theta=0 has zero hidden activations, hence a zero Jacobian and an
    # identically zero hypergradient -- mu=1e-2 collapses the network outright.  The term is
    # only useful in the ELM finite-difference test, where a strictly PD Hessian is needed.
    inner_tikhonov: float = 0.0
    damping: float = 1.0e-2         # lambda in (H + lambda I) z = grad_theta J
    alpha_c: float = 1.0e-6         # ridge on c in the OUTER objective
    clip_hypergrad: Optional[float] = 1.0e2
    c_init_scale: float = 0.0       # c=0 is a fine start once inner_tikhonov = 0
    polish_iters: int = 0           # LBFGS steps after each Adam finetune (0 = off)

    log_every: int = 1
    print_every: int = 25

def flatten(tensors) -> Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])

def broyden_solve(matvec: Callable[[Tensor], Tensor], rhs: Tensor, max_iter: int = 16,
                  rank: int = 16, step: float = 1.0, tol: float = 1.0e-6) -> Dict[str, object]:
    """Low-rank Broyden solve of matvec(z) = rhs.

    Residual map g(z) = matvec(z) - rhs; B_i is a limited-memory approximation of the
    inverse Jacobian, B_i = I + sum_k u_k v_k^T, updated by the 'good' Broyden formula
    (Eq. 14 of Hao et al., ICLR 2023),

        B_{i+1} = B_i + (dz - B_i dg)(dz^T B_i) / (dz^T B_i dg).

    Only u_k, v_k are stored, so no p x p matrix is ever instantiated.  The oldest pair is
    dropped once `rank` pairs are held.
    """
    z = torch.zeros_like(rhs)
    g = matvec(z) - rhs
    # Spectral scaling of B_0.  B_0 = I makes the first update a Richardson step of size 1,
    # which diverges whenever ||H|| > 2 -- and PINN inner Hessians routinely exceed that.
    # gamma = <r,r>/<r,Hr> exactly minimises the residual along that first direction.
    Hr = matvec(rhs)
    denom = torch.dot(rhs, Hr)
    gamma = (torch.dot(rhs, rhs) / denom).item() if denom.abs() > 1e-30 else 1.0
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
        denominator = torch.dot(dz, Bdg)
        if torch.isfinite(denominator) and denominator.abs() > 1e-30:
            us.append((dz - Bdg) / denominator)
            vs.append(apply_BT(dz))
            if len(us) > rank:
                us.pop(0)
                vs.pop(0)
        z, g = z_new, g_new
        residuals.append(torch.linalg.vector_norm(g).item())

    return {"z": z, "residuals": residuals, "iters": len(residuals) - 1, "gamma": gamma}

def neumann_solve(matvec, rhs, terms: int = 16, alpha: float = 1.0e-2) -> Dict[str, object]:
    """Truncated Neumann series for H^{-1} rhs (Lorraine et al., 2020)."""
    v = rhs.clone()
    z = alpha * rhs.clone()
    for _ in range(terms):
        v = v - alpha * matvec(v)
        z = z + alpha * v
    return {"z": z, "residuals": [torch.linalg.vector_norm(matvec(z) - rhs).item()], "iters": terms}

def identity_solve(matvec, rhs, **_) -> Dict[str, object]:
    """T1-T2 (Luketina et al., 2016): H^{-1} replaced by the identity."""
    return {"z": rhs.clone(),
            "residuals": [torch.linalg.vector_norm(matvec(rhs) - rhs).item()], "iters": 0}

def exact_solve(matvec, rhs) -> Dict[str, object]:
    """Dense reference.  Costs p matvecs -- small problems only."""
    columns = []
    basis = torch.zeros_like(rhs)
    for i in range(rhs.numel()):
        basis.zero_()
        basis[i] = 1.0
        columns.append(matvec(basis).clone())
    hessian = torch.stack(columns, dim=1)
    z = torch.linalg.solve(hessian, rhs.unsqueeze(1)).squeeze(1)
    return {"z": z, "hessian": hessian, "residuals": [0.0], "iters": 1}

def test_broyden(p=60, seed=0):
    torch.manual_seed(seed)
    M = torch.randn(p, p)
    H = M @ M.T / p + 0.5 * torch.eye(p)
    b = torch.randn(p)
    matvec = lambda v: H @ v
    z_true = torch.linalg.solve(H, b)
    score = lambda z: (F.cosine_similarity(z, z_true, dim=0).item(),
                       (torch.linalg.vector_norm(z - z_true) / torch.linalg.vector_norm(z_true)).item())

    rows = [(f"broyden({it})", *score(broyden_solve(matvec, b, max_iter=it, rank=it)["z"]))
            for it in (4, 8, 16, 32, 64)]
    for scale in (1e2, 1e4):                       # B_0 = I would diverge here
        Hs, bs = H * scale, b
        zs = torch.linalg.solve(Hs, bs)
        out = broyden_solve(lambda v: Hs @ v, bs, max_iter=16, rank=16)
        rows.append((f"scaled H x{scale:g}",
                     F.cosine_similarity(out["z"], zs, dim=0).item(),
                     (torch.linalg.vector_norm(out["z"] - zs) / torch.linalg.vector_norm(zs)).item()))
    rows.append(("neumann(32)", *score(neumann_solve(matvec, b, terms=32, alpha=0.05)["z"])))
    rows.append(("identity", *score(identity_solve(matvec, b)["z"])))

    print(f"{'solver':<14}{'cosine':>12}{'rel. error':>14}")
    for name, cos, rel in rows:
        print(f"{name:<14}{cos:>12.6f}{rel:>14.3e}")
    return rows

def inner_objective(model_u, train, design, coeff, config: Config,
                    tikhonov: float = 0.0) -> Tuple[Tensor, Dict[str, Tensor]]:
    """E(theta, c) = PDE residual + IC + BC + (mu/2)||theta||^2.

    The observation loss is NOT here -- it is the outer objective.  The Tikhonov term is
    what makes the inner minimizer unique and the Hessian positive definite, i.e. what makes
    Assumption 1 of Hao et al. actually hold.  Without it the inner problem of an
    over-parameterized PINN is rank deficient and the IFT hypergradient is undefined.
    """
    pde_txy = train["pde"].detach().clone().requires_grad_(True)
    _, d_theta = state_operator(model_u, pde_txy)
    loss_pde = 0.5 * torch.mean((d_theta - design @ coeff) ** 2)
    loss_ic = 0.5 * torch.mean(model_u(train["ic"]) ** 2)
    loss_bc = 0.5 * torch.mean(model_u(train["bc"]) ** 2)
    total = (config.weight_pde * loss_pde + config.weight_ic * loss_ic
             + config.weight_bc * loss_bc)
    if tikhonov > 0.0:
        total = total + 0.5 * tikhonov * sum(
            (p**2).sum() for p in model_u.parameters() if p.requires_grad)
    return total, {"pde": loss_pde, "ic": loss_ic, "bc": loss_bc, "d_theta": d_theta}

def outer_objective(model_u, train, coeff, config: Config, alpha_c: float) -> Tuple[Tensor, Tensor]:
    """J(c) = w_obs * L_obs(theta) + 0.5 * alpha_c * ||c||^2."""
    loss_obs = 0.5 * torch.mean((model_u(train["obs"]) - train["u_obs"]) ** 2)
    return config.weight_obs * loss_obs + 0.5 * alpha_c * torch.sum(coeff**2), loss_obs

def hypergradient(model_u, train, design, coeff, config: Config, bpn: BPNConfig,
                  solver: Optional[str] = None,
                  return_diagnostics: bool = False) -> Tuple[Tensor, Dict[str, object]]:
    """dJ/dc = grad_c J - M^T H^{-1} grad_theta J.

    H = d^2E/dtheta dtheta^T (p x p),  M = d^2E/dtheta dc^T (p x q).
    Because c enters E linearly through Ac, M^T z is one extra backward pass.
    Because J does not depend on c through theta, grad_c J = alpha_c * c.
    """
    solver = solver or bpn.linear_solver
    params = [p for p in model_u.parameters() if p.requires_grad]
    coeff = coeff.detach().clone().requires_grad_(True)

    obj_outer, _ = outer_objective(model_u, train, coeff, config, bpn.alpha_c)
    grad_theta_J = flatten(torch.autograd.grad(obj_outer, params))

    # Build the inner graph once and reuse it for every Hessian-vector product.
    energy, _ = inner_objective(model_u, train, design, coeff, config, bpn.inner_tikhonov)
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

def train_inner(model_u, optimizer_u, train, design, coeff, config: Config,
                epochs: int, tikhonov: float = 0.0,
                desc: Optional[str] = None, polish_iters: int = 0) -> Dict[str, float]:
    coeff_const = coeff.detach()
    last: Dict[str, float] = {}
    loop = trange(epochs, desc=desc, unit="ep", leave=False) if desc else range(epochs)
    for _ in loop:
        optimizer_u.zero_grad(set_to_none=True)
        energy, parts = inner_objective(model_u, train, design, coeff_const, config, tikhonov)
        energy.backward()
        if config.grad_clip_u is not None:
            torch.nn.utils.clip_grad_norm_(model_u.parameters(), config.grad_clip_u)
        optimizer_u.step()
        last = {"energy": energy.item(), "pde": parts["pde"].item(),
                "ic": parts["ic"].item(), "bc": parts["bc"].item()}

    if polish_iters > 0:
        # Constant-step Adam hovers around a stationary point rather than reaching one, and
        # the IFT hypergradient needs ||grad_theta E|| genuinely small.  A short LBFGS pass
        # closes that gap; it is the single most effective knob on hypergradient quality.
        params = [p for p in model_u.parameters() if p.requires_grad]
        lbfgs = torch.optim.LBFGS(params, max_iter=polish_iters, history_size=50,
                                  tolerance_grad=1e-12, tolerance_change=1e-14,
                                  line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            e, _ = inner_objective(model_u, train, design, coeff_const, config, tikhonov)
            e.backward()
            return e

        lbfgs.step(closure)
        energy, parts = inner_objective(model_u, train, design, coeff_const, config, tikhonov)
        last = {"energy": energy.item(), "pde": parts["pde"].item(),
                "ic": parts["ic"].item(), "bc": parts["bc"].item()}
    return last

def train_bpn(config: Config, bpn: BPNConfig, feature_map: nn.Module,
              device: Optional[torch.device] = None, verbose: bool = True,
              monitor: Optional[LiveMonitor] = None, plot_every: int = 10):
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data, train, feature_map, model_u, design, dtype = setup(config, feature_map, device)

    optimizer_u = torch.optim.Adam(model_u.parameters(), lr=config.lr_u)
    generator = torch.Generator(device="cpu").manual_seed(config.seed + 7)
    coeff_param = nn.Parameter(
        (bpn.c_init_scale * torch.randn(feature_map.output_dim, 1, generator=generator))
        .to(device=device, dtype=dtype)
    )
    optimizer_c = (torch.optim.Adam([coeff_param], lr=bpn.lr_c)
                   if bpn.outer_optimizer == "adam"
                   else torch.optim.SGD([coeff_param], lr=bpn.lr_c))

    logs = fresh_logs()
    for key in ("outer_iter", "hypergrad_norm", "linear_residual", "inner_grad_norm",
                "broyden_gamma",'coeff_vec'):
        logs[key] = []

    start = time.time()
    train_inner(model_u, optimizer_u, train, design, coeff_param, config,
                bpn.warmup_epochs, bpn.inner_tikhonov,
                desc="warmup" if verbose else None, polish_iters=bpn.polish_iters)
    inner_steps = bpn.warmup_epochs

    bar = trange(bpn.outer_iters, desc="bpn outer", unit="it", disable=not verbose)
    for outer in bar:
        hyper, diagnostics = hypergradient(model_u, train, design, coeff_param, config, bpn)
        optimizer_c.zero_grad(set_to_none=True)
        coeff_param.grad = hyper.clone()
        if config.grad_clip_source is not None:
            torch.nn.utils.clip_grad_norm_([coeff_param], config.grad_clip_source)
        optimizer_c.step()

        last = train_inner(model_u, optimizer_u, train, design, coeff_param, config,
                           bpn.finetune_epochs, bpn.inner_tikhonov,
                           polish_iters=bpn.polish_iters)
        inner_steps += bpn.finetune_epochs

        if outer % bpn.log_every == 0 or outer == bpn.outer_iters - 1:
            coeff_now = coeff_param.detach()
            # ||grad_theta E|| is the p_t term of Theorem 1 made observable.  If this does
            # not stay small, the hypergradient is unreliable no matter how good the linear
            # solver is -- raise finetune_epochs or polish_iters.
            energy_now, _ = inner_objective(model_u, train, design, coeff_now, config,
                                            bpn.inner_tikhonov)
            grads_now = torch.autograd.grad(
                energy_now, [q for q in model_u.parameters() if q.requires_grad])
            inner_grad_norm = torch.linalg.vector_norm(
                torch.cat([q.reshape(-1) for q in grads_now])).item()
            pde_txy = train["pde"].detach().clone().requires_grad_(True)
            _, d_theta = state_operator(model_u, pde_txy)
            with torch.no_grad():
                d_theta = d_theta.detach()
                grad_c = (design.T @ (design @ coeff_now - d_theta) / design.shape[0]
                          + config.ridge * coeff_now)
                obj_outer, loss_obs = outer_objective(model_u, train, coeff_now, config, bpn.alpha_c)
                result = evaluate(model_u, feature_map, coeff_now, data, config)
            for k, v in [("epoch", inner_steps), ("outer_iter", outer),
                         ("wall_time", time.time() - start),
                         ("loss_total", last["energy"] + obj_outer.item()),
                         ("loss_pde", last["pde"]), ("loss_ic", last["ic"]),
                         ("loss_bc", last["bc"]), ("loss_obs", loss_obs.item()),
                         ("err_u", result["err_u"]), ("err_f", result["err_f"]),
                         ("coeff_vec", coeff_now.flatten().tolist()),
                         ("coeff_norm", torch.linalg.vector_norm(coeff_now).item()),
                         ("source_optimality", torch.linalg.vector_norm(grad_c).item()),
                         ("hypergrad_norm", diagnostics["raw_hypergrad_norm"]),
                         ("linear_residual", diagnostics["linear_residuals"][-1]),
                         ("inner_grad_norm", inner_grad_norm),
                         ("broyden_gamma", diagnostics.get("gamma", float("nan"))),
                         ("coeff_vec", coeff_now.flatten().tolist())
                        ]:
                logs[k].append(v)

        if verbose and logs["err_f"]:
            bar.set_postfix(f_rel_l2=f"{logs['err_f'][-1]:.2e}",
                            u_rel_l2=f"{logs['err_u'][-1]:.2e}",
                            obs=f"{logs['loss_obs'][-1]:.2e}",
                            dJdc=f"{logs['hypergrad_norm'][-1]:.1e}",
                            gradE=f"{logs['inner_grad_norm'][-1]:.1e}")
        if monitor is not None and outer % plot_every == 0:
            monitor.update(logs, "epoch", coeff_param.detach(), feature_map, data, config,
                           title=f"bpn -- outer {outer}")

    if monitor is not None:
        monitor.update(logs, "epoch", coeff_param.detach(), feature_map, data, config,
                       title="bpn -- done")
    return logs, model_u, coeff_param.detach(), data

def test_hypergradient_fd(mu=1e-3, eps=1e-4, seed=0):
    torch.set_default_dtype(torch.float64)
    cfg = Config(nt=8, nx=8, ny=8, hidden_dims_u=(3, 40, 40, 1),
                 n_pde=96, n_ic=24, n_bc=32, dtype="float64")
    dev = torch.device("cpu")
    set_seed(seed)
    data = make_problem_data(cfg, dev)
    train = build_training_sets(cfg, data, dev)
    fmap = SineTensorBasis(max_mode=2).to(torch.float64).eval()
    design = source_design(fmap, train["pde"]).detach()
    c0 = torch.tensor([[0.3], [0.1], [-0.2], [0.05]], dtype=torch.float64)

    def make_elm():
        set_seed(seed + 1)
        model = MLP(cfg.hidden_dims_u).to(torch.float64)
        for layer in model.layers[:-1]:                 # ELM: freeze all but the readout
            for p in layer.parameters():
                p.requires_grad_(False)
        return model

    def solve_inner(model, coeff, iters=800):
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.LBFGS(params, max_iter=iters, history_size=200,
                                tolerance_grad=1e-16, tolerance_change=1e-18,
                                line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            e, _ = inner_objective(model, train, design, coeff.detach(), cfg, mu)
            e.backward()
            return e
        opt.step(closure)
        e, _ = inner_objective(model, train, design, coeff.detach(), cfg, mu)
        g = torch.autograd.grad(e, params)
        return e.item(), torch.linalg.vector_norm(torch.cat([x.reshape(-1) for x in g])).item()

    model = make_elm()
    energy, gnorm = solve_inner(model, c0)
    print(f"inner solved: E={energy:.4e}  |grad_theta E|={gnorm:.2e}")
    solved = copy.deepcopy(model.state_dict())

    bpn = BPNConfig(inner_tikhonov=mu, damping=0.0, clip_hypergrad=None)
    analytic, diag = hypergradient(model, train, design, c0, cfg, bpn,
                                   solver="exact", return_diagnostics=True)
    eig = torch.linalg.eigvalsh(0.5 * (diag["hessian"] + diag["hessian"].T))
    print(f"H spectrum: min={eig.min():.3e}  max={eig.max():.3e}  cond={eig.max()/eig.min():.2e}")

    fd = []
    for i in range(c0.numel()):
        vals = []
        for sign in (+1, -1):
            cc = c0.clone()
            cc[i, 0] += sign * eps
            m = make_elm()
            m.load_state_dict(solved)
            _, g = solve_inner(m, cc, iters=3000)
            assert g < 1e-4, f"FD inner solve not converged: |grad|={g:.2e}"
            J, _ = outer_objective(m, train, cc, cfg, bpn.alpha_c)
            vals.append(J.item())
        fd.append((vals[0] - vals[1]) / (2 * eps))
    fd = torch.tensor(fd, dtype=torch.float64)

    cos = F.cosine_similarity(analytic.flatten(), fd, dim=0).item()
    rel = (torch.linalg.vector_norm(analytic.flatten() - fd) / torch.linalg.vector_norm(fd)).item()
    print("analytic   :", np.array2string(analytic.flatten().numpy(), precision=6))
    print("finite-diff:", np.array2string(fd.numpy(), precision=6))
    print(f"cosine = {cos:.7f}   rel. error = {rel:.2%}")
    return cos, rel

def damping_sweep(lambdas=(1e-3, 1e-2, 1e-1, 1.0), warmup=300, seed=0):
    torch.set_default_dtype(torch.float64)
    cfg = Config(nt=8, nx=8, ny=8, hidden_dims_u=(3, 10, 10, 1),
                 n_pde=96, n_ic=24, n_bc=32, dtype="float64")
    dev = torch.device("cpu")
    set_seed(seed)
    data = make_problem_data(cfg, dev)
    train = build_training_sets(cfg, data, dev)
    fmap = SineTensorBasis(max_mode=2).to(torch.float64).eval()
    design = source_design(fmap, train["pde"]).detach()
    coeff = torch.zeros(fmap.output_dim, 1, dtype=torch.float64)

    model = MLP(cfg.hidden_dims_u).to(torch.float64)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_inner(model, opt, train, design, coeff, cfg, warmup, 0.0)
    p = sum(q.numel() for q in model.parameters())
    print(f"p = {p} network parameters, q = {fmap.output_dim} control variables\n")

    header = f"{'lambda':>8}{'eig_min':>12}{'#neg':>7}{'cond':>10}{'broyden':>10}{'neumann':>10}{'T1-T2':>10}"
    print(header + "\n" + "-" * len(header))
    rows = []
    for lam in lambdas:
        bpn = BPNConfig(inner_tikhonov=0.0, damping=lam, clip_hypergrad=None)
        ref, diag = hypergradient(model, train, design, coeff, cfg, bpn,
                                  solver="exact", return_diagnostics=True)
        H = diag["hessian"]
        eig = torch.linalg.eigvalsh(0.5 * (H + H.T))
        cosines = []
        for solver in ("broyden", "neumann", "identity"):
            hg, _ = hypergradient(model, train, design, coeff, cfg, bpn, solver=solver)
            cosines.append(F.cosine_similarity(hg.flatten(), ref.flatten(), dim=0).item())
        print(f"{lam:>8g}{eig.min():>12.2e}{(eig < 0).sum().item():>7d}"
              f"{(eig.max()/eig.abs().min()):>10.1e}"
              f"{cosines[0]:>+10.4f}{cosines[1]:>+10.4f}{cosines[2]:>+10.4f}")
        rows.append((lam, eig.min().item(), (eig < 0).sum().item(), *cosines))
    return rows

def broyden_fidelity(iters=(2, 4, 8, 16, 32, 64), rank=32, lam=1e-2, warmup=300, seed=0):
    torch.set_default_dtype(torch.float64)
    cfg = Config(nt=8, nx=8, ny=8, hidden_dims_u=(3, 10, 10, 1),
                 n_pde=96, n_ic=24, n_bc=32, dtype="float64")
    dev = torch.device("cpu")
    set_seed(seed)
    data = make_problem_data(cfg, dev)
    train = build_training_sets(cfg, data, dev)
    fmap = SineTensorBasis(max_mode=2).to(torch.float64).eval()
    design = source_design(fmap, train["pde"]).detach()
    coeff = torch.zeros(fmap.output_dim, 1, dtype=torch.float64)
    model = MLP(cfg.hidden_dims_u).to(torch.float64)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_inner(model, opt, train, design, coeff, cfg, warmup, 0.0)

    base = BPNConfig(inner_tikhonov=0.0, damping=lam, clip_hypergrad=None)
    ref, _ = hypergradient(model, train, design, coeff, cfg, base, solver="exact")

    xs, ys = [], []
    for it in iters:
        bpn = BPNConfig(inner_tikhonov=0.0, damping=lam, clip_hypergrad=None,
                        broyden_iters=it, broyden_rank=min(rank, it))
        hg, _ = hypergradient(model, train, design, coeff, cfg, bpn, solver="broyden")
        cos = F.cosine_similarity(hg.flatten(), ref.flatten(), dim=0).item()
        xs.append(it); ys.append(cos)
        print(f"broyden iters={it:3d}  cosine={cos:+.6f}")

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.semilogx(xs, ys, "o-", base=2)
    ax.axhline(1.0, ls="--", c="k", lw=0.8)
    ax.set_xlabel("Broyden iterations"); ax.set_ylabel("cosine similarity")
    ax.set_title(f"hypergradient fidelity (damping={lam:g})")
    ax.grid(alpha=0.3); plt.tight_layout(); plt.show()
    return xs, ys

def theorem1_probe(values=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25), mu=1e-3, inner_epochs=6000, seed=0):
    torch.set_default_dtype(torch.float64)
    cfg = Config(nt=16, nx=16, ny=16, hidden_dims_u=(3, 20, 20, 20, 1),
                 n_pde=512, n_ic=128, n_bc=256, lr_u=1e-3, dtype="float64")
    dev = torch.device("cpu")
    set_seed(seed)
    data = make_problem_data(cfg, dev)
    train = build_training_sets(cfg, data, dev)
    fmap = SineTensorBasis(max_mode=3).to(torch.float64).eval()
    design = source_design(fmap, train["pde"]).detach()
    bpn = BPNConfig(inner_tikhonov=mu, damping=0.0, clip_hypergrad=None,
                    broyden_iters=32, broyden_rank=32)

    rows = []
    for v in values:
        coeff = torch.zeros(fmap.output_dim, 1, dtype=torch.float64)
        coeff[0, 0] = v
        set_seed(seed + 1)
        model = MLP(cfg.hidden_dims_u).to(torch.float64)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        train_inner(model, opt, train, design, coeff, cfg, inner_epochs, mu)

        energy, _ = inner_objective(model, train, design, coeff, cfg, mu)
        grads = torch.autograd.grad(energy, [p for p in model.parameters()])
        gnorm = torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in grads])).item()
        J = outer_objective(model, train, coeff, cfg, 0.0)[1].item()
        hg, _ = hypergradient(model, train, design, coeff, cfg, bpn, solver="exact")
        rows.append((v, energy.item(), gnorm, J, hg[0, 0].item()))

    print(f"{'c1':>6}{'E':>12}{'|grad_th E|':>14}{'J = L_obs':>12}{'analytic':>12}{'scan slope':>12}")
    print("-" * 68)
    for i, (v, E, g, J, hg) in enumerate(rows):
        if 0 < i < len(rows) - 1:
            slope = (rows[i + 1][3] - rows[i - 1][3]) / (rows[i + 1][0] - rows[i - 1][0])
            s = f"{slope:>+12.4f}"
        else:
            s = f"{'-':>12}"
        print(f"{v:>6.2f}{E:>12.3e}{g:>14.1e}{J:>12.5f}{hg:>+12.5f}{s}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot([r[0] for r in rows], [r[3] for r in rows], "o-")
    ax[0].set_xlabel("$c_1$"); ax[0].set_ylabel("$J(c)$")
    ax[0].set_title("reduced objective along mode (1,1)"); ax[0].grid(alpha=0.3)
    ax[1].semilogy([r[0] for r in rows], [r[2] for r in rows], "s-")
    ax[1].set_xlabel("$c_1$"); ax[1].set_ylabel(r"$\|\nabla_\theta E\|$")
    ax[1].set_title("inner-solve accuracy (Theorem 1 $p_t$ term)"); ax[1].grid(alpha=0.3)
    plt.tight_layout(); plt.show()
    return rows

MAX_MODE = 5

CONFIG = Config(
    seed=42,
    nt=50,
    nx=50,
    ny=50,
    hidden_dims_u=(3, 20, 20, 20, 20, 1),
    lr_u=1.0e-4,
    n_pde=2048,
    n_ic=512,
    n_bc=1024,
    use_full_observation=True,
    ridge=1.0e-6,
    dtype="float32",
    log_every=25,
    output_dir="bpn_parabolic_vp_matched_results",
)

BPN = BPNConfig(
    warmup_epochs=5_000,
    finetune_epochs=50,
    outer_iters=7_900,
    outer_optimizer="adam",
    lr_c=1.0e-2,
    alpha_c=1.0e-6,
    inner_tikhonov=0.0,
    damping=1.0e-2,
    polish_iters=0,
    clip_hypergrad=1.0e2,
    broyden_iters=16,
    broyden_rank=16,
    c_init_scale=1.0e-2,
    print_every=500,
)

FEATURES = lambda: SineTensorBasis(max_mode=MAX_MODE)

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
