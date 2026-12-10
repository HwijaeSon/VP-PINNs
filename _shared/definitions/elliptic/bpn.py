# Native benchmark definitions. Training entry points are excluded.
import warnings

from dataclasses import dataclass, asdict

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
except ImportError:                                    # tqdm is optional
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

@dataclass
class Config:
    seed: int = 42
    nx: int = 100
    ny: int = 100

    hidden_dims_u: Tuple[int, ...] = (2, 20, 20, 20, 20, 1)   # (x, y) -> u
    lr_u: float = 1.0e-4

    n_pde: int = 4096
    n_bc: int = 1024
    use_full_observation: bool = True
    n_obs: int = 1024

    weight_pde: float = 1.0
    weight_bc: float = 1.0
    weight_obs: float = 100.0          # as in the project's elliptic config

    obs_x0: float = 0.25
    obs_x1: float = 0.75
    obs_y0: float = 0.50
    obs_y1: float = 0.75

    ridge: float = 1.0e-6
    log_every: int = 100
    grad_clip_u: Optional[float] = None
    grad_clip_source: Optional[float] = None

    noise_level: float = 0.0

    dtype: str = "float32"

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def exact_u(x: Tensor, y: Tensor) -> Tensor:
    return torch.sin(torch.pi * x) + y**3

def exact_kappa(x: Tensor, y: Tensor) -> Tensor:
    """Variable PDE coefficient.  Not the unknown."""
    return torch.exp(-30.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))

def exact_f(x: Tensor, y: Tensor) -> Tensor:
    """f = -div(kappa grad u) + kappa u for the fields above (derived analytically)."""
    gauss = torch.exp(-30.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))
    bracket = (
        (torch.pi**2 + 1.0) * torch.sin(torch.pi * x)
        + 60.0 * torch.pi * (x - 0.5) * torch.cos(torch.pi * x)
        + 180.0 * (y - 0.5) * (y**2)
        + y**3
        - 6.0 * y
    )
    return gauss * bracket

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
    """phi_mn(x,y) = sin(m pi x) sin(n pi y), 1 <= m,n <= max_mode.

    MISSPECIFIED for this benchmark: every basis function vanishes on dOmega but f does
    not, so a nonzero approximation floor is unavoidable.  Kept because it makes the
    conditioning story clean; use FixedELMFeatures when you want an expressive dictionary.
    """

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
    """Frozen random tanh features with a linear readout.

    Well specified for the elliptic source; keep boundary_envelope=False, because f is
    nonzero on the boundary.
    """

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

def state_operator(model_u: nn.Module, xy: Tensor) -> Tuple[Tensor, Tensor]:
    """Return (u_theta, d_theta) with d_theta = -div(kappa grad u) + kappa u.

    kappa MUST be evaluated here on the grad-enabled `xy`.  If it is passed in
    pre-computed or detached, autograd cannot see its spatial dependence and the
    product-rule terms kappa_x u_x + kappa_y u_y silently disappear from the divergence.
    kappa carries no trainable parameters, so it contributes nothing to grad_theta.
    """
    kappa = exact_kappa(xy[:, 0:1], xy[:, 1:2])
    u = model_u(xy)
    grad_u = derivative(u, xy)
    flux_x = kappa * grad_u[:, 0:1]
    flux_y = kappa * grad_u[:, 1:2]
    div = derivative(flux_x, xy)[:, 0:1] + derivative(flux_y, xy)[:, 1:2]
    return u, -div + kappa * u

def verify_operator(config: Config, device: torch.device, n: int = 4096) -> float:
    """Apply the operator to the exact u and compare with the analytic f.

    Should be ~1e-8 in float64.  A large value means the operator and the manufactured
    source disagree, which invalidates everything downstream.
    """
    generator = torch.Generator(device=device).manual_seed(0)
    xy = torch.rand(n, 2, generator=generator, device=device) * 0.98 + 0.01
    xy.requires_grad_(True)

    class Exact(nn.Module):
        def forward(self, p):
            return exact_u(p[:, 0:1], p[:, 1:2])

    _, d = state_operator(Exact(), xy)
    f = exact_f(xy[:, 0:1], xy[:, 1:2])
    return float(torch.max(torch.abs(d - f)).item())

def make_problem_data(config: Config, device: torch.device) -> Dict[str, Tensor]:
    x = torch.linspace(0.0, 1.0, config.nx, device=device)
    y = torch.linspace(0.0, 1.0, config.ny, device=device)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    all_xy = torch.stack([X, Y], dim=-1).reshape(-1, 2).detach()

    bc_mask = ((all_xy[:, 0] == 0.0) | (all_xy[:, 0] == 1.0)
               | (all_xy[:, 1] == 0.0) | (all_xy[:, 1] == 1.0))
    obs_mask = ((all_xy[:, 0] >= config.obs_x0) & (all_xy[:, 0] <= config.obs_x1)
                & (all_xy[:, 1] >= config.obs_y0) & (all_xy[:, 1] <= config.obs_y1))
    pde_mask = ~bc_mask
    bc_pool = all_xy[bc_mask]
    # Neumann (flux) boundary condition -- matches VP elliptic core v3.
    # outward unit normals + target flux  d u*/d n  (computed once via autograd).
    normals_pool = torch.zeros_like(bc_pool)
    normals_pool[bc_pool[:, 0] == 0.0, 0] = -1.0
    normals_pool[bc_pool[:, 0] == 1.0, 0] = 1.0
    normals_pool[bc_pool[:, 1] == 0.0, 1] = -1.0
    normals_pool[bc_pool[:, 1] == 1.0, 1] = 1.0
    _bc_req = bc_pool.clone().requires_grad_(True)
    _u_bc_ex = exact_u(_bc_req[:, 0], _bc_req[:, 1]).reshape(-1, 1)
    _grad_u_ex = torch.autograd.grad(_u_bc_ex, _bc_req,
                                     grad_outputs=torch.ones_like(_u_bc_ex),
                                     create_graph=False)[0]
    u_bc_flux_pool = torch.sum(_grad_u_ex * normals_pool, dim=1, keepdim=True).detach()

    return {
        "all_xy": all_xy,
        "pde_pool": all_xy[pde_mask],
        "bc_pool": bc_pool,
        "normals_pool": normals_pool,
        "u_bc_flux_pool": u_bc_flux_pool,
        "obs_pool": all_xy[obs_mask],
        "u_exact_all": exact_u(all_xy[:, 0], all_xy[:, 1]).reshape(-1, 1),
        "xy_eval": all_xy,
        "f_exact_xy": exact_f(all_xy[:, 0], all_xy[:, 1]).reshape(-1, 1),
        "obs_mask": obs_mask,
    }

def _subsample(pool: Tensor, size: int, generator: torch.Generator) -> Tensor:
    if size >= len(pool):
        return pool.detach().clone()
    idx = torch.randperm(len(pool), generator=generator, device=pool.device)[:size]
    return pool[idx].detach().clone()

def build_training_sets(config: Config, data: Dict[str, Tensor],
                        device: torch.device) -> Dict[str, Tensor]:
    generator = torch.Generator(device=device).manual_seed(config.seed + 101)
    bc_pool = data["bc_pool"]
    if config.n_bc >= len(bc_pool):
        bc_idx = torch.arange(len(bc_pool), device=device)
    else:
        bc_idx = torch.randperm(len(bc_pool), generator=generator, device=device)[:config.n_bc]
    bc = bc_pool[bc_idx].detach().clone()
    normals = data["normals_pool"][bc_idx].detach().clone()
    u_bc_flux = data["u_bc_flux_pool"][bc_idx].detach().clone()
    obs = (data["obs_pool"].detach().clone() if config.use_full_observation
           else _subsample(data["obs_pool"], config.n_obs, generator))
    return {
        "pde": _subsample(data["pde_pool"], config.n_pde, generator),
        "bc": bc,
        "normals": normals,
        "u_bc_flux": u_bc_flux,
        "obs": obs,
        "u_obs": exact_u(obs[:, 0], obs[:, 1]).reshape(-1, 1),
    }

def source_design(feature_map: nn.Module, xy: Tensor) -> Tensor:
    """A = Phi(x, y).  No g(t) modulation in the elliptic benchmark."""
    return feature_map(xy)

def dictionary_reference(feature_map: nn.Module, data: Dict[str, Tensor],
                         ridge: float = 0.0) -> Tuple[Tensor, float]:
    """Best possible coefficients and the resulting error floor.

    Because the sine dictionary cannot represent f, there is no sparse ground-truth
    coefficient vector.  The meaningful reference is the least-squares projection of f
    onto the dictionary; `c_ref` is what any method can at best recover, and `floor` is
    the relative source error it still leaves.  Compare methods against this, not 0.
    """
    with torch.no_grad():
        Phi = feature_map(data["xy_eval"])
        f = data["f_exact_xy"]
        gram = Phi.T @ Phi / Phi.shape[0] + ridge * torch.eye(
            Phi.shape[1], dtype=Phi.dtype, device=Phi.device)
        c_ref = torch.linalg.solve(gram, Phi.T @ f / Phi.shape[0])
        floor = (torch.linalg.vector_norm(Phi @ c_ref - f)
                 / torch.linalg.vector_norm(f)).item()
    return c_ref, floor

def fresh_logs() -> Dict[str, list]:
    return {k: [] for k in [
        "epoch", "wall_time", "loss_total", "loss_pde", "loss_bc", "loss_obs",
        "err_u", "err_u_obs", "err_f", "coeff_norm", "source_optimality",
    ]}

def rel_l2(pred, true):
        return (torch.linalg.vector_norm(pred - true) / torch.linalg.vector_norm(true)).item()

@torch.no_grad()
def evaluate(model_u, feature_map, coeff, data, config) -> Dict[str, object]:
    model_u.eval()
    u_pred = model_u(data["all_xy"])
    f_pred = feature_map(data["xy_eval"]) @ coeff
    mask = data["obs_mask"]
    out = {
        "err_u": rel_l2(u_pred, data["u_exact_all"]),
        "err_u_obs": torch.mean((u_pred[mask] - data["u_exact_all"][mask]) ** 2).item(),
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
    # --- noise injection (obs 타겟에만, 1회 고정) ---
    if config.noise_level > 0:
        gen = torch.Generator(device=device).manual_seed(config.seed)
        u_obs_clean = train["u_obs"]
        scale = u_obs_clean.abs().max()
        std   = config.noise_level * scale
        noise = torch.randn(u_obs_clean.shape, generator=gen,
                            device=device, dtype=u_obs_clean.dtype) * std
        train["u_obs"] = (u_obs_clean + noise).detach()
        print(f"  noise={config.noise_level:.0%} | std={std.item():.3e} "
              f"| max|u_obs|={scale.item():.3e}")

    feature_map = feature_map.to(device=device, dtype=dtype).eval()
    for p in feature_map.parameters():
        p.requires_grad_(False)
    model_u = MLP(config.hidden_dims_u).to(device=device, dtype=dtype)
    design = source_design(feature_map, train["pde"]).detach()
    return data, train, feature_map, model_u, design, dtype

class LiveMonitor:
    """In-place live plots during training.

    Uses `display(..., display_id=True)` plus `handle.update(fig)` rather than
    `clear_output()`, so the figure refreshes without wiping the tqdm bar above it.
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
        if self.fig is not None and self.enabled:
            display(self.fig)

@dataclass
class BPNConfig:
    """Outer-loop settings.  Problem settings still come from Config."""

    warmup_epochs: int = 3000
    finetune_epochs: int = 64
    outer_iters: int = 250
    lr_c: float = 5.0e-2
    outer_optimizer: str = "adam"       # "adam" or "sgd"

    linear_solver: str = "broyden"      # broyden | neumann | identity | exact
    broyden_iters: int = 16
    broyden_rank: int = 16
    broyden_step: float = 1.0
    broyden_tol: float = 1.0e-6
    neumann_terms: int = 16
    neumann_alpha: float = 1.0e-2

    # KEEP AT 0 FOR TRAINING.  A tanh MLP driven to theta=0 has zero hidden activations,
    # hence a zero Jacobian and an identically zero hypergradient.  Only the ELM
    # finite-difference test needs mu > 0, where the readout cannot collapse.
    inner_tikhonov: float = 0.0
    damping: float = 1.0e-2             # lambda in (H + lambda I) z = grad_theta J
    alpha_c: float = 1.0e-6             # ridge on c in the OUTER objective
    clip_hypergrad: Optional[float] = 1.0e2
    c_init_scale: float = 0.0
    polish_iters: int = 0               # LBFGS steps after each Adam finetune (0 = off)

    log_every: int = 1
    print_every: int = 25

def flatten(tensors) -> Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])

def broyden_solve(matvec: Callable[[Tensor], Tensor], rhs: Tensor, max_iter: int = 16,
                  rank: int = 16, step: float = 1.0, tol: float = 1.0e-6) -> Dict[str, object]:
    """Low-rank Broyden solve of matvec(z) = rhs (Hao et al., ICLR 2023, Eq. 14)."""
    z = torch.zeros_like(rhs)
    g = matvec(z) - rhs
    # Spectral scaling of B_0.  B_0 = I makes the first update a Richardson step of size 1,
    # which diverges whenever ||H|| > 2 -- and PINN inner Hessians routinely exceed that.
    # gamma = <r,r>/<r,Hr> exactly minimises the residual along that first direction.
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
    """Truncated Neumann series for H^{-1} rhs (Lorraine et al., 2020)."""
    v = rhs.clone()
    z = alpha * rhs.clone()
    for _ in range(terms):
        v = v - alpha * matvec(v)
        z = z + alpha * v
    return {"z": z, "residuals": [torch.linalg.vector_norm(matvec(z) - rhs).item()],
            "iters": terms}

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
    score = lambda z, H_, b_: (
        F.cosine_similarity(z, torch.linalg.solve(H_, b_), dim=0).item(),
        (torch.linalg.vector_norm(z - torch.linalg.solve(H_, b_))
         / torch.linalg.vector_norm(torch.linalg.solve(H_, b_))).item())

    rows = [(f"broyden({it})",
             *score(broyden_solve(lambda v: H @ v, b, max_iter=it, rank=it)["z"], H, b))
            for it in (4, 8, 16, 32, 64)]
    rows.append(("neumann(32)", *score(neumann_solve(lambda v: H @ v, b, terms=32, alpha=0.05)["z"], H, b)))
    rows.append(("identity", *score(identity_solve(lambda v: H @ v, b)["z"], H, b)))
    for scale in (1e2, 1e4):
        Hs = H * scale
        rows.append((f"scaled H x{scale:g}",
                     *score(broyden_solve(lambda v: Hs @ v, b, max_iter=16, rank=16)["z"], Hs, b)))

    print(f"{'solver':<18}{'cosine':>12}{'rel. error':>14}")
    for name, cos, rel in rows:
        print(f"{name:<18}{cos:>12.6f}{rel:>14.3e}")
    return rows

def inner_objective(model_u, train, design, coeff, config: Config,
                    tikhonov: float = 0.0) -> Tuple[Tensor, Dict[str, Tensor]]:
    """E(theta, c) = PDE residual + BC + (mu/2)||theta||^2.

    No initial condition in the elliptic problem, and the BC is non-homogeneous.
    The observation loss is NOT here -- it is the outer objective.
    """
    pde_xy = train["pde"].detach().clone().requires_grad_(True)
    _, d_theta = state_operator(model_u, pde_xy)
    loss_pde = 0.5 * torch.mean((d_theta - design @ coeff) ** 2)
    bc_pts = train["bc"].detach().clone().requires_grad_(True)
    _u_bc_pred = model_u(bc_pts)
    _grad_u_bc = torch.autograd.grad(_u_bc_pred, bc_pts,
                                     grad_outputs=torch.ones_like(_u_bc_pred),
                                     create_graph=True)[0]
    _du_dn = (_grad_u_bc[:, 0:1] * train["normals"][:, 0:1]
              + _grad_u_bc[:, 1:2] * train["normals"][:, 1:2])
    loss_bc = 0.5 * torch.mean((_du_dn - train["u_bc_flux"]) ** 2)
    total = config.weight_pde * loss_pde + config.weight_bc * loss_bc
    if tikhonov > 0.0:
        total = total + 0.5 * tikhonov * sum(
            (p**2).sum() for p in model_u.parameters() if p.requires_grad)
    return total, {"pde": loss_pde, "bc": loss_bc, "d_theta": d_theta}

def outer_objective(model_u, train, coeff, config: Config,
                    alpha_c: float) -> Tuple[Tensor, Tensor]:
    """J(c) = w_obs * L_obs(theta) + 0.5 * alpha_c * ||c||^2."""
    loss_obs = 0.5 * torch.mean((model_u(train["obs"]) - train["u_obs"]) ** 2)
    return config.weight_obs * loss_obs + 0.5 * alpha_c * torch.sum(coeff**2), loss_obs

def hypergradient(model_u, train, design, coeff, config: Config, bpn: BPNConfig,
                  solver: Optional[str] = None,
                  return_diagnostics: bool = False) -> Tuple[Tensor, Dict[str, object]]:
    """dJ/dc = grad_c J - M^T H^{-1} grad_theta J.

    H = d^2E/dtheta dtheta^T (p x p),  M = d^2E/dtheta dc^T (p x q).
    Because c enters E linearly through A c, M^T z is one extra backward pass.
    Because J does not depend on c through theta, grad_c J = alpha_c * c.
    """
    solver = solver or bpn.linear_solver
    params = [p for p in model_u.parameters() if p.requires_grad]
    coeff = coeff.detach().clone().requires_grad_(True)

    obj_outer, _ = outer_objective(model_u, train, coeff, config, bpn.alpha_c)
    grad_theta_J = flatten(torch.autograd.grad(obj_outer, params))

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
        last = {"energy": energy.item(), "pde": parts["pde"].item(), "bc": parts["bc"].item()}

    if polish_iters > 0:
        # Constant-step Adam hovers around a stationary point rather than reaching one, and
        # the IFT hypergradient needs ||grad_theta E|| genuinely small.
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
        last = {"energy": energy.item(), "pde": parts["pde"].item(), "bc": parts["bc"].item()}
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
                "broyden_gamma", "coeff_vec"):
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
            # not stay small the hypergradient is unreliable however good the solver is.
            energy_now, _ = inner_objective(model_u, train, design, coeff_now, config,
                                            bpn.inner_tikhonov)
            grads_now = torch.autograd.grad(
                energy_now, [q for q in model_u.parameters() if q.requires_grad])
            inner_grad_norm = torch.linalg.vector_norm(
                torch.cat([q.reshape(-1) for q in grads_now])).item()

            pde_xy = train["pde"].detach().clone().requires_grad_(True)
            _, d_theta = state_operator(model_u, pde_xy)
            with torch.no_grad():
                d_theta = d_theta.detach()
                grad_c = (design.T @ (design @ coeff_now - d_theta) / design.shape[0]
                          + config.ridge * coeff_now)
                obj_outer, loss_obs = outer_objective(model_u, train, coeff_now, config,
                                                      bpn.alpha_c)
                result = evaluate(model_u, feature_map, coeff_now, data, config)
            for k, v in [("epoch", inner_steps), ("outer_iter", outer),
                         ("wall_time", time.time() - start),
                         ("loss_total", last["energy"] + obj_outer.item()),
                         ("loss_pde", last["pde"]), ("loss_bc", last["bc"]),
                         ("loss_obs", loss_obs.item()),
                         ("err_u", result["err_u"]), ("err_f", result["err_f"]),
                         ("coeff_norm", torch.linalg.vector_norm(coeff_now).item()),
                         ("source_optimality", torch.linalg.vector_norm(grad_c).item()),
                         ("hypergrad_norm", diagnostics["raw_hypergrad_norm"]),
                         ("linear_residual", diagnostics["linear_residuals"][-1]),
                         ("inner_grad_norm", inner_grad_norm),
                         ("broyden_gamma", diagnostics["gamma"]),
                         ("coeff_vec", coeff_now.flatten().tolist())]:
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

MAX_MODE = 5

CONFIG = Config(
    seed=42,
    nx=100,
    ny=100,
    hidden_dims_u=(2, 20, 20, 20, 20, 1),
    lr_u=1.0e-4,
    n_pde=4096,
    n_bc=1024,
    use_full_observation=True,
    n_obs=1024,
    weight_pde=1.0,
    weight_bc=1.0,
    weight_obs=100.0,
    obs_x0=0.25,
    obs_x1=0.75,
    obs_y0=0.50,
    obs_y1=0.75,
    ridge=1.0e-6,
    noise_level=0.0,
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
    alpha_c=1.0e-6,
    clip_hypergrad=1.0e2,
    polish_iters=0,
    c_init_scale=0.0,
    broyden_iters=16,
    broyden_rank=16,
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
