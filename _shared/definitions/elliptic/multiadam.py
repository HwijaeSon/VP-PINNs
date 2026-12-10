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

import matplotlib

import matplotlib.pyplot as plt

from tqdm.auto import trange

Tensor = torch.Tensor

import torch, os

@dataclass
class Config:
    seed: int = 42
    noise_level: float = 0.00

    nx: int = 100
    ny: int = 100

    hidden_dims_u: Tuple[int, ...] = (2, 20, 20, 20, 20, 1)   # (x,y) -> u
    hidden_dims_f: Tuple[int, ...] = (2, 20, 20, 20, 20, 1)   # (x,y) -> f

    n_pde: int = 4096
    n_bc: int = 1024
    use_full_observation: bool = True
    n_obs: int = 1024

    # observation subdomain D
    obs_x0: float = 0.25
    obs_x1: float = 0.75
    obs_y0: float = 0.50
    obs_y1: float = 0.75

    # Loss weights.
    # NOTE: under MultiAdam a weight on a loss that is ALONE in its group is a
    # complete no-op -- the constant cancels between m_hat and sqrt(v_hat).
    # Setting weight_obs=100 would therefore change only the Adam control and
    # make the comparison asymmetric.  Keep 1.0 unless you understand this.
    weight_pde: float = 1.0
    weight_bc: float = 1.0
    weight_obs: float = 100.0

    epochs: int = 400_000
    optimizer_u: str = "multiadam"      # "multiadam" | "adam"
    group_mode: str = "3group"          # "3group" = PDE / BC / obs
    lr_u: float = 1.0e-4                # matched to the VP comparison setting
    betas: Tuple[float, float] = (0.99, 0.99)
    eps: float = 1.0e-8
    lr_f: float = 1.0e-4                # separate Adam on the source net

    log_every: int = 100
    print_every: int = 1000
    plot_every: int = 10_000
    checkpoint_every: int = 10_000
    output_dir: str = "elliptic_multiadam_results_neu_seed42_noise0"
    run_name: str = "nn_source"
    dtype: str = "float32"
    smoke_test: bool = False

    def apply_smoke_test(self) -> "Config":
        if not self.smoke_test:
            return self
        self.nx = self.ny = 16
        self.hidden_dims_u = (2, 10, 10, 1)
        self.hidden_dims_f = (2, 10, 10, 1)
        self.epochs = 60
        self.n_pde, self.n_bc, self.n_obs = 64, 32, 32
        self.log_every, self.print_every = 5, 20
        self.plot_every, self.checkpoint_every = 40, 40
        return self

def set_seed(seed: int) -> None:
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)

class MLP(nn.Module):
    def __init__(self, hidden_dims: Sequence[int]):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(hidden_dims[i], hidden_dims[i + 1])
            for i in range(len(hidden_dims) - 1))
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.act = nn.Tanh()

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
        return self.layers[-1](x)

def exact_u(x: Tensor, y: Tensor) -> Tensor:
    return torch.sin(torch.pi * x) + y ** 3

def exact_c(x: Tensor, y: Tensor) -> Tensor:
    return torch.exp(-30.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))

def exact_f(x: Tensor, y: Tensor) -> Tensor:
    """f = -div(c grad u) + c u  for the fields above (standard operator)."""
    c = exact_c(x, y)
    bracket = ((torch.pi ** 2 + 1.0) * torch.sin(torch.pi * x)
               + 60.0 * torch.pi * (x - 0.5) * torch.cos(torch.pi * x)
               + 180.0 * (y - 0.5) * (y ** 2)
               + y ** 3 - 6.0 * y)
    return c * bracket

def derivative(y: Tensor, x: Tensor) -> Tensor:
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                               create_graph=True, retain_graph=True)[0]

def state_operator(model_u: nn.Module, xy: Tensor, c_field: Tensor
                   ) -> Tuple[Tensor, Tensor]:
    """Return (u_theta, d_theta) with the STANDARD operator
       d_theta = -[ d/dx(c u_x) + d/dy(c u_y) ] + c u ."""
    u = model_u(xy)
    grad_u = derivative(u, xy)
    u_x, u_y = grad_u[:, 0:1], grad_u[:, 1:2]
    flux_x = c_field * u_x
    flux_y = c_field * u_y
    dfx_dx = derivative(flux_x, xy)[:, 0:1]
    dfy_dy = derivative(flux_y, xy)[:, 1:2]
    return u, -(dfx_dx + dfy_dy) + c_field * u

def verify_operator(config: Config, device: torch.device) -> float:
    """Residual of the exact triple (u, c, f); should be ~0 up to autograd
    precision.  A large value means the operator does not match exact_f."""
    n = 64
    x = torch.linspace(0.05, 0.95, n, device=device)
    y = torch.linspace(0.05, 0.95, n, device=device)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1).requires_grad_(True)
    c = exact_c(xy[:, 0], xy[:, 1]).reshape(-1, 1)

    class _Exact(nn.Module):
        def forward(self, p): return exact_u(p[:, 0], p[:, 1]).reshape(-1, 1)

    _, d = state_operator(_Exact(), xy, c)
    f = exact_f(xy[:, 0], xy[:, 1]).reshape(-1, 1)
    return float((d - f).abs().max())

def make_problem_data(config: Config, device: torch.device) -> Dict[str, Tensor]:
    x = torch.linspace(0.0, 1.0, config.nx, device=device)
    y = torch.linspace(0.0, 1.0, config.ny, device=device)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    all_xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1).detach()

    on_bdry = ((all_xy[:, 0] == 0.0) | (all_xy[:, 0] == 1.0)
               | (all_xy[:, 1] == 0.0) | (all_xy[:, 1] == 1.0))
    interior = ~on_bdry
    in_obs = ((all_xy[:, 0] >= config.obs_x0) & (all_xy[:, 0] <= config.obs_x1)
              & (all_xy[:, 1] >= config.obs_y0) & (all_xy[:, 1] <= config.obs_y1))

    bc_pool = all_xy[on_bdry]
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
        "pde_pool": all_xy[interior],
        "bc_pool": bc_pool,
        "normals_pool": normals_pool,
        "u_bc_flux_pool": u_bc_flux_pool,
        "obs_pool": all_xy[in_obs],
        "u_exact_all": exact_u(all_xy[:, 0], all_xy[:, 1]).reshape(-1, 1),
        "f_exact_all": exact_f(all_xy[:, 0], all_xy[:, 1]).reshape(-1, 1),
        "c_all": exact_c(all_xy[:, 0], all_xy[:, 1]).reshape(-1, 1),
    }

def fixed_subsample(pool: Tensor, size: int, gen: torch.Generator) -> Tensor:
    if size >= len(pool):
        return pool.detach().clone()
    idx = torch.randperm(len(pool), generator=gen, device=pool.device)[:size]
    return pool[idx].detach().clone()

def build_training_sets(config: Config, data: Dict[str, Tensor],
                        device: torch.device) -> Dict[str, Tensor]:
    gen = torch.Generator(device=device)
    gen.manual_seed(config.seed + 101)
    pde = fixed_subsample(data["pde_pool"], config.n_pde, gen)
    if config.n_bc >= len(data["bc_pool"]):
        bc_idx = torch.arange(len(data["bc_pool"]), device=device)
    else:
        bc_idx = torch.randperm(len(data["bc_pool"]), generator=gen, device=device)[:config.n_bc]
    bc = data["bc_pool"][bc_idx].detach().clone()
    normals = data["normals_pool"][bc_idx].detach().clone()
    u_bc_flux = data["u_bc_flux_pool"][bc_idx].detach().clone()
    obs = (data["obs_pool"].detach().clone() if config.use_full_observation
           else fixed_subsample(data["obs_pool"], config.n_obs, gen))
    return {"pde": pde, "bc": bc, "obs": obs,
            "c_pde": exact_c(pde[:, 0], pde[:, 1]).reshape(-1, 1),
            "normals": normals, "u_bc_flux": u_bc_flux,
            "u_obs": exact_u(obs[:, 0], obs[:, 1]).reshape(-1, 1)}

class MultiAdam:
    """step() is split into compute_grads() / apply_grads() so a second
    optimizer over *different* parameters can read its gradients from the same
    graph BEFORE any parameter is modified in place."""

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
        assert len(group_losses) == self.n, \
            f"expected {self.n} group losses, got {len(group_losses)}"
        out = []
        for loss in group_losses:
            g = torch.autograd.grad(loss, self.p, retain_graph=True,
                                    create_graph=False, allow_unused=True)
            # A group need not involve every parameter; its true gradient there
            # is exactly zero.  Zeros keep the per-group lists index-aligned.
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
        gn_sq = torch.zeros(self.n, device=dev)     # stays on GPU: no sync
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
        """Call only at logging time -- this is where the GPU sync happens."""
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

@torch.no_grad()
def relative_l2(pred: Tensor, exact: Tensor) -> float:
    return float(torch.linalg.vector_norm(pred - exact)
                 / (torch.linalg.vector_norm(exact) + 1e-30))

@torch.no_grad()
def full_metrics(model_u, model_f, data) -> Dict[str, float]:
    """Evaluated on the FULL nx*ny grid -- disjoint from the subsampled
    training collocation sets."""
    model_u.eval(); model_f.eval()
    u_pred = model_u(data["all_xy"])
    f_pred = model_f(data["all_xy"])
    u_true, f_true = data["u_exact_all"], data["f_exact_all"]
    out = {
        "err_u":    float(torch.mean((u_pred - u_true) ** 2)),
        "err_f":    float(torch.mean((f_pred - f_true) ** 2)),
        "rel_u":    relative_l2(u_pred, u_true),
        "rel_f":    relative_l2(f_pred, f_true),
        "u_std":    float(u_pred.std()),         # collapse watch
        "f_absmax": float(f_pred.abs().max()),
    }
    model_u.train(); model_f.train()
    return out

@torch.no_grad()
def _fields(model_u, model_f, data, config):
    model_u.eval(); model_f.eval()
    nx, ny = config.nx, config.ny
    u_pred = model_u(data["all_xy"]).reshape(nx, ny).cpu().numpy()
    f_pred = model_f(data["all_xy"]).reshape(nx, ny).cpu().numpy()
    u_true = data["u_exact_all"].reshape(nx, ny).cpu().numpy()
    f_true = data["f_exact_all"].reshape(nx, ny).cpu().numpy()
    model_u.train(); model_f.train()
    return u_pred, u_true, f_pred, f_true

def plot_progress(model_u, model_f, data, logs, config, epoch, group_names,
                  tag, save_path=None, show=False):
    u_pred, u_true, f_pred, f_true = _fields(model_u, model_f, data, config)
    ep = logs["epoch"]

    fig, axes = plt.subplots(3, 4, figsize=(21, 14))
    fig.suptitle(f"{tag} | epoch {epoch} | rel_u={logs['rel_u'][-1]:.3e}  "
                 f"rel_f={logs['rel_f'][-1]:.3e} | u_std={logs['u_std'][-1]:.2e}  "
                 f"|f|max={logs['f_absmax'][-1]:.2e}",
                 fontsize=14, fontweight="bold")

    # row 0 : u
    im = axes[0, 0].pcolormesh(u_pred, cmap="viridis")
    plt.colorbar(im, ax=axes[0, 0]); axes[0, 0].set_title("u predicted")
    im = axes[0, 1].pcolormesh(u_true, cmap="viridis")
    plt.colorbar(im, ax=axes[0, 1]); axes[0, 1].set_title("u exact")
    d = np.abs(u_pred - u_true)
    im = axes[0, 2].pcolormesh(d, cmap="hot")
    plt.colorbar(im, ax=axes[0, 2]); axes[0, 2].set_title(f"|u err| max={d.max():.2e}")
    ax = axes[0, 3]
    ax.semilogy(ep, logs["rel_u"], label="u", color="steelblue")
    ax.semilogy(ep, logs["rel_f"], label="f", color="tomato")
    ax.axhline(1.0, color="gray", ls="--", lw=.8)
    ax.legend(fontsize=8); ax.set_xlabel("epoch")
    ax.set_title("relative L2  (1.0 = trivial)")

    # row 1 : f
    im = axes[1, 0].pcolormesh(f_pred, cmap="viridis")
    plt.colorbar(im, ax=axes[1, 0]); axes[1, 0].set_title("f predicted")
    im = axes[1, 1].pcolormesh(f_true, cmap="viridis")
    plt.colorbar(im, ax=axes[1, 1]); axes[1, 1].set_title("f exact")
    d = np.abs(f_pred - f_true)
    im = axes[1, 2].pcolormesh(d, cmap="hot")
    plt.colorbar(im, ax=axes[1, 2]); axes[1, 2].set_title(f"|f err| max={d.max():.2e}")
    ax = axes[1, 3]
    ax.semilogy(ep, logs["err_u"], label="u MSE", color="steelblue")
    ax.semilogy(ep, logs["err_f"], label="f MSE", color="tomato")
    ax.legend(fontsize=8); ax.set_xlabel("epoch")
    ax.set_title(f"MSE errors  (total {logs['train_time_s'][-1]:.0f}s)")

    # row 2 : optimization diagnostics
    ax = axes[2, 0]
    for key, lab in [("loss_pde", "PDE"), ("loss_bc", "BC"), ("loss_obs", "obs")]:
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
    ax.semilogy(ep, logs["u_std"], label="std(u_pred)")
    ax.semilogy(ep, logs["f_absmax"], label="max|f_pred|")
    ax.legend(fontsize=8); ax.set_xlabel("epoch")
    ax.set_title("collapse watch (both -> 0 = trivial)")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.show() if show else plt.close(fig)

GROUP_SPECS = {"3group": ["PDE", "BC", "obs"]}

def _fresh_logs() -> Dict[str, list]:
    return {k: [] for k in
            ("epoch", "loss_total", "loss_pde", "loss_bc", "loss_obs",
             "err_u", "err_f", "rel_u", "rel_f", "u_std", "f_absmax",
             "group_grad_norm", "group_update_norm", "train_time_s")}

def train(config: Config, device: Optional[torch.device] = None,
          show_plots: bool = False, resume: bool = True,
          require_gpu: bool = True):
    assert config.group_mode in GROUP_SPECS
    assert config.optimizer_u in {"multiadam", "adam"}
    group_names = GROUP_SPECS[config.group_mode]
    n_groups = len(group_names)

    config = config.apply_smoke_test()
    set_seed(config.seed)
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if require_gpu and device.type == "cpu":
        raise RuntimeError(
            "CUDA unavailable -> this would silently run on CPU (~100x slower). "
            f"cuda.is_available={torch.cuda.is_available()}, "
            f"device_count={torch.cuda.device_count()}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}. "
            "Fix the device, or pass require_gpu=False to run on CPU anyway.")
    dtype = torch.float64 if config.dtype == "float64" else torch.float32
    torch.set_default_dtype(dtype)

    net_sig = (f"u{'-'.join(map(str, config.hidden_dims_u))}"
               f"_f{'-'.join(map(str, config.hidden_dims_f))}")
    tag = (f"{'smoke_' if config.smoke_test else ''}"
           f"{config.optimizer_u}_{config.group_mode}"
           f"_lru{config.lr_u:g}_lrf{config.lr_f:g}_{net_sig}")
    out_dir = Path(config.output_dir) / config.run_name / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as fp:
        json.dump({**asdict(config), "device": str(device)}, fp, indent=2, default=str)

    op_err = verify_operator(config, device)
    print(f"[{tag}] device={device} epochs={config.epochs} groups={group_names}")
    print(f"[{tag}] operator consistency check: max|L[u_exact] - f_exact| = {op_err:.3e}")
    if op_err > 1e-3:
        print(f"[{tag}] WARNING: operator does NOT match exact_f.")

    data = make_problem_data(config, device)
    tr = build_training_sets(config, data, device)

    # --- noise injection (obs 타겟에만, 1회 고정) ---
    if config.noise_level > 0:
        gen = torch.Generator(device=device).manual_seed(config.seed)
        u_obs_clean = tr["u_obs"]
        scale = u_obs_clean.abs().max()
        std   = config.noise_level * scale
        noise = torch.randn(u_obs_clean.shape, generator=gen,
                            device=device, dtype=u_obs_clean.dtype) * std
        tr["u_obs"] = (u_obs_clean + noise).detach()
        print(f"[{tag}] noise={config.noise_level:.0%} | std={std.item():.3e} "
              f"| max|u_obs|={scale.item():.3e}")

    model_u = MLP(config.hidden_dims_u).to(device=device, dtype=dtype)
    model_f = MLP(config.hidden_dims_f).to(device=device, dtype=dtype)
    params_u, params_f = list(model_u.parameters()), list(model_f.parameters())

    if config.optimizer_u == "multiadam":
        opt_u = MultiAdam(params_u, n_groups=n_groups, lr=config.lr_u,
                          betas=config.betas, eps=config.eps)
    else:
        opt_u = torch.optim.Adam(params_u, lr=config.lr_u)
    opt_f = torch.optim.Adam(params_f, lr=config.lr_f)

    w_pde, w_bc, w_obs = config.weight_pde, config.weight_bc, config.weight_obs

    logs = _fresh_logs()
    best = {"rel_f": float("inf"), "rel_u": float("nan"), "epoch": -1}
    elapsed, start_epoch = 0.0, 0

    cfg_sig = {"hidden_dims_u": list(config.hidden_dims_u),
               "hidden_dims_f": list(config.hidden_dims_f),
               "nx": config.nx, "ny": config.ny, "n_pde": config.n_pde,
               "n_bc": config.n_bc, "group_mode": config.group_mode,
               "optimizer_u": config.optimizer_u, "lr_u": config.lr_u,
               "lr_f": config.lr_f, "seed": config.seed,
               "operator_version": "full_divergence_v2"}

    ckpt_path = out_dir / "checkpoint.pth"
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        if ck.get("cfg_sig") != cfg_sig:
            print(f"[{tag}] checkpoint config mismatch -> ignoring, starting fresh.")
        else:
            model_u.load_state_dict(ck["model_u"])
            model_f.load_state_dict(ck["model_f"])
            opt_f.load_state_dict(ck["opt_f"])
            opt_u.load(ck["opt_u"]) if config.optimizer_u == "multiadam" \
                else opt_u.load_state_dict(ck["opt_u"])
            logs, elapsed, best = ck["logs"], ck["elapsed"], ck["best"]
            start_epoch = ck["epoch"] + 1
            if start_epoch >= config.epochs:
                print(f"[{tag}] already finished.")
                return logs, model_u, model_f, data
            print(f"[{tag}] resuming from epoch {start_epoch}")

    pbar = trange(start_epoch, config.epochs, desc=tag)
    for epoch in pbar:
        t0 = time.perf_counter()                       # ---- timed region ----

        pde_xy = tr["pde"].detach().clone().requires_grad_(True)
        # Keep c connected to pde_xy so divergence includes grad(c).grad(u).
        c_pde = exact_c(pde_xy[:, 0], pde_xy[:, 1]).reshape(-1, 1)
        _, d_theta = state_operator(model_u, pde_xy, c_pde)
        f_on_pde = model_f(pde_xy)
        loss_pde = 0.5 * torch.mean((d_theta - f_on_pde) ** 2)
        bc_pts = tr["bc"].detach().clone().requires_grad_(True)
        _u_bc_pred = model_u(bc_pts)
        _grad_u_bc = torch.autograd.grad(_u_bc_pred, bc_pts,
                                         grad_outputs=torch.ones_like(_u_bc_pred),
                                         create_graph=True)[0]
        _du_dn = (_grad_u_bc[:, 0:1] * tr["normals"][:, 0:1]
                  + _grad_u_bc[:, 1:2] * tr["normals"][:, 1:2])
        loss_bc = 0.5 * torch.mean((_du_dn - tr["u_bc_flux"]) ** 2)
        loss_obs = 0.5 * torch.mean((model_u(tr["obs"]) - tr["u_obs"]) ** 2)

        group_losses = [w_pde * loss_pde, w_bc * loss_bc, w_obs * loss_obs]
        loss_total = sum(group_losses)

        # 1) compute ALL gradients before any parameter is modified in place
        grads_f = torch.autograd.grad(w_pde * loss_pde, params_f,
                                      retain_graph=True, allow_unused=True)
        grads_u = (opt_u.compute_grads(group_losses)
                   if config.optimizer_u == "multiadam"
                   else torch.autograd.grad(loss_total, params_u,
                                            retain_graph=True, allow_unused=True))

        # 2) then apply both optimizers
        opt_f.zero_grad(set_to_none=False)
        for p, g in zip(params_f, grads_f):
            p.grad = g.clone() if g is not None else torch.zeros_like(p)
        opt_f.step()

        if config.optimizer_u == "multiadam":
            opt_u.apply_grads(grads_u)
        else:
            opt_u.zero_grad(set_to_none=False)
            for p, g in zip(params_u, grads_u):
                p.grad = g.clone() if g is not None else torch.zeros_like(p)
            opt_u.step()

        elapsed += time.perf_counter() - t0            # ---- end timed region ----

        if epoch % config.log_every == 0 or epoch == config.epochs - 1:
            m = full_metrics(model_u, model_f, data)
            logs["epoch"].append(epoch)
            logs["loss_total"].append(float(loss_total))
            logs["loss_pde"].append(float(loss_pde))
            logs["loss_bc"].append(float(loss_bc))
            logs["loss_obs"].append(float(loss_obs))
            for k in ("err_u", "err_f", "rel_u", "rel_f", "u_std", "f_absmax"):
                logs[k].append(m[k])
            if config.optimizer_u == "multiadam":
                gn, un = opt_u.group_norms()
                logs["group_grad_norm"].append(gn)
                logs["group_update_norm"].append(un)
            else:
                logs["group_grad_norm"].append([])
                logs["group_update_norm"].append([])
            logs["train_time_s"].append(elapsed)

            if not (np.isfinite(m["rel_f"]) and np.isfinite(float(loss_total))):
                print(f"\n[{tag}] non-finite at epoch {epoch}; aborting."); break

            if m["rel_f"] < best["rel_f"]:
                best = {"rel_f": m["rel_f"], "rel_u": m["rel_u"], "epoch": epoch}
                torch.save({"epoch": epoch, "model_u": model_u.state_dict(),
                            "model_f": model_f.state_dict(), "metrics": m},
                           out_dir / "best_checkpoint.pth")

        if epoch % config.print_every == 0 or epoch == config.epochs - 1:
            pbar.set_postfix(loss=f"{float(loss_total):.2e}",
                             rel_u=f"{logs['rel_u'][-1]:.2e}",
                             rel_f=f"{logs['rel_f'][-1]:.2e}",
                             t=f"{elapsed:.0f}s")

        if config.plot_every > 0 and epoch > 0 and epoch % config.plot_every == 0:
            plot_progress(model_u, model_f, data, logs, config, epoch,
                          group_names, tag,
                          save_path=out_dir / f"progress_{epoch}.png", show=show_plots)

        if config.checkpoint_every > 0 and epoch > 0 \
                and epoch % config.checkpoint_every == 0:
            torch.save({"epoch": epoch, "model_u": model_u.state_dict(),
                        "model_f": model_f.state_dict(),
                        "opt_u": opt_u.state() if config.optimizer_u == "multiadam"
                                 else opt_u.state_dict(),
                        "opt_f": opt_f.state_dict(), "logs": logs,
                        "elapsed": elapsed, "best": best,
                        "cfg_sig": cfg_sig}, ckpt_path)

    plot_progress(model_u, model_f, data, logs, config, logs["epoch"][-1],
                  group_names, tag,
                  save_path=out_dir / "progress_final.png", show=show_plots)
    with (out_dir / "logs.json").open("w", encoding="utf-8") as fp:
        json.dump(logs, fp, indent=2)
    n_run = logs["epoch"][-1] + 1
    summary = {"tag": tag, "operator_check": op_err,
               "final": {k: logs[k][-1] for k in
                         ("rel_u", "rel_f", "err_u", "err_f", "u_std", "f_absmax")},
               "best": best, "total_train_time_s": elapsed,
               "epochs_run": n_run, "sec_per_epoch": elapsed / max(1, n_run)}
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    print(f"[{tag}] final L2_u={logs['rel_u'][-1]:.4e} L2_f={logs['rel_f'][-1]:.4e}"
          f" | best rel_f={best['rel_f']:.4e} @{best['epoch']}"
          f" | {elapsed:.1f}s ({summary['sec_per_epoch']*1e3:.2f} ms/ep)")
    if logs["f_absmax"][-1] < 1e-3 and logs["u_std"][-1] < 1e-2:
        print(f"[{tag}] WARNING: collapsed to a trivial solution.")
    return logs, model_u, model_f, data

import torch

def verify_degenerate_to_adam(device=None, iters=300, lr=1e-3,
                              betas=(0.99, 0.99), eps=1e-8, tol=1e-5):
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    net_a = MLP((2, 16, 16, 1)).to(device)          # MultiAdam(n_groups=1)
    net_b = MLP((2, 16, 16, 1)).to(device)          # torch Adam
    net_b.load_state_dict(net_a.state_dict())       # 동일 초기값

    opt_a = MultiAdam(list(net_a.parameters()), n_groups=1,
                      lr=lr, betas=betas, eps=eps)
    opt_b = torch.optim.Adam(net_b.parameters(), lr=lr, betas=betas, eps=eps)

    x = torch.rand(64, 2, device=device)
    y = torch.sin(3 * x[:, :1]) + x[:, 1:] ** 2

    worst = 0.0
    for it in range(1, iters + 1):
        loss_a = 0.5 * ((net_a(x) - y) ** 2).mean()
        opt_a.step([loss_a])                        # 그룹 1개짜리 리스트

        loss_b = 0.5 * ((net_b(x) - y) ** 2).mean()
        opt_b.zero_grad(); loss_b.backward(); opt_b.step()

        d = max((pa - pb).abs().max().item()
                for pa, pb in zip(net_a.parameters(), net_b.parameters()))
        worst = max(worst, d)
        if it % 50 == 0:
            print(f"  it={it:4d}  loss={loss_a.item():.6e}  max|Δparam|={d:.3e}")

    print(f"\nMAX param diff over {iters} steps = {worst:.3e}")
    if worst < tol:
        print("PASS — MultiAdam(n_groups=1) reduces exactly to Adam")
    else:
        print("FAIL — check eps placement / bias correction / lr scaling")
    return worst

import sys, os, torch, torch.nn as nn

import torch, torch.nn as nn

def verify_against_author(n_groups=3, steps=10, lr=1e-3,
                          betas=(0.99, 0.99), eps=1e-8, tol=1e-6):
    torch.manual_seed(0)
    shapes = [(20, 2), (20,), (20, 20), (20,), (1, 20), (1,)]

    init = [torch.randn(s) for s in shapes]
    mine = MultiAdam([nn.Parameter(p.clone()) for p in init],
                     n_groups=n_groups, lr=lr, betas=betas, eps=eps)
    params_auth = [p.clone() for p in init]

    # 저자 sadam 이 요구하는 외부 state 버퍼
    ea    = [[torch.zeros(s) for s in shapes] for _ in range(n_groups)]
    eas   = [[torch.zeros(s) for s in shapes] for _ in range(n_groups)]
    mx    = [[torch.zeros(s) for s in shapes] for _ in range(n_groups)]
    agg_a = [torch.zeros(s) for s in shapes]
    agg_s = [torch.zeros(s) for s in shapes]
    gw    = torch.ones(n_groups) / n_groups          # Algorithm 2 default

    worst = 0.0
    for it in range(1, steps + 1):
        # 그룹마다 스케일이 3자릿수 다른 gradient
        # -> 그룹별 정규화가 실제로 작동하는 상황에서 비교
        grads = [[torch.randn(s) * (10.0 ** (g - 1)) for s in shapes]
                 for g in range(n_groups)]

        mine.apply_grads([[g.clone() for g in grp] for grp in grads])
        author_sadam(params_auth,
                     [[g.clone() for g in grp] for grp in grads],
                     ea, eas, mx, agg_a, agg_s,
                     [it] * len(shapes),
                     amsgrad=False, beta1=betas[0], beta2=betas[1],
                     lr=lr, weight_decay=0, eps=eps, maximize=False,
                     group_weights=gw, agg_momentum=False,
                     agg_beta1=0, agg_beta2=0)

        d = max((a.detach() - b).abs().max().item()
                for a, b in zip(mine.p, params_auth))
        worst = max(worst, d)
        print(f"  step {it:2d}: max|mine - author| = {d:.3e}")

    print(f"\nMAX DIFF over {steps} steps = {worst:.3e}")
    if worst < tol:
        print("PASS — numerically identical to the authors' implementation")
    else:
        print("FAIL — trace which term diverges (bias correction? eps? gw?)")
    return worst
