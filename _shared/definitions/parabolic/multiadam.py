# Native benchmark definitions. Training entry points are excluded.
from __future__ import annotations

from dataclasses import asdict

from pathlib import Path

from typing import Dict, Optional, Tuple

import json, math, time

import numpy as np

import torch

import torch.nn as nn

from torch.optim import Optimizer

import matplotlib.pyplot as plt

from tqdm.auto import trange

from vp_pinn_core import (
    VPConfig, MLP,
    make_problem_data, build_training_sets, state_operator,
    exact_solution_g, set_seed,
)

Tensor = torch.Tensor

def _sadam(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs,
           agg_exp_avg, agg_exp_avg_sqs, state_steps, *, amsgrad,
           beta1, beta2, lr, weight_decay, eps, maximize, group_weights,
           agg_momentum, agg_beta1, agg_beta2, update_norm_sq=None):
    n_groups, n_params = len(grads), len(grads[0])
    grads_cat, ea_cat, eas_cat, mx_cat = [], [], [], []
    for i in range(n_params):
        grads_cat.append(torch.stack([grads[j][i] for j in range(n_groups)]))
        ea_cat.append(torch.stack([exp_avgs[j][i] for j in range(n_groups)]))
        eas_cat.append(torch.stack([exp_avg_sqs[j][i] for j in range(n_groups)]))
        if amsgrad:
            mx_cat.append(torch.stack([max_exp_avg_sqs[j][i] for j in range(n_groups)]))

    for i, param in enumerate(params):
        grad = grads_cat[i] if not maximize else -grads_cat[i]
        exp_avg, exp_avg_sq = ea_cat[i], eas_cat[i]
        step = state_steps[i]
        bc1 = 1 - beta1 ** step
        bc2 = 1 - beta2 ** step
        if weight_decay != 0:
            grad = grad.add(param.unsqueeze(0), alpha=weight_decay)
        exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad.conj(), value=1 - beta2)
        if amsgrad:
            torch.maximum(mx_cat[i], exp_avg_sq, out=mx_cat[i])
            denom = (mx_cat[i].sqrt() / math.sqrt(bc2)).add_(eps)
        else:
            denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
        step_size = lr / bc1
        update_raw = exp_avg / denom                       # (n_groups, *shape)

        if update_norm_sq is not None:                     # diagnostic
            update_norm_sq += update_raw.reshape(n_groups, -1).pow(2).sum(dim=1)

        update = (update_raw * group_weights.view((-1,) + (1,) * (exp_avg.dim() - 1))).sum(dim=0)
        if agg_momentum:
            b1_, b2_ = 1 - agg_beta1 ** step, 1 - agg_beta2 ** step
            agg_exp_avg[i].mul_(agg_beta1).add_(update, alpha=1 - agg_beta1)
            agg_exp_avg_sqs[i].mul_(agg_beta2).addcmul_(update, update.conj(), value=1 - agg_beta2)
            denom = (agg_exp_avg_sqs[i].sqrt() / math.sqrt(b2_)).add_(eps)
            update = agg_exp_avg[i] / b1_ / denom
        param -= step_size * update

    for i in range(n_groups):
        for j in range(n_params):
            exp_avgs[i][j].copy_(ea_cat[j][i])
            exp_avg_sqs[i][j].copy_(eas_cat[j][i])
            if amsgrad:
                max_exp_avg_sqs[i][j].copy_(mx_cat[j][i])

class MultiAdam(Optimizer):
    """step(group_losses): list of scalar losses, one per group.

    Diagnostics available after each step:
      last_group_grad_norm   : raw ||grad_i|| per group
      last_group_update_norm : ||m_hat_i/(sqrt(v_hat_i)+eps)|| per group.
                               Normalized, this is MultiAdam's implied weighting
                               (cf. Fig. 4-5 of the paper).
    """
    def __init__(self, params, n_groups, lr=1e-3, betas=(0.99, 0.99), eps=1e-8,
                 weight_decay=0, amsgrad=False, maximize=False,
                 group_weights=None, agg_momentum=False, agg_betas=None):
        if agg_momentum and agg_betas is None:
            raise ValueError("agg_betas required when agg_momentum=True")
        if not agg_momentum:
            agg_betas = (0, 0)
        self.is_init_state = True
        self.n_groups = n_groups
        self.betas = betas
        self.lr = lr
        self.group_weights = (torch.ones(n_groups) / n_groups if group_weights is None
                              else torch.tensor(group_weights, dtype=torch.float32))
        self.last_group_grad_norm = [0.0] * n_groups
        self.last_group_update_norm = [0.0] * n_groups
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                      weight_decay=weight_decay, amsgrad=amsgrad,
                                      maximize=maximize, agg_momentum=agg_momentum,
                                      agg_betas=agg_betas))

    def init_states(self):
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                st["step"] = 0
                st["exp_avg"] = [torch.zeros_like(p) for _ in range(self.n_groups)]
                st["exp_avg_sq"] = [torch.zeros_like(p) for _ in range(self.n_groups)]
                st["max_exp_avg_sq"] = [torch.zeros_like(p) for _ in range(self.n_groups)]
                st["agg_exp_avg"] = torch.zeros_like(p)
                st["agg_exp_avg_sqs"] = torch.zeros_like(p)
        self.is_init_state = False

    def step(self, group_losses):
        assert len(group_losses) == self.n_groups
        if self.is_init_state:
            self.init_states()
        self.zero_grad(set_to_none=False)

        grads_g, ea_g, eas_g, mx_g = [], [], [], []
        agg_a, agg_s = [], []
        grad_norm_sq = [0.0] * self.n_groups

        for i, loss in enumerate(group_losses):
            loss.backward(retain_graph=True)
            for group in self.param_groups:
                grads, ea, eas, mx = [], [], [], []
                for p in group["params"]:
                    # A group may not touch every parameter (model_f appears only
                    # in L_pde). Substituting a zero gradient keeps the per-group
                    # lists aligned — otherwise _sadam's indexing misaligns.
                    g_p = p.grad.clone() if p.grad is not None else torch.zeros_like(p)
                    grads.append(g_p)
                    grad_norm_sq[i] += float(g_p.pow(2).sum())
                    if p.grad is not None:
                        p.grad.zero_()
                    st = self.state[p]
                    ea.append(st["exp_avg"][i]); eas.append(st["exp_avg_sq"][i])
                    if group["amsgrad"]:
                        mx.append(st["max_exp_avg_sq"][i])
                    if group["agg_momentum"]:
                        agg_a.append(st["agg_exp_avg"]); agg_s.append(st["agg_exp_avg_sqs"])
                grads_g.append(grads); ea_g.append(ea); eas_g.append(eas); mx_g.append(mx)

        self.last_group_grad_norm = [s ** 0.5 for s in grad_norm_sq]

        with torch.no_grad():
            for group in self.param_groups:
                pwg, steps = [], []
                for p in group["params"]:
                    pwg.append(p)
                    self.state[p]["step"] += 1
                    steps.append(self.state[p]["step"])
                b1, b2 = self.betas
                ab1, ab2 = group["agg_betas"]
                unsq = torch.zeros(self.n_groups, device=pwg[0].device)
                _sadam(pwg, grads_g, ea_g, eas_g, mx_g, agg_a, agg_s, steps,
                       amsgrad=group["amsgrad"], beta1=b1, beta2=b2, lr=self.lr,
                       weight_decay=group["weight_decay"], eps=group["eps"],
                       maximize=group["maximize"],
                       group_weights=self.group_weights.to(pwg[0].device),
                       agg_momentum=group["agg_momentum"],
                       agg_beta1=ab1, agg_beta2=ab2, update_norm_sq=unsq)
                self.last_group_update_norm = unsq.sqrt().tolist()

    def dump_state(self):
        out = {"is_init_state": self.is_init_state, "n_groups": self.n_groups, "state": []}
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p, {})
                if "step" not in st:
                    out["state"].append(None); continue
                out["state"].append({
                    "step": st["step"],
                    "exp_avg": [b.detach().cpu() for b in st["exp_avg"]],
                    "exp_avg_sq": [b.detach().cpu() for b in st["exp_avg_sq"]],
                    "max_exp_avg_sq": [b.detach().cpu() for b in st["max_exp_avg_sq"]],
                    "agg_exp_avg": st["agg_exp_avg"].detach().cpu(),
                    "agg_exp_avg_sqs": st["agg_exp_avg_sqs"].detach().cpu()})
        return out

    def load_dumped_state(self, out):
        self.is_init_state = out["is_init_state"]
        if self.is_init_state:
            return
        self.init_states()
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                saved = out["state"][idx]; idx += 1
                if saved is None:
                    continue
                st = self.state[p]; st["step"] = saved["step"]
                for k in range(self.n_groups):
                    st["exp_avg"][k].copy_(saved["exp_avg"][k].to(p.device))
                    st["exp_avg_sq"][k].copy_(saved["exp_avg_sq"][k].to(p.device))
                    st["max_exp_avg_sq"][k].copy_(saved["max_exp_avg_sq"][k].to(p.device))
                st["agg_exp_avg"].copy_(saved["agg_exp_avg"].to(p.device))
                st["agg_exp_avg_sqs"].copy_(saved["agg_exp_avg_sqs"].to(p.device))

@torch.no_grad()
def relative_l2(pred: Tensor, exact: Tensor) -> float:
    return float(torch.linalg.vector_norm(pred - exact) /
                 (torch.linalg.vector_norm(exact) + 1e-30))

@torch.no_grad()
def full_metrics(model_u, model_f, data, config) -> Dict[str, float]:
    """Evaluate on the FULL (nt,nx,ny) grid — separate from the subsampled
    training collocation sets."""
    model_u.eval(); model_f.eval()
    u_pred = model_u(data["all_txy"])
    f_pred = model_f(data["xy_eval"])
    u_true, f_true = data["u_exact_all"], data["f_exact_xy"]
    nxy = config.nx * config.ny
    out = {
        "err_u": float(torch.mean((u_pred - u_true) ** 2)),
        "err_u_final": float(torch.mean((u_pred[-nxy:] - u_true[-nxy:]) ** 2)),
        "err_f": float(torch.mean((f_pred - f_true) ** 2)),
        "rel_u": relative_l2(u_pred, u_true),
        "rel_u_final": relative_l2(u_pred[-nxy:], u_true[-nxy:]),
        "rel_f": relative_l2(f_pred, f_true),
    }
    model_u.train(); model_f.train()
    return out

@torch.no_grad()
def _fields(model_u, model_f, data, config):
    model_u.eval(); model_f.eval()
    nt, nx, ny = config.nt, config.nx, config.ny
    u_pred = model_u(data["all_txy"]).reshape(nt, nx, ny).cpu().numpy()
    u_true = data["u_exact_all"].reshape(nt, nx, ny).cpu().numpy()
    f_pred = model_f(data["xy_eval"]).reshape(nx, ny).cpu().numpy()
    f_true = data["f_exact_xy"].reshape(nx, ny).cpu().numpy()
    model_u.train(); model_f.train()
    return u_pred, u_true, f_pred, f_true

def plot_progress_multiadam(model_u, model_f, data, logs, config, epoch,
                            group_names, save_path=None, show=True):
    u_pred, u_true, f_pred, f_true = _fields(model_u, model_f, data, config)
    nt = config.nt
    t_idx = [0, nt // 3, 2 * nt // 3, nt - 1]
    t_val = np.linspace(0.0, config.t_final, nt)

    fig = plt.figure(figsize=(22, 13))
    gs = fig.add_gridspec(4, 6, hspace=0.42, wspace=0.32)
    fig.suptitle(f"MultiAdam (NN source) — parabolic inverse | epoch {epoch} | "
                 f"rel_f={logs['rel_f'][-1]:.3e}  rel_u={logs['rel_u'][-1]:.3e}",
                 fontsize=14, fontweight="bold")

    for j, k in enumerate(t_idx):
        ax = fig.add_subplot(gs[0, j])
        im = ax.pcolormesh(u_pred[k], cmap="viridis"); plt.colorbar(im, ax=ax)
        ax.set_title(f"u pred, t={t_val[k]:.2f}", fontsize=9)
        ax = fig.add_subplot(gs[1, j])
        d = np.abs(u_pred[k] - u_true[k])
        im = ax.pcolormesh(d, cmap="hot"); plt.colorbar(im, ax=ax)
        ax.set_title(f"|u err| t={t_val[k]:.2f}, max={d.max():.2e}", fontsize=9)

    ax = fig.add_subplot(gs[0, 4]); im = ax.pcolormesh(f_pred, cmap="viridis")
    plt.colorbar(im, ax=ax); ax.set_title("f predicted", fontsize=9)
    ax = fig.add_subplot(gs[0, 5]); im = ax.pcolormesh(f_true, cmap="viridis")
    plt.colorbar(im, ax=ax); ax.set_title("f exact", fontsize=9)
    ax = fig.add_subplot(gs[1, 4]); d = np.abs(f_pred - f_true)
    im = ax.pcolormesh(d, cmap="hot"); plt.colorbar(im, ax=ax)
    ax.set_title(f"|f err| max={d.max():.2e}", fontsize=9)
    ax = fig.add_subplot(gs[1, 5])
    ax.semilogy(logs["epoch"], logs["rel_u"], label="rel L2 u")
    ax.semilogy(logs["epoch"], logs["rel_f"], label="rel L2 f")
    ax.semilogy(logs["epoch"], logs["rel_u_final"], label="rel L2 u(T)", alpha=.7)
    ax.legend(fontsize=7); ax.set_title("relative L2", fontsize=9); ax.set_xlabel("epoch")

    ax = fig.add_subplot(gs[2, 0:2])
    for key, lab in [("loss_pde", "PDE"), ("loss_ic", "IC"),
                     ("loss_bc", "BC"), ("loss_obs", "obs")]:
        ax.semilogy(logs["epoch"], logs[key], label=lab)
    ax.legend(fontsize=7); ax.set_title("individual losses", fontsize=9); ax.set_xlabel("epoch")

    ax = fig.add_subplot(gs[2, 2:4])
    for gi, gname in enumerate(group_names):
        ax.semilogy(logs["epoch"], [v[gi] for v in logs["group_grad_norm"]], label=gname)
    ax.legend(fontsize=7); ax.set_title("raw gradient norm per group", fontsize=9)
    ax.set_xlabel("epoch")

    ax = fig.add_subplot(gs[2, 4:6])
    w = np.array(logs["group_update_norm"])
    w = w / (w.sum(axis=1, keepdims=True) + 1e-30)
    for gi, gname in enumerate(group_names):
        ax.plot(logs["epoch"], w[:, gi], label=gname)
    ax.set_ylim(0, 1); ax.legend(fontsize=7); ax.set_xlabel("epoch")
    ax.set_title("MultiAdam implied weight", fontsize=9)

    ax = fig.add_subplot(gs[3, 0:2])
    ax.plot(logs["epoch"], logs["train_time_s"], color="black")
    ax.set_title("cumulative training wall-clock (s)", fontsize=9); ax.set_xlabel("epoch")

    ax = fig.add_subplot(gs[3, 2:4])
    ax.semilogy(logs["epoch"], logs["loss_total"], color="black")
    ax.set_title("total loss (logged only)", fontsize=9); ax.set_xlabel("epoch")

    ax = fig.add_subplot(gs[3, 4:6])
    ax.semilogy(logs["train_time_s"], logs["rel_f"], label="rel L2 f")
    ax.semilogy(logs["train_time_s"], logs["rel_u"], label="rel L2 u")
    ax.legend(fontsize=7); ax.set_xlabel("wall-clock (s)")
    ax.set_title("error vs wall-clock (fair-cost view)", fontsize=9)

    if save_path is not None:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.show() if show else plt.close(fig)

def fresh_logs_ma() -> Dict[str, list]:
    return {"epoch": [], "loss_total": [], "loss_pde": [], "loss_ic": [],
            "loss_bc": [], "loss_obs": [],
            "err_u": [], "err_u_final": [], "err_f": [],
            "rel_u": [], "rel_u_final": [], "rel_f": [],
            "group_grad_norm": [], "group_update_norm": [], "train_time_s": []}

def train_multiadam_parabolic(
    config: VPConfig,
    hidden_dims_f: Tuple[int, ...] = (2, 20, 20, 20, 20, 1),
    run_name: str = "nn_source",
    group_mode: str = "3group",          # "3group" | "4group"
    lr_u: float = 1.0e-4,                # MultiAdam learning rate for u
    lr_f: float = 1.0e-4,                # Adam learning rate for f
    betas: Tuple[float, float] = (0.99, 0.99),
    device: Optional[torch.device] = None,
    show_plots: bool = True,
):
    assert group_mode in {"3group", "4group"}
    group_names = (["PDE", "IC+BC", "obs"] if group_mode == "3group"
                   else ["PDE", "IC", "BC", "obs"])
    n_groups = len(group_names)

    config = config.apply_smoke_test()
    set_seed(config.seed)
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if config.dtype == "float64" else torch.float32
    torch.set_default_dtype(dtype)

    out_dir = Path(config.output_dir) / run_name / f"multiadam_{group_mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as fp:
        json.dump({**asdict(config), "optimizer": "MultiAdam",
                   "source": "neural_network", "hidden_dims_f": list(hidden_dims_f),
                   "lr_u": lr_u, "lr_f": lr_f, "betas": list(betas),
                   "group_mode": group_mode}, fp, indent=2)

    data = make_problem_data(config, device)
    train = build_training_sets(config, data, device)

    model_u = MLP(config.hidden_dims_u).to(device=device, dtype=dtype)
    model_f = MLP(hidden_dims_f).to(device=device, dtype=dtype)   # f_phi(x, y)

    params_u = list(model_u.parameters())
    params_f = list(model_f.parameters())
    opt_u = MultiAdam(params_u, n_groups=n_groups, lr=lr_u, betas=betas)
    opt_f = torch.optim.Adam(params_f, lr=lr_f)

    # g(t) at the fixed PDE collocation points
    g_pde = exact_solution_g(train["pde"][:, 0]).reshape(-1, 1).detach()

    logs = fresh_logs_ma()
    best = {"rel_f": float("inf"), "epoch": -1}
    elapsed = 0.0
    pbar = trange(config.epochs, desc=f"MultiAdam-NN:{group_mode}")

    for epoch in pbar:
        t0 = time.perf_counter()                      # ---- timed region ----

        pde_txy = train["pde"].detach().clone().requires_grad_(True)
        _, d_theta = state_operator(model_u, pde_txy)          # u_t - u_xx - u_yy
        f_pred_pde = model_f(pde_txy[:, 1:3])                  # f(x, y)
        residual = d_theta - g_pde * f_pred_pde
        loss_pde = 0.5 * torch.mean(residual ** 2)

        loss_ic = 0.5 * torch.mean(model_u(train["ic"]) ** 2)
        loss_bc = 0.5 * torch.mean(model_u(train["bc"]) ** 2)
        loss_obs = 0.5 * torch.mean((model_u(train["obs"]) - train["u_obs"]) ** 2)

        w_pde, w_ic = config.weight_pde, config.weight_ic
        w_bc, w_obs = config.weight_bc, config.weight_obs
        if group_mode == "3group":
            group_losses = [w_pde * loss_pde,
                            w_ic * loss_ic + w_bc * loss_bc,
                            w_obs * loss_obs]
        else:
            group_losses = [w_pde * loss_pde, w_ic * loss_ic,
                            w_bc * loss_bc, w_obs * loss_obs]

        # f appears only in the PDE residual, so compute its PDE gradient
        # separately before MultiAdam updates the state-network parameters.
        grads_f = torch.autograd.grad(
            w_pde * loss_pde, params_f, retain_graph=True, allow_unused=False
        )

        # MultiAdam is applied only to the state network u.
        opt_u.step(group_losses)

        # Adam updates the inverse source network f using only L_pde.
        opt_f.zero_grad(set_to_none=True)
        for p, g in zip(params_f, grads_f):
            p.grad = g.detach()
        opt_f.step()

        elapsed += time.perf_counter() - t0           # ---- timed region end ----

        loss_total = (w_pde * loss_pde + w_ic * loss_ic
                      + w_bc * loss_bc + w_obs * loss_obs)      # logging only

        if epoch % config.log_every == 0 or epoch == config.epochs - 1:
            m = full_metrics(model_u, model_f, data, config)
            logs["epoch"].append(epoch)
            logs["loss_total"].append(loss_total.item())
            logs["loss_pde"].append(loss_pde.item())
            logs["loss_ic"].append(loss_ic.item())
            logs["loss_bc"].append(loss_bc.item())
            logs["loss_obs"].append(loss_obs.item())
            for k in ("err_u", "err_u_final", "err_f", "rel_u", "rel_u_final", "rel_f"):
                logs[k].append(m[k])
            logs["group_grad_norm"].append(list(opt_u.last_group_grad_norm))
            logs["group_update_norm"].append(list(opt_u.last_group_update_norm))
            logs["train_time_s"].append(elapsed)

            if not np.isfinite(m["rel_f"]) or not np.isfinite(loss_total.item()):
                print(f"\n[MultiAdam] non-finite at epoch {epoch}; aborting.")
                break

            if m["rel_f"] < best["rel_f"]:
                best = {"rel_f": m["rel_f"], "rel_u": m["rel_u"], "epoch": epoch}
                torch.save({"epoch": epoch, "model_u": model_u.state_dict(),
                            "model_f": model_f.state_dict(), "metrics": m},
                           out_dir / "best_checkpoint.pth")

        if epoch % config.print_every == 0 or epoch == config.epochs - 1:
            pbar.set_postfix(loss=f"{loss_total.item():.3e}",
                             L2_f=f"{logs['rel_f'][-1]:.3e}",
                             L2_u=f"{logs['rel_u'][-1]:.3e}",
                             t=f"{elapsed:.0f}s")

        if config.plot_every > 0 and epoch > 0 and epoch % config.plot_every == 0:
            plot_progress_multiadam(model_u, model_f, data, logs, config, epoch,
                                    group_names,
                                    save_path=out_dir / f"progress_{epoch}.png",
                                    show=show_plots)

        if config.checkpoint_every > 0 and epoch > 0 and epoch % config.checkpoint_every == 0:
            torch.save({"epoch": epoch, "model_u": model_u.state_dict(),
                        "model_f": model_f.state_dict(),
                        "opt_u_state": opt_u.dump_state(), "opt_f_state": opt_f.state_dict(),
                        "logs": logs,
                        "elapsed": elapsed}, out_dir / "checkpoint.pth")

    plot_progress_multiadam(model_u, model_f, data, logs, config,
                            logs["epoch"][-1], group_names,
                            save_path=out_dir / "progress_final.png", show=show_plots)
    with (out_dir / "logs.json").open("w", encoding="utf-8") as fp:
        json.dump(logs, fp, indent=2)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fp:
        json.dump({"final": {k: logs[k][-1] for k in
                             ("rel_u", "rel_u_final", "rel_f", "err_u", "err_f")},
                   "best": best, "total_train_time_s": elapsed,
                   "epochs_run": logs["epoch"][-1] + 1}, fp, indent=2)

    print(f"\n[MultiAdam-NN:{group_mode}] final L2_f={logs['rel_f'][-1]:.4e} "
          f"L2_u={logs['rel_u'][-1]:.4e} | best L2_f={best['rel_f']:.4e} "
          f"@epoch {best['epoch']} | train time {elapsed:.1f}s")
    return logs, model_u, model_f, data
