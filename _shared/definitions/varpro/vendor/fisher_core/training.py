from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Tuple
import copy
import csv
import json
import math
import time

import numpy as np
from scipy.optimize import nnls
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import RegularGridInterpolator
from tqdm.auto import trange

from .basis import PositivePartitionRBF2D, build_first_difference_matrix
from .config import TrainConfig
from .data import initial_condition_numpy, load_dataset
from .models import StateMLP, state_derivatives
from .utils import get_dtype, inverse_softplus, relative_l2, save_json, set_seed

Tensor = torch.Tensor
MethodName = Literal["vanilla", "hpinn", "vp"]


class PositiveCoefficientParameter(nn.Module):
    def __init__(self, q: int, initial_offset: float, dtype: torch.dtype) -> None:
        super().__init__()
        raw_init = inverse_softplus(initial_offset)
        self.raw = nn.Parameter(torch.full((q, 1), raw_init, dtype=dtype))

    def forward(self) -> Tensor:
        return F.softplus(self.raw)


class CosineFloorScheduler:
    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, min_lr: float):
        self.optimizer = optimizer
        self.total_steps = max(1, total_steps)
        self.min_lr = min_lr
        self.initial_lrs = [group["lr"] for group in optimizer.param_groups]
        self.step_index = 0

    def step(self) -> None:
        self.step_index += 1
        progress = min(self.step_index / self.total_steps, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        for group, initial_lr in zip(self.optimizer.param_groups, self.initial_lrs):
            group["lr"] = self.min_lr + (initial_lr - self.min_lr) * cosine


class FisherKPPBenchmark:
    def __init__(self, data_path: str | Path, config: TrainConfig):
        self.data_path = Path(data_path)
        self.config = config
        self.dtype = get_dtype(config.dtype)
        self.device = torch.device(config.device)
        self.data = load_dataset(self.data_path)
        self.diffusion = self._read_diffusion()
        self.t_final = float(self.data["t"][-1])

        self.basis = PositivePartitionRBF2D(
            config.n_basis_x,
            config.n_basis_y,
            config.rbf_width_scale,
        ).to(device=self.device, dtype=self.dtype)
        self.q = self.basis.output_dim

        smooth_sparse = build_first_difference_matrix(
            config.n_basis_x,
            config.n_basis_y,
        )
        self.smooth_matrix_np = smooth_sparse.toarray().astype(np.float64)
        self.smooth_matrix = torch.as_tensor(
            self.smooth_matrix_np,
            device=self.device,
            dtype=self.dtype,
        )

        self.training_points = self._make_training_points()
        self.eval_xy, self.r_true_eval = self._make_reaction_eval_grid()
        self.state_eval_txy, self.state_true_eval = self._make_state_eval_points()

    def _read_diffusion(self) -> float:
        raw = self.data.get("config_json")
        if raw is None:
            return 1.0e-2
        payload = json.loads(str(raw.item()))
        return float(payload["diffusion"])

    def _tensor(self, array: np.ndarray) -> Tensor:
        return torch.as_tensor(array, device=self.device, dtype=self.dtype)

    def _make_training_points(self) -> Dict[str, Tensor]:
        cfg = self.config
        rng = np.random.default_rng(cfg.seed + 100)

        pde = np.column_stack([
            rng.uniform(0.0, self.t_final, cfg.n_pde),
            rng.uniform(0.0, 1.0, cfg.n_pde),
            rng.uniform(0.0, 1.0, cfg.n_pde),
        ])

        ic_x = rng.uniform(0.0, 1.0, cfg.n_ic)
        ic_y = rng.uniform(0.0, 1.0, cfg.n_ic)
        ic = np.column_stack([np.zeros(cfg.n_ic), ic_x, ic_y])
        ic_u = initial_condition_numpy(ic_x, ic_y).reshape(-1, 1)

        n_side = max(1, cfg.n_bc // 4)
        t_side = rng.uniform(0.0, self.t_final, 4 * n_side)
        z_side = rng.uniform(0.0, 1.0, 4 * n_side)
        bc = np.concatenate([
            np.column_stack([t_side[:n_side], np.zeros(n_side), z_side[:n_side]]),
            np.column_stack([t_side[n_side:2*n_side], np.ones(n_side), z_side[n_side:2*n_side]]),
            np.column_stack([t_side[2*n_side:3*n_side], z_side[2*n_side:3*n_side], np.zeros(n_side)]),
            np.column_stack([t_side[3*n_side:4*n_side], z_side[3*n_side:4*n_side], np.ones(n_side)]),
        ])
        bc_axis = np.concatenate([
            np.ones(2 * n_side, dtype=np.int64),
            2 * np.ones(2 * n_side, dtype=np.int64),
        ])

        n_obs = min(cfg.max_observations, len(self.data["obs_u"]))
        obs_ids = rng.choice(len(self.data["obs_u"]), size=n_obs, replace=False)
        obs = np.column_stack([
            self.data["obs_t"][obs_ids],
            self.data["obs_x"][obs_ids],
            self.data["obs_y"][obs_ids],
        ])
        obs_u = self.data["obs_u"][obs_ids].reshape(-1, 1)

        return {
            "pde": self._tensor(pde),
            "ic": self._tensor(ic),
            "ic_u": self._tensor(ic_u),
            "bc": self._tensor(bc),
            "bc_axis": torch.as_tensor(bc_axis, device=self.device),
            "obs": self._tensor(obs),
            "obs_u": self._tensor(obs_u),
        }

    def _make_reaction_eval_grid(self) -> Tuple[Tensor, Tensor]:
        n = self.config.eval_grid_size
        x = np.linspace(0.0, 1.0, n)
        y = np.linspace(0.0, 1.0, n)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        xy = np.column_stack([xx.reshape(-1), yy.reshape(-1)])

        # Interpolate the finite-difference truth. This remains valid when the
        # training basis resolution differs from the data-generation basis.
        interpolator = RegularGridInterpolator(
            (self.data["y"], self.data["x"]),
            self.data["r_true"],
            bounds_error=False,
            fill_value=None,
        )
        r_true_np = interpolator(np.column_stack([xy[:, 1], xy[:, 0]])).reshape(-1, 1)
        return self._tensor(xy), self._tensor(r_true_np)

    def _make_state_eval_points(self) -> Tuple[Tensor, Tensor]:
        # Evaluate at the final stored time on the original finite-difference grid.
        t_value = float(self.data["t"][-1])
        x = self.data["x"]
        y = self.data["y"]
        xx, yy = np.meshgrid(x, y, indexing="xy")
        txy = np.column_stack([
            np.full(xx.size, t_value),
            xx.reshape(-1),
            yy.reshape(-1),
        ])
        truth = self.data["u"][-1].reshape(-1, 1)
        return self._tensor(txy), self._tensor(truth)

    def make_shared_initialization(self) -> Dict[str, object]:
        set_seed(self.config.seed)
        model = StateMLP(self.config.hidden_dims, self.t_final).to(
            device=self.device,
            dtype=self.dtype,
        )
        return {
            "state_dict": copy.deepcopy(model.state_dict()),
            "coefficient_offset": self.config.initial_reaction - self.config.reaction_floor,
        }

    def _new_model(self, shared_init: Dict[str, object]) -> StateMLP:
        model = StateMLP(self.config.hidden_dims, self.t_final).to(
            device=self.device,
            dtype=self.dtype,
        )
        model.load_state_dict(shared_init["state_dict"])
        return model

    def reaction_from_coeff(self, xy: Tensor, coeff: Tensor) -> Tensor:
        return self.config.reaction_floor + self.basis(xy) @ coeff

    def pde_terms(self, model: nn.Module) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        pde = self.training_points["pde"].detach().clone().requires_grad_(True)
        u, u_t, _, _, u_xx, u_yy = state_derivatives(model, pde)
        growth = u * (1.0 - u)
        phi = self.basis(pde[:, 1:3])
        d = u_t - self.diffusion * (u_xx + u_yy) - self.config.reaction_floor * growth
        A = phi * growth
        return d, A, u, pde

    def data_losses(self, model: nn.Module) -> Dict[str, Tensor]:
        obs_pred = model(self.training_points["obs"])
        ic_pred = model(self.training_points["ic"])

        bc = self.training_points["bc"].detach().clone().requires_grad_(True)
        bc_u = model(bc)
        grad_bc = torch.autograd.grad(
            bc_u,
            bc,
            grad_outputs=torch.ones_like(bc_u),
            create_graph=True,
            retain_graph=True,
        )[0]
        bc_axis = self.training_points["bc_axis"]
        normal_derivative = torch.where(
            (bc_axis == 1).reshape(-1, 1),
            grad_bc[:, 1:2],
            grad_bc[:, 2:3],
        )

        return {
            "obs": F.mse_loss(obs_pred, self.training_points["obs_u"]),
            "ic": F.mse_loss(ic_pred, self.training_points["ic_u"]),
            "bc": torch.mean(normal_derivative.square()),
        }

    def regularization(self, coeff: Tensor) -> Tensor:
        if self.config.smoothness_lambda <= 0 or self.smooth_matrix.shape[0] == 0:
            return torch.zeros((), device=self.device, dtype=self.dtype)
        return torch.mean((self.smooth_matrix @ coeff).square())

    def joint_losses(self, model: nn.Module, coeff: Tensor) -> Dict[str, Tensor]:
        d, A, _, _ = self.pde_terms(model)
        residual = d - A @ coeff
        losses = self.data_losses(model)
        losses["pde"] = torch.mean(residual.square())
        losses["reg"] = self.regularization(coeff)
        return losses

    def total_loss(self, losses: Dict[str, Tensor], include_pde: bool = True) -> Tensor:
        cfg = self.config
        total = (
            cfg.weight_obs * losses["obs"]
            + cfg.weight_ic * losses["ic"]
            + cfg.weight_bc * losses["bc"]
        )
        if include_pde:
            total = (
                total
                + cfg.weight_pde * losses["pde"]
                + cfg.smoothness_lambda * losses["reg"]
            )
        return total

    def solve_vp_coefficients(self, d: Tensor, A: Tensor) -> Tuple[Tensor, float]:
        cfg = self.config
        n = A.shape[0]
        A_blocks = [
            math.sqrt(cfg.weight_pde / n) * A.detach().cpu().double().numpy()
        ]
        d_blocks = [
            math.sqrt(cfg.weight_pde / n) * d.detach().cpu().double().numpy().reshape(-1)
        ]

        if cfg.smoothness_lambda > 0 and self.smooth_matrix_np.shape[0] > 0:
            m = self.smooth_matrix_np.shape[0]
            A_blocks.append(math.sqrt(cfg.smoothness_lambda / m) * self.smooth_matrix_np)
            d_blocks.append(np.zeros(m, dtype=np.float64))

        A_aug = np.vstack(A_blocks)
        d_aug = np.concatenate(d_blocks)
        maxiter = cfg.nnls_maxiter_factor * self.q
        c_np, _ = nnls(A_aug, d_aug, maxiter=maxiter)

        grad = A_aug.T @ (A_aug @ c_np - d_aug)
        primal = np.maximum(-c_np, 0.0).max(initial=0.0)
        dual = np.maximum(-grad, 0.0).max(initial=0.0)
        complementarity = np.max(np.abs(c_np * grad), initial=0.0)
        scale = 1.0 + np.linalg.norm(d_aug)
        kkt = max(primal, dual, complementarity) / scale

        coeff = torch.as_tensor(c_np, device=self.device, dtype=self.dtype).reshape(-1, 1)
        return coeff, float(kkt)

    @torch.no_grad()
    def evaluate(self, model: nn.Module, coeff: Tensor) -> Dict[str, float]:
        r_pred = self.reaction_from_coeff(self.eval_xy, coeff)
        u_pred = model(self.state_eval_txy)
        return {
            "reaction_rel_l2": float(relative_l2(r_pred, self.r_true_eval).cpu()),
            "state_final_rel_l2": float(relative_l2(u_pred, self.state_true_eval).cpu()),
            "reaction_min": float(r_pred.min().cpu()),
            "reaction_max": float(r_pred.max().cpu()),
        }


def _log_row(
    epoch: int,
    phase: str,
    losses: Dict[str, Tensor],
    total: Tensor,
    metrics: Dict[str, float],
    kkt: float,
    elapsed: float,
) -> Dict[str, float | str]:
    return {
        "epoch": epoch,
        "phase": phase,
        "total": float(total.detach().cpu()),
        "pde": float(losses.get("pde", torch.tensor(float("nan"))).detach().cpu()),
        "obs": float(losses["obs"].detach().cpu()),
        "ic": float(losses["ic"].detach().cpu()),
        "bc": float(losses["bc"].detach().cpu()),
        "reg": float(losses.get("reg", torch.tensor(float("nan"))).detach().cpu()),
        "reaction_rel_l2": metrics["reaction_rel_l2"],
        "state_final_rel_l2": metrics["state_final_rel_l2"],
        "reaction_min": metrics["reaction_min"],
        "reaction_max": metrics["reaction_max"],
        "kkt": kkt,
        "elapsed_seconds": elapsed,
    }


def _write_logs(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_method(
    benchmark: FisherKPPBenchmark,
    method: MethodName,
    shared_init: Dict[str, object],
) -> Dict[str, object]:
    cfg = benchmark.config
    set_seed(cfg.seed)
    model = benchmark._new_model(shared_init)

    output_dir = Path(cfg.output_dir) / method
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(output_dir / "train_config.json")

    initial_offset = float(shared_init["coefficient_offset"])
    coefficient_module: Optional[PositiveCoefficientParameter] = None
    latest_coeff = torch.full(
        (benchmark.q, 1),
        initial_offset,
        device=benchmark.device,
        dtype=benchmark.dtype,
    )

    if method in ("vanilla", "hpinn"):
        coefficient_module = PositiveCoefficientParameter(
            benchmark.q,
            initial_offset,
            benchmark.dtype,
        ).to(benchmark.device)

    if method == "vanilla":
        optimizer = torch.optim.Adam([
            {"params": model.parameters(), "lr": cfg.learning_rate_state},
            {"params": coefficient_module.parameters(), "lr": cfg.learning_rate_coeff},
        ])
        scheduler = CosineFloorScheduler(optimizer, cfg.epochs, cfg.min_learning_rate)
    elif method in ("hpinn", "vp"):
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate_state)
        scheduler = CosineFloorScheduler(
            optimizer,
            cfg.staged_warmup_epochs,
            cfg.min_learning_rate,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    rows: List[Dict[str, object]] = []
    kkt = float("nan")
    start_time = time.perf_counter()

    progress = trange(1, cfg.epochs + 1, desc=method, leave=True)
    for epoch in progress:
        if method in ("hpinn", "vp") and epoch == cfg.staged_warmup_epochs + 1:
            if method == "hpinn":
                optimizer = torch.optim.Adam([
                    {"params": model.parameters(), "lr": cfg.learning_rate_state},
                    {"params": coefficient_module.parameters(), "lr": cfg.learning_rate_coeff},
                ])
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate_state)
            remaining = cfg.epochs - cfg.staged_warmup_epochs
            scheduler = CosineFloorScheduler(optimizer, remaining, cfg.min_learning_rate)

        optimizer.zero_grad(set_to_none=True)

        if method in ("hpinn", "vp") and epoch <= cfg.staged_warmup_epochs:
            phase = "data_fit"
            data_losses = benchmark.data_losses(model)
            losses = {
                **data_losses,
                "pde": torch.full((), float("nan"), device=benchmark.device),
                "reg": torch.full((), float("nan"), device=benchmark.device),
            }
            total = benchmark.total_loss(data_losses, include_pde=False)
            if method == "hpinn":
                latest_coeff = coefficient_module().detach()
        elif method in ("vanilla", "hpinn"):
            phase = "joint"
            coeff = coefficient_module()
            latest_coeff = coeff.detach()
            losses = benchmark.joint_losses(model, coeff)
            total = benchmark.total_loss(losses, include_pde=True)
        else:
            phase = "profile"
            d, A, _, _ = benchmark.pde_terms(model)
            if epoch == cfg.staged_warmup_epochs + 1 or epoch % cfg.vp_solve_every == 0:
                latest_coeff, kkt = benchmark.solve_vp_coefficients(d, A)
            coeff = latest_coeff.detach()
            residual = d - A @ coeff
            losses = benchmark.data_losses(model)
            losses["pde"] = torch.mean(residual.square())
            losses["reg"] = benchmark.regularization(coeff)
            total = benchmark.total_loss(losses, include_pde=True)

        total.backward()
        optimizer.step()
        scheduler.step()

        should_log = epoch == 1 or epoch % cfg.log_every == 0 or epoch == cfg.epochs
        if should_log:
            if method in ("vanilla", "hpinn"):
                latest_coeff = coefficient_module().detach()
            metrics = benchmark.evaluate(model, latest_coeff)
            elapsed = time.perf_counter() - start_time
            row = _log_row(epoch, phase, losses, total, metrics, kkt, elapsed)
            rows.append(row)
            progress.set_postfix(
                loss=f"{row['total']:.2e}",
                rerr=f"{row['reaction_rel_l2']:.2e}",
            )

        if epoch % cfg.print_every == 0 or epoch == cfg.epochs:
            latest = rows[-1]
            print(
                f"[{method}] epoch={epoch:06d} phase={phase:<8s} "
                f"loss={latest['total']:.3e} "
                f"r_err={latest['reaction_rel_l2']:.3e} "
                f"u_err={latest['state_final_rel_l2']:.3e} "
                f"kkt={latest['kkt']:.3e}"
            )

        if epoch % cfg.checkpoint_every == 0 or epoch == cfg.epochs:
            torch.save(
                {
                    "method": method,
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "coeff": latest_coeff.detach().cpu(),
                    "config": asdict(cfg),
                },
                output_dir / "checkpoint.pt",
            )
            _write_logs(rows, output_dir / "logs.csv")

    metrics = benchmark.evaluate(model, latest_coeff)
    metrics["wall_time_seconds"] = time.perf_counter() - start_time
    metrics["method"] = method
    save_json(metrics, output_dir / "metrics.json")
    np.save(output_dir / "coeff.npy", latest_coeff.detach().cpu().numpy())
    _write_logs(rows, output_dir / "logs.csv")

    return {
        "method": method,
        "model": model,
        "coeff": latest_coeff.detach(),
        "metrics": metrics,
        "logs": rows,
        "output_dir": output_dir,
    }


def run_all_methods(data_path: str | Path, config: TrainConfig) -> Dict[str, object]:
    benchmark = FisherKPPBenchmark(data_path, config)
    shared_init = benchmark.make_shared_initialization()

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    torch.save(shared_init["state_dict"], Path(config.output_dir) / "shared_state_init.pt")

    results = {}
    for method in ("vanilla", "hpinn", "vp"):
        results[method] = train_method(benchmark, method, shared_init)

    summary = [results[m]["metrics"] for m in ("vanilla", "hpinn", "vp")]
    with (Path(config.output_dir) / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    return {"benchmark": benchmark, "results": results}
