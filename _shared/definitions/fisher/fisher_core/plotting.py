from __future__ import annotations

from pathlib import Path
from typing import Dict
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from .training import FisherKPPBenchmark


def _load_logs(path: Path):
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def plot_comparison(
    benchmark: FisherKPPBenchmark,
    results: Dict[str, Dict[str, object]],
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n = benchmark.config.eval_grid_size
    x = np.linspace(0.0, 1.0, n)
    y = np.linspace(0.0, 1.0, n)
    truth = benchmark.r_true_eval.detach().cpu().numpy().reshape(n, n)

    fields = {"Truth": truth}
    for method, result in results.items():
        coeff = result["coeff"]
        with torch.no_grad():
            pred = benchmark.reaction_from_coeff(benchmark.eval_xy, coeff)
        fields[method.upper()] = pred.cpu().numpy().reshape(n, n)

    vmin = min(field.min() for field in fields.values())
    vmax = max(field.max() for field in fields.values())

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5), constrained_layout=True)
    for ax, (title, field) in zip(axes[0], fields.items()):
        image = ax.imshow(
            field,
            origin="lower",
            extent=[0, 1, 0, 1],
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(image, ax=axes[0].tolist(), shrink=0.8, label="reaction coefficient r")

    methods = ["vanilla", "hpinn", "vp"]
    for method in methods:
        rows = results[method]["logs"]
        epochs = np.asarray([float(row["epoch"]) for row in rows])
        rerr = np.asarray([float(row["reaction_rel_l2"]) for row in rows])
        uerr = np.asarray([float(row["state_final_rel_l2"]) for row in rows])
        total = np.asarray([float(row["total"]) for row in rows])
        axes[1, 0].semilogy(epochs, total, label=method)
        axes[1, 1].semilogy(epochs, rerr, label=method)
        axes[1, 2].semilogy(epochs, uerr, label=method)

    axes[1, 0].set_title("Total loss")
    axes[1, 1].set_title("Reaction relative L2 error")
    axes[1, 2].set_title("Final-state relative L2 error")
    for ax in axes[1, :3]:
        ax.set_xlabel("epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()

    names = [m.upper() for m in methods]
    values = [results[m]["metrics"]["reaction_rel_l2"] for m in methods]
    axes[1, 3].bar(names, values)
    axes[1, 3].set_yscale("log")
    axes[1, 3].set_title("Final reaction error")
    axes[1, 3].set_ylabel("relative L2")
    axes[1, 3].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Fisher--KPP inverse reaction coefficient benchmark", fontsize=15)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path
