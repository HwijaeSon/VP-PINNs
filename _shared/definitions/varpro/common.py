"""Shared utilities for matched Dong--Wang VarPro-F1 baselines.

The state is represented by a single-domain random-weight neural network.
All hidden weights are sampled once with Xavier initialization and then frozen.
Only the linear output coefficients are optimized by nonlinear least squares.
At every residual evaluation, the inverse-field coefficients are conditionally
eliminated by ordinary LS (paper-style VarPro-F1) or optional constraint-matched
NNLS, with the uploaded regularization retained in either case.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple
import json
import math
import time

import numpy as np
from scipy.optimize import least_squares, nnls

try:
    import torch
except ModuleNotFoundError:  # Allows LS-only utility tests without PyTorch.
    torch = None


Array = np.ndarray


def _require_torch() -> None:
    if torch is None:
        raise ModuleNotFoundError(
            "PyTorch is required for the random-network feature construction. "
            "Install the packages in requirements.txt."
        )


@dataclass
class SolverSummary:
    success: bool
    status: int
    message: str
    cost: float
    optimality: float
    nfev: int
    njev: Optional[int]
    elapsed_seconds: float


def relative_l2(prediction: Array, truth: Array) -> float:
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    denominator = max(np.linalg.norm(truth), 1.0e-15)
    return float(np.linalg.norm(prediction - truth) / denominator)


def mse(prediction: Array, truth: Array) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    return float(np.mean((prediction - truth) ** 2))


def _xavier_matrix(
    generator: torch.Generator,
    fan_in: int,
    fan_out: int,
) -> Array:
    _require_torch()
    bound = math.sqrt(6.0 / float(fan_in + fan_out))
    # Every uploaded benchmark uses float32 network parameters. Draw in that
    # dtype first so a fixed seed reproduces PyTorch's original Xavier stream,
    # then promote to float64 for the SciPy solve.
    weight = torch.empty((fan_out, fan_in), dtype=torch.float32)
    weight.uniform_(-bound, bound, generator=generator)
    return weight.double().numpy()


def random_feature_jet(
    points: Array,
    hidden_dims: Sequence[int],
    seed: int,
    *,
    input_scale: Optional[Sequence[float]] = None,
    input_shift: Optional[Sequence[float]] = None,
    hard_dirichlet_2d: bool = False,
) -> Tuple[Array, Array, Array]:
    """Evaluate frozen tanh features and their first/diagonal second derivatives.

    Parameters
    ----------
    points:
        Array with shape ``(n, d)`` in physical coordinates.
    hidden_dims:
        Original state-network dimensions, including input and scalar output.
        The hidden widths are kept exactly; the final scalar layer is replaced
        by a variable linear readout.
    input_scale, input_shift:
        Optional affine normalization ``z = scale * x + shift``.
    hard_dirichlet_2d:
        Multiply every feature by ``x(1-x)y(1-y)`` as in the Darcy code.

    Returns
    -------
    value, first, second:
        ``value`` has shape ``(n,p)`` and the derivative arrays have shape
        ``(n,p,d)``. A constant output-bias feature is appended, so
        ``p = hidden_dims[-2] + 1``.
    """
    _require_torch()
    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("points must have shape (n,d)")
    dims = tuple(int(v) for v in hidden_dims)
    if dims[0] != x.shape[1] or dims[-1] != 1 or len(dims) < 3:
        raise ValueError("hidden_dims must match the input dimension and end in 1")

    d = x.shape[1]
    scale = np.ones(d, dtype=np.float64) if input_scale is None else np.asarray(input_scale, dtype=np.float64)
    shift = np.zeros(d, dtype=np.float64) if input_shift is None else np.asarray(input_shift, dtype=np.float64)
    if scale.shape != (d,) or shift.shape != (d,):
        raise ValueError("input_scale and input_shift must have one entry per input")

    h = x * scale.reshape(1, -1) + shift.reshape(1, -1)
    first = np.zeros((len(x), d, d), dtype=np.float64)
    diagonal = np.arange(d)
    first[:, diagonal, diagonal] = scale
    second = np.zeros_like(first)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    # Freeze all original hidden layers. Biases remain zero, matching the
    # uploaded PINN initialization; the readout bias is represented explicitly.
    for fan_in, fan_out in zip(dims[:-2], dims[1:-1]):
        weight = _xavier_matrix(generator, fan_in, fan_out)
        z = h @ weight.T
        z_first = np.einsum("nid,oi->nod", first, weight, optimize=True)
        z_second = np.einsum("nid,oi->nod", second, weight, optimize=True)
        h = np.tanh(z)
        activation_first = 1.0 - h**2
        activation_second = -2.0 * h * activation_first
        second = (
            activation_second[:, :, None] * z_first**2
            + activation_first[:, :, None] * z_second
        )
        first = activation_first[:, :, None] * z_first

    ones = np.ones((len(x), 1), dtype=np.float64)
    zeros = np.zeros((len(x), 1, d), dtype=np.float64)
    value = np.concatenate([h, ones], axis=1)
    first = np.concatenate([first, zeros], axis=1)
    second = np.concatenate([second, zeros], axis=1)

    if hard_dirichlet_2d:
        if d != 2:
            raise ValueError("hard_dirichlet_2d requires two-dimensional inputs")
        x0 = x[:, 0]
        x1 = x[:, 1]
        envelope = x0 * (1.0 - x0) * x1 * (1.0 - x1)
        envelope_first = np.column_stack([
            (1.0 - 2.0 * x0) * x1 * (1.0 - x1),
            x0 * (1.0 - x0) * (1.0 - 2.0 * x1),
        ])
        envelope_second = np.column_stack([
            -2.0 * x1 * (1.0 - x1),
            -2.0 * x0 * (1.0 - x0),
        ])
        raw_value = value
        raw_first = first
        raw_second = second
        value = envelope[:, None] * raw_value
        first = (
            envelope[:, None, None] * raw_first
            + envelope_first[:, None, :] * raw_value[:, :, None]
        )
        second = (
            envelope[:, None, None] * raw_second
            + 2.0 * envelope_first[:, None, :] * raw_first
            + envelope_second[:, None, :] * raw_value[:, :, None]
        )

    return value, first, second


def random_feature_values(
    points: Array,
    hidden_dims: Sequence[int],
    seed: int,
    *,
    input_scale: Optional[Sequence[float]] = None,
    input_shift: Optional[Sequence[float]] = None,
    hard_dirichlet_2d: bool = False,
) -> Array:
    """Evaluate only the frozen features, avoiding derivative storage."""
    _require_torch()
    x = np.asarray(points, dtype=np.float64)
    dims = tuple(int(v) for v in hidden_dims)
    if x.ndim != 2 or dims[0] != x.shape[1] or dims[-1] != 1:
        raise ValueError("points and hidden_dims are inconsistent")
    d = x.shape[1]
    scale = np.ones(d, dtype=np.float64) if input_scale is None else np.asarray(input_scale, dtype=np.float64)
    shift = np.zeros(d, dtype=np.float64) if input_shift is None else np.asarray(input_shift, dtype=np.float64)
    h = x * scale.reshape(1, -1) + shift.reshape(1, -1)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    for fan_in, fan_out in zip(dims[:-2], dims[1:-1]):
        weight = _xavier_matrix(generator, fan_in, fan_out)
        h = np.tanh(h @ weight.T)
    value = np.concatenate([h, np.ones((len(x), 1), dtype=np.float64)], axis=1)
    if hard_dirichlet_2d:
        if d != 2:
            raise ValueError("hard_dirichlet_2d requires two-dimensional inputs")
        envelope = x[:, 0] * (1.0 - x[:, 0]) * x[:, 1] * (1.0 - x[:, 1])
        value = envelope[:, None] * value
    return value


def random_output_initialization(
    hidden_dims: Sequence[int],
    seed: int,
) -> Array:
    """Xavier readout initialization consistent with the frozen feature draw."""
    _require_torch()
    dims = tuple(int(v) for v in hidden_dims)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    for fan_in, fan_out in zip(dims[:-2], dims[1:-1]):
        _xavier_matrix(generator, fan_in, fan_out)
    output_weight = _xavier_matrix(generator, dims[-2], 1).reshape(-1)
    return np.concatenate([output_weight, np.zeros(1, dtype=np.float64)])


def ridge_coefficient_map(
    design: Array,
    state_operator: Array,
    ridge: float,
) -> Array:
    """Return ``C`` such that ``c*(beta) = C beta`` for a fixed ridge problem."""
    design = np.asarray(design, dtype=np.float64)
    state_operator = np.asarray(state_operator, dtype=np.float64)
    n, q = design.shape
    gram = design.T @ design / n + float(ridge) * np.eye(q)
    rhs = design.T @ state_operator / n
    try:
        factor = np.linalg.cholesky(gram)
        intermediate = np.linalg.solve(factor, rhs)
        return np.linalg.solve(factor.T, intermediate)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(gram, rhs, rcond=None)[0]


def solve_nnls_augmented(
    design: Array,
    target: Array,
    *,
    ridge: float = 0.0,
    regularizer: Optional[Array] = None,
    regularizer_weight: float = 0.0,
    maxiter: Optional[int] = None,
) -> Tuple[Array, Array, Array]:
    """Solve the constrained coefficient subproblem and return augmented blocks."""
    design = np.asarray(design, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    blocks = [design]
    targets = [target]
    q = design.shape[1]
    if ridge > 0.0:
        blocks.append(math.sqrt(ridge) * np.eye(q))
        targets.append(np.zeros(q, dtype=np.float64))
    if (
        regularizer is not None
        and regularizer_weight > 0.0
        and np.asarray(regularizer).shape[0] > 0
    ):
        reg = np.asarray(regularizer, dtype=np.float64)
        blocks.append(math.sqrt(regularizer_weight / reg.shape[0]) * reg)
        targets.append(np.zeros(reg.shape[0], dtype=np.float64))
    augmented_design = np.vstack(blocks)
    augmented_target = np.concatenate(targets)
    if maxiter is None:
        maxiter = 20 * q
    coefficients, _ = nnls(
        augmented_design,
        augmented_target,
        maxiter=int(maxiter),
    )
    return coefficients, augmented_design, augmented_target


def solve_linear_augmented(
    design: Array,
    target: Array,
    *,
    ridge: float = 0.0,
    regularizer: Optional[Array] = None,
    regularizer_weight: float = 0.0,
) -> Tuple[Array, Array, Array]:
    """Solve the ordinary augmented LS step used by Dong--Wang VarPro-F1."""
    design = np.asarray(design, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    blocks = [design]
    targets = [target]
    q = design.shape[1]
    if ridge > 0.0:
        blocks.append(math.sqrt(ridge) * np.eye(q))
        targets.append(np.zeros(q, dtype=np.float64))
    if (
        regularizer is not None
        and regularizer_weight > 0.0
        and np.asarray(regularizer).shape[0] > 0
    ):
        reg = np.asarray(regularizer, dtype=np.float64)
        blocks.append(math.sqrt(regularizer_weight / reg.shape[0]) * reg)
        targets.append(np.zeros(reg.shape[0], dtype=np.float64))
    augmented_design = np.vstack(blocks)
    augmented_target = np.concatenate(targets)
    coefficients = np.linalg.lstsq(
        augmented_design,
        augmented_target,
        rcond=None,
    )[0]
    return coefficients, augmented_design, augmented_target


def run_nonlinear_least_squares(
    residual: Callable[[Array], Array],
    beta0: Array,
    *,
    jacobian: Optional[Callable[[Array], Array] | Array] = None,
    max_nfev: int,
    verbose: int = 2,
) -> Tuple[Array, SolverSummary]:
    """Run SciPy's nonlinear least-squares solver with a faithful budget cap."""
    start = time.perf_counter()
    if isinstance(jacobian, np.ndarray):
        constant = np.asarray(jacobian, dtype=np.float64)

        def jacobian_function(_: Array) -> Array:
            return constant

        jac = jacobian_function
    elif jacobian is None:
        jac = "2-point"
    else:
        jac = jacobian

    result = least_squares(
        residual,
        np.asarray(beta0, dtype=np.float64).reshape(-1),
        jac=jac,
        max_nfev=int(max_nfev),
        verbose=int(verbose),
    )
    elapsed = time.perf_counter() - start
    summary = SolverSummary(
        success=bool(result.success),
        status=int(result.status),
        message=str(result.message),
        cost=float(result.cost),
        optimality=float(result.optimality),
        nfev=int(result.nfev),
        njev=None if result.njev is None else int(result.njev),
        elapsed_seconds=float(elapsed),
    )
    return result.x, summary


def save_result_bundle(
    output_dir: str | Path,
    *,
    benchmark: str,
    metrics: Dict[str, float | int | str | bool],
    hyperparameters: Dict[str, object],
    solver: SolverSummary,
    beta: Array,
    coefficients: Array,
    predictions: Dict[str, Array],
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": benchmark,
        **metrics,
        "solver": asdict(solver),
        "hyperparameters": hyperparameters,
    }
    (output / "metrics.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    np.save(output / "state_output_coefficients.npy", np.asarray(beta))
    np.save(output / "inverse_coefficients.npy", np.asarray(coefficients))
    np.savez_compressed(output / "predictions.npz", **predictions)
    return output
