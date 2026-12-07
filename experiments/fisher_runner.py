#!/usr/bin/env python3
"""Shared Fisher source imports and the frozen Table 1 target.

The supplied numerical forward solver is reused with its true reaction field
replaced in memory. Use run_experiment.py to select a paper method.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'source/aaai/fisher'
sys.path.insert(0, str(SOURCE))
import numpy as np
import torch
from fisher_core import basis as fb, data as fd, training as ft
from fisher_core.config import DataConfig, TrainConfig

CANDIDATES = {
    'analytic_shifted': {'family': 'analytic_wide', 'offset': 1.1, 'width_factor': 1.0,
        'components': [[.75,.38,.29,.10,.13],[.55,.67,.74,.12,.10]]},
}


def target_reaction(xy, candidate):
    spec = CANDIDATES[candidate]
    xy = np.asarray(xy)
    x, y = xy[:, 0], xy[:, 1]
    w = spec['width_factor']
    return spec['offset'] + sum(a*np.exp(-((x-cx)**2/(sx*w)+(y-cy)**2/(sy*w)))
        for a,cx,cy,sx,sy in spec['components'])


def replace_target(function, assignment, expression, extra_globals):
    """Replace one target-field assignment, retaining every other original AST node."""
    tree = ast.parse(inspect.getsource(function))
    replaced = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == assignment for t in node.targets):
            node.value = ast.parse(expression, mode="eval").body
            replaced += 1
    if replaced != 1:
        raise RuntimeError(f"Expected one {assignment} assignment; got {replaced}")
    namespace = {**function.__globals__, **extra_globals}
    exec(compile(ast.fix_missing_locations(tree), str(SOURCE / "fisher_core/data.py"), "exec"), namespace)
    return namespace[function.__name__]



class QuietProgress:
    def __init__(self, iterable):
        self.iterable = iterable
    def __iter__(self):
        return iter(self.iterable)
    def set_postfix(self, **kwargs):
        pass


if __name__ == '__main__':
    raise SystemExit('This module supplies shared helpers. Use run_experiment.py for the paper experiments.')
