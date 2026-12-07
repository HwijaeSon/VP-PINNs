"""Compatibility contexts for the Table 1 accuracy runners.

The scientific steppers accept these contexts around their numerical work.
They are inert: no clocks, profiler, synchronization, or extra updates.
Cost, memory, and fixed-time-budget experiments are excluded from this release.
"""
from contextlib import nullcontext


class NullTiming:
    def phase(self, name):
        return nullcontext()

    def cpu_compute(self, name):
        return nullcontext()

    def transfer(self, name):
        return nullcontext()


def cpu_clock_metadata(device):
    return {"profiling_enabled": False, "scope": "Table 1 accuracy only"}


def _unsupported(*args, **kwargs):
    raise ValueError("Only Table 1 accuracy runs are included; use run_experiment.py.")


profile_steps = _unsupported
benchmark_wall_steps = _unsupported
measure_memory_steps = _unsupported
