"""Compute-only profiling for explicitly annotated training updates.

GPU work: union of raw Kineto CUDA kernel intervals, excluding device copies,
memsets and host runtime/synchronization calls. CUDA-run CPU work: thread_time_ns
inside explicit, nonoverlapping numerical scopes, excluding other process threads.
CPU-only runs retain process_time_ns to include CPU PyTorch worker computation.
Both clocks are recorded; BLAS/PyTorch thread counts remain one.
Their sum is a SERIAL COMPUTE RESOURCE TIME, never an end-to-end wall time.

Callable contract: step(timing, iteration) performs exactly one training update.
Scopes: timing.phase(name), timing.cpu_compute(name), timing.transfer(name).
All routines consume updates; callers must account for consumed_steps. Profiling
warmup updates are excluded from measured compute and must not become free
training in a matched-budget experiment. Use warmup_steps=0 for budget accounting.
No function in this module reserves a GPU or launches training by itself.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
import resource
import tempfile
import time
from typing import Callable

import torch
from threadpoolctl import threadpool_info, threadpool_limits

TIMING_VERSION = 'cpu_thread_v2'
TRACE_INTEGRITY_VERSION = 'cuda_launch_correlation_v1'

# These APIs launch one ordinary kernel. CUDA graphs and other launch APIs need
# a separate cardinality policy; treating them as ordinary launches can conceal
# dropped kernel records. Fail explicitly until such a policy is implemented.
_ORDINARY_KERNEL_LAUNCHES = {
    name+suffix
    for name in ('cudaLaunchKernel', 'cudaLaunchKernelExC',
                 'cudaLaunchCooperativeKernel', 'cuLaunchKernel',
                 'cuLaunchKernelEx', 'cuLaunchCooperativeKernel')
    for suffix in ('', '_ptsz')
}


def cpu_clock_metadata(device):
    cuda = torch.device(device).type == 'cuda'
    return {
        'timing_version': TIMING_VERSION,
        'cpu_clock': 'thread_time_ns' if cuda else 'process_time_ns',
        'cpu_clock_scope': (
            'Calling thread CPU time inside numerical scopes; other process threads excluded. '
            'Single-thread synchronous CPU numerics are required.' if cuda else
            'Whole-process CPU time inside numerical scopes, including CPU PyTorch worker work; '
            'other process-thread work may also be included.'),
        'cpu_secondary_clocks_role': 'Diagnostic only; compute budget uses cpu_numeric_seconds, never the sum of both clocks.',
        'cpu_clock_limitation': 'Same-thread profiler callbacks and instrumentation perturbation are not removed by thread CPU time.',
    }


def interval_union_us(intervals):
    """Union length, avoiding double counting overlapping/duplicate kernels."""
    intervals = sorted((float(a), float(b)) for a, b in intervals if b > a)
    total = 0.0
    if not intervals:
        return total
    begin, end = intervals[0]
    for left, right in intervals[1:]:
        if left <= end:
            end = max(end, right)
        else:
            total += end-begin
            begin, end = left, right
    return total + end-begin


def summarize_cuda_trace(trace, *, validate_launches=False):
    """Parse exported torch.profiler Chrome events, never CPU inclusive totals.

Kineto uses separate kernel/gpu_memcpy/gpu_memset categories. CPU aten parents,
CUDA runtime launch calls, annotations and synchronization intervals are excluded
from the kernel total, so nested CPU attribution cannot count a kernel twice.
Actual CUDA profiles must request validate_launches=True. The default permits
standalone interval-accounting fixtures without host launch events; its returned
metadata explicitly says that launch coverage has not been validated.
"""
    intervals = {kind: defaultdict(list) for kind in ('kernel', 'gpu_memcpy', 'gpu_memset')}
    sums = defaultdict(float)
    counts = defaultdict(int)
    names = defaultdict(float)
    runtime_copy = []
    runtime_sync = []
    launch_correlations = defaultdict(list)
    kernel_correlations = defaultdict(list)
    for event in trace.get('traceEvents', []):
        if event.get('ph') != 'X':
            continue
        category = event.get('cat', '')
        if category not in intervals and category not in ('cuda_runtime', 'cuda_driver'):
            continue
        if 'ts' not in event or 'dur' not in event:
            raise ValueError(f'CUDA {category} event lacks an explicit timestamp or duration')
        begin = float(event['ts'])
        duration = float(event['dur'])
        if not math.isfinite(begin) or not math.isfinite(duration) or duration < 0:
            raise ValueError('Nonfinite or negative trace interval')
        if not math.isfinite(begin+duration):
            raise ValueError('Nonfinite trace interval endpoint')
        if category == 'kernel' and (duration <= 0 or begin+duration <= begin):
            raise ValueError('CUDA kernel interval must have strictly positive duration')
        name = str(event.get('name', ''))
        if category in ('cuda_runtime', 'cuda_driver'):
            if validate_launches and 'launch' in name.lower():
                if name not in _ORDINARY_KERNEL_LAUNCHES:
                    raise ValueError(f'Unsupported CUDA launch API for trace integrity validation: {name}')
                correlation = event.get('args', {}).get('correlation')
                if type(correlation) is not int or correlation <= 0:
                    raise ValueError(f'CUDA launch {name} lacks a positive integer correlation id')
                launch_correlations[correlation].append(name)
            if 'memcpy' in name.lower():
                runtime_copy.append((begin, begin+duration))
            if 'synchronize' in name.lower():
                runtime_sync.append((begin, begin+duration))
            continue
        device = event.get('args', {}).get('device')
        if device is None:
            raise ValueError(f'CUDA {category} event lacks explicit device id')
        device = str(device)
        intervals[category][device].append((begin, begin+duration))
        sums[category] += duration
        counts[category] += 1
        if category == 'kernel':
            names[name] += duration
            if validate_launches:
                correlation = event.get('args', {}).get('correlation')
                if type(correlation) is not int or correlation <= 0:
                    raise ValueError('CUDA kernel lacks a positive integer launch correlation id')
                kernel_correlations[correlation].append(name)
    if validate_launches:
        missing = sorted(launch_correlations.keys()-kernel_correlations.keys())
        orphan = sorted(kernel_correlations.keys()-launch_correlations.keys())
        duplicates = sorted(key for key, values in kernel_correlations.items() if len(values) != 1)
        duplicate_launches = sorted(key for key, values in launch_correlations.items() if len(values) != 1)
        if missing or orphan or duplicates or duplicate_launches:
            raise ValueError(
                'CUDA launch/kernel correlation mismatch: '
                f'missing_kernels={len(missing)} {missing[:8]}, '
                f'orphan_kernels={len(orphan)} {orphan[:8]}, '
                f'duplicate_kernels={len(duplicates)} {duplicates[:8]}, '
                f'duplicate_launches={len(duplicate_launches)} {duplicate_launches[:8]}')
    result = {}
    for kind, key in (('kernel', 'gpu_kernel'), ('gpu_memcpy', 'gpu_transfer'), ('gpu_memset', 'gpu_memset')):
        by_device = {device: interval_union_us(value)/1e6 for device, value in intervals[kind].items()}
        result[key+'_seconds'] = sum(by_device.values())
        result[key+'_sum_seconds'] = sums[kind]/1e6
        result[key+'_count'] = counts[kind]
        result[key+'_seconds_by_device'] = by_device
    result['gpu_kernel_overlap_seconds'] = result['gpu_kernel_sum_seconds']-result['gpu_kernel_seconds']
    result['gpu_kernel_sum_seconds_by_name'] = dict(sorted(names.items(), key=lambda pair: -pair[1]))
    result['gpu_kernel_sum_seconds_by_name'] = {name: value/1e6 for name, value in result['gpu_kernel_sum_seconds_by_name'].items()}
    result['cuda_runtime_memcpy_host_seconds'] = interval_union_us(runtime_copy)/1e6
    result['cuda_runtime_sync_host_seconds'] = interval_union_us(runtime_sync)/1e6
    result['trace_integrity_version'] = TRACE_INTEGRITY_VERSION
    result['trace_launch_coverage_validated'] = bool(validate_launches)
    result['cuda_kernel_launch_count'] = sum(map(len, launch_correlations.values())) if validate_launches else None
    result['trace_integrity_limitation'] = (
        'Positive intervals and ordinary-launch correlation coverage cannot detect '
        'simultaneous loss of a launch and its kernel; raw trace diagnostics and '
        'exclusive-device execution remain necessary.')
    return result


def _retain_invalid_trace(trace_path, error, *, output_dir, device, label,
                          start_iteration, measured_steps):
    """Preserve evidence before the temporary profiler directory is removed."""
    base = (Path(output_dir)/'trace_failures' if output_dir is not None else
            Path(__file__).resolve().parents[1]/'results'/'timing_trace_failures')
    destination = base/f'{time.time_ns()}_{os.getpid()}'
    destination.mkdir(parents=True, exist_ok=False)
    saved = destination/'trace.json'
    if trace_path.exists():
        saved.write_bytes(trace_path.read_bytes())
    (destination/'integrity_failure.json').write_text(json.dumps({
        'profile_valid': False, 'trace_integrity_version': TRACE_INTEGRITY_VERSION,
        'error': str(error), 'error_type': type(error).__name__,
        'device': str(device), 'label': str(label),
        'start_iteration': start_iteration, 'measured_steps': measured_steps,
        'raw_trace_saved': saved.exists(), 'torch_version': torch.__version__,
    }, indent=2)+'\n')
    return destination.resolve()


class NullTiming:
    """Same call surface with no timers, annotations, barriers or side effects."""
    def phase(self, name):
        return nullcontext()

    def cpu_compute(self, name):
        return nullcontext()

    def transfer(self, name):
        return nullcontext()


class TimingHooks:
    def __init__(self, device):
        self.device = torch.device(device)
        self.cpu_scopes_ns = defaultdict(int)
        self.cpu_scopes_process_ns = defaultdict(int)
        self.cpu_scopes_thread_ns = defaultdict(int)
        self.cpu_scope_calls = defaultdict(int)
        self.transfer_wall_ns = defaultdict(int)
        self.synchronization_wall_ns = 0
        self._numeric_active = False
        self._transfer_active = False

    def _sync(self):
        if self.device.type == 'cuda':
            start = time.perf_counter_ns()
            torch.cuda.synchronize(self.device)
            self.synchronization_wall_ns += time.perf_counter_ns()-start

    @contextmanager
    def phase(self, name):
        # Annotation lifetime is a CPU range, not a GPU elapsed-time measurement.
        with torch.profiler.record_function('vp_timing.phase.'+str(name)):
            yield

    @contextmanager
    def cpu_compute(self, name):
        if self._numeric_active or self._transfer_active:
            raise RuntimeError('CPU numeric/transfer scopes cannot nest or overlap')
        self._sync()  # Outside the CPU clock: no outstanding GPU work overlaps it.
        with torch.profiler.record_function('vp_timing.cpu.'+str(name)):
            self._numeric_active = True
            start_process = time.process_time_ns()
            start_thread = time.thread_time_ns()
            try:
                yield
            finally:
                elapsed_thread = time.thread_time_ns()-start_thread
                elapsed_process = time.process_time_ns()-start_process
                self._numeric_active = False
                elapsed = elapsed_thread if self.device.type == 'cuda' else elapsed_process
                self.cpu_scopes_ns[str(name)] += elapsed
                self.cpu_scopes_process_ns[str(name)] += elapsed_process
                self.cpu_scopes_thread_ns[str(name)] += elapsed_thread
                self.cpu_scope_calls[str(name)] += 1

    @contextmanager
    def transfer(self, name):
        if self._numeric_active or self._transfer_active:
            raise RuntimeError('CPU numeric/transfer scopes cannot nest or overlap')
        self._sync()
        with torch.profiler.record_function('vp_timing.transfer.'+str(name)):
            self._transfer_active = True
            start = time.perf_counter_ns()
            try:
                yield
                # Makes explicit transfer wall diagnostics complete for async
                # copies. The primary copy measurement remains the device trace.
                self._sync()
            finally:
                self.transfer_wall_ns[str(name)] += time.perf_counter_ns()-start
                self._transfer_active = False


@contextmanager
def _single_thread_numerics():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            yield threadpool_info()
    finally:
        torch.set_num_threads(old_threads)


def _device(device):
    value = torch.device(device)
    if value.type not in ('cpu', 'cuda'):
        raise ValueError('Only CPU and CUDA devices are supported')
    if value.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA profiling requested but CUDA is unavailable')
        value = torch.device('cuda', torch.cuda.current_device() if value.index is None else value.index)
    return value


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _rss_bytes():
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1])*1024
    except (FileNotFoundError, PermissionError):
        pass
    return None


def _memory(device):
    value = {'cpu_rss_bytes': _rss_bytes(),
             'cpu_process_lifetime_peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024}
    if device.type == 'cuda':
        value.update(gpu_allocated_bytes=torch.cuda.memory_allocated(device),
                     gpu_reserved_bytes=torch.cuda.memory_reserved(device),
                     gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                     gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return value


def _validate_counts(warmup_steps, measured_steps):
    if type(warmup_steps) is not int or warmup_steps < 0 or type(measured_steps) is not int or measured_steps < 1:
        raise ValueError('warmup_steps >= 0 and measured_steps >= 1 must be integers')
    if measured_steps > 256:
        raise ValueError('Use multiple windows of at most256 updates to bound profiler memory')


def profile_steps(step: Callable, *, device, warmup_steps=3, measured_steps=10,
                  start_iteration=0, label='steady', output_dir=None, retain_trace=False):
    """Profile bounded real updates; return plain JSON-serializable measurements.

No logging/evaluation belongs inside step. GPU scopes may launch kernels
asynchronously, but CPU numeric scopes must contain only CPU numerical work.
Recorded profiler wall time is instrumentation-affected, not bare training time.
"""
    _validate_counts(warmup_steps, measured_steps)
    device = _device(device)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with _single_thread_numerics() as pools:
        for iteration in range(start_iteration, start_iteration+warmup_steps):
            step(NullTiming(), iteration)
        _sync(device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        memory_before = _memory(device)
        timing = TimingHooks(device)
        session_start = time.perf_counter_ns()
        with torch.profiler.profile(activities=activities, record_shapes=False,
                profile_memory=False, with_stack=False, with_flops=False) as profiler:
            start_wall = time.perf_counter_ns()
            start_cpu = time.process_time_ns()
            for iteration in range(start_iteration+warmup_steps, start_iteration+warmup_steps+measured_steps):
                with timing.phase('iteration_'+str(iteration)):
                    step(timing, iteration)
            _sync(device)
            profiled_wall = (time.perf_counter_ns()-start_wall)/1e9
            measured_cpu = (time.process_time_ns()-start_cpu)/1e9
        session_wall = (time.perf_counter_ns()-session_start)/1e9
        memory_after = _memory(device)
        # Use native raw CUDA activity categories, not inclusive CPU op totals
        # or CUDA-event fallback durations that contain host launch gaps.
        with tempfile.TemporaryDirectory(prefix='vp_timing_') as temp:
            trace_path = Path(temp)/'trace.json'
            try:
                profiler.export_chrome_trace(str(trace_path))
                trace = json.loads(trace_path.read_text())
                gpu = summarize_cuda_trace(trace, validate_launches=device.type == 'cuda')
                if device.type == 'cuda' and (not gpu['gpu_kernel_count'] or gpu['gpu_kernel_seconds'] <= 0):
                    raise RuntimeError('Profiler produced no positive-duration native CUDA kernel events. Check CUPTI support; no timing result is valid.')
                if device.type == 'cuda' and set(gpu['gpu_kernel_seconds_by_device']) != {str(device.index)}:
                    raise RuntimeError('Profile contains work on a device other than the requested single CUDA device')
            except Exception as error:
                destination = _retain_invalid_trace(trace_path, error,
                    output_dir=output_dir, device=device, label=label,
                    start_iteration=start_iteration, measured_steps=measured_steps)
                raise RuntimeError(f'Invalid timing trace; evidence retained at {destination}: {error}') from error
            cpu_scopes = {key: value/1e9 for key, value in timing.cpu_scopes_ns.items()}
            process_scopes = {key: value/1e9 for key, value in timing.cpu_scopes_process_ns.items()}
            thread_scopes = {key: value/1e9 for key, value in timing.cpu_scopes_thread_ns.items()}
            cpu_numeric = sum(cpu_scopes.values())
            compute = gpu['gpu_kernel_seconds']+cpu_numeric
            result = {
                'run_kind': 'compute_profile', 'profile_valid': compute > 0,
                'device': str(device), 'label': str(label), 'torch_version': torch.__version__,
                'start_iteration': start_iteration, 'warmup_steps': warmup_steps,
                'measured_steps': measured_steps, 'consumed_steps': warmup_steps+measured_steps,
                'compute_only_seconds': compute,
                'per_step_compute_only_seconds': compute/measured_steps,
                'cpu_numeric_seconds': cpu_numeric, 'cpu_scopes_seconds': cpu_scopes,
                'cpu_numeric_process_seconds_diagnostic': sum(process_scopes.values()),
                'cpu_numeric_thread_seconds_diagnostic': sum(thread_scopes.values()),
                'cpu_scopes_process_seconds_diagnostic': process_scopes,
                'cpu_scopes_thread_seconds_diagnostic': thread_scopes,
                **cpu_clock_metadata(device),
                'cpu_scope_calls': dict(timing.cpu_scope_calls), **gpu,
                'profiled_wall_seconds': profiled_wall,
                'profiler_session_wall_seconds': session_wall,
                'whole_profiled_loop_cpu_process_seconds': measured_cpu,
                'explicit_transfer_wall_seconds': {key: value/1e9 for key, value in timing.transfer_wall_ns.items()},
                'instrumentation_synchronization_wall_seconds': timing.synchronization_wall_ns/1e9,
                'memory_before': memory_before, 'memory_after': memory_after,
                'memory_scope': 'Profiler-contaminated diagnostic; use separate measure_memory_steps for reportable peaks. CPU peak is process-lifetime, not per-window.',
                'threadpools': [{key: pool.get(key) for key in ('user_api','internal_api','num_threads','prefix','version')} for pool in pools],
                'metric_definition': 'Single-device kernel-interval union plus explicitly scoped CPU numerical '+('calling-thread' if device.type=='cuda' else 'whole-process')+' time; serialized compute resource time, not elapsed wall time.',
                'excluded_from_compute': ['GPU memcpy activities','GPU memset activities','host CUDA launch/wait/synchronization','CPU-GPU transfers','profiler setup/export','logging/evaluation/IO outside step'],
                'limitations': ['Profiler perturbation is not mathematically zero; timings need repeated exclusive-device windows.',
                    'CUDA CPU scopes use calling-thread CPU time; CPU-only scopes retain whole-process time. Both clocks are recorded; BLAS/PyTorch threads are fixed to1.',
                    'Thread CPU time excludes background threads but retains same-thread profiler perturbation; secondary clock readings add small measurement overhead.',
                    'CPU numerical work outside cpu_compute scopes is omitted; wrappers must annotate all such work.',
                    'cpu_compute scopes must not launch CUDA work; their pre-barrier prevents earlier GPU work overlapping.',
                    'Warmup updates advance training but are not included in measured compute.'],
            }
            if output_dir is not None:
                output = Path(output_dir);output.mkdir(parents=True,exist_ok=True)
                if retain_trace:
                    destination = output/'trace.json'
                    destination.write_bytes(trace_path.read_bytes())
                    result['trace_path'] = str(destination.resolve())
                (output/'profile.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def benchmark_wall_steps(step: Callable, *, device, warmup_steps=3, measured_steps=10,
                         start_iteration=0, label='steady'):
    """Separate unprofiled wall measurement; all real transfers are included."""
    _validate_counts(warmup_steps, measured_steps)
    device = _device(device)
    with _single_thread_numerics():
        for iteration in range(start_iteration,start_iteration+warmup_steps):
            step(NullTiming(),iteration)
        _sync(device)
        start = time.perf_counter_ns()
        for iteration in range(start_iteration+warmup_steps,start_iteration+warmup_steps+measured_steps):
            step(NullTiming(),iteration)
        _sync(device)
        elapsed = (time.perf_counter_ns()-start)/1e9
    return {'run_kind':'wall_profile','label':label,'device':str(device),
            'consumed_steps':warmup_steps+measured_steps,'measured_steps':measured_steps,
            'wall_seconds':elapsed,'per_step_wall_seconds':elapsed/measured_steps,
            'includes_transfers':True,'includes_profiler':False}


def measure_memory_steps(step: Callable, *, device, warmup_steps=3, measured_steps=1,
                         start_iteration=0, label='steady'):
    """Separate unprofiled memory probe. Prefer a fresh process for CPU peak RSS."""
    _validate_counts(warmup_steps, measured_steps)
    device = _device(device)
    with _single_thread_numerics():
        for iteration in range(start_iteration,start_iteration+warmup_steps):
            step(NullTiming(),iteration)
        _sync(device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        before = _memory(device)
        for iteration in range(start_iteration+warmup_steps,start_iteration+warmup_steps+measured_steps):
            step(NullTiming(),iteration)
        _sync(device)
        after = _memory(device)
    return {'run_kind':'memory_profile','label':label,'device':str(device),
            'consumed_steps':warmup_steps+measured_steps,'measured_steps':measured_steps,
            'memory_before':before,'memory_after':after,
            'includes_profiler':False,
            'gpu_peak_scope':'PyTorch allocator allocated/reserved peak, excludes CUDA context and non-PyTorch allocations',
            'cpu_peak_scope':'Linux process-lifetime RSS high-water mark; cannot be reset for a phase. Use one fresh process per compared case and report baseline RSS.'}


# User-facing shorthand; deliberately not torch.profiler.profile.
profile = profile_steps
