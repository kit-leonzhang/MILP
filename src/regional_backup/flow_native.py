"""可选的原生分流器，在线状态掩码与 NumPy 实现通用。"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .flow import FlowProfile, FrozenFlowAllocator


NATIVE_ABI = 1
LIBRARY_NAME = {'win32': 'rru_flow_kernel.dll', 'darwin': 'rru_flow_kernel.dylib'}.get(
    sys.platform, 'rru_flow_kernel.so')


def _find_library() -> Path:
    directories = [Path(__file__).parent, *(Path(entry) for entry in sys.path if entry)]
    for directory in directories:
        candidate = directory / LIBRARY_NAME
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f'{LIBRARY_NAME} is unavailable. Run scripts/build_native_flow.py.')


@lru_cache(maxsize=4)
def _load_library(path: Path):
    library = ctypes.CDLL(str(path))
    library.rru_flow_abi.argtypes = ()
    library.rru_flow_abi.restype = ctypes.c_int
    if library.rru_flow_abi() != NATIVE_ABI:
        raise RuntimeError(f'Unexpected native-flow ABI in {path}')
    size = ctypes.c_size_t
    array = ctypes.c_void_p
    library.rru_profile.argtypes = (
        size, size, size, size,  # 数组维度和稀疏条目数
        array, array, array, array, array, array, array, array,  # 分流权重和备用规则
        size, array, size, array, array,  # 紧凑及稀疏覆盖数据
        array, array, array, array, array,  # PRB 和功耗系数
        array, array,  # 在线状态掩码
        array, array, array, array, array, array,  # 输出数组和临时缓冲区
    )
    library.rru_profile.restype = None
    batch = getattr(library, 'rru_snapshot_batch', None)
    if batch is not None:
        batch.argtypes = (*library.rru_profile.argtypes[:22], *((size,) * 6),
                          ctypes.c_double, *((array,) * 18))
        batch.restype = None
    charge = getattr(library, 'rru_advance_charge', None)
    if charge is not None:
        charge.argtypes = size, ctypes.c_double, ctypes.c_int32, array, array
        charge.restype = ctypes.c_int32
    return library


def _address(array) -> int:
    return array.ctypes.data


class NativeFrozenFlowAllocator(FrozenFlowAllocator):
    """复用 NumPy 实现的 LRU 缓存和返回类型，用编译后的内核执行分流。"""

    def __init__(self, arrays, max_cached_profiles=4096, *, library_path=None):
        super().__init__(arrays, max_cached_profiles)
        self.library_path = Path(library_path).resolve() if library_path is not None else _find_library()
        library = _load_library(self.library_path)
        self._kernel = library.rru_profile
        self._batch_kernel = getattr(library, 'rru_snapshot_batch', None)
        self._charge_kernel = getattr(library, 'rru_advance_charge', None)
        self.advance_charge = self._advance_charge if self._charge_kernel is not None else None
        fields = (
            (self.weighted_grids, np.int64),
            (self.weighted_cells, np.int64),
            (self.weights, np.float64),
            (self.weighted_demand, np.float64),
            (arrays.grid_total_gb, np.float64),
            (self.fallback_offsets, np.int64),
            (self.fallback_cell, np.int64),
            (self.fallback_signal, np.float64),
            (self.good_grid, np.int64),
            (self.good_cell, np.int64),
            (arrays.cell_hardware, np.int64),
            (arrays.hardware_intercept_kw, np.float64),
            (arrays.prb_slope_percent_per_gb, np.float64),
            (arrays.prb_intercept_percent, np.float64),
            (arrays.cell_power_slope_kw, np.float64),
        )
        # 保存传给 ctypes 的缓冲区引用，防止内核使用时数组已被回收。
        self._buffers = tuple(np.ascontiguousarray(values, dtype=dtype) for values, dtype in fields)
        packed_width = 0 if self.coverage_bits is None else self.coverage_bits.shape[1]
        self._arguments = (
            arrays.grid_count, arrays.cell_count, arrays.hardware_count, self.weights.size,
            *map(_address, self._buffers[:8]),
            packed_width, _address(self.coverage_bits) if packed_width else None,
            self.good_grid.size, *map(_address, self._buffers[8:]),
        )
        self._snapshot_arrays = tuple(np.ascontiguousarray(values, dtype=dtype) for values, dtype in (
            (arrays.hardware_source, np.int64),
            (arrays.hardware_cell_count, np.int64),
            (arrays.static_power_kw, np.float64),
            (arrays.nonwork_power_kw, np.float64),
        ))
        self._check_against_reference()

    def _advance_charge(self, jump, remaining, rates, epsilon):
        """就地推进连续内存中的回放数组。传入 0 时改用逐分钟回放。"""
        return self._charge_kernel(remaining.size, epsilon, jump, _address(rates), _address(remaining))

    def snapshot_batch(self, commands, powered, coverage_required, minimum_sources, rules):
        """在供电组合已知时，返回指令可行性掩码及各电源的精确功耗。"""
        if self._batch_kernel is None:
            return None
        data = self.arrays
        commands = np.ascontiguousarray(commands, dtype=np.uint8)
        powered = np.ascontiguousarray(powered, dtype=np.bool_)
        num_sources = len(data.static_power_kw)
        if (commands.ndim != 2 or commands.shape[1] != data.hardware_count
                or commands.max(initial=0) > 4 or powered.shape != (num_sources,)):
            raise ValueError('Invalid fixed-power command batch')
        num_candidates = commands.shape[0]
        rates = np.empty((num_candidates, num_sources))
        allowed = np.empty(num_candidates, dtype=np.bool_)
        scratch = (
            np.empty(data.hardware_count, dtype=np.uint8),
            np.empty(data.cell_count, dtype=np.uint8),
            np.empty((data.cell_count + 7) // 8, dtype=np.uint8),
            np.empty(num_sources, dtype=np.uintp),
            np.empty(data.grid_count),
            np.empty(data.cell_count),
            np.empty(data.cell_count),
            np.empty(data.hardware_count),
            np.empty(data.cell_count),
            np.empty(data.grid_count, dtype=np.bool_),
        )
        capacity = rules.prb_capacity_percent
        started = perf_counter()
        self._batch_kernel(
            *self._arguments, num_sources, num_candidates, coverage_required, minimum_sources,
            rules.min_active_rrus_per_working_power, rules.min_active_cells_per_working_rru,
            capacity if capacity is not None else float('inf'),
            *map(_address, (*self._snapshot_arrays, powered, commands, rates, allowed, *scratch)))
        self.allocation_seconds += perf_counter() - started
        return allowed, rates

    def _allocate_native(self, active_cells, packed_cells):
        arrays = self.arrays
        weight_total = np.empty(arrays.grid_count)
        traffic = np.empty(arrays.cell_count)
        prb = np.empty(arrays.cell_count)
        power = np.empty(arrays.hardware_count)
        fallback = np.empty(arrays.cell_count)
        covered = np.empty(arrays.grid_count, dtype=np.bool_)
        self._kernel(*self._arguments, *map(_address, (
            active_cells, packed_cells, weight_total, traffic, prb, power, fallback, covered)))
        unserved = max(0.0, float(self.total_demand_gb - traffic.sum()))
        return FlowProfile(traffic, prb, power, covered, unserved)

    def _check_against_reference(self):
        """用 NumPy 校验原生结果，发现差异即拒绝启用该库。"""
        reference = FrozenFlowAllocator(self.arrays, max_cached_profiles=0)
        indexes = np.arange(self.arrays.cell_count)
        masks = (indexes < 0, indexes >= 0, indexes % 2 == 0, indexes % 7 == 0)
        for active in masks:
            expected = reference.profile(active)
            actual = self._allocate_native(active, np.packbits(active))
            if (actual.unserved_gb != expected.unserved_gb
                    or not all(np.array_equal(getattr(actual, name), getattr(expected, name)) for name in (
                        'cell_traffic_gb', 'raw_prb_percent', 'hardware_work_kw', 'covered_grids'))):
                raise RuntimeError(f'Native flow failed its NumPy comparison. Rebuild {self.library_path}.')

    def profile(self, active_cells):
        active_cells = np.ascontiguousarray(active_cells, dtype=np.bool_)
        if active_cells.shape != (self.arrays.cell_count,):
            raise ValueError('Expected one online flag per cell')
        packed_cells = np.packbits(active_cells)
        key = packed_cells.tobytes()
        cached = self.cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            self.cache.move_to_end(key)
            return cached
        self.cache_misses += 1
        started = perf_counter()
        result = self._allocate_native(active_cells, packed_cells)
        if self.max_cached_profiles:
            self.cache[key] = result
            if len(self.cache) > self.max_cached_profiles:
                self.cache.popitem(last=False)
        self.allocation_seconds += perf_counter() - started
        return result
