"""按冻结的真实需求和接收权重，在当前在线小区之间重新分流。

每个截面都从同一份栅格需求出发。暂无接收者的需求记为未承载，
恢复服务后可重新分配。
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
import time
import numpy as np


@dataclass(frozen=True)
class FlowProfile:
    cell_traffic_gb: np.ndarray
    raw_prb_percent: np.ndarray
    hardware_work_kw: np.ndarray
    covered_grids: np.ndarray
    unserved_gb: float


class FrozenFlowAllocator:
    """用完整的在线小区掩码缓存分流结果，并限制缓存大小。"""

    def __init__(self, arrays, max_cached_profiles=4096):
        self.arrays = arrays
        self.max_cached_profiles = max_cached_profiles
        self.cache = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0
        self.allocation_seconds = 0.0
        self.total_demand_gb = float(arrays.grid_total_gb.sum())

        # 只有非零权重参与按比例分流。
        weighted = arrays.entry_weight_gb != 0.
        self.weighted_grids = arrays.entry_grid[weighted]
        self.weighted_cells = arrays.entry_cell[weighted]
        self.weights = arrays.entry_weight_gb[weighted]
        self.weighted_demand = arrays.grid_total_gb[self.weighted_grids] * self.weights

        # 将可按信号补位的记录按栅格索引，避免每次查找都扫描整张表。
        qualifying = np.flatnonzero(arrays.entry_rsrp_dbm > -100)
        qualifying = qualifying[np.argsort(arrays.entry_grid[qualifying], kind='stable')]
        self.fallback_grid = arrays.entry_grid[qualifying]
        self.fallback_cell = arrays.entry_cell[qualifying]
        self.fallback_signal = arrays.entry_rsrp_dbm[qualifying]
        fallback_counts = np.bincount(self.fallback_grid, minlength=arrays.grid_count)
        self.fallback_offsets = np.r_[0, fallback_counts.cumsum()]

        good_grid = arrays.entry_grid[arrays.entry_good_signal]
        good_cell = arrays.entry_cell[arrays.entry_good_signal]
        packed_width = (arrays.cell_count + 7) // 8
        # 位图占用较大时，改用稀疏的栅格与小区索引。
        if arrays.grid_count * packed_width <= good_grid.nbytes + good_cell.nbytes:
            self.coverage_bits = np.zeros((arrays.grid_count, packed_width), dtype=np.uint8)
            bits = (128 >> (good_cell % 8)).astype(np.uint8)
            np.bitwise_or.at(self.coverage_bits, (good_grid, good_cell // 8), bits)
        else:
            self.coverage_bits = None
        self.good_grid, self.good_cell = good_grid, good_cell

    def _unweighted_traffic(self, active_cells, grids, traffic):
        """在线权重为零时，由信号最强的合格小区接流，并列者均分。"""
        data = self.arrays
        starts = self.fallback_offsets[grids]
        lengths = self.fallback_offsets[grids + 1] - starts
        # 只展开本次需要补位的栅格。先生成连续位置，再平移到各栅格的索引区间。
        end_positions = lengths.cumsum()
        offsets = starts - end_positions + lengths
        entries = np.arange(end_positions[-1]) + np.repeat(offsets, lengths)
        entries = entries[active_cells[self.fallback_cell[entries]]]
        entry_grid = self.fallback_grid[entries]
        entry_signal = self.fallback_signal[entries]
        strongest = np.full(data.grid_count, -np.inf)
        np.maximum.at(strongest, entry_grid, entry_signal)
        winners = entry_signal == strongest[entry_grid]
        winner_grid = entry_grid[winners]
        winner_count = np.bincount(winner_grid, minlength=data.grid_count)
        shares = data.grid_total_gb[winner_grid] / winner_count[winner_grid]
        winner_cells = self.fallback_cell[entries[winners]]
        traffic += np.bincount(winner_cells, weights=shares, minlength=data.cell_count)

    def _coverage(self, active_cells, packed_cells):
        if self.coverage_bits is not None:
            return np.any(self.coverage_bits & packed_cells, axis=1)
        return np.bincount(self.good_grid, weights=active_cells[self.good_cell],
                           minlength=self.arrays.grid_count) > 0

    def profile(self, active_cells):
        """计算当前在线集合的业务、原始 PRB、工作功耗与覆盖。"""
        packed_cells = np.packbits(active_cells)
        key = packed_cells.tobytes()
        if key in self.cache:
            self.cache_hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.cache_misses += 1
        started = time.perf_counter()
        data = self.arrays
        online_entries = active_cells[self.weighted_cells]
        weight_sum = np.bincount(self.weighted_grids,
                                 weights=self.weights * online_entries,
                                 minlength=data.grid_count)
        entry_weight_sum = weight_sum[self.weighted_grids]
        allocation = np.zeros(self.weights.size)
        can_receive = online_entries & (entry_weight_sum > 0.)
        np.divide(self.weighted_demand, entry_weight_sum, out=allocation, where=can_receive)
        traffic = np.bincount(self.weighted_cells, weights=allocation, minlength=data.cell_count)
        unweighted = np.flatnonzero((weight_sum <= 0.) & (data.grid_total_gb != 0.))
        if unweighted.size:
            self._unweighted_traffic(active_cells, unweighted, traffic)
        raw_prb = data.prb_slope_percent_per_gb * traffic + data.prb_intercept_percent
        # 保留原始 PRB 供验收，工作功耗使用裁剪后的 PRB。
        power_load = data.cell_power_slope_kw * np.clip(raw_prb, 0, 100) / 100
        hardware_work = data.hardware_intercept_kw + np.bincount(
            data.cell_hardware, weights=power_load, minlength=data.hardware_count)
        covered = self._coverage(active_cells, packed_cells)
        result = FlowProfile(traffic, raw_prb, hardware_work, covered,
                             max(0.0, float(self.total_demand_gb - traffic.sum())))
        self.cache[key] = result
        if len(self.cache) > self.max_cached_profiles:
            self.cache.popitem(last=False)
        self.allocation_seconds += time.perf_counter() - started
        return result
