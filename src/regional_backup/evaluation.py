"""按事件快速评估候选调度，必要时回退到独立的逐分钟实现。

设备指令和电池耗尽之间，流量分配和功率保持不变。快评只跳过这些稳定区间，
检查的容量、覆盖率和工作电源数仍按原口径计算。
"""
from __future__ import annotations

from collections import OrderedDict
from copy import copy
from dataclasses import dataclass, asdict
import math
import time
import numpy as np

from .flow import FrozenFlowAllocator
from .validation import BoundaryValidator

BATTERY_EPSILON_KWH = 1e-9


@dataclass
class ProblemArrays:
    grid_count: int
    cell_count: int
    hardware_count: int
    entry_grid: np.ndarray
    entry_cell: np.ndarray
    entry_rsrp_dbm: np.ndarray
    entry_weight_gb: np.ndarray
    entry_good_signal: np.ndarray
    grid_total_gb: np.ndarray
    prb_slope_percent_per_gb: np.ndarray
    prb_intercept_percent: np.ndarray
    cell_power_slope_kw: np.ndarray
    cell_hardware: np.ndarray
    hardware_source: np.ndarray
    hardware_intercept_kw: np.ndarray
    nonwork_power_kw: np.ndarray
    initial_energy_kwh: np.ndarray
    static_power_kw: np.ndarray
    hardware_cell_count: np.ndarray


def compile_arrays(scenario, hardware_names, source_names):
    """一次性把栅格、小区、设备和电源的名称映射为数组索引。"""
    cell_names = sorted(scenario.opt_cells)
    grids = sorted(scenario.optimization_grids)
    cell_index = {name: index for index, name in enumerate(cell_names)}
    hardware_index = {name: index for index, name in enumerate(hardware_names)}
    source_index = {name: index for index, name in enumerate(source_names)}
    weights = scenario.original_grid_traffic or scenario.initial_grid_traffic
    entries = [(grid_index, cell_index[cell], signal, weights.get(grid, {}).get(cell, 0.))
               for grid_index, grid in enumerate(grids)
               for cell, signal in sorted(scenario.grid_rsrp[grid].items())]
    entry_grid, entry_cell, signal, weight = zip(*entries)
    cell_slopes = np.zeros(len(cell_names))
    for hardware in hardware_names:
        model = scenario.hardware_power_models[hardware]
        for cell, slope in zip(model.cells, model.load_slopes):
            if cell in cell_index:
                cell_slopes[cell_index[cell]] = slope
    return ProblemArrays(
        grid_count=len(grids), cell_count=len(cell_names), hardware_count=len(hardware_names),
        entry_grid=np.array(entry_grid, dtype=int), entry_cell=np.array(entry_cell, dtype=int),
        entry_rsrp_dbm=np.array(signal), entry_weight_gb=np.array(weight),
        entry_good_signal=np.array(signal) >= scenario.rsrp_threshold,
        grid_total_gb=np.array([scenario.frozen_grid_totals[grid] for grid in grids]),
        prb_slope_percent_per_gb=np.array([scenario.table5_coefficients[cell][0] for cell in cell_names]),
        prb_intercept_percent=np.array([scenario.table5_coefficients[cell][1] for cell in cell_names]),
        cell_power_slope_kw=cell_slopes,
        cell_hardware=np.array([hardware_index[scenario.cell_to_hardware[cell]] for cell in cell_names]),
        hardware_source=np.array([source_index[scenario.hardware_specs[h].power] for h in hardware_names]),
        hardware_intercept_kw=np.array([scenario.hardware_power_models[h].intercept_kw for h in hardware_names]),
        nonwork_power_kw=np.array([[v or 0. for v in scenario.hardware_power_models[h].energy_power_kw]
                                   for h in hardware_names]),
        initial_energy_kwh=np.array([scenario.power_initial_kwh[p] for p in source_names]),
        static_power_kw=np.array([scenario.power_static_kw[p] for p in source_names]),
        hardware_cell_count=np.array([len(scenario.hardware_specs[h].cells) for h in hardware_names]),
    )


@dataclass
class EvaluationResult:
    last_feasible_minute: int
    first_failure_minute: int | None
    failure_reason: str
    remaining_energy_kwh: np.ndarray
    states: np.ndarray
    active_cells: np.ndarray
    peak_raw_prb_percent: float
    events: int
    elapsed_seconds: float


@dataclass
class EvaluationStats:
    evaluations: int = 0
    events: int = 0
    validation_seconds: float = 0.
    evaluation_seconds: float = 0.
    evaluation_allocation_seconds: float = 0.
    numerical_fallbacks: int = 0
    prefix_resumes: int = 0
    prefix_saved_events: int = 0
    snapshot_hits: int = 0
    snapshot_misses: int = 0


@dataclass(frozen=True)
class DiagnosticRow:
    time_min: int
    alive: bool


@dataclass(frozen=True)
class ReplayPrefix:
    remaining_kwh: np.ndarray
    peak_prb_percent: float
    events: int


@dataclass(frozen=True)
class PowerSnapshot:
    active_cells: np.ndarray
    rates_kw: np.ndarray
    draining: np.ndarray
    peak_prb_percent: float
    failure_reason: str


_MAX_NATIVE_JUMP = int(np.iinfo(np.int32).max)


def _battery_event_jump(energy, rates, draining, limit):
    if not draining.size:
        return limit
    minutes_to_empty = (energy[draining] - BATTERY_EPSILON_KWH) * 60 / rates[draining]
    # 耗尽时刻接近整数分钟时，浮点舍入可能改变判定，交给逐分钟回放。
    distance_from_integer = np.abs(minutes_to_empty - np.rint(minutes_to_empty))
    if np.any(distance_from_integer < 1e-7):
        return 0
    return min(limit, max(1, math.ceil(float(minutes_to_empty.min()))))


class FrozenFlowEvaluator:
    """对冻结需求和可恢复业务规则下的调度做快速评估。"""

    def __init__(self, scenario, horizon_minutes=1000, coverage_fraction=.85, minimum_sources=6,
                 max_cached_profiles=4096, max_cached_prefixes=4096, max_cached_snapshots=8192,
                 *, allocator_factory=FrozenFlowAllocator):
        if (scenario.out_cells or not scenario.redistribute_on_active_change
                or scenario.migration_weight_basis != 'original'
                or scenario.unserved_traffic_policy != 'retain'
                or scenario.frozen_grid_totals is None
                or scenario.migration_zero_weight_rule != 'strongest_signal'
                or scenario.migration_zero_weight_min_rsrp != -100):
            raise ValueError('This evaluator requires the current recovery flow model')
        if type(horizon_minutes) is not int or horizon_minutes < 0:
            raise ValueError('Horizon must be a nonnegative integer number of minutes')
        if coverage_fraction != .85 or minimum_sources != 6:
            raise ValueError('The current minute verifier requires 85% coverage and six working sources')
        self.scenario = scenario
        self.horizon_minutes = horizon_minutes
        self.hardware_names = sorted(scenario.hardware_specs)
        self.source_names = sorted(scenario.power_initial_kwh)
        self.coverage_required = math.ceil(coverage_fraction * len(scenario.optimization_grids) - 1e-12)
        self.minimum_sources = minimum_sources
        self.arrays = compile_arrays(scenario, self.hardware_names, self.source_names)
        self.boundary_validator = BoundaryValidator(scenario, self.hardware_names)
        self.allocator_factory = allocator_factory
        self.flow = self.allocator_factory(self.arrays, max_cached_profiles)
        self._advance_charge = getattr(self.flow, 'advance_charge', None)
        if type(max_cached_prefixes) is not int or max_cached_prefixes < 0:
            raise ValueError('Prefix cache size must be a nonnegative integer')
        if type(max_cached_snapshots) is not int or max_cached_snapshots < 0:
            raise ValueError('Snapshot cache size must be a nonnegative integer')
        self.max_cached_prefixes = max_cached_prefixes
        self.max_cached_snapshots = max_cached_snapshots
        self.prefix_cache = OrderedDict()
        self.snapshot_cache = OrderedDict()
        self.stats = EvaluationStats()
        self._undersized_hardware = (self.arrays.hardware_cell_count
                                     < scenario.min_active_cells_per_working_rru)
        self._has_undersized_hardware = bool(self._undersized_hardware.any())

    def statistics(self):
        return {**asdict(self.stats), 'allocation_seconds': self.flow.allocation_seconds,
                'cache_hits': self.flow.cache_hits, 'cache_misses': self.flow.cache_misses,
                'cached_profiles': len(self.flow.cache)}

    def fork(self):
        """并行分支共用输入数组，各自维护评估缓存。"""
        worker = copy(self)
        worker.flow = self.allocator_factory(self.arrays, self.flow.max_cached_profiles)
        worker._advance_charge = getattr(worker.flow, 'advance_charge', None)
        worker.prefix_cache = OrderedDict()
        worker.snapshot_cache = OrderedDict()
        worker.stats = EvaluationStats()
        return worker

    def _failure_reason(self, profile, working, active, peak_prb=None):
        data, rules = self.arrays, self.scenario
        counts = np.bincount(data.hardware_source, weights=working, minlength=len(self.source_names))
        reasons = []
        if np.count_nonzero(profile.covered_grids) < self.coverage_required:
            reasons.append('coverage_below_target')
        if np.count_nonzero(counts) < self.minimum_sources:
            reasons.append('working_powers_below_minimum')
        if (rules.min_active_rrus_per_working_power > 1
                and np.any((counts > 0) & (counts < rules.min_active_rrus_per_working_power))):
            reasons.append('working_rrus_below_minimum')
        if self._has_undersized_hardware and np.any(working & self._undersized_hardware):
            reasons.append('working_cells_below_minimum')
        if rules.prb_capacity_percent is not None:
            if peak_prb is None:
                peak_prb = profile.raw_prb_percent[active].max(initial=-np.inf)
            if peak_prb > rules.prb_capacity_percent + 1e-9:
                reasons.append('prb_capacity_exceeded')
        return '+'.join(reasons)

    def diagnostic_frames(self, schedule):
        """把恒功率区间展开为逐分钟截面，供候选搜索定位故障。"""
        frames = []
        self.evaluate(schedule, _frames=frames)
        return frames

    def _prefix_keys(self, events):
        """为各指令时刻索引此前的轨迹，前缀不含检查点本身的指令。"""
        previous = []
        keys = {}
        for minute, states in events.items():
            if minute > self.horizon_minutes:
                break
            if previous:
                keys[minute] = (tuple(previous), minute)
            previous.append((minute, states.tobytes()))
        return keys

    def _power_snapshot(self, states, battery_alive):
        """根据当前设备指令与有电集合计算流量、功率和服务条件。"""
        key = (states.tobytes(), battery_alive.tobytes()) if self.max_cached_snapshots else None
        cached = self.snapshot_cache.get(key)
        if cached is not None:
            self.snapshot_cache.move_to_end(key)
            self.stats.snapshot_hits += 1
            return cached

        self.stats.snapshot_misses += 1
        data = self.arrays
        hardware_alive = battery_alive[data.hardware_source]
        working = (states == 0) & hardware_alive
        active = working[data.cell_hardware]
        profile = self.flow.profile(active)
        peak = float(profile.raw_prb_percent[active].max(initial=-np.inf))
        failure = self._failure_reason(profile, working, active, peak)
        hardware_power = profile.hardware_work_kw.copy()
        nonworking_hardware = np.flatnonzero(states > 0)
        power_mode_indices = states[nonworking_hardware] - 1
        hardware_power[nonworking_hardware] = data.nonwork_power_kw[nonworking_hardware, power_mode_indices]
        hardware_power[~hardware_alive] = 0.
        rates = data.static_power_kw + np.bincount(
            data.hardware_source, weights=hardware_power, minlength=len(self.source_names))
        rates[~battery_alive] = 0.
        draining = np.flatnonzero(rates > 0)
        active.setflags(write=False)
        rates.setflags(write=False)
        snapshot = PowerSnapshot(active, rates, draining, peak, failure)
        if key is not None:
            self.snapshot_cache[key] = snapshot
            if len(self.snapshot_cache) > self.max_cached_snapshots:
                self.snapshot_cache.popitem(last=False)
        return snapshot

    def evaluate(self, schedule, *, _frames=None):
        """沿指令和耗尽边界推进，返回首个失效分钟和诊断指标。"""
        started = time.perf_counter()
        allocation_before = self.flow.allocation_seconds
        events = self.boundary_validator.normalize(schedule)
        self.stats.validation_seconds += time.perf_counter() - started
        self.stats.evaluations += 1
        data = self.arrays
        energy = data.initial_energy_kwh.copy()
        minute = 0
        event_count = 0
        peak = 0.
        states = events[0]
        prefix_keys = self._prefix_keys(events) if self.max_cached_prefixes and _frames is None else {}

        # 从最长的已验证公共前缀恢复。需要完整诊断截面时从第 0 分钟开始。
        for checkpoint in reversed(prefix_keys):
            key = prefix_keys[checkpoint]
            prefix = self.prefix_cache.get(key)
            if prefix is None:
                continue
            self.prefix_cache.move_to_end(key)
            minute = checkpoint
            energy = prefix.remaining_kwh.copy()
            peak = prefix.peak_prb_percent
            event_count = prefix.events
            self.stats.prefix_resumes += 1
            self.stats.prefix_saved_events += prefix.events
            states = events[minute]
            break

        actions = iter(t for t in events if t > minute)
        next_action = next(actions, self.horizon_minutes)
        advance_charge = self._advance_charge if _frames is None else None
        while True:
            if minute == next_action and minute in events:
                states = events[minute]
                next_action = next(actions, self.horizon_minutes)
            if minute in prefix_keys and prefix_keys[minute] not in self.prefix_cache:
                self.prefix_cache[prefix_keys[minute]] = ReplayPrefix(energy.copy(), peak, event_count)
                if len(self.prefix_cache) > self.max_cached_prefixes:
                    self.prefix_cache.popitem(last=False)
            event_count += 1
            battery_alive = energy > BATTERY_EPSILON_KWH
            network = self._power_snapshot(states, battery_alive)
            source_power = network.rates_kw
            active = network.active_cells
            failure = network.failure_reason
            if not failure:
                peak = max(peak, network.peak_prb_percent)
            terminal = bool(failure) or minute == self.horizon_minutes
            if terminal:
                if _frames is not None:
                    _frames.append(dict(row=DiagnosticRow(minute, not failure), states=states,
                                        remaining=energy, rates=source_power, active=active))
                elapsed = time.perf_counter() - started
                self.stats.events += event_count
                self.stats.evaluation_seconds += elapsed
                self.stats.evaluation_allocation_seconds += self.flow.allocation_seconds - allocation_before
                return EvaluationResult(
                    last_feasible_minute=minute - 1 if failure else minute,
                    first_failure_minute=minute if failure else None,
                    failure_reason=failure,
                    remaining_energy_kwh=energy,
                    states=states.copy(),
                    active_cells=active.copy(),
                    peak_raw_prb_percent=peak,
                    events=event_count,
                    elapsed_seconds=elapsed,
                )

            # 跳到下一条指令或更早的耗尽边界，再按这个区间的功率扣电。
            jump = min(next_action, self.horizon_minutes) - minute
            if advance_charge is not None and 0 < jump <= _MAX_NATIVE_JUMP:
                jump = advance_charge(jump, energy, source_power, BATTERY_EPSILON_KWH)
            else:
                jump = _battery_event_jump(energy, source_power, network.draining, jump)
                if jump:
                    if _frames is not None:
                        for offset in range(jump):
                            remaining = np.maximum(0., energy - source_power * offset / 60.)
                            _frames.append(dict(row=DiagnosticRow(minute + offset, True), states=states,
                                                remaining=remaining, rates=source_power, active=active))
                    energy = np.maximum(0, energy - source_power * jump / 60)
            if not jump:
                self.stats.numerical_fallbacks += 1
                self.stats.evaluation_allocation_seconds += self.flow.allocation_seconds - allocation_before
                return self._minute_fallback(schedule, started, _frames)
            minute += jump

    def _minute_fallback(self, schedule, started, frames=None):
        from .verification import verify_schedule
        verified = verify_schedule(self.scenario, schedule, self.horizon_minutes,
                                   compare_scalar=False)
        if frames is not None:
            frames[:] = verified['frames']
        last = verified['frames'][-1]
        elapsed = time.perf_counter() - started
        self.stats.events += len(verified['frames'])
        self.stats.evaluation_seconds += elapsed
        return EvaluationResult(verified['last_feasible_minute'], verified['first_failure_minute'],
                                last['row'].failure_reason, last['remaining'], last['states'],
                                last['active'], verified['peak_raw_prb_percent'],
                                len(verified['frames']), elapsed)
