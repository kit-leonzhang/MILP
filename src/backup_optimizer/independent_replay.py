"""每分钟核验一次的独立 NumPy 回放实现。

它与主仿真只共享已解析的场景数据和结果结构。
流量迁移、覆盖、耗电和调度校验均独立实现。
"""
from __future__ import annotations

import csv
from pathlib import Path
import time
import math
import numpy as np

from .model_engine import (
    GROUP_SLEEP_SINGLE_INTERVAL, Scenario, Schedule, SimulationConfig, SimulationResult, TimelineRow,
)


class MatrixReplay:
    def __init__(self, scenario: Scenario):
        if scenario.prb_capacity_percent is not None and (not np.isfinite(scenario.prb_capacity_percent) or scenario.prb_capacity_percent <= 0):
            raise ValueError('PRB capacity must be finite and positive')
        if any(type(v) is not int or v<1 for v in (scenario.min_active_rrus_per_working_power,scenario.min_active_cells_per_working_rru)):
            raise ValueError('Minimum active RRU/cell counts must be positive integers')
        if scenario.redistribute_on_active_change and scenario.migration_weight_basis != 'original':
            raise ValueError('Active-change redistribution requires immutable original weights')
        if scenario.migration_zero_weight_rule not in {'uniform', 'strongest_signal'}:
            raise ValueError('Unknown zero-weight migration rule')
        if scenario.unserved_traffic_policy not in {'retain', 'drop'}:
            raise ValueError('Unknown unserved-traffic policy')
        fallback_floor = scenario.migration_zero_weight_min_rsrp
        if fallback_floor is not None and not np.isfinite(fallback_floor):
            raise ValueError('Zero-weight RSRP floor must be finite')
        if scenario.frozen_grid_totals is not None:
            if not scenario.redistribute_on_active_change:
                raise ValueError('Frozen grid demand requires active-change redistribution')
            if set(scenario.frozen_grid_totals) != set(scenario.optimization_grids):
                raise ValueError('Frozen demand must cover exactly the optimization grids')
            if any(not np.isfinite(q) or q < 0 for q in scenario.frozen_grid_totals.values()):
                raise ValueError('Frozen grid demand must be finite and nonnegative')
        self.scenario = scenario
        self.grids = sorted(scenario.optimization_grids)
        self.cells = sorted(scenario.opt_cells | scenario.out_cells)
        self.hardware = sorted(scenario.hardware_specs)
        self.powers = sorted(scenario.power_initial_kwh)
        self.ci = {x: i for i, x in enumerate(self.cells)}
        self.hi = {x: i for i, x in enumerate(self.hardware)}
        self.pi = {x: i for i, x in enumerate(self.powers)}
        self.initial = np.zeros((len(self.grids), len(self.cells)))
        self.original = np.zeros_like(self.initial)
        original = (scenario.initial_grid_traffic if scenario.original_grid_traffic is None
                    else scenario.original_grid_traffic)
        self.good = np.zeros_like(self.initial, dtype=bool)
        self.receiving = np.zeros_like(self.initial, dtype=bool)
        self.relations = np.zeros_like(self.initial, dtype=bool)
        self.signal = np.full_like(self.initial, -np.inf)
        for gi, grid in enumerate(self.grids):
            for cell, value in scenario.initial_grid_traffic.get(grid, {}).items():
                self.initial[gi, self.ci[cell]] = value
            for cell, value in original.get(grid, {}).items():
                if cell in self.ci:
                    self.original[gi, self.ci[cell]] = value
            for cell, rsrp in scenario.grid_rsrp.get(grid, {}).items():
                self.relations[gi, self.ci[cell]] = True
                self.signal[gi, self.ci[cell]] = rsrp
                self.good[gi, self.ci[cell]] = rsrp >= scenario.rsrp_threshold
                self.receiving[gi, self.ci[cell]] = rsrp >= (scenario.migration_rsrp_threshold if scenario.migration_rsrp_threshold is not None else scenario.rsrp_threshold)
        self.hp = np.array([self.pi[scenario.hardware_specs[h].power] for h in self.hardware])
        self.cell_hw = np.array([self.hi[scenario.cell_to_hardware[c]] if c in scenario.opt_cells else -1 for c in self.cells])
        self.opt = self.cell_hw >= 0
        self.out_shutdown = np.array([scenario.shutdown_time_h.get(c, np.inf) for c in self.cells])
        self.prb_slope = np.array([scenario.table5_coefficients.get(c, (0, 0))[0] for c in self.cells])
        self.prb_intercept = np.array([scenario.table5_coefficients.get(c, (0, 0))[1] for c in self.cells])
        self.load_slopes = np.zeros(len(self.cells))
        self.work_intercept = np.array([scenario.hardware_power_models[h].intercept_kw for h in self.hardware])
        self.fixed = np.array([[v or 0.0 for v in scenario.hardware_power_models[h].energy_power_kw] for h in self.hardware])
        for h in self.hardware:
            model = scenario.hardware_power_models[h]
            for c, value in zip(model.cells, model.load_slopes):
                if c in self.ci and c in scenario.opt_cells:
                    self.load_slopes[self.ci[c]] = value or 0.0
        self.frozen_mass = (None if scenario.frozen_grid_totals is None else
                            np.array([scenario.frozen_grid_totals[g] for g in self.grids]))
        self.energy = np.array([scenario.power_initial_kwh[p] for p in self.powers])
        self.static = np.array([scenario.power_static_kw[p] for p in self.powers])

    def run(self, schedule: Schedule, horizon_minutes: int = 1800, output_prefix: Path | None = None,
            on_snapshot=None, include_grid_traffic=False, track_peak_prb=False):
        started = time.perf_counter()
        s = self.scenario
        peak_raw_prb = -math.inf
        codes = {'work': 0, 'sleep_poweroff': 1, 'sleep_extreme': 2, 'sleep_deep': 3, 'carrier_shutdown': 4}
        snapshots = schedule.snapshots()
        normalized = {}
        previous = np.zeros(len(self.hardware), dtype=int)
        used = np.zeros(len(self.hardware), dtype=bool)
        single_interval = s.group_sleep_policy == GROUP_SLEEP_SINGLE_INTERVAL
        initial_sleep = np.array([schedule.state_at(0, h) in ('sleep_poweroff', 'sleep_extreme', 'sleep_deep') for h in self.hardware])
        for minute, raw in sorted(snapshots.items()):
            if minute < 0 or set(raw) - set(self.hardware):
                raise ValueError('Invalid independent schedule minute/hardware')
            states = np.array([codes[raw.get(h, 'work')] for h in self.hardware])
            sleeping = (states > 0) & (states < 4)
            was_sleeping = (previous > 0) & (previous < 4)
            if np.any(was_sleeping & sleeping & (previous != states)):
                raise ValueError('Sleep mode changed within its interval')
            if not single_interval:
                if np.any(was_sleeping & ~sleeping & ~initial_sleep):
                    raise ValueError('Cannot wake after a post-initial shutdown (meeting rule 11)')
                if np.any(sleeping & (previous == 4)) or np.any((states == 4) & was_sleeping):
                    raise ValueError('Direct sleep/carrier transition')
            entering = sleeping & ~was_sleeping
            if np.any(entering & used):
                raise ValueError('Second sleep interval')
            used |= entering
            for i, h in enumerate(self.hardware):
                spec = s.hardware_specs[h]
                if sleeping[i]:
                    supported = (spec.energy_modes[states[i] - 1] if single_interval
                                 else states[i] == codes.get(spec.selected_sleep_state, -1))
                    if not supported:
                        raise ValueError('Unsupported sleep')
                if states[i] == 4 and not spec.energy_modes[3]:
                    raise ValueError('Unsupported carrier')
            for hardware_set in s.group_to_hardware.values():
                group_states = states[[self.hi[h] for h in hardware_set]]
                if np.any((group_states > 0) & (group_states < 4)) and len(set(group_states)) != 1:
                    raise ValueError('Unsynchronized group')
            normalized[minute] = states
            previous = states

        handles = []
        if output_prefix:
            output_prefix.parent.mkdir(parents=True, exist_ok=True)
            def writer(suffix, header):
                f = Path(str(output_prefix) + suffix).open('w', encoding='utf-8-sig', newline='')
                handles.append(f)
                w = csv.writer(f); w.writerow(header)
                return w
            coverage_writer = writer('_grid_coverage.csv', ['time_min'] + [f'{x}:{y}' for x, y in self.grids])
            energy_writer = writer('_power_trace.csv', ['time_min', 'power', 'remaining_kwh', 'power_kw', 'working', 'battery_alive'])
        q = self.initial.copy()
        pool = np.array([s.initial_suspended_by_grid.get(g, 0.0) for g in self.grids], dtype=float)
        remaining = self.energy.copy()
        states = np.zeros(len(self.hardware), dtype=int)
        last_active = None
        timeline = []
        depletion = {}
        max_error = 0.0
        dropped = 0.0
        try:
            for t in range(horizon_minutes + 1):
                if t in normalized:
                    states = normalized[t]
                battery = remaining > 1e-9
                hw_work = (states == 0) & battery[self.hp]
                active = (t / 60.0 < self.out_shutdown)
                active[self.opt] = hw_work[self.cell_hw[self.opt]]
                if last_active is None or not np.array_equal(active, last_active):
                    candidates = self.receiving & active[None, :]
                    if s.redistribute_on_active_change:
                        changed = ~active if last_active is None else active != last_active
                        affected = (self.relations & changed[None, :]).any(axis=1)
                        if self.frozen_mass is None:
                            pool[affected] += q[affected].sum(axis=1)
                        elif s.unserved_traffic_policy == 'drop':
                            available = pool[affected] + q[affected].sum(axis=1)
                            pool[affected] = np.minimum(self.frozen_mass[affected], available)
                        else:
                            pool[affected] = self.frozen_mass[affected]
                        q[affected] = 0.0
                    else:
                        holders = (self.good & active[None, :]) if s.release_weak_holdings else np.broadcast_to(active, q.shape)
                        pool += np.where(holders, 0.0, q).sum(axis=1)
                        q = np.where(holders, q, 0.0)
                    if s.migration_weight_basis not in {'current', 'original'}:
                        raise ValueError('Unknown migration weight basis')
                    weight = np.where(candidates, self.original if s.migration_weight_basis == 'original' else q, 0.0)
                    totals = weight.sum(axis=1)
                    counts = candidates.sum(axis=1)
                    strongest_rule = s.migration_zero_weight_rule == 'strongest_signal'
                    positive_floor = 0.0 if strongest_rule else 1e-12
                    ready = (pool > positive_floor) & (counts > 0)
                    if s.redistribute_on_active_change:
                        ready &= affected
                    proportional = ready & (totals > positive_floor)
                    zero = ready & ~proportional
                    q[proportional] += weight[proportional] * (pool[proportional] / totals[proportional])[:, None]
                    allocated = proportional.copy()
                    if strongest_rule:
                        fallback = candidates[zero].copy()
                        if s.migration_zero_weight_min_rsrp is not None:
                            fallback &= self.signal[zero] > s.migration_zero_weight_min_rsrp
                        strongest = np.where(fallback, self.signal[zero], -np.inf).max(axis=1)
                        winners = fallback & (self.signal[zero] == strongest[:, None])
                        winner_counts = winners.sum(axis=1)
                        shares = np.divide(pool[zero], winner_counts, out=np.zeros_like(winner_counts, dtype=float), where=winner_counts > 0)
                        q[zero] += winners * shares[:, None]
                        allocated[zero] = winner_counts > 0
                    else:
                        q[zero] += candidates[zero] * (pool[zero] / counts[zero])[:, None]
                        allocated[zero] = True
                    pool[allocated] = 0.0
                    if s.unserved_traffic_policy == 'drop':
                        discarded = affected if s.redistribute_on_active_change else np.ones(len(self.grids), dtype=bool)
                        dropped += float(pool[discarded].sum())
                        pool[discarded] = 0.0
                    q[q <= positive_floor] = 0.0
                    cell_traffic = q.sum(axis=0)
                    grid_good = (self.good & active[None, :]).any(axis=1)
                    good_count = int(grid_good.sum())
                    total = float(cell_traffic.sum() + pool.sum())
                    last_active = active.copy()
                error = abs(total + dropped - s.total_initial_traffic)
                max_error = max(max_error, error)
                if error > 1e-8:
                    raise RuntimeError(f'Independent flow conservation failed: {error}')
                working = np.bincount(self.hp, weights=hw_work.astype(int), minlength=len(self.powers)) > 0
                count = int(working.sum())
                fraction = good_count / len(self.grids)
                reasons = []
                if fraction < .85 - 1e-12: reasons.append('coverage_below_target')
                if count < 6: reasons.append('working_powers_below_minimum')
                working_counts = np.bincount(self.hp, weights=hw_work.astype(int), minlength=len(self.powers))
                if np.any((working_counts>0)&(working_counts<s.min_active_rrus_per_working_power)):
                    reasons.append('working_rrus_below_minimum')
                if any(hw_work[i] and len(s.hardware_specs[h].cells)<s.min_active_cells_per_working_rru for i,h in enumerate(self.hardware)):
                    reasons.append('working_cells_below_minimum')
                raw_prb = self.prb_slope * cell_traffic + self.prb_intercept
                if s.prb_capacity_percent is not None and np.any(raw_prb[active & self.opt] > s.prb_capacity_percent + 1e-9):
                    reasons.append('prb_capacity_exceeded')
                reason = '+'.join(reasons)
                if track_peak_prb and not reason and active.any():
                    peak_raw_prb = max(peak_raw_prb, float(raw_prb[active].max()))
                timeline.append(TimelineRow(t, t, t / 60, fraction, good_count, len(self.grids), count,
                    float(pool.sum()), total, int((~battery).sum()), float(remaining.min()), not reason, reason))
                prb = np.clip(raw_prb, 0, 100) / 100
                hw_rate = self.work_intercept + np.bincount(self.cell_hw[self.opt],
                    weights=(prb * self.load_slopes)[self.opt], minlength=len(self.hardware))
                nonwork = states > 0
                hw_rate[nonwork] = self.fixed[np.flatnonzero(nonwork), states[nonwork] - 1]
                hw_rate[~battery[self.hp]] = 0
                rates = self.static + np.bincount(self.hp, weights=hw_rate, minlength=len(self.powers))
                if on_snapshot is not None:
                # 传入副本，避免绘图或导出回调改写回放数据。
                    snapshot=dict(row=timeline[-1], remaining=remaining.copy(),
                        rates=np.where(battery,rates,0.0), states=states.copy(),
                        hardware_rates=hw_rate.copy(), active=active.copy(),
                        traffic=cell_traffic.copy(), coverage=grid_good.copy(),
                        grid_traffic=q.sum(axis=1), grid_suspended=pool.copy(),
                        cumulative_dropped_gb=dropped)
                    if include_grid_traffic:
                        snapshot['grid_cell_traffic']=q.copy()
                    on_snapshot(snapshot)
                if output_prefix:
                    coverage_writer.writerow([t] + grid_good.astype(int).tolist())
                    energy_writer.writerows([t, p, f'{remaining[i]:.15g}', f'{rates[i] if battery[i] else 0:.15g}', int(working[i]), int(battery[i])] for i, p in enumerate(self.powers))
                if reason or t == horizon_minutes:
                    break
                for i, p in enumerate(self.powers):
                    if p not in depletion and battery[i] and rates[i] > 1e-12 and rates[i] / 60 >= remaining[i] - 1e-12:
                        depletion[p] = t + 60 * remaining[i] / rates[i]
                remaining = np.maximum(0, remaining - rates / 60)
        finally:
            for f in handles: f.close()
        result = SimulationResult(SimulationConfig(horizon_hours=horizon_minutes / 60), s, tuple(timeline),
            timeline[-1].time_h, depletion, ('Independent NumPy recursive minute replay',))
        stats = {'elapsed_seconds': time.perf_counter() - started, 'max_flow_error': max_error,
                 'cumulative_dropped_gb': dropped}
        if track_peak_prb:
            stats['peak_raw_prb_percent'] = peak_raw_prb if peak_raw_prb != -math.inf else 0.
        return result, stats


def compare_replays(reference: SimulationResult, independent: SimulationResult) -> dict:
    if len(reference.timeline) != len(independent.timeline):
        raise AssertionError('Replay endpoints differ')
    max_traffic = max_energy = max_depletion = 0.0
    exact_fields = ('time_min', 'good_grids', 'total_grids', 'working_powers', 'depleted_powers', 'alive', 'failure_reason')
    for a, b in zip(reference.timeline, independent.timeline):
        if any(getattr(a, key) != getattr(b, key) for key in exact_fields):
            raise AssertionError(f'Replay discrete state differs at {a.time_min}')
        max_traffic = max(max_traffic, abs(a.total_current_traffic - b.total_current_traffic), abs(a.suspended_traffic - b.suspended_traffic))
        max_energy = max(max_energy, abs(a.min_remaining_kwh - b.min_remaining_kwh))
    if set(reference.power_depletion_min) != set(independent.power_depletion_min):
        raise AssertionError('Replay depleted powers differ')
    for p, t in reference.power_depletion_min.items():
        max_depletion = max(max_depletion, abs(t - independent.power_depletion_min[p]))
    if max(max_traffic, max_energy, max_depletion) > 1e-8:
        raise AssertionError('Replay numeric mismatch')
    return {'identical_discrete_trajectory': True, 'max_traffic_difference': max_traffic,
        'max_min_energy_difference': max_energy, 'max_depletion_minute_difference': max_depletion}
