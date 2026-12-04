"""独立验证调度，提供逐分钟交叉检查和实际耗尽时刻回放。"""
from __future__ import annotations

import math

import numpy as np
from backup_optimizer.independent_replay import MatrixReplay, compare_replays
from backup_optimizer.model_engine import SimulationConfig, simulate
from .schedule_io import scenario_for_verification
from .validation import normalized_events


def verify_schedule(scenario, schedule, horizon_minutes, *, compare_scalar=True, include_frames=True,
                    compiled_scalar=False):
    """逐分钟回放，可用矩阵实现与标量实现交叉核对。"""
    normalized_events(scenario, schedule, sorted(scenario.hardware_specs))
    checked_scenario = scenario_for_verification(scenario, schedule)
    replay = MatrixReplay(checked_scenario)
    frames = []

    def collect(snapshot):
        snapshot['raw_prb_percent'] = replay.prb_slope * snapshot['traffic'] + replay.prb_intercept
        frames.append(snapshot)

    matrix, stats = replay.run(schedule, horizon_minutes, on_snapshot=collect if include_frames else None,
                               track_peak_prb=not include_frames)
    dual = None
    if compare_scalar:
        scalar_check = simulate
        if compiled_scalar:
            from .verification_scalar import simulate_indexed

            scalar_check = simulate_indexed
        scalar = scalar_check(checked_scenario, schedule,
                              SimulationConfig(horizon_hours=horizon_minutes / 60,
                                               rsrp_threshold=scenario.rsrp_threshold))
        dual = compare_replays(scalar, matrix)
    valid = [row for row in matrix.timeline if row.alive]
    failed = [row for row in matrix.timeline if not row.alive]
    if include_frames:
        online_peaks = (float(frame['raw_prb_percent'][frame['active']].max())
                        for frame in frames if frame['row'].alive and frame['active'].any())
        peak = max(online_peaks, default=0.)
    else:
        peak = stats.pop('peak_raw_prb_percent')
    summary = {
        'last_feasible_minute': valid[-1].time_min if valid else -1,
        'first_failure_minute': failed[0].time_min if failed else None,
        'failure_reason': matrix.timeline[-1].failure_reason,
        'peak_raw_prb_percent': peak,
        'minimum_good_grids': min((row.good_grids for row in valid), default=None),
        'minimum_working_sources': min((row.working_powers for row in valid), default=None),
        'independent_dual_replay': dual,
        'matrix_replay_stats': stats,
    }
    return {**summary, 'frames': frames}


def verify_continuous_depletion(evaluator, schedule, *, claimed_minute=None, on_event=None):
    """在每次整数分钟下达指令或电池实际耗尽时，核对服务条件。"""
    actions = iter(evaluator.boundary_validator.normalize(schedule).items())
    _, states = next(actions)
    next_action = next(actions, None)
    energy = evaluator.arrays.initial_energy_kwh.copy()
    alive = energy > 0.
    horizon = evaluator.horizon_minutes
    minute = 0.
    event_count = 0
    depleted_sources = []
    time_tolerance_minutes = 1e-9
    peak_feasible = 0.
    good_minimum = len(evaluator.scenario.optimization_grids)
    working_minimum = len(evaluator.source_names)
    hardware_sources = evaluator.arrays.hardware_source
    feasible_events = 0

    while True:
        snapshot = evaluator._power_snapshot(states, alive)
        event_count += 1
        if on_event is not None:
            on_event(dict(minute=minute, states=states.copy(), energy=energy.copy(), alive=alive.copy(),
                          snapshot=snapshot, depleted_sources=list(depleted_sources)))
        if snapshot.failure_reason:
            break
        feasible_events += 1
        if np.isfinite(snapshot.peak_prb_percent):
            peak_feasible = max(peak_feasible, snapshot.peak_prb_percent)
        profile = evaluator.flow.profile(snapshot.active_cells)
        good_minimum = min(good_minimum, int(np.count_nonzero(profile.covered_grids)))
        working = (states == 0) & alive[hardware_sources]
        working_minimum = min(working_minimum, int(np.unique(hardware_sources[working]).size))
        if minute >= horizon:
            break

        # 先找下一条指令和最早的电池耗尽，再按当前恒定功率扣电。
        depletion_times = np.full(len(energy), np.inf)
        draining = snapshot.draining
        depletion_times[draining] = minute + 60. * energy[draining] / snapshot.rates_kw[draining]
        action_minute = next_action[0] if next_action is not None else np.inf
        depletion_minute = float(depletion_times.min())
        if abs(depletion_minute - action_minute) <= time_tolerance_minutes:
            depletion_minute = action_minute
        stop = min(depletion_minute, action_minute, horizon)
        elapsed_hours = (stop - minute) / 60.
        energy = np.maximum(0., energy - snapshot.rates_kw * elapsed_hours)
        minute = float(stop)

        # 同刻的耗尽和指令合并处理，下一轮统一检查合并后的状态。
        newly_depleted = alive & (depletion_times <= minute + time_tolerance_minutes)
        alive[newly_depleted] = False
        energy[newly_depleted] = 0.
        depleted_sources = [evaluator.source_names[i] for i in np.flatnonzero(newly_depleted)]
        if next_action is not None and action_minute <= minute:
            states = next_action[1]
            next_action = next(actions, None)

    failure = minute if snapshot.failure_reason else None
    if failure is not None and abs(failure - round(failure)) <= time_tolerance_minutes:
        failure = float(round(failure))
    return {
        'first_failure_minute': failure,
        'failure_reason': snapshot.failure_reason,
        'last_feasible_integer_minute': horizon if failure is None else math.ceil(failure) - 1,
        'failing_raw_prb_percent': float(snapshot.peak_prb_percent)
        if failure is not None and np.isfinite(snapshot.peak_prb_percent) else None,
        'depleted_sources_at_failure': depleted_sources if failure is not None else [],
        'event_count': event_count,
        'peak_raw_prb_percent': float(peak_feasible),
        'minimum_good_grids': good_minimum if feasible_events else None,
        'minimum_working_sources': working_minimum if feasible_events else None,
        'checked_integer_claim': claimed_minute,
        'passes_integer_claim': (None if claimed_minute is None else
                                 0 <= claimed_minute <= horizon and (failure is None or failure > claimed_minute)),
    }

