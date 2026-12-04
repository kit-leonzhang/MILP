"""固定一条 RRU 状态和电池耗尽序列，用 MILP 调整各段时长。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule

from .cold_milp import ModelRows
from .evaluation import BATTERY_EPSILON_KWH, FrozenFlowEvaluator
from .search import SearchResult


@dataclass(frozen=True)
class EventSequence:
    minutes: tuple[int, ...]
    powered: np.ndarray
    draw_kw: np.ndarray


def event_sequence(evaluator: FrozenFlowEvaluator, schedule: Schedule) -> EventSequence:
    """保留可行区间内的指令和耗尽事件，每段内的功率恒定。"""
    command_minutes = set(schedule.snapshots())
    selected = []
    previous_powered = None
    for frame in evaluator.diagnostic_frames(schedule):
        if not frame['row'].alive:
            break
        minute = frame['row'].time_min
        powered = frame['remaining'] > BATTERY_EPSILON_KWH
        if previous_powered is None or minute in command_minutes or np.any(powered != previous_powered):
            selected.append((minute, powered, frame['rates']))
        previous_powered = powered
    if not selected:
        raise ValueError('Event retiming requires a feasible minute-zero configuration')
    minutes, powered, draw_kw = zip(*selected)
    return EventSequence(minutes, np.stack(powered), np.stack(draw_kw))


def _timing_model(evaluator, sequence):
    # 用 kW·分钟表示电量，在边界处略微放宽约束。候选时刻仍需经过精确回放。
    cutoff = 60 * (evaluator.arrays.initial_energy_kwh - BATTERY_EPSILON_KWH)
    margin = 1e-6
    count = len(sequence.minutes)
    rows = ModelRows()
    rows.add(np.arange(count), np.ones(count), upper=evaluator.horizon_minutes + 1)
    for source, energy in enumerate(cutoff):
        live_intervals = np.flatnonzero(sequence.powered[:, source])
        if not live_intervals.size:
            continue
        last = int(live_intervals[-1])
        minutes = np.arange(last + 1)
        draw = sequence.draw_kw[minutes, source]
        # 最后一段有电区间的最后一个整分钟检查点，距该段起点 d[last]−1 分钟。
        rows.add(minutes, draw, upper=energy + draw[-1] + margin)
        if last + 1 < count:
            # 在下个已观测边界耗尽。功耗非负，因此之前的有电检查点也能满足预算。
            rows.add(minutes, draw, lower=energy - margin)
    return rows


def retime_events(evaluator: FrozenFlowEvaluator, schedule: Schedule, *, seconds=3.) -> SearchResult:
    """联立调整全部事件边界，再回放调整后的指令。"""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Retiming seconds must be finite and nonnegative')
    started = perf_counter()
    deadline = started + seconds
    initial = evaluator.evaluate(schedule)
    best, best_schedule = initial, schedule
    stats = dict(status='skipped', interval_count=0, solver_seconds=0., improvements=[])
    if seconds and initial.first_failure_minute and initial.last_feasible_minute >= 0:
        try:
            import highspy
        except ImportError:
            stats['status'] = 'HiGHS unavailable'
        else:
            sequence = event_sequence(evaluator, schedule)
            count = len(sequence.minutes)
            stats['interval_count'] = count
            rows = _timing_model(evaluator, sequence)
            solver = highspy.Highs()
            solver.setOptionValue('output_flag', False)
            solver.setOptionValue('threads', 1)
            solver.addVars(count, np.ones(count), np.full(count, evaluator.horizon_minutes + 1.))
            columns = np.arange(count, dtype=np.int32)
            solver.changeColsIntegrality(count, columns, np.ones(count, dtype=np.uint8))
            solver.changeColsCost(count, columns, -np.ones(count))
            rows.write(solver)
            remaining = deadline - perf_counter()
            if remaining > 0:
                solver.setOptionValue('time_limit', remaining)
                solve_started = perf_counter()
                solver.run()
                stats['solver_seconds'] = perf_counter() - solve_started
                stats['status'] = solver.modelStatusToString(solver.getModelStatus())
                solution = solver.getSolution()
                if solution.value_valid:
                    durations = np.rint(solution.col_value).astype(int)
                    new_minutes = np.cumsum(durations) - durations
                    times = dict(zip(sequence.minutes, map(int, new_minutes)))
                    proposal = Schedule({times[t]: states for t, states in schedule.snapshots().items()
                                         if t in times})
                    replay = evaluator.evaluate(proposal)
                    stats.update(model_minute=int(durations.sum()) - 1,
                                 replay_minute=replay.last_feasible_minute)
                    if replay.last_feasible_minute > best.last_feasible_minute:
                        best, best_schedule = replay, proposal
                        stats['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                                          event_minutes=times))
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(best_schedule, initial, best, stats)
