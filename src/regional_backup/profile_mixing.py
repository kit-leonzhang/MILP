"""选择各阶段的深休眠状态，并分配不同载波模式的整数时长。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule

from .cold_milp import ModelRows
from .evaluation import BATTERY_EPSILON_KWH
from .profile_dispatch import _phases
from .profile_quick import _flexible_source_cases
from .retention_cases import enumerate_retention_cases
from .search import SearchResult
from .validation import STATE_NAMES


@dataclass(frozen=True)
class MixedPhaseColumns:
    dwell: np.ndarray
    first: np.ndarray
    last: np.ndarray
    signature: np.ndarray
    signature_states: np.ndarray
    work_states: np.ndarray


def _columns(phases):
    cursor = 0
    layers = []
    for phase in phases:
        states = np.stack([profile.states for profile in phase.profiles])
        deep = np.where((states > 0) & (states < 4), states, 0)
        signatures, grouping = np.unique(deep, axis=0, return_inverse=True)
        count = len(states)
        dwell = np.arange(cursor, cursor + count, dtype=np.int32)
        first, last = dwell + count, dwell + 2 * count
        cursor += 3 * count
        signature = np.arange(cursor, cursor + len(signatures), dtype=np.int32)
        cursor += len(signatures)
        layers.append((MixedPhaseColumns(dwell, first, last, signature, signatures, states),
                       grouping))
    return layers, cursor


def _phase_rows(rows, phase, layout, grouping):
    size = phase.duration_limit
    profile_count = len(layout.dwell)
    rows.add(layout.dwell, np.ones(profile_count), lower=1., upper=size)
    rows.add(layout.signature, np.ones(len(layout.signature)), lower=1., upper=1.)
    rows.add(layout.first, np.ones(profile_count), lower=1., upper=1.)
    rows.add(layout.last, np.ones(profile_count), lower=1., upper=1.)
    for index, column in enumerate(layout.signature):
        shared = layout.dwell[grouping == index]
        rows.add([column, *shared], [-float(size), *np.ones(len(shared))], upper=0.)
    for index, (dwell, first, last) in enumerate(zip(layout.dwell, layout.first, layout.last)):
        rows.add((dwell, first), (1., -1.), lower=0.)
        rows.add((dwell, last), (1., -1.), lower=0.)
        # 如果阶段首尾是同一状态，且中间插入其他状态，首尾状态合计至少占两分钟。
        shared = layout.dwell[(grouping == grouping[index]) & (layout.dwell != dwell)]
        if shared.size:
            rows.add([*shared, dwell, first, last], [*np.ones(len(shared)), -float(size),
                                                     float(size), float(size)], upper=float(size))


def _transition_rows(rows, layers):
    initial = layers[0][0]
    for before, after in zip(layers, layers[1:]):
        before, after = before[0], after[0]
        a = before.signature_states
        b = after.signature_states
        for radio in range(a.shape[1]):
            deep_now = a[:, radio] > 0
            deep_next = b[:, radio] > 0
            if not deep_now.any() and not deep_next.any():
                continue
            first = initial.signature[initial.signature_states[:, radio] > 0]
            left = before.signature[deep_now]
            right = after.signature[deep_next]
            indices, inverse = np.unique(np.r_[right, first, left], return_inverse=True)
            coefficients = np.bincount(inverse, weights=np.r_[np.ones(len(right) + len(first)),
                                                                -np.ones(len(left))])
            rows.add(indices, coefficients, lower=0., upper=1.)
            # 阶段首尾的配置通过 WORK 衔接。阶段内各配置的深休眠状态保持一致。
            first_carrier = after.first[after.work_states[:, radio] == 4]
            last_carrier = before.last[before.work_states[:, radio] == 4]
            if left.size and first_carrier.size:
                rows.add(np.r_[left, first_carrier], np.ones(len(left) + len(first_carrier)), upper=1.)
            if right.size and last_carrier.size:
                rows.add(np.r_[right, last_carrier], np.ones(len(right) + len(last_carrier)), upper=1.)
            for mode in np.unique(a[deep_now, radio]):
                old_mode = before.signature[a[:, radio] == mode]
                other_mode = after.signature[deep_next & (b[:, radio] != mode)]
                if other_mode.size:
                    rows.add(np.r_[old_mode, other_mode], np.ones(len(old_mode) + len(other_mode)), upper=1.)


def _model(evaluator, phases, target, strict):
    layers, size = _columns(phases)
    rows = ModelRows()
    upper = np.ones(size)
    objective = np.zeros(size)
    all_time = np.concatenate([layer.dwell for layer, _ in layers])
    rows.add(all_time, np.ones(len(all_time)), lower=target + 1, upper=evaluator.horizon_minutes + 1)
    for phase, (layout, grouping) in zip(phases, layers):
        upper[layout.dwell] = phase.duration_limit
        objective[layout.dwell] = -1.
        _phase_rows(rows, phase, layout, grouping)

    powered = np.stack([phase.powered for phase in phases])
    rates = tuple(np.stack([profile.rates for profile in phase.profiles]) / 60. for phase in phases)
    for source, charge in enumerate(evaluator.arrays.initial_energy_kwh):
        alive = np.flatnonzero(powered[:, source])
        if not alive.size:
            continue
        last = int(alive[-1])
        time_columns = np.concatenate([layers[index][0].dwell for index in alive])
        power = np.concatenate([rates[index][:, source] for index in alive])
        end_columns = layers[last][0].last
        energy = charge - BATTERY_EPSILON_KWH
        rows.add(np.r_[time_columns, end_columns], np.r_[power, -rates[last][:, source]], upper=energy)
        if strict and last < len(phases) - 1:
            rows.add(time_columns, power, lower=energy)
    _transition_rows(rows, layers)
    return rows, upper, objective, layers


def _mix_schedule(evaluator, phases, layers, values):
    commands = {}
    previous = None
    minute = 0
    used = []
    for phase, (layout, _) in zip(phases, layers):
        dwell = np.rint(values[layout.dwell]).astype(int)
        first = int(np.argmax(values[layout.first]))
        last = int(np.argmax(values[layout.last]))
        other = [(index, int(time)) for index, time in enumerate(dwell)
                 if time > 0 and index not in (first, last)]
        if first != last:
            order = [(first, int(dwell[first])), *other, (last, int(dwell[last]))]
        elif other:
            order = [(first, 1), *other, (last, int(dwell[last]) - 1)]
        else:
            order = [(first, int(dwell[first]))]
        used.append(len(order))
        for profile, duration in order:
            if duration <= 0:
                raise ValueError('Chosen phase boundary has no integer dwell')
            states = phase.profiles[profile].states
            if previous is None or not np.array_equal(previous, states):
                commands[minute] = {name: STATE_NAMES[mode] for name, mode in zip(evaluator.hardware_names,
                                                                               states) if mode}
            minute += duration
            previous = states
    return Schedule(commands), used, minute - 1


def _solve_mix(highspy, evaluator, phases, target, deadline, *, strict):
    rows, upper, objective, layers = _model(evaluator, phases, target, strict)
    info = dict(strict_outages=strict, variables=len(upper), rows=len(rows.starts),
                phases=len(phases), profiles=sum(len(phase.profiles) for phase in phases),
                signatures=sum(len(layout.signature) for layout, _ in layers))
    remained = deadline - perf_counter()
    if remained <= 0.:
        return None, {**info, 'status': 'model_build_budget'}
    solver = highspy.Highs()
    solver.setOptionValue('output_flag', False)
    solver.setOptionValue('threads', 1)
    solver.setOptionValue('mip_max_improving_sols', 1)
    indices = np.arange(len(upper), dtype=np.int32)
    solver.addVars(len(upper), np.zeros(len(upper)), upper)
    solver.changeColsCost(len(upper), indices, objective)
    solver.changeColsIntegrality(len(upper), indices, np.ones(len(upper), dtype=np.uint8))
    rows.write(solver)
    started = perf_counter()
    solver.setOptionValue('time_limit', max(0., deadline - started))
    solver.run()
    solution = solver.getSolution()
    info.update(status=solver.modelStatusToString(solver.getModelStatus()),
                solve_seconds=perf_counter() - started)
    if not solution.value_valid:
        return None, info
    proposal, mixture, horizon = _mix_schedule(evaluator, phases, layers, np.asarray(solution.col_value))
    info.update(proposed_minute=horizon, phases_with_mixing=sum(count > 1 for count in mixture))
    return proposal, info


def repair_mixed_profiles(evaluator, schedule, *, seconds=95., case_count=5, width=33):
    """选择休眠时段，并允许在这些时段之外多次切换载波模式。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if any(type(value) is not int or value < 1 for value in (case_count, width)):
        raise ValueError('Positive case and profile counts are required')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(attempts=[], improvements=[])
    if not seconds or initial.first_failure_minute is None or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})

    frames = evaluator.diagnostic_frames(schedule)
    late = _flexible_source_cases(evaluator, frames, started + min(.7, .10 * seconds))
    earlier, catalog = enumerate_retention_cases(evaluator, frames, started + min(3., .15 * seconds),
                                                width=4, limit=case_count)
    stats['retention_catalog'] = catalog
    cases = tuple(dict.fromkeys((*late[:3], *earlier, *late)))[:case_count]
    use_bulk = getattr(evaluator.flow, '_batch_kernel', None) is not None
    for index, retained in enumerate(cases):
        now = perf_counter()
        if now >= deadline:
            break
        stop = now + (deadline - now) / (len(cases) - index)
        phases = _phases(evaluator, frames, retained, width, now + .22 * (stop - now), True,
                         bulk=use_bulk, bank_workers=4 if use_bulk else 1)
        record = dict(sources=[evaluator.source_names[s] for s in retained], tries=[],
                      profile_seconds=perf_counter() - now)
        stats['attempts'].append(record)
        if not phases:
            continue
        for attempt, strict in enumerate((True, False)):
            step = perf_counter()
            if stop - step < .4:
                break
            boundary = step + (.55 if attempt == 0 else 1.) * (stop - step)
            proposed, info = _solve_mix(highspy, evaluator, phases, best.last_feasible_minute + 1,
                                        boundary, strict=strict)
            record['tries'].append(info)
            if proposed is None:
                continue
            try:
                verified = evaluator.evaluate(proposed)
            except ValueError as error:
                info['replay_error'] = str(error)
                continue
            info['replay_minute'] = verified.last_feasible_minute
            if verified.last_feasible_minute > best.last_feasible_minute:
                plan, best = proposed, verified
                stats['improvements'].append(dict(through_minute=best.last_feasible_minute,
                                                  retained=record['sources']))
                break
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
