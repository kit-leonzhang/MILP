"""在可行前缀结束时重新配置尚有电的设备，尝试继续服务。"""
from __future__ import annotations

from time import perf_counter
import math

import numpy as np

from backup_optimizer.model_engine import Schedule

from .evaluation import BATTERY_EPSILON_KWH
from .profile_dispatch import _groups
from .search import SearchResult
from .terminal_capacity import capacity_closure
from .validation import STATE_NAMES


def _allowed_target_states(evaluator, groups, frames, powered, possible):
    data = evaluator.arrays
    expected = frames[-1]['states']
    states = expected.copy()
    may_receive = np.isin(evaluator.hardware_names, possible)
    hardware_live = powered[data.hardware_source]
    additions = []
    for group in groups:
        indices = group.members
        live_members = indices[hardware_live[indices]]
        if not live_members.size:
            continue
        if may_receive[live_members].all():
            if np.any(expected[indices] != 0):
                additions.append(group)
                states[indices] = 0
            continue
        if np.all(expected[live_members] != 0):
            continue
        if 4 in group.off_modes and np.all((expected[indices] == 0) | (expected[indices] == 4)):
            states[indices] = 4
        else:
            # 当前在工作的组，只有此前没用过一次组休眠，才能在末段再进入休眠。
            deep_used = any(np.any((0 < row['states'][indices]) & (row['states'][indices] < 4))
                            for row in frames[:-1])
            common = next((mode for mode in group.off_modes if mode < 4), None)
            if deep_used or common is None or np.any(expected[indices] != 0):
                return None, ()
            states[indices] = common
    return states, tuple(additions)


def _wake_neighbors(evaluator, states, additions, frames, original, powered, deadline):
    remains = frames[-1]['remaining']
    baseline_rates = np.maximum(1e-8, remains) * 60.

    def score(profile):
        used = profile.rates_kw / baseline_rates
        return (float(np.max(used, initial=0.)), float((used * used).sum()),
                profile.peak_prb_percent)

    current = states
    present = list(additions)
    while present and perf_counter() < deadline:
        best = None
        for index, group in enumerate(present):
            if perf_counter() >= deadline:
                break
            new = current.copy()
            new[group.members] = original[group.members]
            snapshot = evaluator._power_snapshot(new, powered)
            if snapshot.failure_reason:
                continue
            rating = score(snapshot)
            if best is None or rating < best[0]:
                best = rating, index, new
        if best is None:
            break
        _, index, current = best
        present.pop(index)
        yield current


def extend_at_failure(evaluator, schedule, *, seconds=.5, rounds=4):
    """只在已观测的首次失效分钟试用满足约束的配置。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if type(rounds) is not int or rounds < 1:
        raise ValueError('Round count must be a positive integer')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    records = []
    for _ in range(rounds):
        if (perf_counter() >= deadline or best.first_failure_minute is None
                or evaluator.scenario.prb_capacity_percent is None):
            break
        target = best.first_failure_minute
        frames = evaluator.diagnostic_frames(plan)
        remaining = frames[-1]['remaining']
        powered = remaining > BATTERY_EPSILON_KWH
        closure = capacity_closure(evaluator, powered, include_rounds=False)
        note = dict(minute=target, closure_reason=closure['reason'], trials=[])
        records.append(note)
        if closure['infeasible']:
            break
        groups = _groups(evaluator, frames)
        states, additions = _allowed_target_states(evaluator, groups, frames, powered,
                                                   closure['remaining_possible_rrus'])
        if states is None:
            break
        original = frames[-1]['states']
        if evaluator._power_snapshot(states, powered).failure_reason:
            break
        before = best.last_feasible_minute
        source_commands = {time: changes for time, changes in plan.snapshots().items() if time < target}

        def submit(proposed):
            commands = dict(source_commands)
            commands[target] = {name: STATE_NAMES[state] for name, state in
                                zip(evaluator.hardware_names, proposed) if state}
            candidate = Schedule(commands)
            try:
                checked = evaluator.evaluate(candidate)
            except ValueError as error:
                note['trials'].append(dict(rejected=str(error)))
                return None
            changed = [name for name, a, b in zip(evaluator.hardware_names, original, proposed) if a != b]
            note['trials'].append(dict(last_feasible_minute=checked.last_feasible_minute, changed=changed))
            return candidate, checked

        latest = submit(states)
        if latest is not None and latest[1].last_feasible_minute > best.last_feasible_minute:
            plan, best = latest
        for neighbor in _wake_neighbors(evaluator, states, additions, frames, original, powered, deadline):
            latest = submit(neighbor)
            if latest is not None and latest[1].last_feasible_minute > best.last_feasible_minute:
                plan, best = latest
        if best.last_feasible_minute == before:
            break
    return SearchResult(plan, initial, best, dict(rounds=records, elapsed_seconds=perf_counter() - started))
