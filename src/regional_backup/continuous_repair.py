"""修复实际掉电与下一次计划唤醒之间的短暂服务缺口。"""
from __future__ import annotations

from bisect import bisect_right
import math

import numpy as np

from .policy_schedule import IndexedSchedule
from .verification import verify_continuous_depletion


def continuous_score(report, horizon):
    failure = report['first_failure_minute']
    return (report['last_feasible_integer_minute'], horizon if failure is None else failure)


def _wake_blocks(evaluator, previous, current):
    """按组处理深睡唤醒，载波关断后的唤醒仍可逐 RRU 生成。"""
    wakes = set(np.flatnonzero((previous != 0) & (current == 0)).tolist())
    positions = {name: i for i, name in enumerate(evaluator.hardware_names)}
    blocks = []
    for members in evaluator.scenario.group_to_hardware.values():
        group = sorted(positions[name] for name in members)
        sleeping = any(1 <= previous[i] <= 3 for i in group)
        changed = tuple(i for i in group if i in wakes)
        if sleeping and changed:
            blocks.append(changed)
        elif changed:
            blocks.extend((i,) for i in changed)
    return blocks


def _advance_wake(evaluator, events, old_minute, new_minute, radios):
    times = sorted(set(events) | {new_minute})
    original_times = list(events)
    previous = bisect_right(original_times, old_minute - 1) - 1
    radios = list(radios)
    previous_states = events[original_times[previous]][radios]
    states = []
    for minute in times:
        row = events[original_times[bisect_right(original_times, minute) - 1]].copy()
        if new_minute <= minute < old_minute:
            if np.any(row[radios] != previous_states):
                return None
            row[radios] = 0
        states.append(row)
    names = evaluator.hardware_names
    return IndexedSchedule(times, np.stack(states), names, {name: i for i, name in enumerate(names)})


def repair_continuous_handoffs(evaluator, schedule, *, max_advance_minutes=2):
    """试探提前已有唤醒。仅保留连续回放确认能延长可行时长的改动。"""
    report = verify_continuous_depletion(evaluator, schedule)
    moves = []
    while report['depleted_sources_at_failure']:
        failure = report['first_failure_minute']
        safe_minute = math.floor(failure)
        if failure == safe_minute:
            safe_minute -= 1
        if safe_minute < 0:
            break

        events = evaluator.boundary_validator.normalize(schedule)
        candidates = []
        previous = events[0]
        for minute, states in events.items():
            if safe_minute < minute <= safe_minute + max_advance_minutes:
                blocks = _wake_blocks(evaluator, previous, states)
                if len(blocks) > 1:
                    candidates.append((minute, tuple(i for block in blocks for i in block)))
                candidates.extend((minute, block) for block in blocks)
            previous = states

        best = None
        best_score = continuous_score(report, evaluator.horizon_minutes)
        for minute, radios in candidates:
            proposal = _advance_wake(evaluator, events, minute, safe_minute, radios)
            if proposal is None:
                continue
            try:
                checked = verify_continuous_depletion(evaluator, proposal)
            except ValueError:
                # 前移指令可能删掉设备规则要求的工作段，交给合法性校验。
                continue
            score = continuous_score(checked, evaluator.horizon_minutes)
            if score > best_score:
                best_score = score
                best = proposal, checked, minute, radios
        if best is None:
            break

        schedule, report, minute, radios = best
        moves.append({
            'previous_failure_minute': failure,
            'from_minute': minute,
            'to_minute': safe_minute,
            'hardware': [evaluator.hardware_names[i] for i in radios],
        })
    return schedule, report, moves

