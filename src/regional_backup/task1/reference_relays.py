"""从归档调度复现 Task 1 原实例的末段接班搜索。"""
from __future__ import annotations

from collections import defaultdict
from itertools import product
import math
from time import perf_counter

import numpy as np

from ..policy_schedule import STATE_CODES, IndexedSchedule
from ..verification import verify_continuous_depletion


WORK = STATE_CODES["work"]
CARRIER_SHUTDOWN = STATE_CODES["carrier_shutdown"]

# 以下设备和试探时刻来自归档实例，顺序和原接班搜索一致。
RELAY_MINUTES = (
    (400, 404, 406, 408, 412, 414, 418, 422, 435, 460, 0),  # AP9 向 AP4 交接
    (406, 409, 412, 414, 416),  # BM9 唤醒
    (406, 413, 414, 405),  # AA6 唤醒
    (520, 521, 522, 523, 524),  # BE3 唤醒
    (0, 1, 2, 3, 4),  # AM1 临时工作时长
)
REPLANNED_RRUS = (
    "BM9_1", "AA6_1", "AP4_1", "BE3_1", "AR7_1", "AD6_1", "AE1_1", "BC2_1", "AM1_1",
)
HELPER_BY_OUTAGE = {
    "BM": "AR7_1", "AO": "AD6_1", "BE": "AE1_1", "AP": "BC2_1", "AR": "AM1_1",
}


def _incremental_commands(evaluator, schedule):
    """抽出初始状态和后续发生变化的 RRU 指令。"""
    snapshots = evaluator.boundary_validator.normalize(schedule)
    initial = snapshots[0]
    previous = initial
    commands = {}
    for minute, states in snapshots.items():
        if minute:
            for radio in np.flatnonzero(states != previous):
                commands[minute, int(radio)] = int(states[radio])
        previous = states
    return initial, commands


def _schedule_from_commands(initial, commands, names, positions):
    """把增量指令展开为完整快照。同刻动作一起生效，未改动的状态沿用。"""
    by_minute = defaultdict(list)
    for (minute, radio), state in commands.items():
        by_minute[minute].append((radio, state))
    minutes = (0, *sorted(by_minute))
    matrix = np.empty((len(minutes), len(names)), dtype=np.int8)
    matrix[0] = initial
    for row, minute in enumerate(minutes[1:], start=1):
        matrix[row] = matrix[row - 1]
        for radio, state in by_minute[minute]:
            matrix[row, radio] = state
    return IndexedSchedule(minutes, matrix, names, positions)


def optimize_reference_relays(evaluator, seed, seconds):
    """在归档调度附近试探接班时刻，保留连续回放最好的候选。

    返回调度、回放结果和搜索统计。达到时限可以提前停止遍历。
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("The relay search budget must be finite and nonnegative")
    names = evaluator.hardware_names
    positions = {name: index for index, name in enumerate(names)}
    required = set(REPLANNED_RRUS) | {"AP9_1"}
    missing = required.difference(positions)
    if missing:
        raise ValueError(f"The Task 1 reference relay search requires {', '.join(sorted(missing))}")
    initial, original_commands = _incremental_commands(evaluator, seed)
    selected = {positions[name] for name in REPLANNED_RRUS}
    fixed_commands = {key: state for key, state in original_commands.items() if key[1] not in selected}

    original_check = verify_continuous_depletion(evaluator, seed)
    best_schedule, best_check = seed, original_check
    reference_duration = original_check["first_failure_minute"]
    best_duration = evaluator.horizon_minutes if reference_duration is None else reference_duration
    started = perf_counter()
    deadline = started + seconds
    cache = {}
    invalid = 0
    improvements = []

    def replay(commands):
        nonlocal best_schedule, best_check, best_duration, invalid
        signature = tuple(sorted(commands.items()))
        if signature in cache:
            return cache[signature]
        candidate = _schedule_from_commands(initial, commands, names, positions)
        try:
            check = verify_continuous_depletion(evaluator, candidate)
        except ValueError:
            invalid += 1
            cache[signature] = (-1.0, ())
            return cache[signature]
        failure = check["first_failure_minute"]
        duration = evaluator.horizon_minutes if failure is None else failure
        cache[signature] = (duration, check["depleted_sources_at_failure"])
        if duration > best_duration + 1e-8:
            best_schedule, best_check, best_duration = candidate, check, duration
            improvements.append({"first_failure_minute": failure, "trial": len(cache)})
        return cache[signature]

    for ap_switch, bm_wake, aa_wake, be_wake, am_pulse in product(*RELAY_MINUTES):
        if perf_counter() >= deadline:
            break
        commands = fixed_commands.copy()
        commands[bm_wake, positions["BM9_1"]] = WORK
        commands[aa_wake, positions["AA6_1"]] = WORK
        if ap_switch:
            commands[350, positions["AP9_1"]] = WORK
            commands[ap_switch, positions["AP9_1"]] = CARRIER_SHUTDOWN
            commands[ap_switch, positions["AP4_1"]] = WORK
        else:
            commands[350, positions["AP4_1"]] = WORK
        # 沿用第 581 分钟的 AP8 唤醒，届时由 AP4 交班。
        commands[581, positions["AP4_1"]] = CARRIER_SHUTDOWN
        commands[be_wake, positions["BE3_1"]] = WORK
        commands[502 + am_pulse, positions["AD6_1"]] = WORK
        commands[be_wake, positions["AD6_1"]] = CARRIER_SHUTDOWN
        if am_pulse:
            commands[502, positions["AM1_1"]] = WORK
            commands[502 + am_pulse, positions["AM1_1"]] = CARRIER_SHUTDOWN

        # 以当前首个失效时刻为期限，尝试在掉电前的整数分钟唤醒指定替补。
        activated_helpers = set()
        for _ in range(5):
            duration, outages = replay(commands)
            helper = next((HELPER_BY_OUTAGE[site] for site in outages
                           if site in HELPER_BY_OUTAGE and HELPER_BY_OUTAGE[site] not in activated_helpers), None)
            if duration < 540 or helper is None:
                break
            updated = commands.copy()
            updated[math.floor(duration), positions[helper]] = WORK
            updated_duration, _ = replay(updated)
            if updated_duration <= duration + 1e-8:
                break
            commands = updated
            activated_helpers.add(helper)

    stats = {
        "method": "reference_case_terminal_relay_sweep",
        "reference_minutes": reference_duration,
        "trials": len(cache),
        "invalid": invalid,
        "improvements": improvements,
        "wall_seconds": perf_counter() - started,
    }
    return best_schedule, best_check, stats
