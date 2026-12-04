"""读取和写入统一指令格式 time_min,hardware,state。"""
from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import replace
from pathlib import Path

from backup_optimizer.model_engine import GROUP_SLEEP_SINGLE_INTERVAL, Schedule, WORK, SLEEP_STATES
from .validation import STATE_CODES


def read_schedule(path: Path, scenario) -> Schedule:
    """读取增量指令，按时刻展开为完整快照，未变更设备沿用上一状态。"""
    actions = defaultdict(dict)
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'time_min', 'hardware', 'state'} <= set(reader.fieldnames or []):
            raise ValueError('Schedule columns must contain time_min,hardware,state')
        for row in reader:
            number = float(row['time_min'])
            if number < 0 or not number.is_integer():
                raise ValueError('Schedule times must be nonnegative integer minutes')
            minute = int(number)
            hardware, state = row['hardware'], row['state']
            if hardware not in scenario.hardware_specs or state not in STATE_CODES:
                raise ValueError(f'Unknown equipment/state: {hardware}, {state}')
            if hardware in actions[minute]:
                raise ValueError(f'Duplicate schedule action: {minute}, {hardware}')
            actions[minute][hardware] = state
    current = {hardware: WORK for hardware in scenario.hardware_specs}
    snapshots = {0: current.copy()}
    for minute, updates in sorted(actions.items()):
        current.update(updates)
        snapshots[minute] = current.copy()
    return Schedule(snapshots)


def write_schedule(path: Path, schedule, hardware_names):
    """将完整快照写入 CSV，一并保存可独立回放的初始状态。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_min', 'hardware', 'state'])
        for minute, snapshot in sorted(schedule.snapshots().items()):
            writer.writerows((minute, hardware, snapshot.get(hardware, WORK))
                             for hardware in hardware_names)


def scenario_for_verification(scenario, schedule):
    """为旧版校验接口提取调度已用的休眠方式。

    当前单段休眠规则直接按设备的能力表校验。旧接口要求为每台设备指定一种休眠方式。
    """
    if scenario.group_sleep_policy == GROUP_SLEEP_SINGLE_INTERVAL:
        return scenario
    selected = {}
    for snapshot in schedule.snapshots().values():
        for hardware, state in snapshot.items():
            if state in SLEEP_STATES:
                selected[hardware] = state
    return replace(scenario, hardware_specs={
        name: replace(spec, selected_sleep_state=selected.get(name, spec.selected_sleep_state))
        for name, spec in scenario.hardware_specs.items()})
