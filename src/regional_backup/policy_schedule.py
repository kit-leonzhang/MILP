"""在既有设备状态矩阵中只替换受影响的 RRU 列，生成修复候选。"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, OrderedDict

import numpy as np

from backup_optimizer.model_engine import Schedule, WORK


STATE_CODES = {'work': 0, 'sleep_poweroff': 1, 'sleep_extreme': 2,
               'sleep_deep': 3, 'carrier_shutdown': 4}
STATE_NAMES = tuple(STATE_CODES)


class IndexedSchedule:
    """供评估器使用的完整事件矩阵，行对应分钟，列对应 RRU。"""

    def __init__(self, minutes, states, hardware_names, positions, validator=None):
        self.minutes = tuple(minutes)
        self.states = states
        self.states.setflags(write=False)
        self.hardware_names = hardware_names
        self._positions = positions
        self._validator = validator

    def state_at(self, minute, hardware):
        boundary = bisect_right(self.minutes, minute) - 1
        radio = self._positions.get(hardware)
        if boundary < 0 or radio is None:
            return WORK
        return STATE_NAMES[self.states[boundary, radio]]

    def snapshots(self):
        return {minute: dict(zip(self.hardware_names, (STATE_NAMES[code] for code in states)))
                for minute, states in zip(self.minutes, self.states)}

    def materialize(self):
        return Schedule(self.snapshots())


class PolicyComposer:
    """预处理共同的调度，再覆盖有改动的设备组。"""

    def __init__(self, policies, hardware_names, *, validator=None):
        self.policies = policies
        self.hardware_names = tuple(hardware_names)
        self._positions = {name: index for index, name in enumerate(self.hardware_names)}
        self._columns = tuple(np.array([self._positions[name] for name in policy.hardware], dtype=np.intp)
                              for policy in policies)
        self._encoded = OrderedDict()
        self._layouts = OrderedDict()
        self._time_counts = Counter(minute for policy in policies for minute, _ in policy.boundaries)
        self._minutes = np.array(sorted(self._time_counts), dtype=np.int64)
        self._states = np.zeros((len(self._minutes), len(self.hardware_names)), dtype=np.int8)
        for group, policy in enumerate(policies):
            self._apply(group, policy, self._minutes, self._states)
        self._validator = validator if (validator is not None
                                        and validator.hardware_names == self.hardware_names
                                        and validator.matches_group_policies(policies)) else None
        self._invalid_groups = frozenset()
        if self._validator is not None:
            self._invalid_groups = frozenset(group for group, policy in enumerate(policies)
                                             if not self._group_is_valid(group, policy))

    def _encode(self, policy):
        encoded = self._encoded.get(policy)
        if encoded is None:
            minutes, states = zip(*sorted(policy.boundaries, key=lambda entry: entry[0]))
            if minutes[0] != 0 or any(m < 0 or int(m) != m for m in minutes):
                raise ValueError('Group policy requires an initial state and nonnegative integer boundaries')
            try:
                values = np.array([tuple(STATE_CODES[state] for state in row) for row in states], dtype=np.int8)
            except KeyError as error:
                raise ValueError(f'Unknown equipment state: {error}') from error
            encoded = np.array(minutes, dtype=np.int64), values
            self._encoded[policy] = encoded
            if len(self._encoded) > 2048:
                self._encoded.popitem(last=False)
        return encoded

    def _apply(self, group, policy, minutes, states):
        times, values = self._encode(policy)
        if len(times) == 1:
            states[:, self._columns[group]] = values[0]
        else:
            active = np.searchsorted(times, minutes, side='right') - 1
            states[:, self._columns[group]] = values[active]

    def _group_is_valid(self, group, policy):
        original = self.policies[group]
        if policy.name != original.name or policy.hardware != original.hardware:
            return False
        _, states = self._encode(policy)
        return self._validator.check_group_policy(policy, self._columns[group], states)

    def _layout(self, edits):
        """候选只要指令时刻相同，就可复用事件索引，设备模式可以不同。"""
        key = tuple((group, tuple(minute for minute, _ in policy.boundaries))
                    for group, policy in edits.items())
        cached = self._layouts.get(key)
        if cached is not None:
            return cached
        time_counts = self._time_counts.copy()
        for group, boundaries in key:
            time_counts.subtract(minute for minute, _ in self.policies[group].boundaries)
            time_counts.update(boundaries)
        minutes = tuple(sorted(minute for minute, count in time_counts.items() if count > 0))
        times = np.asarray(minutes, dtype=np.int64)
        inherited = np.searchsorted(self._minutes, times, side='right') - 1
        cached = minutes, times, inherited
        self._layouts[key] = cached
        if len(self._layouts) > 1024:
            self._layouts.popitem(last=False)
        return cached

    def compose(self, edits):
        minutes, times, inherited = self._layout(edits)
        states = self._states[inherited]
        for group, policy in edits.items():
            self._apply(group, policy, times, states)
        validator = None
        if (self._validator is not None and self._invalid_groups.issubset(edits)
                and all(self._group_is_valid(group, policy) for group, policy in edits.items())):
            validator = self._validator
        return IndexedSchedule(minutes, states, self.hardware_names, self._positions, validator)
