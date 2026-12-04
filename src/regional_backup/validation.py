"""评估调度前，检查每个指令边界的设备模式和同组同步规则。

0 表示工作，1 表示断电休眠，2 表示极深休眠，3 表示深度休眠，4 表示载波关断。
同一组共享一段休眠，且组内模式一致。旧版只允许在开头或末尾休眠，
休眠与载波关断之间还要求先进入工作状态。
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from backup_optimizer.model_engine import GROUP_SLEEP_BOUNDARY, GROUP_SLEEP_SINGLE_INTERVAL

from .policy_schedule import IndexedSchedule, STATE_CODES, STATE_NAMES


def _validate_transitions(events, capabilities, groups, single_interval):
    """定位非法调度中第一个不满足规则的指令时刻。"""
    hardware_count = len(capabilities)
    starts_asleep = (events[0] >= 1) & (events[0] <= 3)
    used_sleep = np.zeros(hardware_count, dtype=bool)
    previous = np.zeros(hardware_count, dtype=np.int8)
    for minute, states in events.items():
        sleeping = (states >= 1) & (states <= 3)
        if not capabilities[np.arange(len(states)), states].all():
            raise ValueError(f"Unsupported equipment mode at minute {minute}")
        for members in groups:
            group_sleep = sleeping[members]
            if group_sleep.any() and (not group_sleep.all() or len(set(states[members])) != 1):
                raise ValueError(f"Unsynchronized group sleep at minute {minute}")
        previous_sleeping = (previous >= 1) & (previous <= 3)
        if np.any(previous_sleeping & sleeping & (previous != states)):
            raise ValueError(f"Sleep mode changes within an interval at minute {minute}")
        entering = sleeping & ~previous_sleeping
        if np.any(entering & used_sleep):
            raise ValueError(f"Second sleep interval at minute {minute}")
        used_sleep |= entering
        if not single_interval:
            if np.any(~starts_asleep & previous_sleeping & ~sleeping):
                raise ValueError(f"Wake after terminal sleep at minute {minute}")
            if np.any((previous_sleeping & (states == 4)) | ((previous == 4) & sleeping)):
                raise ValueError(f"Sleep/carrier transition lacks WORK at minute {minute}")
        previous = states


class BoundaryValidator:
    """预编译设备能力表，供同一场景的候选调度复用。"""

    def __init__(self, scenario, hardware_names):
        self.hardware_names = tuple(hardware_names)
        policy = getattr(scenario, 'group_sleep_policy', GROUP_SLEEP_BOUNDARY)
        self._single_interval = policy == GROUP_SLEEP_SINGLE_INTERVAL
        index = self._index = {name: i for i, name in enumerate(self.hardware_names)}
        self.known_hardware = set(index)
        self.indices = np.arange(len(index))
        self.capabilities = np.array([(1, *scenario.hardware_specs[name].energy_modes)
                                      for name in self.hardware_names], dtype=bool)
        self._group_members = {name: tuple(sorted(members)) for name, members in scenario.group_to_hardware.items()}
        self.groups = [np.array([index[name] for name in names], dtype=int)
                       for names in scenario.group_to_hardware.values() if len(names) > 1]
        self._snapshot_orders = OrderedDict()
        self._checked_group_policies = OrderedDict()

    def matches_group_policies(self, policies):
        return (len(policies) == len(self._group_members)
                and self._group_members == {policy.name: policy.hardware for policy in policies})

    def _valid_modes(self, states, deep, indices):
        before, after = states[:-1], states[1:]
        before_deep, after_deep = deep[:-1], deep[1:]
        if not self.capabilities[indices, states].all():
            return False
        changes_sleep_mode = before_deep & after_deep & (before != after)
        if np.any(changes_sleep_mode):
            return False
        if self._single_interval:
            entries = deep[0] + np.count_nonzero(~before_deep & after_deep, axis=0)
            return not np.any(entries > 1)
        changes_sleep = np.count_nonzero(before_deep != after_deep, axis=0)
        if np.any(changes_sleep > 1):
            return False
        sleep_to_carrier = before_deep & (after == 4)
        carrier_to_sleep = (before == 4) & after_deep
        return not np.any(sleep_to_carrier | carrier_to_sleep)

    def check_group_policy(self, policy, indices, states):
        """检查一组设备的轨迹，供复用这段轨迹的候选共享结果。"""
        cached = self._checked_group_policies.get(policy)
        if cached is not None:
            return cached
        deep = (states >= 1) & (states <= 3)
        if len(states) == 1:
            valid = self.capabilities[indices, states[0]].all()
        else:
            valid = self._valid_modes(states, deep, indices)
        if valid and len(indices) > 1:
            synchronized = (states == states[:, [0]]).all(axis=1)
            valid = not np.any(deep.any(axis=1) & ~synchronized)
        self._checked_group_policies[policy] = valid
        if len(self._checked_group_policies) > 4096:
            self._checked_group_policies.popitem(last=False)
        return valid

    def _encode_snapshot(self, snapshot):
        """将截面转为固定设备顺序的状态数组，相同截面复用编码。"""
        order = tuple(snapshot)
        entry = self._snapshot_orders.get(order)
        if entry is None:
            unknown = snapshot.keys() - self.known_hardware
            if unknown:
                raise ValueError(f"Unknown scheduled hardware: {sorted(unknown)}")
            positions = np.asarray([self._index[name] for name in order], dtype=np.intp)
            entry = positions, OrderedDict()
            self._snapshot_orders[order] = entry
            if len(self._snapshot_orders) > 4:
                self._snapshot_orders.popitem(last=False)
        positions, cache = entry
        values = tuple(snapshot.values())
        try:
            states = cache.get(values)
            if states is None:
                codes = np.fromiter(map(STATE_CODES.__getitem__, values), dtype=np.int8, count=len(values))
                states = np.zeros(len(self.hardware_names), dtype=np.int8)
                states[positions] = codes
                cache[values] = states
                if len(cache) > 1024:
                    cache.popitem(last=False)
        except (KeyError, TypeError):
            # 按固定设备顺序重新定位非法模式，便于给出具体错误。
            try:
                return np.array([STATE_CODES[snapshot.get(name, "work")]
                                 for name in self.hardware_names], dtype=np.int8)
            except KeyError as error:
                raise ValueError(f"Unknown equipment state: {error}") from error
        return states.copy()

    def normalize(self, schedule):
        if isinstance(schedule, IndexedSchedule) and schedule.hardware_names == self.hardware_names:
            states = schedule.states.copy()
            events = dict(zip(schedule.minutes, states))
            if schedule._validator is self:
                return events
        else:
            events = {}
            snapshots = {0: {}, **schedule.snapshots()}
            for minute, snapshot in sorted(snapshots.items()):
                if minute < 0 or int(minute) != minute:
                    raise ValueError("Event minutes must be nonnegative integers")
                events[int(minute)] = self._encode_snapshot(snapshot)
            states = np.stack(tuple(events.values()))
        deep = (states >= 1) & (states <= 3)
        valid = self._valid_modes(states, deep, self.indices)
        # 组内只要有设备休眠，该时刻整组必须处于同一休眠模式。
        # 载波关断以单台设备为单位。
        for group in self.groups:
            synchronized = (states[:, group] == states[:, group[0], None]).all(axis=1)
            if np.any(deep[:, group].any(axis=1) & ~synchronized):
                valid = False
                break
        if not valid:
            _validate_transitions(events, self.capabilities, self.groups, self._single_interval)
        return events


def normalized_events(scenario, schedule, hardware_names):
    """校验规则后，返回每个指令分钟的完整设备状态数组。"""
    return BoundaryValidator(scenario, hardware_names).normalize(schedule)
