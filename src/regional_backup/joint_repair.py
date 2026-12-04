"""在首个失效分钟联合调整少量 RRU 的合法调度。

每轮分别检查失效分钟的接收缺口和前序的可节电量。先用静态截面给候选排序，
再用含自然耗尽的完整回放判定可行性。保留少量有潜力的局部修改，供后续组合。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import zip_longest
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import CARRIER_SHUTDOWN, SLEEP_STATES, WORK
from .evaluation import BATTERY_EPSILON_KWH, FrozenFlowEvaluator
from .policy_schedule import IndexedSchedule, PolicyComposer
from .search import GroupPolicy, SearchResult, split_group_policies
from .validation import STATE_CODES
from .verification import verify_schedule


@dataclass(frozen=True)
class RepairHint:
    """一类合法动作，按它对当前参考截面的影响排序。"""

    group: int
    members: tuple[str, ...]
    state: str
    source: int | None
    power_saving_kw: float
    rank: tuple


@dataclass(frozen=True)
class RepairEdit:
    group: int
    policy: GroupPolicy
    source: int | None


@dataclass
class RankedTrial:
    edits: tuple[RepairEdit, ...]
    remaining_kwh: np.ndarray
    score: tuple


def _policy_state(policy, minute):
    return next(states for start, states in reversed(policy.boundaries) if start <= minute)


def _overlay(policy, members, state, begin, end):
    """覆盖指定时段的设备状态，保留该组的其他指令。"""
    minutes = {minute for minute, _ in policy.boundaries} | {begin}
    if end is not None:
        minutes.add(end)
    boundaries = []
    for minute in sorted(minutes):
        values = _policy_state(policy, minute)
        if minute >= begin and (end is None or minute < end):
            values = tuple(state if member in members else value
                           for member, value in zip(policy.hardware, values))
        if not boundaries or values != boundaries[-1][1]:
            boundaries.append((minute, values))
    return replace(policy, boundaries=tuple(boundaries))


def _wake(policy, members, minute):
    current = _policy_state(policy, minute)
    original = _policy_state(policy, 0)
    modes = {current[policy.hardware.index(member)] for member in members}
    if len(modes) != 1:
        return None
    mode = next(iter(modes))
    if mode in SLEEP_STATES:
        # 此候选只结束初始休眠区间一次。
        if original != current or any(states != original for start, states in policy.boundaries
                                      if start <= minute):
            return None
        end = next((start for start, states in policy.boundaries if start > minute), None)
    elif mode == CARRIER_SHUTDOWN:
        # 只替换当前生效的载波关断区间。
        index = policy.hardware.index(members[0])
        end = next((start for start, states in policy.boundaries
                    if start > minute and states[index] != mode), None)
    else:
        return None
    return _overlay(policy, members, WORK, minute, end)


def _carrier_pulse(policy, hardware, begin, end):
    index = policy.hardware.index(hardware)
    if begin < 0 or end <= begin:
        return None
    if _policy_state(policy, max(0, begin - 1))[index] != WORK:
        return None
    if any(values[index] != WORK for minute, values in policy.boundaries if begin <= minute <= end):
        return None
    if _policy_state(policy, end)[index] != WORK:
        return None
    return _overlay(policy, (hardware,), CARRIER_SHUTDOWN, begin, end)


def _initial_wakeup(policy):
    """识别整组初始休眠、随后持续工作的轨迹。"""
    if len(policy.boundaries) != 2:
        return None
    (_, initial), (minute, working) = policy.boundaries
    if (len(set(initial)) == 1 and initial[0] != WORK
            and all(state == WORK for state in working)):
        return minute, initial[0]
    return None


def _snapshot_measure(evaluator, states, source_alive):
    arrays = evaluator.arrays
    work = (states == STATE_CODES[WORK]) & source_alive[arrays.hardware_source]
    active = work[arrays.cell_hardware]
    profile = evaluator.flow.profile(active)
    power = profile.hardware_work_kw.copy()
    off = np.flatnonzero(states > 0)
    power[off] = arrays.nonwork_power_kw[off, states[off] - 1]
    power[~source_alive[arrays.hardware_source]] = 0
    source_power = arrays.static_power_kw + np.bincount(
        arrays.hardware_source, weights=power, minlength=len(evaluator.source_names))
    source_power[~source_alive] = 0
    return source_power, _service_deficits(evaluator, active, profile)


def _service_deficits(evaluator, active, profile):
    arrays = evaluator.arrays
    source_working = arrays.hardware_source[arrays.cell_hardware[active]]
    coverage_shortfall = max(0, evaluator.coverage_required - np.count_nonzero(profile.covered_grids))
    source_shortfall = max(0, evaluator.minimum_sources - len(set(map(int, source_working))))
    capacity = evaluator.scenario.prb_capacity_percent
    if capacity is None:
        excess = np.zeros(1)
    else:
        excess = np.maximum(0.0, profile.raw_prb_percent[active] / capacity - 1)
    # 归一化不同规模的缺口，便于排序。每站 RRU 和小区数量等约束由回放精确检查。
    return (coverage_shortfall / max(1, evaluator.coverage_required),
            source_shortfall / max(1, evaluator.minimum_sources),
            float(excess.max(initial=0)), float(excess.sum()) / max(1, arrays.cell_count))


def _identify_critical_sources(frames, lookback):
    """先考虑刚掉电的电源，再考虑可行前缀内相邻的耗尽事件。"""
    previous, failed = frames[-2:]
    energy = previous['remaining']
    rate = previous['rates']
    lifetime = np.divide(60 * energy, rate, out=np.full(len(energy), np.inf), where=rate > 0)
    newly_dead = (energy > BATTERY_EPSILON_KWH) & (failed['remaining'] <= BATTERY_EPSILON_KWH)
    recently_dead = (frames[max(0, len(frames) - lookback - 2)]['remaining']
                     > BATTERY_EPSILON_KWH) & (failed['remaining'] <= BATTERY_EPSILON_KWH)
    candidates = [int(source) for source in np.flatnonzero(newly_dead)]
    candidates += [int(source) for source in np.flatnonzero(recently_dead & ~newly_dead)]
    candidates += [int(source) for source in np.argsort(lifetime, kind='stable')
                   if energy[source] > BATTERY_EPSILON_KWH and lifetime[source] <= lookback]
    candidates = list(dict.fromkeys(candidates))[:4]
    deficits = {}
    for source in candidates:
        if recently_dead[source] and not newly_dead[source]:
            # 用较早耗尽电源最后一次有电的截面估算电量缺口。
            last_live = next(frame for frame in reversed(frames[:-1])
                             if frame['remaining'][source] > BATTERY_EPSILON_KWH)
            extra_minutes = failed['row'].time_min - last_live['row'].time_min
        else:
            last_live, extra_minutes = previous, 1
        need = last_live['rates'][source] * extra_minutes / 60 - last_live['remaining'][source]
        # 对临近耗尽但已经能撑到目标的电源，以当前功率再工作一分钟估算搜索尺度。
        deficits[source] = max(float(need + BATTERY_EPSILON_KWH),
                               float(last_live['rates'][source] / 60) if not recently_dead[source] else 1e-5)
    return deficits


def _shortlist_hints(evaluator, policies, frame, deficits, *, receiver, deadline,
                     include_sleep=False, fast=False):
    current = frame['states']
    minute = frame['row'].time_min
    alive = frame['remaining'] > BATTERY_EPSILON_KWH
    by_hardware = {name: index for index, name in enumerate(evaluator.hardware_names)}
    initial_power, initial_deficits = _snapshot_measure(evaluator, current, alive)
    hints = {source: [] for source in deficits}
    receiver_hints = []
    arrays = evaluator.arrays
    monotone_power = fast and (arrays.prb_slope_percent_per_gb >= 0).all() and (
        arrays.cell_power_slope_kw >= 0).all()
    for group, policy in enumerate(policies):
        if perf_counter() >= deadline:
            break
        state_names = _policy_state(policy, minute)
        options = []
        if any(state in SLEEP_STATES for state in state_names):
            if _wake(policy, policy.hardware, minute) is not None:
                options.append((policy.hardware, WORK))
        else:
            for hardware, state in zip(policy.hardware, state_names):
                if state == CARRIER_SHUTDOWN:
                    options.append(((hardware,), WORK))
                elif (not receiver and state == WORK
                      and evaluator.scenario.hardware_specs[hardware].energy_modes[3]):
                    options.append(((hardware,), CARRIER_SHUTDOWN))
            if include_sleep and not receiver and all(
                    all(state == WORK for state in states) for _, states in policy.boundaries):
                group_modes = [mode for mode in sorted(SLEEP_STATES) if all(
                    evaluator.scenario.hardware_specs[name].energy_modes[STATE_CODES[mode] - 1]
                    for name in policy.hardware)]
                if group_modes:
                    indexes = [by_hardware[name] for name in policy.hardware]
                    mode = min(group_modes, key=lambda item: evaluator.arrays.nonwork_power_kw[
                        indexes, STATE_CODES[item] - 1].sum())
                    options.append((policy.hardware, mode))
            if fast and include_sleep and not receiver:
                initial_wakeup = _initial_wakeup(policy)
                if initial_wakeup is not None and initial_wakeup[0] <= minute:
                    options.append((policy.hardware, initial_wakeup[1]))

        for members, state in options:
            indexes = [by_hardware[name] for name in members]
            if not alive[evaluator.arrays.hardware_source[indexes]].any():
                continue
            # 功耗斜率非负时，关停其他站的接收设备不会减少关键站的负载。
            if monotone_power and state != WORK and not any(
                    source in deficits for source in arrays.hardware_source[indexes]):
                continue
            changed = current.copy()
            changed[indexes] = STATE_CODES[state]
            power, shortfalls = _snapshot_measure(evaluator, changed, alive)
            violation = max(shortfalls), sum(shortfalls)
            if receiver and (state == WORK and violation < (max(initial_deficits), sum(initial_deficits))):
                receiver_hints.append(RepairHint(group, members, state, None, 0., violation))
            for source in deficits:
                saving = float(initial_power[source] - power[source])
                if saving > 1e-6:
                    # 保留部分仍有缺口的动作，其他同步修改可弥补缺口。
                    rank = (bool(max(shortfalls)), -saving, *violation)
                    hints[source].append(RepairHint(group, members, state, source, saving, rank))
    return receiver_hints, hints


def _choose(hints, maximum, maximum_per_group):
    chosen, group_count = [], {}
    for hint in sorted(hints, key=lambda hint: (hint.rank, hint.group, hint.members)):
        count = group_count.get(hint.group, 0)
        if count >= maximum_per_group:
            continue
        chosen.append(hint)
        group_count[hint.group] = count + 1
        if len(chosen) >= maximum:
            break
    return chosen


def _energy_edits(policies, hints, deficits, target, lookback, *, fast=False):
    """按实测节电功率估计所需时长，并在附近生成候选。"""
    for hint_set in zip_longest(*[_choose(items, 6, 2) for items in hints.values()]):
        for hint in (hint for hint in hint_set if hint is not None):
            policy = policies[hint.group]
            minutes = 60 * deficits[hint.source] / hint.power_saving_kw
            lengths = sorted(set(min(lookback, max(1, math.ceil(minutes * factor)))
                                 for factor in (1.05, 1.30, 1.80, 3.0))
                             | set(range(3, min(lookback + 1, 16), 4)))
            wakeup = _initial_wakeup(policy) if fast and hint.state != WORK else None
            if wakeup is not None and len(hint.members) == len(policy.hardware):
                wake_minute, old_mode = wakeup
                if hint.state == old_mode:
                    for duration in dict.fromkeys((max(1, lookback // 3), max(1, lookback), *lengths)):
                        minute = min(wake_minute + duration, target)
                        if minute <= wake_minute:
                            continue
                        delayed = replace(policy, boundaries=(policy.boundaries[0],
                                                               (minute, policy.boundaries[-1][1])))
                        yield RepairEdit(hint.group, delayed, hint.source)
                    continue
            if hint.state in SLEEP_STATES:
                lengths = list(dict.fromkeys([max(1, lookback // part) for part in (3, 5, 2, 8)]
                                             + lengths))
                yield RepairEdit(hint.group, _overlay(policy, hint.members, hint.state, 0, None),
                                 hint.source)
                if fast:
                    # 若早段仍有覆盖余量，可延长初始休眠，为后续多个接力事件留电。
                    # 唤醒时刻需早于实际接流需求。
                    for duration in dict.fromkeys(max(1, target * scale // 8) for scale in (3, 5, 7)):
                        yield RepairEdit(hint.group, _overlay(policy, hint.members, hint.state,
                                                              0, duration), hint.source)
            for duration in lengths:
                if hint.state == WORK:
                    candidate = _wake(policy, hint.members, max(0, target - duration))
                    if candidate is not None:
                        yield RepairEdit(hint.group, candidate, hint.source)
                elif hint.state in SLEEP_STATES:
                    # 对原轨迹始终工作的组，试探初始休眠或末段休眠。
                    yield RepairEdit(hint.group, _overlay(policy, hint.members, hint.state,
                                                          0, duration), hint.source)
                    begin = max(0, target - duration)
                    yield RepairEdit(hint.group, _overlay(policy, hint.members, hint.state,
                                                          begin, None), hint.source)
                else:
                    end_offsets = (0, 4, 10, 20, 35, lookback // 2)
                    for offset in dict.fromkeys(end_offsets):
                        end = target - offset
                        begin = end - duration
                        if begin < max(0, target - lookback):
                            continue
                        candidate = _carrier_pulse(policy, hint.members[0], begin, end)
                        if candidate is not None:
                            yield RepairEdit(hint.group, candidate, hint.source)


def _collect_edits(evaluator, policies, frames, deficits, mode, lookback, deadline,
                   include_sleep=False, fast=False):
    target = frames[-1]['row'].time_min
    edits = []
    if mode in {'receiver', 'joint'}:
        receiver_hints, _ = _shortlist_hints(evaluator, policies, frames[-1], {},
                                              receiver=True, deadline=deadline)
        for hint in _choose(receiver_hints, 12, 1):
            proposed = _wake(policies[hint.group], hint.members, target)
            if proposed is not None:
                edits.append(RepairEdit(hint.group, proposed, None))
    if mode in {'energy', 'joint'} and deficits:
        power_hints = {source: [] for source in deficits}
        # 在最后可行截面排序直接保电动作，再看较早截面还有哪些设备可供接替。
        anchor = max(0, target - min(lookback // 2, 20))
        anchor_minutes = dict.fromkeys((target - 1, anchor, 0) if include_sleep else (target - 1, anchor))
        for minute in anchor_minutes:
            _, hints = _shortlist_hints(evaluator, policies, frames[minute], deficits,
                                         receiver=False, deadline=deadline,
                                         include_sleep=include_sleep, fast=fast)
            for source, entries in hints.items():
                power_hints[source].extend(entries)
        edits.extend(_energy_edits(policies, power_hints, deficits, target, lookback, fast=fast))
    # 去重时保留动作归属，供后续按电源筛选。
    return list(dict.fromkeys(edits))


def _sleep_handoffs(evaluator, policies, frames, edits, deadline):
    """交换初始值守角色，或用备用设备唤醒配合末段休眠。"""
    index = {name: i for i, name in enumerate(evaluator.hardware_names)}
    data = evaluator.arrays
    anchors_per_donor = {}
    seen = set()
    for donor in edits:
        if perf_counter() >= deadline:
            return
        boundaries = donor.policy.boundaries
        if len(boundaries) > 2:
            continue
        minute, sleeping = boundaries[-1]
        mode = sleeping[0]
        if mode not in SLEEP_STATES or donor.source is None:
            continue
        key = donor.group, donor.policy
        if key in seen:
            continue
        seen.add(key)
        donors_tested = anchors_per_donor.get(donor.group, 0)
        if donors_tested >= 4 or (donor.group not in anchors_per_donor and len(anchors_per_donor) >= 4):
            continue
        anchors_per_donor[donor.group] = donors_tested + 1
        frame = frames[minute]
        alive = frame['remaining'] > BATTERY_EPSILON_KWH
        if not alive[donor.source]:
            continue
        states = frame['states'].copy()
        states[[index[name] for name in donor.policy.hardware]] = STATE_CODES[mode]
        _, shortages = _snapshot_measure(evaluator, states, alive)
        if minute and not any(shortages):
            continue
        matches = []
        for group, policy in enumerate(policies):
            if perf_counter() >= deadline:
                break
            if group == donor.group:
                continue
            wake_minute = max(0, minute - 1)
            old = _policy_state(policy, wake_minute)
            members = (policy.hardware,) if all(state in SLEEP_STATES for state in old) else tuple(
                (name,) for name, state in zip(policy.hardware, old) if state == CARRIER_SHUTDOWN)
            for receivers in members:
                positions = [index[name] for name in receivers]
                if not alive[data.hardware_source[positions]].all() or np.any(states[positions] == 0):
                    continue
                if minute == 0 and not np.all(data.hardware_source[positions] == donor.source):
                    continue
                wake = _wake(policy, receivers, wake_minute)
                if wake is None:
                    continue
                switched = states.copy()
                switched[positions] = 0
                power, shortages = _snapshot_measure(evaluator, switched, alive)
                saving = frame['rates'][donor.source] - power[donor.source]
                if not any(shortages) and saving > 0.:
                    matches.append((-saving, group, wake))
        matches.sort(key=lambda item: (item[0], item[1]))
        for _, group, wake in matches[:6 if minute == 0 else 3]:
            yield donor, RepairEdit(group, wake, donor.source)


def _balanced_trials(trials, source_lanes, limit=12):
    """保留目标截面得分较好的局部修改，并给各电源保留替代动作。"""
    by_score = sorted(trials, key=lambda item: item.score)
    if not by_score:
        return []
    lanes = [by_score]
    for source in source_lanes:
        lanes.append(sorted((trial for trial in trials
                             if any(edit.source == source for edit in trial.edits)),
                            key=lambda trial: (trial.score[0], -trial.remaining_kwh[source],
                                               trial.score[1:])))
    chosen, keys, group_sets = [], set(), {}
    for row in zip_longest(*lanes):
        for trial in row:
            if trial is None or trial.edits in keys:
                continue
            group_key = tuple(edit.group for edit in trial.edits)
            if group_sets.get(group_key, 0) >= 3:
                continue
            keys.add(trial.edits)
            group_sets[group_key] = group_sets.get(group_key, 0) + 1
            chosen.append(trial)
            if len(chosen) == limit:
                return chosen
    return chosen


def repair_schedule(evaluator: FrozenFlowEvaluator, initial_schedule, *, seconds=10.0,
                    mode='joint', max_candidates=None, include_sleep=False, fast=False) -> SearchResult:
    """在同一预算内搜索保电动作和替补接收设备。

    ``receiver`` 只修改失效截面，``energy`` 搜索前序节电动作，
    ``joint`` 可联动两类动作。完整回放确认服务延长后才替换父方案。

    ``include_sleep`` 允许尝试给原方案始终工作的组安排初始或末段休眠。
    ``fast`` 允许推迟启动时间，并在当前失效点修复后尽早转向下一处失效。
    """
    if mode not in {'receiver', 'energy', 'joint'}:
        raise ValueError('Repair mode must be receiver, energy or joint')
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Search seconds must be finite and nonnegative')
    if max_candidates is not None and (type(max_candidates) is not int or max_candidates < 0):
        raise ValueError('max_candidates must be a nonnegative integer or None')
    started = perf_counter()
    initial_result = evaluator.evaluate(initial_schedule)
    search_started = perf_counter()
    deadline = (started if include_sleep else search_started) + seconds
    best_schedule, best_result = initial_schedule, initial_result
    stats = {'mode': mode, 'fast': fast, 'requested_search_seconds': seconds,
             'initial_evaluation_seconds': search_started - started,
             'diagnostic_seconds': 0., 'proposal_seconds': 0., 'candidate_seconds': 0.,
             'candidate_evaluations': 0, 'invalid_candidates': 0,
             'rounds': [], 'improvements': []}

    def budget_available():
        return (perf_counter() < deadline and
                (max_candidates is None or stats['candidate_evaluations'] < max_candidates))

    while budget_available() and best_result.first_failure_minute is not None:
        parent = best_schedule
        target = best_result.first_failure_minute
        if target == 0:
            break
        diagnostic_started = perf_counter()
        if fast:
            frames = evaluator.diagnostic_frames(parent)
        else:
            frames = verify_schedule(evaluator.scenario, parent, target, compare_scalar=False)['frames']
        if frames[-1]['row'].time_min != target or frames[-1]['row'].alive:
            raise AssertionError('Parent event and diagnostic replay disagree')
        policies = split_group_policies(parent, evaluator.scenario)
        lookback = min(target, max(20, target // 4))
        deficits = _identify_critical_sources(frames, lookback)
        stats['diagnostic_seconds'] += perf_counter() - diagnostic_started
        round_stats = {'target_minute': target, 'lookback_minutes': lookback,
                       'critical_deficits_kwh': {evaluator.source_names[source]: deficit
                                                 for source, deficit in deficits.items()},
                       'single_evaluations': 0, 'combined_evaluations': 0}
        stats['rounds'].append(round_stats)
        proposal_started = perf_counter()
        edits = _collect_edits(evaluator, policies, frames, deficits, mode, lookback, deadline,
                              include_sleep=include_sleep, fast=fast)
        stats['proposal_seconds'] += perf_counter() - proposal_started
        round_stats['generated_edits'] = len(edits)
        seen = set()
        first_improvement = None
        composer = PolicyComposer(policies, evaluator.hardware_names, validator=evaluator.boundary_validator)

        def evaluate_edits(edits):
            nonlocal best_schedule, best_result, first_improvement
            edits = tuple(sorted(edits, key=lambda edit: edit.group))
            signature = tuple((edit.group, edit.policy) for edit in edits)
            if signature in seen or not budget_available():
                return None
            seen.add(signature)
            candidate_started = perf_counter()
            stats['candidate_evaluations'] += 1
            counter = 'single_evaluations' if len(edits) == 1 else 'combined_evaluations'
            round_stats[counter] += 1
            try:
                schedule = composer.compose({edit.group: edit.policy for edit in edits})
                result = evaluator.evaluate(schedule)
            except ValueError:
                stats['invalid_candidates'] += 1
                stats['candidate_seconds'] += perf_counter() - candidate_started
                return None
            if result.last_feasible_minute > best_result.last_feasible_minute:
                best_schedule, best_result = schedule, result
                if first_improvement is None:
                    first_improvement = stats['candidate_evaluations']
                stats['improvements'].append({'target_minute': target,
                    'last_feasible_minute': best_result.last_feasible_minute,
                    'groups': [edit.policy.name for edit in edits],
                    'elapsed_search_seconds': perf_counter() - search_started})
            profile = evaluator.flow.profile(result.active_cells)
            violations = _service_deficits(evaluator, result.active_cells, profile)
            score = (-result.last_feasible_minute, max(violations), sum(violations))
            stats['candidate_seconds'] += perf_counter() - candidate_started
            return RankedTrial(edits, result.remaining_energy_kwh, score)

        def enough_trials_after_improvement(extra_trials):
            if not fast or first_improvement is None:
                return False
            return stats['candidate_evaluations'] >= first_improvement + extra_trials

        if include_sleep:
            now = perf_counter()
            handoff_deadline = min(deadline, now + .4 * max(0., deadline - now))
            candidate_before_handoffs = stats['candidate_seconds']
            for handoff in _sleep_handoffs(evaluator, policies, frames, edits, handoff_deadline):
                evaluate_edits(handoff)
                if best_result.last_feasible_minute >= target + 2 and enough_trials_after_improvement(5):
                    break
            stats['proposal_seconds'] += (perf_counter() - now
                                          - (stats['candidate_seconds'] - candidate_before_handoffs))
            if fast and best_result.last_feasible_minute >= target + 2:
                continue

        lanes = {source: [edit for edit in edits if edit.source == source]
                 for source in (None, *deficits)}
        singles = []
        # 各电源和接收动作轮流评估，给不同方向都保留搜索预算。
        for row in zip_longest(*lanes.values()):
            for edit in (edit for edit in row if edit is not None):
                if (not budget_available() or round_stats['single_evaluations'] >= 150
                        or enough_trials_after_improvement(24)):
                    break
                trial = evaluate_edits((edit,))
                if trial is not None:
                    singles.append(trial)
            if (not budget_available() or round_stats['single_evaluations'] >= 150
                    or enough_trials_after_improvement(24)):
                break

        if fast and best_result.last_feasible_minute >= target + 2:
            continue
        singleton_beam = _balanced_trials(singles, deficits, limit=18)
        beam = singleton_beam
        for layer_budget in (100, 60):
            if not budget_available():
                break
            extensions = []
            if fast and best_result.last_feasible_minute >= target:
                layer_budget = min(layer_budget, 20)
            layer_limit = round_stats['combined_evaluations'] + layer_budget
            for partial in beam:
                if not budget_available() or round_stats['combined_evaluations'] >= layer_limit:
                    break
                used = {edit.group for edit in partial.edits}
                for singleton in singleton_beam:
                    if (not budget_available() or round_stats['combined_evaluations'] >= layer_limit
                            or enough_trials_after_improvement(48)):
                        break
                    if singleton.edits[0].group in used:
                        continue
                    trial = evaluate_edits((*partial.edits, *singleton.edits))
                    if trial is not None:
                        extensions.append(trial)
            beam = _balanced_trials(extensions, deficits, limit=12)
            if not beam or best_result.last_feasible_minute >= target:
                break
        if best_result.last_feasible_minute < target:
            break

    stats.update(search_wall_seconds=perf_counter() - search_started,
                 total_wall_seconds=perf_counter() - started,
                 initial_feasible_minutes=initial_result.last_feasible_minute,
                 best_feasible_minutes=best_result.last_feasible_minute,
                 optimality_proven=False)
    if isinstance(best_schedule, IndexedSchedule):
        best_schedule = best_schedule.materialize()
    return SearchResult(best_schedule, initial_result, best_result, stats)
