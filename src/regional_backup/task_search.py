"""围绕瓶颈生成候选，并用连续事件回放比较四个任务的目标值。"""
from __future__ import annotations

from bisect import bisect_right
from itertools import combinations
import math
from time import perf_counter

import numpy as np

from .policy_schedule import IndexedSchedule
from .task_metrics import measure_active_prb, score_tasks
from .verification import verify_continuous_depletion


def objective_key(scores, task, cap):
    """按任务规则构造排序键，数值较大的方案优先。"""
    # 插入等效指令后，回放数值可能有机器精度内的差异。舍入只用于排名。
    service = round(scores["task1"]["service_duration_minutes"], 6)
    if task == 1:
        return (service,)
    if task == 2:
        return round(scores["task2"][cap]["controlled_duration_minutes"], 6), service
    if task == 3:
        result = scores["task3"]
        if not result["feasible"]:
            return 0, service
        return 1, -round(result["peak_prb_pct"], 6), service
    result = scores["task4"][cap]
    controlled = result["controlled_duration_minutes"]
    dispersion = result["duration_weighted_prb_stddev_pp"]
    outlier_key = 0.
    if controlled:
        mean_outlier_count = result["outlier_cell_minutes"] / controlled
        outlier_key = -round(mean_outlier_count, 6)
    dispersion_key = -round(dispersion, 6) if dispersion is not None else 0.
    return round(controlled, 6), outlier_key, dispersion_key, service


def _event_score(evaluator, frame, states, task, cap, *, alive=None):
    """先用一个瓶颈截面给局部修改排序，再选择候选做完整回放。"""
    available_sources = frame["alive"] if alive is None else alive
    snapshot = evaluator._power_snapshot(states, available_sources)
    profile = evaluator.flow.profile(snapshot.active_cells)
    deficit = max(0, evaluator.coverage_required - int(profile.covered_grids.sum()))
    prb = measure_active_prb(profile.raw_prb_percent, snapshot.active_cells)
    peak = prb.maximum_pct if prb.maximum_pct is not None else math.inf
    if task == 4:
        mean = prb.mean_pct if prb.mean_pct is not None else math.inf
        fraction = prb.outlier_fraction if prb.outlier_fraction is not None else math.inf
        load = (max(0., fraction - .1), max(0., mean - cap), prb.outlier_cells, mean)
    elif task == 3:
        load = (peak,)
    elif task == 2:
        load = (max(0., peak - cap),)
    else:
        load = ()
    return bool(snapshot.failure_reason), deficit, *load, float(snapshot.rates_kw.sum())


class CandidateSchedules:
    """在现有调度上生成改时、接班、临时组休眠等候选动作。"""

    def __init__(self, evaluator, schedule):
        self.evaluator = evaluator
        self.events = evaluator.boundary_validator.normalize(schedule)
        self.times = tuple(self.events)
        self.names = evaluator.hardware_names
        self.index = {name: i for i, name in enumerate(self.names)}
        self.groups = tuple(np.array(sorted(self.index[name] for name in members), dtype=np.intp)
                            for members in evaluator.scenario.group_to_hardware.values())
        self.hardware_source = evaluator.arrays.hardware_source
        self.capabilities = evaluator.boundary_validator.capabilities
        self.matrix = np.stack(list(self.events.values()))

    def state_at(self, minute):
        """取不晚于目标时刻的最后一条指令执行后的状态。"""
        index = bisect_right(self.times, minute) - 1
        return self.events[self.times[index]]

    def _candidate(self, times, matrix):
        # 合并连续相同的状态，保留第 0 分钟的完整配置。
        keep = np.r_[True, np.any(matrix[1:] != matrix[:-1], axis=1)]
        minutes = tuple(int(minute) for minute, use in zip(times, keep) if use)
        return IndexedSchedule(minutes, matrix[keep], self.names, self.index)

    def replace(self, begin, end, radios, state):
        """覆盖指定 RRU 在左闭右开区间内的状态，未给终点时持续到调度末尾。"""
        boundary_times = set(self.times)
        boundary_times.add(begin)
        if end is not None:
            boundary_times.add(end)
        times = sorted(boundary_times)
        matrix = self.matrix[np.searchsorted(self.times, times, side="right") - 1]
        rows = (np.asarray(times) >= begin)
        if end is not None:
            rows &= np.asarray(times) < end
        matrix[np.ix_(rows, radios)] = state
        return self._candidate(times, matrix)

    def retime(self, anchor):
        """尝试移动离瓶颈最近的指令，避免覆盖期间另有动作的设备。"""
        nearby = sorted(range(1, len(self.times)), key=lambda i: abs(self.times[i] - anchor))[:7]
        for index in nearby:
            minute = self.times[index]
            before, after = self.matrix[index - 1:index + 1]
            changed = np.flatnonzero(before != after)
            blocks = [group for group in self.groups if np.any(before[group] != after[group])]
            offsets = (-1, 1, -5, 5, -20, 20, -60, 60)
            targets = dict.fromkeys([anchor, *(minute + offset for offset in offsets)])
            for target in targets:
                if not 0 <= target <= self.evaluator.horizon_minutes or target == minute:
                    continue
                begin, end = sorted((minute, target))
                original, moved = (before, after) if target < minute else (after, before)
                first = bisect_right(self.times, begin) - 1
                last = bisect_right(self.times, end - 1)
                for radios in (changed, *blocks):
                    if radios.size and np.all(self.matrix[first:last, radios] == original[radios]):
                        yield "retime", self.replace(begin, end, radios, moved[radios])

    def wake_at(self, frame, anchor, task, cap):
        """在瓶颈附近尝试单组、单设备和两组同时唤醒。"""
        radio_alive = frame["alive"][self.hardware_source]
        reference = frame["states"]
        choices = []
        for group in self.groups:
            if not np.any(radio_alive[group] & (reference[group] != 0)):
                continue
            variants = [group]
            if np.all(np.isin(reference[group], [0, 4])) and len(group) > 1:
                variants.extend(np.array([i]) for i in group if reference[i] == 4)
            for radios in variants:
                change = reference.copy()
                change[radios] = 0
                choices.append((_event_score(self.evaluator, frame, change, task, cap), radios))
        blocks = [radios for _, radios in sorted(choices, key=lambda item: item[0])[:12]]
        pairs = (np.unique(np.r_[left, right]) for left, right in combinations(blocks[:6], 2))
        for radios in (*blocks, *pairs):
            for duration in (None, 20, 5):
                end = anchor + duration if duration is not None else None
                yield "wake_with_coverage_load_screen", self.replace(anchor, end, radios, 0)

    def sleep_windows(self, frame, anchor, task, cap):
        """寻找能提前休眠并在瓶颈前接班的同步组。"""
        if anchor <= 1:
            return
        data = self.evaluator.arrays
        starting = self.state_at(max(0, anchor - 1))
        choices = []
        for group in self.groups:
            if np.any((self.matrix[:, group] > 0) & (self.matrix[:, group] < 4)):
                continue
            modes = np.flatnonzero(self.capabilities[group, 1:4].all(axis=0)) + 1
            if not modes.size:
                continue
            draw = data.nonwork_power_kw[np.ix_(group, modes - 1)].sum(axis=0)
            mode = int(modes[draw.argmin()])
            saving = float(np.maximum(0., data.hardware_intercept_kw[group] -
                                      data.nonwork_power_kw[group, mode - 1]).sum())
            if not saving:
                continue
            endpoint = frame["states"].copy()
            endpoint[group] = 0
            with_group = frame["alive"].copy()
            with_group[self.hardware_source[group]] = True
            rank = _event_score(self.evaluator, frame, endpoint, task, cap, alive=with_group)
            choices.append(((*rank[:-1], -saving), group, mode))
        for _, radios, mode in sorted(choices, key=lambda item: item[0])[:22]:
            starts = dict.fromkeys([*(max(0, anchor - length) for length in (12, 35, 90, 180)), 0])
            for begin in starts:
                # 区间结束时恢复原调度的状态，包括原有的方式 4。
                if np.any(starting[radios] == 0) or np.any(self.state_at(begin)[radios] == 0):
                    yield "temporary_group_sleep", self.replace(begin, anchor, radios, mode)

    def splice(self, anchor, donor, donor_minute):
        """将另一条调度的后缀对齐到接续时刻，并保留前缀的组休眠历史。"""
        if anchor <= 0:
            return None
        donor_times = [minute + anchor - donor_minute for minute in donor.times if minute > donor_minute]
        times = sorted({anchor, *donor_times, *(minute for minute in self.times if minute < anchor)})
        prior = self.matrix[:bisect_right(self.times, anchor - 1)]
        previous = prior[-1]
        sleep_already_used = np.any((prior > 0) & (prior < 4), axis=0)
        matrix = []
        for minute in times:
            if minute < anchor:
                matrix.append(self.state_at(minute))
                continue
            state = donor.state_at(minute - anchor + donor_minute).copy()
            wants_sleep = (state > 0) & (state < 4)
            was_asleep = (previous > 0) & (previous < 4)
            # 已经用掉一次组休眠的设备，可以保持原休眠或改用支持的方式 4。
            blocked = sleep_already_used & wants_sleep & ~was_asleep
            state[blocked] = np.where(self.capabilities[blocked, 4], 4, 0)
            continuing_sleep = wants_sleep & was_asleep
            state[continuing_sleep] = previous[continuing_sleep]
            sleep_already_used |= (state > 0) & (state < 4)
            matrix.append(state)
            previous = state
        return self._candidate(times, np.stack(matrix))

    def thin_suffix(self, anchor, frame, *, limit):
        """PRB 越限后尝试关停富余的 RRU，延长剩余服务时间。"""
        evaluator = self.evaluator
        if anchor <= 0:
            return None
        data = evaluator.arrays
        prior = self.matrix[:bisect_right(self.times, anchor - 1)]
        used = np.any((prior > 0) & (prior < 4), axis=0)
        states = self.state_at(anchor).copy()
        alive = frame["alive"]
        remaining = frame["energy"] - frame["snapshot"].rates_kw * ((anchor - frame["minute"]) / 60.)
        remaining = np.maximum(remaining, 1e-8)
        before = states.copy()

        choices = []
        for group in self.groups:
            if not np.any((states[group] == 0) & alive[self.hardware_source[group]]):
                continue
            modes = np.flatnonzero(self.capabilities[group, 1:4].all(axis=0)) + 1
            if modes.size and not used[group].any():
                draw = data.nonwork_power_kw[np.ix_(group, modes - 1)].sum(axis=0)
                choices.append((group, int(modes[draw.argmin()])))
            choices.extend((np.array([i]), 4) for i in group
                           if states[i] == 0 and self.capabilities[i, 4])
        for _ in range(limit):
            base = evaluator._power_snapshot(states, alive)
            active = evaluator.flow.profile(base.active_cells)
            ranked = []
            for radios, mode in choices:
                if not (states[radios] == 0).any() or np.any(np.isin(states[radios], [1, 2, 3])):
                    continue
                saving = active.hardware_work_kw[radios] - data.nonwork_power_kw[radios, mode - 1]
                priority = float((saving / remaining[self.hardware_source[radios]]).sum())
                if saving.sum() > 0.:
                    ranked.append((priority, radios, mode))
            selected = None
            for _, radios, mode in sorted(ranked, key=lambda item: -item[0]):
                proposed = states.copy()
                proposed[radios] = mode
                working = (proposed == 0) & alive[self.hardware_source]
                if len(np.unique(self.hardware_source[working])) < evaluator.minimum_sources:
                    continue
                snapshot = evaluator._power_snapshot(proposed, alive)
                if not snapshot.failure_reason and snapshot.rates_kw.sum() < base.rates_kw.sum():
                    selected = proposed
                    break
            if selected is None:
                break
            states = selected
        if np.array_equal(states, before):
            return None
        times = [minute for minute in self.times if minute < anchor] + [anchor]
        return self._candidate(times, np.vstack((prior, states)))


def _targets(scores, task, cap):
    finish = scores["task1"]["service_duration_minutes"]
    if task == 2:
        primary = scores["task2"][cap]["controlled_duration_minutes"]
    elif task == 4:
        primary = scores["task4"][cap]["controlled_duration_minutes"]
    elif task == 3 and scores["task3"]["feasible"]:
        return (scores["task3"]["peak_prb_minute"],)
    else:
        primary = finish
    return tuple(dict.fromkeys((primary, finish)))


def improve_task(evaluator, seeds, task, cap=None, *, seconds=12., minimum_service=0.):
    """先选最佳起点，再按固定顺序枚举瓶颈事件附近的修改。"""
    started = perf_counter()
    deadline = started + seconds

    def rank(result):
        return objective_key(result, task, cap)

    seed_scores = [(name, schedule, score_tasks(evaluator, schedule)) for name, schedule in seeds.items()]
    eligible = [item for item in seed_scores if item[2]["task1"]["service_duration_minutes"] >= minimum_service]
    if not eligible:
        raise ValueError("No reference reaches the requested service duration")
    seed, best, scores = max(eligible, key=lambda item: rank(item[2]))
    initial = scores
    donors = [CandidateSchedules(evaluator, schedule) for _, schedule, _ in seed_scores]
    trials = invalid = 0
    improvements = []
    seen = set()
    while perf_counter() < deadline:
        current = CandidateSchedules(evaluator, best)
        trace = []
        verify_continuous_depletion(evaluator, best, on_event=trace.append)
        changed = False

        def consider(label, proposal):
            nonlocal best, scores, trials, invalid, changed
            signature = (proposal.minutes, proposal.states.tobytes())
            if signature in seen:
                return
            seen.add(signature)
            trials += 1
            try:
                report = score_tasks(evaluator, proposal)
            except ValueError:
                invalid += 1
                return
            if report["task1"]["service_duration_minutes"] < minimum_service:
                return
            proposal_key = rank(report)
            if proposal_key > rank(scores):
                best, scores, changed = proposal, report, True
                improvements.append({"move": label, "trial": trials, "objective": proposal_key})

        for target in _targets(scores, task, cap):
            frame = min(trace, key=lambda event: abs(event["minute"] - target))
            anchor = max(0, math.floor(target))
            if task in (2, 4):
                # PRB 可以在非整数分钟越限，控制指令只能发在整数分钟。
                for cut in dict.fromkeys((math.ceil(target), anchor)):
                    before_cut = next(event for event in reversed(trace) if event["minute"] <= cut)
                    if before_cut["snapshot"].failure_reason or perf_counter() >= deadline:
                        continue
                    for limit in (16, 45, 90):
                        proposal = current.thin_suffix(cut, before_cut, limit=limit)
                        if proposal is not None:
                            consider("shed_redundant_rrus_after_threshold", proposal)
                        if perf_counter() >= deadline:
                            break
            for donor in donors:
                if task in (2, 4):
                    stride = max(1, len(donor.times) // 7)
                    donor_times = donor.times[::stride]
                else:
                    donor_times = (min(anchor, donor.times[-1]),)
                for donor_minute in donor_times:
                    if perf_counter() >= deadline:
                        break
                    cuts = (anchor, math.ceil(target)) if task in (2, 4) else (anchor,)
                    for cut in dict.fromkeys(cuts):
                        proposal = current.splice(cut, donor, donor_minute)
                        if proposal is not None:
                            consider("combine_prefix_and_continuation", proposal)
            neighborhoods = (current.wake_at(frame, anchor, task, cap),
                             current.sleep_windows(frame, anchor, task, cap),
                             current.retime(anchor))
            for moves in neighborhoods:
                if perf_counter() >= deadline:
                    break
                for label, proposal in moves:
                    if perf_counter() >= deadline:
                        break
                    consider(label, proposal)
        if not changed:
            break
    return best, {"reference": seed, "reference_scores": initial, "scores": scores,
                  "trials": trials, "invalid": invalid, "improvements": improvements,
                  "elapsed_seconds": perf_counter() - started}
