"""峰值和均值目标共用的临界事件 RRU 联合修复。"""
from __future__ import annotations

from itertools import combinations
import math
from time import perf_counter

import numpy as np

from .task_search import CandidateSchedules
from .verification import verify_continuous_depletion


class CriticalEventRepair:
    """围绕当前瓶颈生成动作组合，由任务决定怎样筛选和接纳。

    子类提供 static_key 对快照排序，并通过 try_plan 回放候选、比较任务目标。
    """

    def __init__(self, evaluator, deadline):
        self.e = evaluator
        self.deadline = deadline
        self.sources = evaluator.arrays.hardware_source
        self.caps = evaluator.boundary_validator.capabilities
        self.data = evaluator.arrays
        self.standalone = all(len(radios) == 1 for radios in evaluator.scenario.group_to_hardware.values())
        self.rounds = set()

    def changes(self, ctx, frames, begin, cap, protected, *, wide=False):
        if not self.standalone:
            yield from self.synchronized_group_changes(ctx, frames, begin, cap, protected, wide=wide)
            return
        reference = ctx.state_at(begin)
        prior = ctx.matrix[np.asarray(ctx.times) < begin]
        used = ((prior > 0) & (prior < 4)).any(axis=0)
        working = reference == 0
        alive_any = np.logical_or.reduce(tuple(f["alive"] for f in frames))[self.sources]
        choices = []
        best_modes = np.argmin(np.where(self.caps[:, 1:4], self.data.nonwork_power_kw[:, :3], np.inf), axis=1) + 1
        for i in np.flatnonzero(alive_any):
            if not working[i]:
                choices.append((int(i), 0))
            elif self.caps[i, 4]:
                choices.append((int(i), 4))
            elif not used[i] and self.caps[i, 1:4].any():
                choices.append((int(i), int(best_modes[i])))

        def evaluate(override):
            state = reference.copy()
            for radio, mode in override:
                state[radio] = mode
            return self.static_key(state, frames, cap, protected)

        rank = {edit: evaluate((edit,)) for edit in choices}
        if not rank:
            return
        ranked = sorted(choices, key=rank.__getitem__)
        for edit in ranked[:24]:
            yield (edit,), False
        if not wide:
            return
        reserve_additions = [x for x in ranked if x[1] == 0][:15]
        reserve_removals = [x for x in ranked if x[1] != 0][:13]
        pool = list(dict.fromkeys([*ranked[:16], *reserve_additions, *reserve_removals]))
        couples = sorted(combinations(pool, 2), key=evaluate)
        for pair in couples[:26]:
            yield pair, True
        beams = sorted({tuple(sorted((*base, x))) for base in couples[:14] for x in pool if x not in base},
                       key=evaluate)
        for triple in beams[:12]:
            yield triple, True

    def legal_pulse(self, ctx, plan, radios):
        """一次休眠已用完时，将临时工作之后的再次休眠替换为方式 4 或继续工作。"""
        if not self.standalone:
            return plan
        states = plan.states.copy()
        for radio in radios:
            sleep_used = False
            previous = 0
            for j, state in enumerate(states[:, radio]):
                if 1 <= state <= 3:
                    if 1 <= previous <= 3:
                        states[j, radio] = previous
                    elif sleep_used:
                        states[j, radio] = 4 if self.caps[radio, 4] else 0
                    else:
                        sleep_used = True
                previous = states[j, radio]
        return ctx._candidate(plan.minutes, states)

    def repair(self, cap, candidate, *, protect_tail=False):
        e = self.e
        running = cap, candidate.identifier, protect_tail
        if running in self.rounds:
            return
        self.rounds.add(running)
        trace = []
        verify_continuous_depletion(e, candidate.schedule, on_event=trace.append)
        ctx = CandidateSchedules(e, candidate.schedule)
        cutoff = candidate.front(cap)
        hit = min(range(len(trace)), key=lambda i: abs(trace[i]["minute"] - cutoff))
        late = trace[hit]
        early = trace[max(0, hit - 1)]
        protected = np.flatnonzero(trace[-2]["alive"]) if protect_tail and len(trace) >= 2 else np.array([], dtype=int)
        for delta in (0, 1, 4, 12, 27):
            if perf_counter() >= self.deadline:
                return
            begin = max(0, math.floor(cutoff) - delta)
            prior = next(row for row in reversed(trace) if row["minute"] <= begin)
            frames = [late, prior] if early is not late and not np.array_equal(prior["alive"], late["alive"]) else [late]
            for edits, large in self.changes(ctx, frames, begin, cap, protected, wide=delta in (0, 4)):
                if perf_counter() >= self.deadline:
                    return
                states = np.array([state for _, state in edits], dtype=np.int8)
                radios = np.array([i for i, _ in edits], dtype=np.intp)
                for length in (None, 8, 21, 45) if not large else (None, 18):
                    end = begin + length if length is not None else None
                    plan = ctx.replace(begin, end, radios, states)
                    desc = ",".join(f"{ctx.names[i]}={mode}" for i, mode in edits)
                    self.try_plan(plan, f"repair{cap}:t{begin}:{length}:{desc}:base{candidate.identifier}")
                    if length is not None:
                        fixed = self.legal_pulse(ctx, plan, radios)
                        self.try_plan(fixed, f"pulse{cap}:t{begin}:{length}:{desc}:base{candidate.identifier}")

        # 固定其他 RRU，试探移动一条已经存在的状态切换指令。
        for _, plan in ctx.retime(math.floor(cutoff)):
            if perf_counter() >= self.deadline:
                return
            self.try_plan(plan, f"retime{cap}:base{candidate.identifier}")

    def recombine(self, candidates):
        for cap, item in candidates:
            front = CandidateSchedules(self.e, item.schedule)
            right = math.floor(item.front(cap))
            viable = sorted({int(t) for t in (*front.times, right, math.ceil(item.front(cap)))
                             if max(1, right - 150) <= t <= right + 1}, reverse=True)[:12]
            donors = tuple(dict.fromkeys(v.identifier for v in self.by_floor.values()))
            donor_by_id = {v.identifier: v for v in self.by_floor.values()}
            for donor_id in donors:
                if donor_id == item.identifier:
                    continue
                if perf_counter() >= self.deadline:
                    return
                donor = CandidateSchedules(self.e, donor_by_id[donor_id].schedule)
                for anchor in viable:
                    for take in (anchor, anchor + 15, anchor - 15):
                        if take < 0:
                            continue
                        self.try_plan(front.splice(anchor, donor, take),
                                      f"splice{cap}:t{anchor}:take{take}:b{item.identifier}+{donor_id}")

    def synchronized_group_changes(self, ctx, frames, begin, cap, protected, *, wide):
        """试探方式 1–3 时，以整个同步组为单位生成指令。"""
        reference = ctx.state_at(begin)
        prior = ctx.matrix[np.asarray(ctx.times) < begin]
        used_sleep = ((prior >= 1) & (prior <= 3)).any(axis=0)
        powered = np.logical_or.reduce(tuple(frame["alive"] for frame in frames))[self.sources]
        candidates = set()
        for members in ctx.groups:
            if not powered[members].any():
                continue
            awake = reference[members]
            if np.any((awake >= 1) & (awake <= 3)):
                candidates.add(tuple((int(radio), 0) for radio in members))
                for changed in members:
                    candidates.add(tuple((int(radio), 0 if radio == changed or not self.caps[radio, 4] else 4)
                                         for radio in members))
                continue
            for radio in members:
                if reference[radio] == 4:
                    candidates.add(((int(radio), 0),))
                elif self.caps[radio, 4]:
                    candidates.add(((int(radio), 4),))
            if not used_sleep[members].any():
                common = np.flatnonzero(self.caps[members, 1:4].all(axis=0))
                if common.size:
                    power = self.data.nonwork_power_kw[np.ix_(members, common)].sum(axis=0)
                    mode = int(common[power.argmin()]) + 1
                    candidates.add(tuple((int(radio), mode) for radio in members))

        def rank(edits):
            state = reference.copy()
            for radio, mode in edits:
                state[radio] = mode
            return self.static_key(state, frames, cap, protected)

        ranked = sorted(candidates, key=lambda edits: (rank(edits), edits))[:24]
        for one in ranked:
            yield one, len(one) > 1
        if wide:
            paired = set()
            for first, second in combinations(ranked[:16], 2):
                left = {radio for radio, _ in first}
                if left.isdisjoint(radio for radio, _ in second):
                    paired.add(tuple(sorted(first + second)))
            for edits in sorted(paired, key=lambda proposal: (rank(proposal), proposal))[:26]:
                yield edits, True
