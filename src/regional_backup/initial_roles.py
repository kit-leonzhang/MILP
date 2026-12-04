"""重排 RRU 的初始任务，为服务后段需要的电源保留电量。"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations, product
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import WORK

from .evaluation import BATTERY_EPSILON_KWH, EvaluationResult
from .event_retime import retime_events
from .joint_repair import _wake
from .policy_schedule import PolicyComposer
from .profile_outages import repair_flexible_outages
from .profile_quick import _flexible_source_cases
from .search import GroupPolicy, SearchResult, split_group_policies
from .validation import STATE_NAMES


@dataclass(frozen=True)
class RadioRole:
    index: int
    policy: GroupPolicy
    radios: np.ndarray
    sources: tuple[int, ...]
    initial_wake: GroupPolicy | None


@dataclass(frozen=True)
class ReserveSwap:
    donor: RadioRole
    helper: RadioRole | None
    standby: int
    initial_saving_kw: float
    normalized_saving: float


@dataclass(frozen=True)
class SwapTrial:
    swap: ReserveSwap
    wake_minute: int | None
    changes: dict[int, GroupPolicy]
    result: EvaluationResult
    rank: tuple


def _radio_roles(evaluator, policies):
    positions = {name: index for index, name in enumerate(evaluator.hardware_names)}
    hardware_source = evaluator.arrays.hardware_source
    roles = []
    for index, policy in enumerate(policies):
        radios = np.asarray([positions[name] for name in policy.hardware], dtype=np.intp)
        sources = tuple(map(int, np.unique(hardware_source[radios])))
        wake = _wake(policy, policy.hardware, 0) if len(set(policy.boundaries[0][1])) == 1 else None
        roles.append(RadioRole(index, policy, radios, sources, wake))
    return roles


def _donor_modes(evaluator, frames, retain, roles):
    data = evaluator.arrays
    initial = frames[0]['states']
    charge = frames[0]['remaining'] > BATTERY_EPSILON_KWH
    original_power = frames[0]['rates']
    working_fraction = np.mean([frame['states'] == 0 for frame in frames[:-1]], axis=0)
    last = frames[-2]
    shortage = np.maximum(1e-6, last['rates'] / 60. - last['remaining'])
    energy = np.maximum(data.initial_energy_kwh, 1e-8)
    burden = np.zeros(len(energy))
    burden[list(retain)] = (shortage / energy)[list(retain)]
    importance = (1. / energy) * (1. + 2. * burden / max(burden.max(), 1e-8))
    eligible = []
    for role in roles:
        if not (initial[role.radios] == 0).all() or not set(role.sources).issubset(retain):
            continue
        options = [mode for mode in range(1, 5)
                   if all(evaluator.scenario.hardware_specs[name].energy_modes[mode - 1]
                          for name in role.policy.hardware)]
        if not options:
            continue
        standby = min(options, key=lambda mode: data.nonwork_power_kw[role.radios, mode - 1].sum())
        changed = initial.copy()
        changed[role.radios] = standby
        candidate_power = evaluator._power_snapshot(changed, charge).rates_kw
        saved = float((original_power - candidate_power)[list(role.sources)].sum())
        score = saved * working_fraction[role.radios].mean() * (1. + 50. * burden[list(role.sources)].sum())
        if score > 0.:
            eligible.append((float(score), role, standby))
    eligible.sort(key=lambda item: (-item[0], item[1].index))
    return eligible, importance


def _initial_profiles(evaluator, commands, powered):
    batch = getattr(evaluator.flow, 'snapshot_batch', None)
    if batch is not None:
        profiles = batch(commands, powered, evaluator.coverage_required,
                         evaluator.minimum_sources, evaluator.scenario)
        if profiles is not None:
            return profiles
    snapshots = [evaluator._power_snapshot(states, powered) for states in commands]
    return (np.array([not state.failure_reason for state in snapshots]),
            np.stack([state.rates_kw for state in snapshots]))


def _screen_swaps(evaluator, frames, retain, roles, deadline):
    donors, importance = _donor_modes(evaluator, frames, retain, roles)
    selectable = [role for role in roles if role.initial_wake is not None]
    initial = frames[0]['states']
    powered = frames[0]['remaining'] > BATTERY_EPSILON_KWH
    original_power = frames[0]['rates']
    banks = []
    profiles_tested = 0
    for _, donor, standby in donors[:26]:
        if perf_counter() >= deadline:
            break
        alternatives = [None, *(role for role in selectable
                                if not set(role.sources).intersection(donor.sources))]
        commands = np.tile(initial, (len(alternatives), 1))
        commands[:, donor.radios] = standby
        for index, role in enumerate(alternatives[1:], 1):
            commands[index, role.radios] = 0
        feasible, rates = _initial_profiles(evaluator, commands, powered)
        profiles_tested += len(rates)
        savings = original_power - rates
        donor_saving = savings[:, list(donor.sources)].sum(axis=1)
        score = savings @ importance
        bank = [ReserveSwap(donor, alternatives[index], standby, float(donor_saving[index]),
                            float(score[index]))
                for index in np.flatnonzero(feasible & (donor_saving > 0.))]
        bank.sort(key=lambda row: (-row.normalized_saving, -row.initial_saving_kw,
                                  -1 if row.helper is None else row.helper.index))
        if bank:
            banks.append(bank[:12])
    return banks, profiles_tested


def _swap_changes(swap, wake_minute):
    original = swap.donor.policy
    standby = (STATE_NAMES[swap.standby],) * len(original.hardware)
    states = ((0, standby),)
    if wake_minute is not None:
        states += ((wake_minute, (WORK,) * len(original.hardware)),)
    changes = {swap.donor.index: replace(original, boundaries=states)}
    if swap.helper is not None:
        changes[swap.helper.index] = swap.helper.initial_wake
    return changes


def _single_swaps(evaluator, composer, banks, retained, last_rates, target, deadline):
    trials = []
    retained = list(retained)

    def replay(swap, wake_minute):
        changes = _swap_changes(swap, wake_minute)
        try:
            result = evaluator.evaluate(composer.compose(changes))
        except ValueError:
            return None
        unserved_minutes = max(0, target - (result.first_failure_minute or target))
        reserve = result.remaining_energy_kwh[retained] - last_rates * (unserved_minutes / 60.)
        rank = (-result.last_feasible_minute, -int(np.count_nonzero(reserve > BATTERY_EPSILON_KWH)),
                -float(reserve.sum()))
        trial = SwapTrial(swap, wake_minute, changes, result, rank)
        trials.append(trial)
        return result

    for ordinal in range(max(map(len, banks), default=0)):
        for bank in banks:
            if ordinal >= len(bank) or perf_counter() >= deadline:
                continue
            swap = bank[ordinal]
            result = replay(swap, None)
            anchor = result.first_failure_minute if result else None
            if not anchor or perf_counter() >= deadline:
                continue
            if not np.all(result.remaining_energy_kwh[list(swap.donor.sources)] > BATTERY_EPSILON_KWH):
                continue
            awake = replay(swap, anchor)
            if (awake is not None and awake.last_feasible_minute < anchor and anchor >= 3
                    and perf_counter() < deadline):
                corrected = max(1, min(anchor - 1, awake.first_failure_minute or anchor - 1))
                replay(swap, corrected)
        if perf_counter() >= deadline:
            break
    trials.sort(key=lambda trial: trial.rank)
    return trials


def _best_compound(evaluator, composer, trials, retained, initial_minute, deadline):
    groups = {}
    for trial in trials:
        choices = groups.setdefault(trial.swap.donor.index, [])
        if len(choices) < 5 and trial.result.last_feasible_minute >= initial_minute - 6:
            choices.append(trial)
    candidates = 0
    best = None
    best_rank = (np.inf,)
    for first, second in combinations(groups.values(), 2):
        for left, right in product(first, second):
            if perf_counter() >= deadline:
                return best, candidates
            if any(group in right.changes and right.changes[group] != policy
                   for group, policy in left.changes.items()):
                continue
            combined = composer.compose({**left.changes, **right.changes})
            try:
                result = evaluator.evaluate(combined)
            except ValueError:
                continue
            candidates += 1
            reserve = result.remaining_energy_kwh[list(retained)]
            score = (-result.last_feasible_minute, -int(np.count_nonzero(reserve > BATTERY_EPSILON_KWH)),
                     -round(float(reserve.sum()), 9))
            if score < best_rank:
                best, best_rank = (combined, result, left, right), score
    return best, candidates


def repair_initial_roles(evaluator, schedule, *, seconds):
    """围绕电池耗尽时刻，保留可行的单项和多项设备调整。"""
    started = perf_counter()
    deadline = started + seconds
    initial = evaluator.evaluate(schedule)
    stats = dict(method='cross_site_reserve', budget_seconds=seconds)
    if seconds < .72 or not initial.first_failure_minute:
        return SearchResult(schedule, initial, initial, {**stats, 'status': 'no_budget_or_terminal_cutoff'})
    frames = evaluator.diagnostic_frames(schedule)
    cases = _flexible_source_cases(evaluator, frames, started + min(.13, .18 * seconds))
    if not cases:
        return SearchResult(schedule, initial, initial, {**stats, 'status': 'no_terminal_case'})
    retained = cases[0]
    policies = split_group_policies(schedule, evaluator.scenario)
    composer = PolicyComposer(policies, evaluator.hardware_names, validator=evaluator.boundary_validator)
    roles = _radio_roles(evaluator, policies)
    banks, profiles = _screen_swaps(evaluator, frames, retained, roles, started + .19 * seconds)
    proposal_stop = started + max(.26, .34 * seconds)
    singles = _single_swaps(evaluator, composer, banks, retained, frames[-2]['rates'][list(retained)],
                            initial.first_failure_minute, proposal_stop)
    compound, pairs = _best_compound(evaluator, composer, singles, retained, initial.last_feasible_minute,
                                     proposal_stop)
    stats.update(terminal_sources=[evaluator.source_names[site] for site in retained],
                 profiles_screened=profiles, single_replays=len(singles), pair_replays=pairs,
                 proposal_seconds=perf_counter() - started)
    best_plan, best = schedule, initial
    if singles and singles[0].result.last_feasible_minute > initial.last_feasible_minute:
        single = singles[0]
        best_plan = composer.compose(single.changes).materialize()
        best = single.result
        stats['selected_single'] = dict(
            donor=single.swap.donor.policy.hardware, wake_minute=single.wake_minute,
            helper=single.swap.helper.policy.hardware if single.swap.helper is not None else (),
            early_saving_kw=single.swap.initial_saving_kw, verified_minute=best.last_feasible_minute)
    if compound is None or deadline - perf_counter() < .20:
        return SearchResult(best_plan, initial, best, {**stats, 'status': 'no_usable_pair'})

    candidate, raw, left, right = compound
    stats['role_edits'] = [
        dict(donor=trial.swap.donor.policy.hardware, wake_minute=trial.wake_minute,
             helper=trial.swap.helper.policy.hardware if trial.swap.helper is not None else (),
             early_saving_kw=trial.swap.initial_saving_kw,
             isolated_end_minute=trial.result.last_feasible_minute)
        for trial in (left, right)]
    stats['before_retime'] = raw.last_feasible_minute
    timed = retime_events(evaluator, candidate.materialize(), seconds=min(.12, deadline - perf_counter()))
    retimed = timed.best_result
    stats['after_retime'] = retimed.last_feasible_minute
    if retimed.last_feasible_minute > best.last_feasible_minute:
        best_plan, best = timed.schedule, retimed
    if (retimed.last_feasible_minute >= max(initial.last_feasible_minute - 1, raw.last_feasible_minute)
            and deadline - perf_counter() >= .23):
        repaired = repair_flexible_outages(
            evaluator, timed.schedule, seconds=deadline - perf_counter(), limit=1, span=0,
            profiles_per_mask=30, use_wide_retention=False, strict_first=False,
            max_paths=36, bank_share=.74, continue_gains=1, integer_seconds=.15)
        stats['cohort'] = repaired.stats
        if repaired.best_result.last_feasible_minute > best.last_feasible_minute:
            best_plan, best = repaired.schedule, repaired.best_result
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(best_plan, initial, best, stats)

