"""按区块候选能否保住一套完整可用的供电集合来比较。"""
from __future__ import annotations

from itertools import combinations
import math
from time import perf_counter

import numpy as np

from .evaluation import BATTERY_EPSILON_KWH
from .profile_dispatch import _retention_sets
from .search import SearchResult, split_group_policies
from .terminal_exchange import _rank_feeder_sites, _rebuild_block, _score, _standby_groups


def repair_scored_blocks(evaluator, schedule, *, seconds=5., beam_width=6, rank_by='retention') -> SearchResult:
    """重建候选供电集合，并保留能维持原服务时长的有用方案。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be nonnegative and finite')
    if type(beam_width) is not int or beam_width < 1:
        raise ValueError('Beam width must be a positive integer')
    if rank_by not in {'retention', 'survival', 'prb'}:
        raise ValueError('Unknown ranking for block proposals')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    best_schedule = schedule
    stats = dict(attempts=[], improvements=[], candidate_evaluations=0, rank_by=rank_by)
    if not initial.first_failure_minute or not seconds or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(best_schedule, initial, best, stats)

    frames = evaluator.diagnostic_frames(schedule)
    cases = _retention_sets(evaluator, frames, started + .10 * seconds)[:5]
    case_indices = [np.asarray(case, dtype=int) for case in cases if case]
    reference_energy = np.maximum(1e-8, evaluator.arrays.initial_energy_kwh)

    def objective(result):
        base = _score(evaluator, result)
        if rank_by == 'prb':
            return base
        energy = result.remaining_energy_kwh
        if rank_by == 'survival' or not case_indices:
            return (*base[:2], -int(np.count_nonzero(energy > BATTERY_EPSILON_KWH)), *base[2:])
        retention = min((int(np.count_nonzero(energy[case] <= BATTERY_EPSILON_KWH)),
                         -round(float(np.min(energy[case] / reference_energy[case])), 8))
                        for case in case_indices)
        return (*base[:2], retention[0], *base[2:4], retention[1], base[4])

    policies = split_group_policies(schedule, evaluator.scenario)
    positions = {name: index for index, name in enumerate(evaluator.hardware_names)}
    feeders = _rank_feeder_sites(evaluator, initial)[:5]
    blocks = list(dict.fromkeys([*cases, *combinations(feeders[:4], 2), *((site,) for site in feeders)]))
    for index, selected in enumerate(blocks):
        now = perf_counter()
        if now >= deadline or best.first_failure_minute is None:
            break
        groups = _standby_groups(evaluator, policies, set(selected), positions)
        trial_stop = now + (deadline - now) / (len(blocks) - index)
        trial = _rebuild_block(evaluator, policies, groups, trial_stop, stats, rank=objective,
                               beam_width=beam_width)
        if trial is None:
            continue
        node, proposed = trial
        row = dict(sources=[evaluator.source_names[site] for site in selected],
                   end_minute=node.result.last_feasible_minute, elapsed_seconds=perf_counter() - now)
        stats['attempts'].append(row)
        if objective(node.result) < objective(best):
            best_schedule, best = proposed, node.result
            stats['improvements'].append(row)
    stats['total_wall_seconds'] = perf_counter() - started
    return SearchResult(best_schedule, initial, best, stats)
