"""末段搜索难以继续改进时，尝试更早保留不同的备用电源组合。"""
from __future__ import annotations

import math
from time import perf_counter

from .profile_dispatch import _groups, _phases, _solve
from .profile_paths import _screen_paths
from .profile_pricing import _energy_prices, _expand_phase, _propagate_profiles, _receiver_weights
from .retention_cases import enumerate_retention_cases
from .search import SearchResult


def _candidate_cases(evaluator, frames, deadline, case_count):
    sets, catalog = enumerate_retention_cases(evaluator, frames, deadline,
                                             width=5, limit=max(12, case_count * 2))
    # 让前段的低耗电备用组合与最后一次掉电附近的组合一起参与比较。
    # 两站组合大多已经试过，此处优先安排至少三站的组合。
    ranked = sorted(enumerate(sets), key=lambda item: (len(item[1]) < 3, item[0]))
    return [sites for _, sites in ranked[:case_count]], catalog


def repair_retention_profiles(evaluator, schedule, *, seconds=180., case_count=12,
                              bank_width=55, rounds=2):
    """选择较小的供电站组合并扩宽配置候选库，最后用精确回放验收。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if any(type(value) is not int or value < 1 for value in (case_count, bank_width, rounds)):
        raise ValueError('Positive profile, case and round counts are required')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    audit = dict(rounds=[], improvements=[])
    if seconds == 0. or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, audit)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**audit, 'status': 'missing_highspy'})

    accelerated = getattr(evaluator.flow, '_batch_kernel', None) is not None
    for _ in range(rounds):
        now = perf_counter()
        if deadline - now < 2. or best.first_failure_minute is None:
            break
        frames = evaluator.diagnostic_frames(plan)
        target = best.last_feasible_minute + 1
        round_stop = min(deadline, now + max(20., .7 * (deadline - now)))
        cases, catalog = _candidate_cases(evaluator, frames, now + min(5., .2 * (round_stop - now)),
                                          case_count)
        record = dict(target_minute=target, catalog=catalog, probes=[], solve_trials=[])
        audit['rounds'].append(record)
        groups = _groups(evaluator, frames)
        overlaps = _receiver_weights(evaluator, groups)
        promising = []
        bank_stop = perf_counter() + .30 * (round_stop - perf_counter())
        for index, sources in enumerate(cases):
            tick = perf_counter()
            if tick >= bank_stop:
                break
            limit = tick + (bank_stop - tick) / (len(cases) - index)
            phases = _phases(evaluator, frames, sources, bank_width, limit, True,
                             bulk=accelerated, bank_workers=4 if accelerated else 1)
            note = dict(retained=[evaluator.source_names[source] for source in sources],
                        build_seconds=perf_counter() - tick)
            record['probes'].append(note)
            if not phases:
                note['status'] = 'no_complete_bank'
                continue
            linear = _energy_prices(highspy, evaluator, phases, target,
                                    min(round_stop, perf_counter() + 1.))
            if linear is None:
                note['status'] = 'no_continuous_allocation'
                continue
            prices, dwell, deficit = linear
            note.update(continuous_deficit=deficit, phase_count=len(phases),
                        profiles=sum(len(phase.profiles) for phase in phases))
            promising.append((deficit, index, phases, prices, dwell, note['retained']))

        prior = best.last_feasible_minute
        for order, (deficit, _, phases, prices, dwell, source_names) in enumerate(sorted(promising)):
            tick = perf_counter()
            if tick >= round_stop:
                break
            case_stop = tick + (round_stop - tick) / (len(promising) - order)
            trace = dict(retained=source_names, original_continuous_deficit=deficit)
            record['solve_trials'].append(trace)
            if deficit <= 1e-8:
                path, info = _screen_paths(highspy, evaluator, phases, target,
                                          min(case_stop, tick + 2.), strict=True, max_paths=256)
                trace['path'] = info
                if path is not None:
                    plan, best = path
                    audit['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                                      method='legal_path', retained=source_names))
                    break

            tick = perf_counter()
            if case_stop - tick < .55:
                continue
            price_stop = tick + .45 * (case_stop - tick)
            expanded = tuple(_expand_phase(evaluator, phase, groups, overlaps, prices, data, price_stop, True)
                             for phase, data in zip(phases, dwell))
            expanded = _propagate_profiles(evaluator, phases, expanded, prices, price_stop)
            trace['added_profiles'] = sum(len(new.profiles) - len(old.profiles)
                                          for old, new in zip(phases, expanded))
            after = _energy_prices(highspy, evaluator, expanded, target,
                                   min(case_stop, perf_counter() + .8))
            if after is not None:
                trace['expanded_continuous_deficit'] = after[2]
                if after[2] > 1e-8:
                    continue
            tick = perf_counter()
            proposed, solver = _solve(highspy, evaluator, expanded, target,
                                      tick + .80 * (case_stop - tick), relax_depletion_boundary=True,
                                      stop_at_first=True)
            trace['integer'] = solver
            if proposed is None:
                continue
            try:
                checked = evaluator.evaluate(proposed)
            except ValueError as error:
                trace['replay_error'] = str(error)
                continue
            trace['replayed_minute'] = checked.last_feasible_minute
            if checked.last_feasible_minute > best.last_feasible_minute:
                plan, best = proposed, checked
                audit['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                                 method='expanded_integer', retained=source_names))
                break
        if best.last_feasible_minute == prior:
            break
    audit['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, audit)
