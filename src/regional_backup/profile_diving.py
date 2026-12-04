"""逐步固定 LP 的配置选择，得到一条完整且衔接合法的路径。"""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from .profile_dispatch import _model, _phases, _schedule_from_columns
from .profile_quick import _flexible_source_cases
from .search import SearchResult


def _dive(highspy, evaluator, phases, target, deadline, *, strict):
    rows, upper, objective, offsets, minutes = _model(
        evaluator, phases, target, relax_depletion_boundary=not strict)
    count = len(upper)
    minimum = np.zeros(count)
    minimum[minutes] = 1.
    solver = highspy.Highs()
    solver.setOptionValue('output_flag', False)
    solver.setOptionValue('threads', 1)
    solver.setOptionValue('solver', 'simplex')
    solver.addVars(count, minimum, upper)
    solver.changeColsCost(count, np.arange(count, dtype=np.int32), objective)
    rows.write(solver)
    fixed = set()
    rejected = 0
    rejected_values = []
    last_column = None
    last_phase = None
    record = dict(profile_count=int(offsets[-1]), phases=len(phases), strict_outages=strict)

    while perf_counter() < deadline:
        solver.setOptionValue('time_limit', max(0., deadline - perf_counter()))
        solver.run()
        status = solver.getModelStatus()
        if status == highspy.HighsModelStatus.kInfeasible:
            if last_column is None:
                break
            # 只撤销最近一次固定选择，并在当前分支禁用它，再求解剩余配置的连续松弛。
            solver.changeColBounds(last_column, 0., 0.)
            fixed.remove(last_phase)
            rejected += 1
            rejected_values.append((last_phase, last_column - int(offsets[last_phase])))
            last_column = last_phase = None
            continue
        if status != highspy.HighsModelStatus.kOptimal:
            break
        if len(fixed) == len(phases):
            # 各阶段配置都已固定，只剩各段时长需要按整数求解。
            solver.setOptionValue('solver', 'choose')
            solver.changeColsIntegrality(len(minutes), minutes.astype(np.int32),
                                         np.ones(len(minutes), dtype=np.uint8))
            solver.setOptionValue('time_limit', max(0., deadline - perf_counter()))
            solver.run()
            solution = solver.getSolution()
            record.update(fixed_phases=len(fixed), rejected_fixes=rejected, rejected_options=rejected_values,
                          status=solver.modelStatusToString(solver.getModelStatus()))
            if not solution.value_valid:
                return None, record
            return _schedule_from_columns(evaluator, phases, offsets, minutes,
                                          solution.col_value, record), record
        values = np.asarray(solver.getSolution().col_value)
        choices = []
        for phase in range(len(phases)):
            if phase in fixed:
                continue
            left, right = int(offsets[phase]), int(offsets[phase + 1])
            column = left + int(np.argmax(values[left:right]))
            choices.append((-values[column], phase, column))
        _, last_phase, last_column = min(choices)
        solver.changeColBounds(last_column, 1., 1.)
        fixed.add(last_phase)
        solver.setOptionValue('presolve', 'off')

    record.update(fixed_phases=len(fixed), rejected_fixes=rejected, rejected_options=rejected_values,
                  status=solver.modelStatusToString(solver.getModelStatus()))
    return None, record


def repair_profile_diving(evaluator, schedule, *, seconds=4., width=45) -> SearchResult:
    """把连续分配转为每阶段一套配置，再回放整条调度。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be nonnegative and finite')
    if type(width) is not int or width < 2:
        raise ValueError('Bank width must be at least 2')
    started = perf_counter()
    stop = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    stats = dict(attempts=[], improvements=[])
    if not seconds or not initial.first_failure_minute or evaluator.scenario.prb_capacity_percent is None:
        return SearchResult(plan, initial, best, stats)
    try:
        import highspy
    except ImportError:
        return SearchResult(plan, initial, best, {**stats, 'status': 'missing_highspy'})

    frames = evaluator.diagnostic_frames(schedule)
    cases = _flexible_source_cases(evaluator, frames, started + .10 * seconds)[:2]
    for index, retained in enumerate(cases):
        now = perf_counter()
        if now >= stop:
            break
        deadline = now + (stop - now) / (len(cases) - index)
        build_stop = now + .65 * (deadline - now)
        phases = _phases(evaluator, frames, retained, width, build_stop, False)
        case = dict(sources=[evaluator.source_names[s] for s in retained], trials=[],
                    build_seconds=perf_counter() - now)
        stats['attempts'].append(case)
        if not phases:
            case['status'] = 'no_complete_profile_bank'
            continue
        for strict in (True, False):
            tick = perf_counter()
            if tick >= deadline:
                break
            solve_stop = tick + (deadline - tick) * (.50 if strict else 1.)
            candidate, info = _dive(highspy, evaluator, phases, best.last_feasible_minute + 1,
                                    solve_stop, strict=strict)
            case['trials'].append(info)
            if candidate is None:
                continue
            try:
                result = evaluator.evaluate(candidate)
            except ValueError as error:
                info['replay_error'] = str(error)
                continue
            info['replay_minute'] = result.last_feasible_minute
            if result.last_feasible_minute > best.last_feasible_minute:
                best, plan = result, candidate
                stats['improvements'].append(dict(last_feasible_minute=best.last_feasible_minute,
                                                  sources=case['sources']))
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(plan, initial, best, stats)
