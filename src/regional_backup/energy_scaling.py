"""针对初始电量按统一倍率变化的实例，构造可按比例恢复的冷启动方案。"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule

from .evaluation import BATTERY_EPSILON_KWH
from .profile_dispatch import Phase, _phase_checkpoints, _profile
from .profile_paths import _round_path_durations
from .search import SearchResult


def _reference_energy(evaluator):
    calibrated = evaluator.scenario.calibrated_initial_kwh
    if calibrated is not None:
        return np.asarray([calibrated[name] for name in evaluator.source_names])
    # 静态功耗为全开工作功耗的四分之一。设计电量 E=(4×静态功耗+静态功耗)×4 小时。
    return 20. * evaluator.arrays.static_power_kw


def uniform_calibration_ratio(evaluator, tolerance=.015):
    """计算各站实际电量相对四小时标定值的共同倍率。"""
    nominal = _reference_energy(evaluator)
    energy = evaluator.arrays.initial_energy_kwh
    if nominal.size == 0 or np.any(nominal <= 1e-8):
        return None
    ratios = energy / nominal
    ratio = float(np.median(ratios))
    if not math.isfinite(ratio) or ratio <= 0. or np.max(abs(ratios / ratio - 1.)) > tolerance:
        return None
    return ratio


def _projected_phases(evaluator, proxy_frames, ratio, deadline):
    checkpoints = _phase_checkpoints(proxy_frames)
    phases, centers = [], []
    for start, end in zip(checkpoints, (*checkpoints[1:], len(proxy_frames))):
        if perf_counter() >= deadline:
            return (), np.empty(0)
        frame = proxy_frames[start]
        powered = frame['remaining'] > BATTERY_EPSILON_KWH
        profile = _profile(evaluator, frame['states'], powered)
        if profile is None:
            # 只保留归一化调度中按原始规则复算仍可行的前段。
            break
        expected = ratio * (end - start)
        limit = max(2, math.ceil(expected * 1.25) + 5)
        phases.append(Phase(round(ratio * start), limit, powered, (profile,)))
        centers.append(max(1., expected))
    return tuple(phases), np.asarray(centers)


def project_scaled_schedule(evaluator, proxy_evaluator, schedule, ratio, *, seconds=.8,
                            integer_retime=True):
    """重新计算整数操作时刻，用原始电量核验每个候选。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if not math.isfinite(ratio) or ratio <= 0.:
        raise ValueError('Energy ratio must be positive and finite')
    started = perf_counter()
    deadline = started + seconds
    incumbent = Schedule({0: {}})
    initial = best = evaluator.evaluate(incumbent)
    stats = dict(scale=ratio, attempts=[])
    commands = schedule.snapshots()
    for bias in (.5, .25, .75, 0.):
        if perf_counter() >= deadline:
            break
        projected = Schedule({math.floor(ratio * start + bias): state for start, state in sorted(commands.items())})
        try:
            result = evaluator.evaluate(projected)
        except ValueError as error:
            stats['attempts'].append(dict(method='rounded_events', bias=bias, rejected=str(error)))
            continue
        stats['attempts'].append(dict(method='rounded_events', bias=bias,
                                      accepted_minute=result.last_feasible_minute))
        if result.last_feasible_minute > best.last_feasible_minute:
            incumbent, best = projected, result
    highspy = None
    if integer_retime:
        try:
            import highspy
        except ImportError:
            pass
    if highspy is not None and deadline - perf_counter() >= .14:
        frames = proxy_evaluator.diagnostic_frames(schedule)
        phases, center = _projected_phases(evaluator, frames, ratio, deadline)
        if phases and deadline - perf_counter() >= .08:
            proposed_limit = min(evaluator.horizon_minutes, round(center.sum()) - 1)
            target = max(best.last_feasible_minute + 1, min(proposed_limit, best.last_feasible_minute + 4))
            trajectory = tuple(phase.profiles[0] for phase in phases)
            for iteration, strict in enumerate((True, False)):
                now = perf_counter()
                if now >= deadline:
                    break
                proposed, record = _round_path_durations(
                    highspy, evaluator, phases, trajectory, center, target,
                    now + (.45 if iteration == 0 else 1.) * (deadline - now),
                    strict=strict, stop_at_first=False)
                stats['attempts'].append(dict(method='integer_duration', **record))
                if proposed is None:
                    continue
                try:
                    checked = evaluator.evaluate(proposed)
                except ValueError as error:
                    stats['attempts'][-1]['rejected'] = str(error)
                    continue
                stats['attempts'][-1]['accepted_minute'] = checked.last_feasible_minute
                if checked.last_feasible_minute > best.last_feasible_minute:
                    incumbent, best = proposed, checked
    stats['elapsed_seconds'] = perf_counter() - started
    return SearchResult(incumbent, initial, best, stats)


def _project_recent(evaluator, proxy, guides, ratio, deadline, quality, *, stop_near_projection=False):
    """将近期最优方案映射回原始电量的整分钟时间轴，再比较表现。"""
    projections = []
    selected = None
    finalists = []
    for proxy_minute, schedule in guides:
        remaining = deadline - perf_counter()
        if remaining <= 0. and selected is not None:
            break
        candidate = project_scaled_schedule(evaluator, proxy, schedule, ratio,
                                             seconds=max(0., min(.07, remaining)), integer_retime=False)
        raw_minute = candidate.best_result.last_feasible_minute
        projections.append(dict(normalized_minute=proxy_minute, rounded_minute=raw_minute))
        finalists.append((raw_minute, proxy_minute, schedule))
        if selected is None or raw_minute > selected.best_result.last_feasible_minute:
            selected = candidate
        # 若最新方案离连续缩放估计不到一分钟，就把快速预算留给后续搜索。
        # 已接纳的分钟都用实际电量复算。
        if stop_near_projection and len(projections) == 1 and raw_minute >= math.floor(ratio * proxy_minute) - 1:
            return selected, projections
    finalists.sort(key=lambda entry: (-entry[0], -entry[1]))
    for _, proxy_minute, schedule in finalists[:2 if quality else 1]:
        seconds = min(7. if quality else .35, deadline - perf_counter())
        if seconds < .10:
            break
        timed = project_scaled_schedule(evaluator, proxy, schedule, ratio, seconds=seconds)
        raw_minute = timed.best_result.last_feasible_minute
        projections.append(dict(normalized_minute=proxy_minute, integer_retimed_minute=raw_minute,
                                trials=timed.stats['attempts']))
        if raw_minute > selected.best_result.last_feasible_minute:
            selected = timed
    return selected, projections


def construct_scale_transfer(evaluator, *, seconds=8.4, method='auto', repair=True,
                             proxy_variant='phase-frontier', quality_variant='staged-quality'):
    """先用归一化电量从全开状态求解，再恢复原始电量。"""
    from .cold_start import QUICK_CHAIN_SECONDS, optimize_cold

    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    cross_site = proxy_variant == 'cross-site-reserve'
    quick_cap = 9.10 if cross_site else QUICK_CHAIN_SECONDS
    quality = seconds > quick_cap
    variant = quality_variant if quality else proxy_variant
    ratio = uniform_calibration_ratio(evaluator)
    if ratio is None or abs(ratio - 1.) < .025:
        return optimize_cold(evaluator, seconds=seconds, method=method, repair=repair,
                             variant=variant)
    started = perf_counter()
    stop = started + seconds
    proxy = evaluator.fork()
    normalized = evaluator.arrays.initial_energy_kwh / ratio
    nominal = _reference_energy(evaluator)
    normalized = np.where(np.isclose(normalized, nominal, rtol=2e-13, atol=2e-15), nominal, normalized)
    energy = dict(zip(evaluator.source_names, map(float, normalized)))
    proxy.scenario = replace(evaluator.scenario, power_initial_kwh=energy)
    proxy.arrays = replace(evaluator.arrays, initial_energy_kwh=normalized)
    reserve = min(16., .12 * seconds) if quality else min(.09 if cross_site else .28, seconds * .04)
    checkpoints = deque(maxlen=5 if quality else 4)

    def retain(schedule, evaluation):
        checkpoints.append((evaluation.last_feasible_minute, schedule))

    proposed = optimize_cold(proxy, seconds=max(0., stop - perf_counter() - reserve),
                             method=method, repair=repair, variant=variant, _on_incumbent=retain)
    if not checkpoints or checkpoints[-1][1] is not proposed.schedule:
        checkpoints.append((proposed.best_result.last_feasible_minute, proposed.schedule))
    result, projections = _project_recent(evaluator, proxy, reversed(checkpoints), ratio,
                                          min(stop, perf_counter() + 18.), quality,
                                          stop_near_projection=cross_site and not quality)
    plan, best = result.schedule, result.best_result
    stats = dict(result.stats, method='calibration_scaled_projection', normalizing_ratio=ratio,
                 normalized_end_minute=proposed.best_result.last_feasible_minute,
                 normalized_search=proposed.stats, projected_end_minute=best.last_feasible_minute,
                 uses_warm_schedule=False, projected_checkpoints=projections)
    fallback_budget = 9. if cross_site else 8.45
    # 分阶段候选扩展策略已在本次运行中保留快速分支并完成时间映射。
    if quality and quality_variant == 'staged-quality' and stop - perf_counter() > fallback_budget + .5:
        fast = construct_scale_transfer(evaluator, seconds=fallback_budget, method=method,
                                        repair=repair, proxy_variant=proxy_variant)
        stats['short_alternative'] = fast.stats
        if fast.best_result.last_feasible_minute > best.last_feasible_minute:
            plan, best = fast.schedule, fast.best_result
    if quality and stop - perf_counter() >= 3.:
        from .frontier_search import continue_frontier

        refinement_cap = 6. if quality_variant == 'column-quality' else 80.
        final = continue_frontier(evaluator, plan, seconds=min(refinement_cap, stop - perf_counter()))
        plan, best = final.schedule, final.best_result
        stats['original_energy_refinement'] = final.stats
    stats.update(total_wall_seconds=perf_counter() - started,
                 quick_feasible_minutes=(None if quality else best.last_feasible_minute))
    return SearchResult(plan, result.initial_result, best, stats)
