"""从场景数据构造初始调度，再按剩余预算做接班和修复。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.util import find_spec
import math
from time import perf_counter

from backup_optimizer.model_engine import Schedule

from .cold_greedy import construct_greedy
from .cold_milp import construct_milp
from .evaluation import EvaluationResult, FrozenFlowEvaluator
from .joint_repair import repair_schedule
from .search import SearchResult
from .target_repair import repair_target


QUICK_PHASE_SECONDS = 8.3
QUICK_CHAIN_SECONDS = 8.7
ROLE_BASE_SECONDS = 8.4
ROLE_SEARCH_SECONDS = 8.92
FRONTIER_PROBE_CAP_SECONDS = .52
COLD_VARIANTS = ('reference', 'adaptive', 'balanced', 'portfolio', 'relink',
                 'phase', 'priced', 'priced-quick', 'one-pass', 'extended', 'phase-path',
                 'phase-chain', 'phase-local', 'phase-reserve', 'phase-frontier', 'staged-quality',
                 'focused-quality', 'scale-aware', 'cross-site-reserve', 'scale-aware-reserve',
                 'column-quality', 'scale-column-quality')
PROFILE_VARIANTS = frozenset({'phase', 'priced', 'priced-quick', 'one-pass', 'extended',
                              'phase-path', 'phase-chain', 'phase-local', 'phase-reserve', 'phase-frontier',
                              'staged-quality', 'focused-quality', 'cross-site-reserve'})
PRICED_VARIANTS = PROFILE_VARIANTS - {'phase'}
CHAIN_VARIANTS = frozenset({'phase-chain', 'phase-local', 'phase-reserve', 'phase-frontier',
                            'cross-site-reserve'})


@dataclass
class Incumbent:
    schedule: Schedule
    evaluation: EvaluationResult
    stages: list[dict] = field(default_factory=list)
    on_improvement: Callable[[Schedule, EvaluationResult], None] | None = None

    def consider(self, stage, schedule, evaluation, seconds, details):
        improved = evaluation.last_feasible_minute > self.evaluation.last_feasible_minute
        if improved:
            self.schedule, self.evaluation = schedule, evaluation
            if self.on_improvement is not None:
                self.on_improvement(schedule, evaluation)
        self.stages.append(dict(stage=stage, candidate_minute=evaluation.last_feasible_minute,
                                best_minute=self.evaluation.last_feasible_minute,
                                elapsed_seconds=seconds, accepted=improved, details=details))
        return improved


def optimize_cold(evaluator: FrozenFlowEvaluator, *, seconds=10., method='auto',
                  repair=True, variant='adaptive', _on_incumbent=None) -> SearchResult:
    """在同一预算内构造首解、确定唤醒时刻并继续改进。"""
    constructors = {'greedy': construct_greedy, 'milp': construct_milp}
    if method not in {'auto', *constructors}:
        raise ValueError(f'Unknown construction method: {method}')
    if variant not in COLD_VARIANTS:
        raise ValueError(f'Unknown cold search variant: {variant}')
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Search seconds must be finite and nonnegative')

    if variant == 'column-quality':
        from .column_quality import optimize_column_quality

        return optimize_column_quality(evaluator, seconds=seconds, method=method, repair=repair,
                                       on_incumbent=_on_incumbent)

    if variant in {'scale-aware', 'scale-aware-reserve', 'scale-column-quality'}:
        from .energy_scaling import construct_scale_transfer

        if repair:
            proxy = 'phase-frontier' if variant == 'scale-aware' else 'cross-site-reserve'
            quality = 'column-quality' if variant == 'scale-column-quality' else 'staged-quality'
            result = construct_scale_transfer(evaluator, seconds=seconds, method=method,
                                              proxy_variant=proxy, quality_variant=quality)
        else:
            result = optimize_cold(evaluator, seconds=seconds, method=method, repair=repair,
                                   variant='staged-quality')
        result.stats['variant'] = variant
        return result

    started = perf_counter()
    deadline = started + seconds
    cap = QUICK_CHAIN_SECONDS if variant in CHAIN_VARIANTS else QUICK_PHASE_SECONDS
    reserve_variant = variant == 'cross-site-reserve'
    if reserve_variant:
        cap = ROLE_BASE_SECONDS
    quick_seconds = min(seconds, cap) if repair else seconds
    quick_deadline = started + quick_seconds
    construction_deadline = started + (.47 * quick_seconds if repair else seconds)
    all_work = Schedule({0: {}})
    baseline = evaluator.evaluate(all_work)
    best = Incumbent(all_work, baseline, on_improvement=_on_incumbent)
    primary = method
    if method == 'auto':
        primary = 'milp' if find_spec('highspy') is not None else 'greedy'
    methods = ('milp', 'greedy') if method == 'auto' and primary == 'milp' else (primary,)
    constructed_plans = []
    for name in methods:
        remaining = construction_deadline - perf_counter()
        if remaining <= 0 or best.evaluation.first_failure_minute is None:
            break
        stage_started = perf_counter()
        # 给唤醒回放和相近候选的对比留出预算。每次 MILP 只试少量静态模型。
        allocation = remaining * (.72 if name == 'milp' else .50)
        if variant in PROFILE_VARIANTS and name == 'milp':
            capped_probe = reserve_variant or (variant == 'phase-frontier' and seconds <= quick_seconds)
            probe_cap = FRONTIER_PROBE_CAP_SECONDS if capped_probe else None
            constructed = construct_milp(evaluator, seconds=min(2.6, allocation), probe_workers=5,
                                         probe_cap=probe_cap)
        else:
            constructed = constructors[name](evaluator, seconds=allocation)
        details = dict(constructed.stats)
        constructed_plans.append((constructed.best_result.last_feasible_minute, constructed.schedule))
        for candidate in details.pop('candidates', []):
            constructed_plans.append((candidate['last_feasible_minute'],
                                      Schedule({0: candidate['initial_states']})))
        best.consider(name, constructed.schedule, constructed.best_result,
                      perf_counter() - stage_started, details)
        if variant in PROFILE_VARIANTS and best.evaluation.last_feasible_minute > baseline.last_feasible_minute:
            break

    # 静态续航相近的调度，接班能力可能不同。先试几个状态不同的起点。
    wake_plans = []
    for _, plan in sorted(constructed_plans, key=lambda pair: -pair[0]):
        if all(previous.snapshots() != plan.snapshots() for previous in wake_plans):
            wake_plans.append(plan)
        if len(wake_plans) == 3:
            break
    for index, plan in enumerate(wake_plans):
        if variant in PROFILE_VARIANTS:
            break
        remaining = construction_deadline - perf_counter()
        if remaining <= 0 or best.evaluation.first_failure_minute is None:
            break
        stage_started = perf_counter()
        staged = repair_target(evaluator, plan, seconds=remaining / (len(wake_plans) - index),
                               lookback_minutes=45, coordinated=True)
        best.consider('timed_wakes', staged.schedule, staged.evaluation,
                      perf_counter() - stage_started,
                      dict(seed_minute=staged.parent_evaluation.last_feasible_minute,
                           evaluated_candidates=staged.evaluated_candidates,
                           accepted_moves=staged.accepted_moves, trace=staged.trace,
                           stop_reason=staged.stop_reason))

    construction_finished = perf_counter()
    constructed_minute = best.evaluation.last_feasible_minute
    constructed_schedule = best.schedule
    construction_stages = list(best.stages)
    guide_plans = list(wake_plans)
    quick_checkpoints = []
    if repair:
        repair_plans = [best.schedule]
        # 保留一个备选起点，因为静态续航最长的方案也可能更难接班。
        if variant not in PROFILE_VARIANTS:
            for plan in wake_plans:
                if plan.snapshots() != best.schedule.snapshots():
                    repair_plans.append(plan)
                    break
        for index, plan in enumerate(repair_plans):
            remaining = quick_deadline - perf_counter()
            if remaining <= 0 or best.evaluation.first_failure_minute is None:
                break
            if index == 1 and variant in {'balanced', 'portfolio', 'relink'}:
                from .terminal_exchange import repair_site_blocks

                stage_started = perf_counter()
                exchanged = repair_site_blocks(evaluator, best.schedule, seconds=.70 * remaining,
                                               first_gain_only=variant != 'balanced')
                progressed = best.consider('quick_site_repair', exchanged.schedule, exchanged.best_result,
                                           perf_counter() - stage_started, exchanged.stats)
                remaining = quick_deadline - perf_counter()
                if remaining <= 0 or best.evaluation.first_failure_minute is None:
                    break
                if progressed:
                    plan = best.schedule
            stage_started = perf_counter()
            refined = repair_schedule(evaluator, plan, seconds=remaining,
                                      mode='joint', include_sleep=True, fast=True)
            guide_plans.append(refined.schedule)
            best.consider('joint_repair', refined.schedule, refined.best_result,
                          perf_counter() - stage_started, refined.stats)
            quick_checkpoints.append((refined.schedule, refined.best_result))
        if variant in PROFILE_VARIANTS:
            short_run = reserve_variant or seconds <= quick_seconds
            chain = variant in CHAIN_VARIANTS and short_run
            path_fast = (variant == 'phase-path' or chain) and short_run
            _quick_blocks(evaluator, best, quick_deadline,
                          quick_transfer=variant in {'priced-quick', 'one-pass', 'extended',
                                                     'phase-path', *CHAIN_VARIANTS} and short_run,
                          stop_after_transfer_gain=path_fast, proactive_transfer=chain)
            if path_fast:
                cohort_rounds = {'phase-reserve': 1, 'phase-frontier': 2,
                                 'cross-site-reserve': 2}.get(variant, 0)
                _quick_phase_path(evaluator, best, quick_deadline, chain=chain,
                                  allow_local=variant in {'phase-local', 'phase-reserve', 'phase-frontier',
                                                          'cross-site-reserve'},
                                  cohort_rounds=cohort_rounds)
                if reserve_variant:
                    from .initial_roles import repair_initial_roles

                    role_started = perf_counter()
                    role_seconds = started + min(seconds, ROLE_SEARCH_SECONDS) - role_started
                    if role_seconds >= .72 and best.evaluation.first_failure_minute is not None:
                        shifted = repair_initial_roles(evaluator, best.schedule, seconds=role_seconds)
                        best.consider('quick_initial_role_swaps', shifted.schedule, shifted.best_result,
                                      perf_counter() - role_started, shifted.stats)

    quick_minute = best.evaluation.last_feasible_minute
    short_cap = ROLE_SEARCH_SECONDS if reserve_variant else quick_seconds
    if repair and seconds > short_cap:
        seeds = [(best.schedule, best.evaluation)]
        if variant in {'portfolio', 'relink'} or variant in PROFILE_VARIANTS:
            # 也从本次搜索早期的较好候选继续试，保留不同的接班机会。
            seeds.extend((plan, evaluation) for plan, evaluation in quick_checkpoints[:1]
                         if plan.snapshots() != best.schedule.snapshots())
        for index, (plan, evaluation) in enumerate(seeds):
            stage_started = perf_counter()
            remaining = deadline - stage_started
            if remaining <= 0 or best.evaluation.first_failure_minute is None:
                break
            # 普通修复之后，给分阶段模型单独留一部分预算。
            lane_stop = stage_started + remaining / (len(seeds) - index)
            if variant in PROFILE_VARIANTS:
                lane_stop = min(lane_stop, stage_started + 23.)
            lane = _improve_quality(evaluator, plan, evaluation, lane_stop, variant, guide_plans)
            for stage in lane.stages:
                stage['lane_seed_minute'] = evaluation.last_feasible_minute
            best.stages.extend(lane.stages)
            if lane.evaluation.last_feasible_minute > best.evaluation.last_feasible_minute:
                best.schedule, best.evaluation = lane.schedule, lane.evaluation
        if variant in PROFILE_VARIANTS:
            profile_stop = min(deadline, started + 120.) if variant in PRICED_VARIANTS else deadline
            pass_limit = 1 if variant in {'one-pass', 'phase-path', *CHAIN_VARIANTS} else None
            if variant in {'staged-quality', 'focused-quality'}:
                pass_limit = 2
            _improve_with_profiles(evaluator, best, profile_stop, pass_limit=pass_limit)
        if variant in PRICED_VARIANTS:
            from .profile_pricing import repair_priced_profiles

            stage_started = perf_counter()
            if deadline - stage_started > 3.:
                result = repair_priced_profiles(evaluator, best.schedule, seconds=min(150., deadline - stage_started))
                best.consider('priced_profile_expansion', result.schedule, result.best_result,
                              perf_counter() - stage_started, result.stats)
        if variant in {'extended', 'staged-quality', 'focused-quality'} and deadline - perf_counter() >= 10.:
            from .profile_extension import extend_profile_search

            stage_started = perf_counter()
            widths = (40,) if variant == 'focused-quality' else (40, 55, 70)
            result = extend_profile_search(evaluator, best.schedule, seconds=deadline - stage_started,
                                           widths=widths)
            best.consider('extended_profiles', result.schedule, result.best_result,
                          perf_counter() - stage_started, result.stats)

    finished = perf_counter()
    stats = dict(method=method, variant=variant, primary_constructor=primary, uses_warm_schedule=False,
                 budget_seconds=seconds, construction_seconds=construction_finished - started,
                 repair_seconds=finished - construction_finished if repair else 0.,
                 total_wall_seconds=finished - started,
                 quick_feasible_minutes=quick_minute,
                 constructed_feasible_minutes=constructed_minute,
                 constructor_stages=construction_stages,
                 repair_stages=best.stages[len(construction_stages):])
    return SearchResult(best.schedule, baseline, best.evaluation, stats, constructed_schedule)


def _quick_blocks(evaluator, best, deadline, *, quick_transfer=False, stop_after_transfer_gain=False,
                  proactive_transfer=False):
    """在短时段内交替重排整站设备和尝试局部联合修复。"""
    from .terminal_exchange import repair_site_blocks

    previous_gain = None
    while best.evaluation.first_failure_minute is not None:
        started = perf_counter()
        if deadline - started < .10:
            break
        if quick_transfer and deadline - started < .14 * QUICK_PHASE_SECONDS:
            _try_quick_transfer(evaluator, best, deadline)
            break
        previous = best.evaluation.last_feasible_minute
        exchanged = repair_site_blocks(evaluator, best.schedule, seconds=.50 * (deadline - started))
        best.consider('quick_site_repair', exchanged.schedule, exchanged.best_result,
                      perf_counter() - started, exchanged.stats)
        started = perf_counter()
        if deadline - started > 0 and best.evaluation.first_failure_minute is not None:
            refined = repair_schedule(evaluator, exchanged.schedule, seconds=deadline - started,
                                      mode='joint', include_sleep=True, fast=True)
            best.consider('quick_joint_repair', refined.schedule, refined.best_result,
                          perf_counter() - started, refined.stats)
        after_cycle = best.evaluation.last_feasible_minute
        gain = after_cycle - previous
        slower_cycle = previous_gain is not None and 0 < 3 * gain <= previous_gain
        if gain == 0 or (proactive_transfer and slower_cycle):
            if quick_transfer:
                _try_quick_transfer(evaluator, best, deadline)
            transferred = best.evaluation.last_feasible_minute > after_cycle
            if (stop_after_transfer_gain and transferred) or (gain == 0 and not transferred):
                break
        if gain > 0:
            previous_gain = gain


def _quick_phase_path(evaluator, best, deadline, *, chain=False, allow_local=False, cohort_rounds=0):
    from .profile_paths import repair_profile_paths

    parallel_bank = chain and getattr(evaluator.flow, '_batch_kernel', None) is not None
    minimum_window = .78 if parallel_bank else 1.3
    local = False
    for step in range(8 if chain else 1):
        started = perf_counter()
        remaining = deadline - started
        if remaining < (.30 if local else minimum_window) or best.evaluation.first_failure_minute is None:
            break
        first_solution = step < 2 and not local
        budget = 1.55 if local else (2.4 if first_solution else 3.)
        previous = best.evaluation.last_feasible_minute
        result = repair_profile_paths(
            evaluator, best.schedule, seconds=min(budget, remaining),
            width=36, max_cases=1, stop_at_first=first_solution, bulk=parallel_bank,
            bank_workers=4 if parallel_bank else 1, integer_seconds=.32 if chain else None,
            local_bank=local, strict_first=not local)
        stage = 'quick_local_phase_paths' if local else 'quick_legal_phase_paths'
        progressed = best.consider(stage, result.schedule, result.best_result,
                                   perf_counter() - started, result.stats)
        if local and not progressed:
            local = False
            continue
        if not progressed:
            break
        if local and _quick_restore_cohorts(evaluator, best, deadline, rounds=cohort_rounds):
            break
        local = allow_local and (local or best.evaluation.last_feasible_minute >= previous + 2)


def _quick_restore_cohorts(evaluator, best, deadline, *, rounds):
    count = 0
    while count < rounds:
        follow_up = rounds > 1 and count == rounds - 1
        if not _quick_restore_cohort(evaluator, best, deadline, follow_up=follow_up):
            break
        count += 1
    return count > 0


def _quick_restore_cohort(evaluator, best, deadline, *, follow_up=False):
    from .evaluation import BATTERY_EPSILON_KWH
    from .profile_outages import repair_flexible_outages

    if deadline - perf_counter() < .60 or not best.evaluation.first_failure_minute:
        return False
    frames = evaluator.diagnostic_frames(best.schedule)
    live_before = frames[-2]['remaining'] > BATTERY_EPSILON_KWH
    live_now = frames[-1]['remaining'] > BATTERY_EPSILON_KWH
    if (live_before & ~live_now).sum() < 3:
        return False
    started = perf_counter()
    result = repair_flexible_outages(
        evaluator, best.schedule, seconds=max(0., deadline - started), limit=1, span=0,
        profiles_per_mask=30, use_wide_retention=False, strict_first=False, max_paths=40,
        bank_share=.78, continue_gains=int(follow_up), integer_seconds=.14 if follow_up else .65)
    return best.consider('quick_cohort_phase_paths', result.schedule, result.best_result,
                         perf_counter() - started, result.stats)


def _try_quick_transfer(evaluator, best, deadline):
    from .fast_transfer import repair_fast_transfer
    from .terminal_exchange import repair_site_blocks

    started = perf_counter()
    available = deadline - started
    if available < .18:
        return
    transfer = repair_fast_transfer(evaluator, best.schedule, seconds=min(.28, .37 * available),
                                    max_edits=3, per_source=2, beam_width=3)
    best.consider('quick_reserve_transfer', transfer.schedule, transfer.best_result,
                  perf_counter() - started, transfer.stats)
    started = perf_counter()
    if started < deadline and best.evaluation.first_failure_minute is not None:
        exchanged = repair_site_blocks(evaluator, transfer.schedule, seconds=deadline - started,
                                       first_gain_only=True)
        best.consider('quick_transfer_site_repair', exchanged.schedule, exchanged.best_result,
                      perf_counter() - started, exchanged.stats)


def _improve_with_profiles(evaluator, best, deadline, *, pass_limit=None):
    from .profile_dispatch import repair_profile_dispatch

    completed = 0
    while best.evaluation.first_failure_minute is not None and (pass_limit is None or completed < pass_limit):
        started = perf_counter()
        available = deadline - started
        if available < 3.:
            break
        adjusted = repair_profile_dispatch(evaluator, best.schedule,
                                           seconds=min(55., available), bank_width=45)
        improved = best.consider('profile_dispatch', adjusted.schedule, adjusted.best_result,
                                 perf_counter() - started, adjusted.stats)
        completed += 1
        if not improved:
            break


def _improve_quality(evaluator, plan, evaluation, deadline, variant, guide_plans):
    from .reserve_transfer import repair_reserve_transfer
    from .terminal_exchange import repair_site_blocks

    lane = Incumbent(plan, evaluation)
    while perf_counter() < deadline and lane.evaluation.first_failure_minute is not None:
        before = lane.evaluation.last_feasible_minute
        started = perf_counter()
        exchanged = repair_site_blocks(evaluator, lane.schedule, seconds=.75 * (deadline - started))
        lane.consider('site_block_repair', exchanged.schedule, exchanged.best_result,
                      perf_counter() - started, exchanged.stats)
        started = perf_counter()
        if started < deadline and lane.evaluation.first_failure_minute is not None:
            # 即使整体续航暂时持平，重排也可能让接班只需修改少量设备。
            refined = repair_schedule(evaluator, exchanged.schedule, seconds=deadline - started,
                                      mode='joint', include_sleep=True, fast=True)
            lane.consider('post_block_joint_repair', refined.schedule, refined.best_result,
                          perf_counter() - started, refined.stats)
        if lane.evaluation.last_feasible_minute > before:
            continue

        started = perf_counter()
        if variant == 'reference' or deadline - started < 2.:
            break
        transfer = repair_reserve_transfer(evaluator, lane.schedule, seconds=min(6., .6 * (deadline - started)))
        lane.consider('reserve_transfer', transfer.schedule, transfer.best_result,
                      perf_counter() - started, transfer.stats)
        started = perf_counter()
        if started < deadline and lane.evaluation.first_failure_minute is not None:
            repaired = repair_site_blocks(evaluator, transfer.schedule, seconds=deadline - started)
            lane.consider('post_transfer_site_repair', repaired.schedule, repaired.best_result,
                          perf_counter() - started, repaired.stats)
        if lane.evaluation.last_feasible_minute > before:
            continue
        if variant != 'relink' or not _relink(evaluator, lane, deadline, guide_plans):
            break
    return lane


def _relink(evaluator, lane, deadline, candidates):
    """再试本次运行已生成的不同候选调度。"""
    from .cold_relink import relink_schedules

    for guide in _distinct_guides(lane.schedule, candidates):
        started = perf_counter()
        if deadline - started < 1.:
            break
        result = relink_schedules(evaluator, lane.schedule, guide, seconds=min(5., deadline - started))
        if lane.consider('relink', result.schedule, result.best_result, perf_counter() - started, result.stats):
            return True
    return False


def _distinct_guides(parent, candidates):
    """候选去重，按最新生成的顺序优先处理。"""
    current = parent.snapshots()
    seen = [current]
    guides = []
    for plan in reversed(candidates):
        snapshots = plan.snapshots()
        if snapshots not in seen:
            seen.append(snapshots)
            guides.append(plan)
    return guides
