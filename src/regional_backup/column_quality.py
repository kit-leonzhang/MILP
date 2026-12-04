"""从原始输入构造两条保电调度，并细化它们的合法分阶段配置。"""
from __future__ import annotations

from time import perf_counter

from .initial_roles import repair_initial_roles
from .phase_column_descent import repair_phase_columns
from .role_bridge import repair_role_bridges
from .search import SearchResult


def optimize_column_quality(evaluator, *, seconds, method, repair, on_incumbent=None):
    from .cold_start import optimize_cold

    started = perf_counter()
    deadline = started + seconds
    base = optimize_cold(evaluator, seconds=min(8.65, seconds), method=method, repair=repair,
                         variant='phase-frontier', _on_incumbent=on_incumbent)
    plan, best = base.schedule, base.best_result
    stages = list(base.stats['repair_stages'])

    def consider(label, trial, tick):
        nonlocal plan, best
        result = trial.best_result
        accepted = result.last_feasible_minute > best.last_feasible_minute
        if accepted:
            plan, best = trial.schedule, result
            if on_incumbent is not None:
                on_incumbent(plan, best)
        stages.append(dict(stage=label, candidate_minute=result.last_feasible_minute,
                           best_minute=best.last_feasible_minute, elapsed_seconds=perf_counter() - tick,
                           accepted=accepted, details=trial.stats))

    if repair and best.first_failure_minute not in (None, 0):
        now = perf_counter()
        if deadline - now >= .72:
            direct = repair_initial_roles(evaluator, base.schedule, seconds=min(2.4, deadline - now))
            consider('quality_initial_role_swaps', direct, now)
            now = perf_counter()
            bridge_budget = min(22., deadline - now - 6.)
            if bridge_budget >= 1.:
                bridge = repair_role_bridges(evaluator.fork(), base.schedule, seconds=bridge_budget,
                                             prefer_safe_relay=True)
                consider('quality_role_bridge', bridge, now)
                now = perf_counter()
                if deadline - now >= 1.:
                    refined = repair_phase_columns(evaluator.fork(), bridge.schedule, direct.schedule,
                                                    seconds=deadline - now)
                    consider('quality_phase_column_descent', refined, now)

    elapsed = perf_counter() - started
    stats = dict(base.stats, variant='column-quality', budget_seconds=seconds, uses_warm_schedule=False,
                 repair_stages=stages, quality_wall_seconds=elapsed,
                 repair_seconds=elapsed - base.stats['construction_seconds'] if repair else 0.,
                 total_wall_seconds=elapsed)
    return SearchResult(plan, base.initial_result, best, stats)

