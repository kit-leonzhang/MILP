"""围绕当前服务截止时刻继续搜索，并逐步扩大修复范围。"""
from __future__ import annotations

import math
from time import perf_counter

from .event_retime import retime_events
from .profile_outages import repair_flexible_outages
from .profile_paths import repair_profile_paths
from .profile_pricing import repair_priced_profiles
from .profile_windows import repair_profile_windows
from .search import SearchResult


def continue_frontier(evaluator, schedule, *, seconds=65., max_steps=12):
    """每次确认服务延长后，先重新试探小范围修复。"""
    if not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('Search seconds must be finite and nonnegative')
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError('Step limit must be a positive integer')
    started = perf_counter()
    deadline = started + seconds
    initial = best = evaluator.evaluate(schedule)
    plan = schedule
    trace = []
    recipes = (
        ('same_states', retime_events, .50, {}),
        ('fixed_outage_cohort', repair_flexible_outages, 1.65,
         dict(limit=1, span=0, profiles_per_mask=30, use_wide_retention=False,
              strict_first=False, max_paths=95, bank_share=.68)),
        ('local_geometry', repair_profile_paths, 1.7,
         dict(width=36, max_cases=1, local_bank=True, strict_first=False,
              integer_seconds=.3, stop_at_first=False)),
        ('short_outage_moves', repair_flexible_outages, 9.,
         dict(limit=3, span=1, profiles_per_mask=24, use_wide_retention=True,
              strict_first=False, max_paths=150)),
        ('narrow_dwell_windows', repair_profile_windows, 17., dict(case_count=4, width=44)),
        ('shadow_price_expansion', repair_priced_profiles, 34.,
         dict(max_cases=4, bank_width=45, propagate=True, round_limit=2)),
    )
    for _ in range(max_steps):
        previous = best.last_feasible_minute
        if best.first_failure_minute is None:
            break
        for label, method, allocation, options in recipes:
            tick = perf_counter()
            if deadline - tick < .15:
                break
            candidate = method(evaluator, plan, seconds=min(allocation, deadline - tick), **options)
            endpoint = candidate.best_result.last_feasible_minute
            trace.append(dict(method=label, before=previous, proposed=endpoint,
                              elapsed_seconds=perf_counter() - tick, search=candidate.stats))
            if endpoint > previous:
                plan, best = candidate.schedule, candidate.best_result
                break
        if best.last_feasible_minute == previous:
            break
    return SearchResult(plan, initial, best,
                        dict(stages=trace, elapsed_seconds=perf_counter() - started))
