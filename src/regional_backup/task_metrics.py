"""用连续回放轨迹计算四项区域备电任务的指标。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .verification import verify_continuous_depletion

PEAK_CAPS = (200, 250, 300)
MEAN_CAPS = (200, 250, 300, 500)


@dataclass(frozen=True)
class ActivePrb:
    """当前在服小区的原始 PRB 统计，单位为百分比。"""

    active_cells: int
    maximum_pct: float | None
    mean_pct: float | None
    outlier_cells: int
    stddev_pp: float | None

    @property
    def outlier_fraction(self):
        return self.outlier_cells / self.active_cells if self.active_cells else None

    @property
    def outlier_limit_exceeded(self):
        # 用整数比较判定 10% 的边界，恰好占 10% 时仍达标。
        return 10 * self.outlier_cells > self.active_cells


def measure_active_prb(raw_prb_percent, active_cells):
    values = raw_prb_percent[active_cells]
    count = values.size
    if not count:
        return ActivePrb(0, None, None, 0, None)
    mean = math.fsum(values) / count
    squared = math.fsum((float(value) - mean) ** 2 for value in values)
    return ActivePrb(count, float(values.max()), mean,
                     int(np.count_nonzero(values > 3. * mean)), math.sqrt(squared / count))


def _first_at(events, test):
    return next((minute for minute, stats in events if test(stats)), None)


def _controlled_time(service_end, *breaches):
    return min([service_end, *(minute for minute in breaches if minute is not None)])


def _balance_prefix(events, end):
    """在达标前缀内统计离群小区数与 PRB 离散度。"""
    durations = (min(events[i + 1][0], end) - minute if i + 1 < len(events) else end - minute
                 for i, (minute, _) in enumerate(events))
    intervals = [(duration, stats) for (_, stats), duration in zip(events, durations)
                 if duration > 0]
    outlier_minutes = math.fsum(duration * stats.outlier_cells for duration, stats in intervals)
    dispersion_minutes = math.fsum(duration * stats.stddev_pp for duration, stats in intervals
                                    if stats.stddev_pp is not None)
    return {
        "maximum_outlier_cells": max((stats.outlier_cells for _, stats in intervals), default=None),
        "outlier_cell_minutes": outlier_minutes,
        "duration_weighted_prb_stddev_pp": dispersion_minutes / end if end else None,
        "maximum_prb_stddev_pp": max((stats.stddev_pp for _, stats in intervals
                                      if stats.stddev_pp is not None), default=None),
    }


def score_tasks(evaluator, schedule, *, peak_caps=PEAK_CAPS, mean_caps=MEAN_CAPS,
                task3_minutes=720, include_events=False):
    """回放一次，继续运行到覆盖或工作站数失效，计算四项任务的分数。

    峰值和均值按严格超限记录。Task 3 需要通过目标时刻，峰值取闭区间
    [0, task3_minutes]。Task 4 的均衡指标取达标前缀。
    """
    if evaluator.scenario.prb_capacity_percent is not None:
        raise ValueError("Task scoring needs an uncapped service evaluator")
    if not math.isfinite(task3_minutes) or task3_minutes <= 0:
        raise ValueError("Task 3 requires a positive finite endpoint")
    peak_caps, mean_caps = tuple(peak_caps), tuple(mean_caps)
    if any(not math.isfinite(cap) or cap <= 0 for cap in peak_caps + mean_caps):
        raise ValueError("PRB limits must be positive and finite")

    events = []
    details = []
    terminal = None

    def observe(event):
        nonlocal terminal
        snapshot = event["snapshot"]
        minute = event["minute"]
        profile = evaluator.flow.profile(snapshot.active_cells)
        prb = measure_active_prb(profile.raw_prb_percent, snapshot.active_cells)
        if snapshot.failure_reason:
            terminal = prb
        else:
            events.append((minute, prb))
        if include_events:
            sources = evaluator.arrays.hardware_source
            working = (event["states"] == 0) & event["alive"][sources]
            details.append({
                "minute": minute, "failure_reason": snapshot.failure_reason,
                "depleted_sources": event["depleted_sources"],
                "working_sources": int(np.unique(sources[working]).size),
                "working_rrus": int(working.sum()), "working_cells": prb.active_cells,
                "maximum_prb_pct": prb.maximum_pct, "mean_prb_pct": prb.mean_pct,
                "outlier_cells": prb.outlier_cells, "outlier_fraction": prb.outlier_fraction,
                "prb_stddev_pp": prb.stddev_pp,
                "covered_grids": int(profile.covered_grids.sum()),
                "good_coverage_ratio": float(profile.covered_grids.mean()),
                "served_traffic_gb": math.fsum(profile.cell_traffic_gb),
                "unserved_traffic_gb": profile.unserved_gb,
            })

    service = verify_continuous_depletion(evaluator, schedule, on_event=observe)
    failure = service["first_failure_minute"]
    service_end = evaluator.horizon_minutes if failure is None else failure
    task1 = {"service_duration_minutes": service_end, "service_first_failure_minute": failure,
             "evaluation_horizon_reached": failure is None}

    task2 = {}
    for cap in peak_caps:
        peak_break = _first_at(events, lambda prb: prb.maximum_pct is not None and prb.maximum_pct > cap)
        task2[cap] = {
            **task1, "first_prb_breach_minute": peak_break,
            "controlled_duration_minutes": _controlled_time(service_end, peak_break),
            "prb_exceeded_at_service_failure": (
                None if terminal is None or terminal.maximum_pct is None else terminal.maximum_pct > cap),
        }

    task3_feasible = evaluator.horizon_minutes >= task3_minutes and (failure is None or failure > task3_minutes)
    eligible = [(minute, prb.maximum_pct) for minute, prb in events
                if minute <= task3_minutes and prb.maximum_pct is not None]
    peak_time, peak = max(eligible, key=lambda sample: sample[1]) if task3_feasible and eligible else (None, None)
    task3 = {**task1, "horizon_minute": task3_minutes, "feasible": task3_feasible,
             "peak_prb_pct": peak, "peak_prb_minute": peak_time}

    task4 = {}
    outlier_breach = _first_at(events, lambda prb: prb.outlier_limit_exceeded)
    for cap in mean_caps:
        mean_breach = _first_at(events, lambda prb: prb.mean_pct is not None and prb.mean_pct > cap)
        first_breach = min((t for t in (mean_breach, outlier_breach) if t is not None), default=None)
        controlled = _controlled_time(service_end, first_breach)
        task4[cap] = {
            **task1, "first_mean_breach_minute": mean_breach,
            "first_outlier_fraction_breach_minute": outlier_breach, "first_breach_minute": first_breach,
            "controlled_duration_minutes": controlled,
            "mean_exceeded_at_service_failure": (
                None if terminal is None or terminal.mean_pct is None else terminal.mean_pct > cap),
            "outlier_fraction_exceeded_at_service_failure": (
                None if terminal is None or not terminal.active_cells else terminal.outlier_limit_exceeded),
            **_balance_prefix(events, controlled),
        }

    result = {"service": service, "task1": task1, "task2": task2, "task3": task3, "task4": task4}
    if include_events:
        result["events"] = details
    return result

