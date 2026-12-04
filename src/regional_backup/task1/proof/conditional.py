"""逐项重建并复核上界证明中的站点存活条件。"""
from __future__ import annotations

import json
from fractions import Fraction
from itertools import combinations

import numpy as np

from ...evaluation import FrozenFlowEvaluator
from .power_floors import SCALE, optimistic_availability

TICK = 1000  # 每分钟 1000 个时间刻度，后续计算使用整数刻度。


def terminal_cohorts(trace, target_tick):
    """枚举目标时刻所有达到最低工作站数的潜在站点组合。"""
    phase = next(p for p in reversed(trace["stages"]) if p["start_minute"] * TICK <= target_tick)
    return list(combinations(phase["possible_sources"], trace["required_sources"]))


def build_phase_budgets(trace, target, survivors, requirements, subdivision=16):
    """按时间分段，计算各站点不同末次工作阶段的放宽电量预算。

    设定必须存活时刻时，先扣除到该时刻的基础耗电。
    允许提前退出的站点，在最后工作阶段只为实际工作的时长支付基础耗电。
    """
    stages = [stage for stage in trace["stages"] if stage["start_minute"] * TICK < target]
    start_ticks = [p["start_minute"] * TICK for p in stages]
    boundaries = [0, target]
    boundaries.extend(v * TICK for v in requirements.values() if 0 < v * TICK < target)
    for left, right in zip(start_ticks, start_ticks[1:] + [target]):
        boundaries.extend(range(left, right, subdivision * TICK))
    boundaries = sorted(set(boundaries))
    lengths = [right - left for left, right in zip(boundaries, boundaries[1:])]
    considered = tuple(trace["energy_upper_kw_minutes"])
    choices = {}
    phase_idx = 0
    relevant = []
    for left in boundaries[:-1]:
        while phase_idx + 1 < len(start_ticks) and left >= start_ticks[phase_idx + 1]:
            phase_idx += 1
        relevant.append(stages[phase_idx])
    for name in considered:
        energy = round(trace["energy_upper_kw_minutes"][name] * SCALE) * TICK
        base = [0]
        extra = []
        rate = []
        for length, stage in zip(lengths, relevant):
            if name not in stage["rate_lower_kw"]:
                break
            lo = round(stage["rate_lower_kw"][name] * SCALE)
            extra.append(round(stage["working_rate_lower_kw"][name] * SCALE) - lo)
            rate.append(lo)
            base.append(base[-1] + length * lo)
        alive_until = boundaries[len(extra)]
        deadline = target if name in survivors else requirements.get(name, 0) * TICK
        if deadline > alive_until:
            raise ValueError(f"{name} cannot remain alive through its forced deadline")
        forced_phases = boundaries.index(deadline)
        reserved = base[forced_phases]
        options = [(len(extra), False, energy - reserved)] if deadline == target else []
        if deadline != target:
            if forced_phases:
                options.append((forced_phases, False, energy - reserved))
            for i in range(forced_phases, len(extra)):
                budget = energy - base[i]
                if budget <= 0:
                    break
                options.append((i + 1, True, budget))
        choices[name] = (extra, rate, options)
    return lengths, choices


def maximum_weighted_work(lengths, data, prices):
    """枚举末次工作阶段，用分数背包求该站的最大加权工作量。"""
    extra_rates, base_rates, options = data
    weighted = [i for i, price in enumerate(prices[:len(extra_rates)]) if price > 0]
    base_order = sorted(
        weighted,
        key=lambda i: (extra_rates[i] == 0, Fraction(prices[i], extra_rates[i]) if extra_rates[i] else 0),
        reverse=True,
    )
    best_work = 0
    for stop, charge_last_base, budget in options:
        if budget < 0:
            continue
        last = stop - 1 if charge_last_base else -1
        order = [i for i in base_order if i < stop and i != last]
        if last >= 0 and prices[last]:
            # 末次工作阶段若需另付基础功耗，就按新的单位耗电收益重新插入。
            cost = extra_rates[last] + base_rates[last]
            position = next((j for j, i in enumerate(order) if extra_rates[i] * prices[last] > cost * prices[i]),
                            len(order))
            order.insert(position, last)
        total = 0
        for i in order:
            cost = extra_rates[i] + (base_rates[i] if i == last else 0)
            duration = lengths[i]
            if cost and budget < cost * duration:
                duration = Fraction(budget, cost)
                total += prices[i] * duration
                break
            budget -= cost * duration
            total += prices[i] * duration
        best_work = max(best_work, total)
    return best_work


def exact_record(lengths, source_options, weights, required):
    """用精确数值比较全局需求与各站放宽供给量之和。"""
    demand = required * sum(l * v for l, v in zip(lengths, weights))
    source_max = {name: maximum_weighted_work(lengths, data, weights) for name, data in source_options.items()}
    capacity = sum(source_max.values())
    return {
        "integer_prices": weights, "interval_lengths_ticks": lengths,
        "required_weighted_work": str(demand), "optimistic_weighted_work": str(capacity),
        "weighted_deficit": str(demand - capacity),
        "source_weighted_work": {name: str(value) for name, value in source_max.items()},
        "proven_infeasible": capacity < demand,
    }


def check_rounding_budget(e):
    """检查编译后输入的双精度误差是否落在预留舍入裕度内。"""
    data = e.arrays
    exact_float = lambda x: Fraction.from_float(float(x))
    unit = Fraction(1, 2**53)
    gamma = lambda count: count * unit / (1 - count * unit)
    grid_terms = int(np.bincount(data.entry_grid).max())
    cell_terms = int(np.bincount(data.entry_cell).max())
    total_demand = sum(map(exact_float, data.grid_total_gb))
    max_prb_slope = max(map(exact_float, data.prb_slope_percent_per_gb))
    intercept_magnitude = max(map(exact_float, np.abs(data.prb_intercept_percent)))
    slopes = list(map(exact_float, data.cell_power_slope_kw))
    sensitivity = max(p * exact_float(q) / 100
                      for p, q in zip(slopes, data.prb_slope_percent_per_gb))
    positive = data.entry_weight_gb[data.entry_weight_gb > 0]
    positive_demand = data.grid_total_gb[data.grid_total_gb > 0]
    smallest_share = exact_float(positive.min()) * exact_float(positive_demand.min()) / (
        1 + sum(map(exact_float, positive)))
    if smallest_share <= Fraction(1, 2**1022):
        raise ValueError("The flow rounding calculation assumes all positive shares are normal binary64 values")
    # 权重和小区流量均非负，求和时不存在正负抵消。
    # 系数 4 覆盖乘法、除法、汇总和并列最强信号的均分误差。
    # PRB 裁剪不会放大传入的数值误差。
    allocation = 4 * gamma(grid_terms + cell_terms + 8) * total_demand * sensitivity
    power_terms = sum(abs(exact_float(x)) for row in (
        data.static_power_kw, data.hardware_intercept_kw,
        data.nonwork_power_kw.max(axis=1), data.cell_power_slope_kw) for x in row)
    conversion = gamma(16) * (max_prb_slope * total_demand + intercept_magnitude) * sum(slopes) / 100
    addition = gamma(data.hardware_count + data.cell_count + 12) * power_terms
    scale_error = gamma(2) * power_terms
    rate_error = allocation + conversion + addition + scale_error + Fraction(1, 2**990)
    energy_error = gamma(2) * 60 * SCALE * max(map(exact_float, data.initial_energy_kwh))
    if rate_error >= Fraction(1, 10**8) or energy_error >= 10:
        raise ValueError("The proof's outward rounding margin is too small for the compiled instance")
    return {"conservative_rate_error_kw": float(rate_error),
            "outward_rate_margin_kw": 1e-8,
            "energy_scaling_error_in_integer_units": float(energy_error)}


def verify_condition_chain(path, scenario, audit):
    """先验证推导本站存活上界的证据，再在后续条件中使用该上界。"""
    log = json.loads(path.read_text(encoding="utf-8"))
    if log["inputs"] != audit["input_files"] or log["inherited_caps"]:
        raise ValueError("Frozen inputs differ or the proof uses unverified inherited caps")
    e = FrozenFlowEvaluator(scenario, horizon_minutes=1200)
    checked_caps = {}
    closure = False
    count = 0
    for row in log["certificates"]:
        target = int(Fraction(str(row["target"])) * TICK)
        if target != int(Fraction(str(log["target"])) * TICK):
            raise ValueError("A conditional step has a different endpoint")
        caps = row["available_caps"]
        if any(name not in checked_caps or cap < checked_caps[name] for name, cap in caps.items()):
            raise ValueError("An availability restriction lacks a preceding implication")
        trace = optimistic_availability(scenario, e, refine_local=True, availability_caps=caps)
        evidence = row["certificate"]
        if "pointwise_first_infeasible_checkpoint" in evidence:
            checkpoint = trace["first_infeasible_checkpoint"]
            if evidence["pointwise_first_infeasible_checkpoint"] != checkpoint or checkpoint * TICK > target:
                raise ValueError("The claimed pointwise exclusion does not reproduce")
        else:
            terminal = terminal_cohorts(trace, target)
            if set(tuple(r["survivors"]) for r in evidence["terminal_cases"]) != set(terminal):
                raise ValueError("Not all terminal cohorts have a witness")
            for witness in evidence["terminal_cases"]:
                survivors = tuple(witness["survivors"])
                lengths, options = build_phase_budgets(trace, target, survivors, row["requirement"], log["subdivision"])
                prices = witness["integer_prices"]
                if len(lengths) != len(prices) or not all(type(v) is int and v >= 0 for v in prices):
                    raise ValueError("The phase price vector must contain one nonnegative integer per phase")
                check = exact_record(lengths, options, prices, e.minimum_sources)
                if check != {key: witness[key] for key in check} or not check["proven_infeasible"]:
                    raise ValueError("An exact weighted comparison failed")
                count += 1
        if row["requirement"]:
            if len(row["requirement"]) != 1:
                raise ValueError("A station-availability implication must have a single premise")
            name, clock = next(iter(row["requirement"].items()))
            if clock * TICK > target:
                raise ValueError("A station-availability premise exceeds the target horizon")
            checked_caps[name] = min(clock - 1, checked_caps.get(name, clock - 1))
        else:
            closure = True
    if bool(log["certified"]) != closure:
        raise ValueError("Declared outcome differs from the certified implications")
    return {"verified": closure, "target": log["target"], "verified_availability_caps": checked_caps,
            "exact_weighted_comparisons": count, "solver_required": False,
            "rounding_check": check_rounding_budget(e)}
