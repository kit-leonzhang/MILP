"""复核目标时刻的联合配置不等式。"""
from __future__ import annotations

import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

from ...evaluation import FrozenFlowEvaluator
from ...inputs import load_inputs
from .conditional import TICK, build_phase_budgets, maximum_weighted_work, terminal_cohorts, verify_condition_chain
from .power_floors import SCALE, LocalFloors, combined_coverage_mask, optimistic_availability


class JointProblem:
    """为末段联合不等式构造工作站的放宽配置。"""

    def __init__(self, evaluator, trace, target, terminal, subdivision, joint_from, split_groups):
        self.minimum_sources = evaluator.minimum_sources
        self.terminal = terminal
        self.lengths, budgets_by_source = build_phase_budgets(trace, target, terminal, {}, subdivision)
        self.optional = [p for p in evaluator.source_names if p not in terminal]
        self.data = [budgets_by_source[p] for p in self.optional]
        # 终端站必须存活到目标时刻，只有一个预算选项。选项的第三项是扣除基础耗电后的余量。
        terminal_options = [budgets_by_source[name][2] for name in terminal]
        self.budget = np.array([options[0][2] for options in terminal_options], dtype=np.int64)
        lookup = LocalFloors(evaluator)
        starts = np.r_[0, np.cumsum(self.lengths[:-1])].tolist()
        phases = [next(f for f in reversed(trace["stages"]) if f["start_minute"] * TICK <= start)
                  for start in starts]
        cache = {}
        self.descriptions = []
        self.portfolios = []
        for phase in phases:
            start = phase["start_minute"]
            if start not in cache:
                names = tuple(phase["possible_sources"])
                base_rate = {p: round(phase["rate_lower_kw"][p] * SCALE) for p in names}
                extra_rate = {p: round(phase["working_rate_lower_kw"][p] * SCALE) - base_rate[p] for p in names}
                if start >= joint_from:
                    # 到联合枚举的起点后，同时检查工作站数和覆盖。起点前按单站下界放宽。
                    working_sets = [choice for k in range(self.minimum_sources, len(names) + 1)
                                    for choice in combinations(names, k)
                                    if combined_coverage_mask(lookup.source_masks[p] for p in choice).bit_count()
                                    >= evaluator.coverage_required]
                    rows = []
                    for choice in working_sets:
                        membership = [int(p in choice) for p in self.optional]
                        if split_groups:
                            portfolios = lookup.mask_draws(choice, terminal, split_groups)
                        else:
                            portfolios = [tuple(lookup.draw_when_others_idle(choice, p) if p in choice else None
                                                for p in terminal)]
                        terminal_rates = [[max(extra_rate[p], cost - base_rate[p]) if p in choice else 0
                                           for p, cost in zip(terminal, draw)] for draw in portfolios]
                        if len(terminal_rates) > 1:
                            # 证书权重非负。另一个向量逐项更低时，可以去掉成本较高的向量。
                            rate_matrix = np.asarray(sorted(set(map(tuple, terminal_rates))), dtype=np.int64)
                            keep = np.ones(len(rate_matrix), dtype=bool)
                            for i, vector in enumerate(rate_matrix):
                                if keep[i]:
                                    dominated = (rate_matrix >= vector).all(axis=1)
                                    dominated[i] = False
                                    keep[dominated] = False
                            terminal_rates = rate_matrix[keep].tolist()
                        rows.extend([*membership, *vector] for vector in terminal_rates)
                    cache[start] = (None, np.asarray(rows, dtype=np.int64))
                else:
                    rows = [[int(p == host) for p in self.optional] +
                            [extra_rate[p] if p == host else 0 for p in terminal] for host in names]
                    cache[start] = (names, np.asarray(rows, dtype=np.int64))
            names, rows = cache[start]
            self.descriptions.append(names)
            self.portfolios.append(rows)

    def _minimum_configuration_cost(self, idx, prices, multipliers):
        options = self.portfolios[idx]
        weights = [*prices, *multipliers]
        cost = [sum(weight * int(term) for weight, term in zip(weights, row)) for row in options]
        if self.descriptions[idx] is not None:
            return sum(sorted(cost)[:self.minimum_sources])
        return min(cost)

    def exact(self, prices, multipliers):
        """使用整数和分数精确比较全局需求与放宽供给。"""
        # 把工作时间权重放大到与功率整数相同的尺度，逐阶段计算最低成本。
        prices_by_phase = [[row[j] * SCALE for row in prices] for j in range(len(self.lengths))]
        demands = sum(self._minimum_configuration_cost(j, prices_by_phase[j], multipliers) * length
                      for j, length in enumerate(self.lengths))
        source = {}
        for p, data, row in zip(self.optional, self.data, prices):
            source[p] = maximum_weighted_work(self.lengths, data, [v * SCALE for v in row])
        budget = sum(a * int(b) for a, b in zip(multipliers, self.budget))
        capacity = sum(source.values()) + budget
        return {"no_legal_endpoint": demands > capacity, "joint_demand": str(demands),
                "optimistic_capacity": str(capacity), "deficit": str(demands - capacity),
                "int_source_prices": prices, "int_energy_prices": multipliers,
                "terminal": list(self.terminal), "phase_lengths": self.lengths,
                "optional_source_bound": {p: str(v) for p, v in source.items()}}


def verify_joint(certificate_path, condition_path, scenario, audit):
    """重新构造放宽配置，并逐一核对每个末段站点组合的证据。"""
    saved = json.loads(certificate_path.read_text(encoding="utf-8"))
    if saved["input_files"] != audit["input_files"]:
        raise ValueError("The joint certificate does not match the input fingerprints")
    if saved["requirement"] or not saved["all_resolved"]:
        raise ValueError("The joint certificate must establish exclusion without further conditions")
    conditional = verify_condition_chain(condition_path, scenario, audit)
    if saved["target"] != conditional["target"]:
        raise ValueError("The joint certificate and conditional proof use different horizons")
    confirmed = conditional["verified_availability_caps"]
    if any(name not in confirmed or limit < confirmed[name] for name, limit in saved["caps"].items()):
        raise ValueError("The joint certificate assumes a stricter cap than the conditional proof")
    e = FrozenFlowEvaluator(scenario, horizon_minutes=1200)
    target = int(Fraction(str(saved["target"])) * TICK)
    trace = optimistic_availability(scenario, e, refine_local=True, availability_caps=saved["caps"])
    expected = terminal_cohorts(trace, target)
    reports = {tuple(x["cohort"]): x["proof"] for x in saved["certificate"]}
    if not expected or set(expected) != set(reports) or len(reports) != len(saved["certificate"]):
        raise ValueError("Expected exactly one joint witness for every possible terminal cohort")
    checks = []
    for cohort in expected:
        problem = JointProblem(e, trace, target, cohort, saved.get("subdivision", 16),
                               saved["joint_from"], saved["split_groups"])
        record = reports[cohort]
        prices = record["int_source_prices"]
        energy = record["int_energy_prices"]
        if (len(prices) != len(problem.optional) or len(energy) != len(cohort)
                or any(len(row) != len(problem.lengths) for row in prices)):
            raise ValueError("The joint price dimensions do not match the reconstructed model")
        if any(type(v) is not int or v < 0 for row in [*prices, energy] for v in row):
            raise ValueError("All joint prices must be nonnegative integers")
        outcome = problem.exact(prices, energy)
        if not outcome["no_legal_endpoint"] or outcome != record:
            raise ValueError(f"The exact joint inequality for {cohort} did not reproduce")
        checks.append({"terminal": list(cohort), "verified": True, "exact_replay_matches_saved": True,
                       "deficit": outcome["deficit"]})
    return {"verified": bool(checks), "target": saved["target"], "terminal_checks": checks,
            "confirmed_caps": conditional["verified_availability_caps"],
            "conditional_weighted_comparisons": conditional["exact_weighted_comparisons"],
            "rounding_check": conditional["rounding_check"], "solver_required": False}


def verify_upper(input_folder: str | Path, condition_log: str | Path,
                 prices: str | Path) -> dict:
    """用输入快照、条件推导记录和整数价格复核目标时刻不可行。

    先比对输入指纹，再重建功耗和覆盖的放宽模型，依次核对条件推导及末段联合不等式。
    整个核验只做数值计算，无需求解器。
    """
    scenario, audit = load_inputs(Path(input_folder), prb_limit_percent=None)
    checked = verify_joint(Path(prices), Path(condition_log), scenario, audit)
    return {
        **checked,
        "target_excluded_minute": checked["target"],
        "exact_inequalities_verified": (
            checked["conditional_weighted_comparisons"] + len(checked["terminal_checks"])
        ),
        "input_files": audit["input_files"],
    }
