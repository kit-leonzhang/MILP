"""编排 Task 1 的输入、搜索、历史复现和独立验收。"""
from hashlib import sha256
from time import perf_counter

import numpy as np

from backup_optimizer.model_engine import Schedule
from ..evaluation import FrozenFlowEvaluator
from ..inputs import load_inputs
from ..schedule_io import read_schedule, write_schedule
from ..task_search import CandidateSchedules, improve_task
from ..verification import verify_continuous_depletion, verify_schedule


# 这两个时刻来自已归档实验，仅供 reproduce 重建当时的求解过程。
RECORDED_SPLICE_MINUTE = 392
RECORDED_RETIME_HORIZON = 816.
COLD_CONSTRUCTION_SHARE = .55
CRITICAL_SEARCH_SHARE = .55


def load_task1(input_folder, horizon):
    """读取六份输入。Task 1 的 PRB 容量设为无限制。"""
    scenario, audit = load_inputs(input_folder, prb_limit_percent=None)
    return FrozenFlowEvaluator(scenario, horizon_minutes=horizon), audit


def replay(evaluator, schedule, *, claimed_minute=None):
    """先逐事件算真实掉电，再用两套逐分钟实现核对整数截面。"""
    events = []
    source_by_rru = evaluator.arrays.hardware_source

    def observe(event):
        snapshot = event["snapshot"]
        powered_rrus = event["alive"][source_by_rru]
        working_rrus = (event["states"] == 0) & powered_rrus
        working_sources = np.unique(source_by_rru[working_rrus])
        profile = evaluator.flow.profile(snapshot.active_cells)
        events.append({
            "minute": event["minute"],
            "working_sources": [evaluator.source_names[i] for i in working_sources],
            "covered_grids": int(profile.covered_grids.sum()),
            "depleted_sources": event["depleted_sources"],
            "failure_reason": snapshot.failure_reason,
        })

    continuous = verify_continuous_depletion(evaluator, schedule, claimed_minute=claimed_minute,
                                             on_event=observe)
    integer_check = verify_schedule(evaluator.scenario, schedule, evaluator.horizon_minutes,
                                    include_frames=False, compiled_scalar=True)
    if continuous["passes_integer_claim"] is False:
        raise ValueError(f"调度在第 {claimed_minute} 分钟已无法服务")
    if not integer_check["independent_dual_replay"]["identical_discrete_trajectory"]:
        raise ValueError("矩阵回放与标量回放的整数轨迹不同")
    del integer_check["frames"]
    return {"continuous": continuous, "independent_integer": integer_check, "events": events}


def compare_commands(evaluator, actual, reference):
    """在两份调度的指令边界取并集，逐时刻比较完整 RRU 状态。"""
    actual_actions = CandidateSchedules(evaluator, actual)
    reference_actions = CandidateSchedules(evaluator, reference)
    boundaries = set(actual_actions.times) | set(reference_actions.times)
    for minute in boundaries:
        if not np.array_equal(actual_actions.state_at(minute), reference_actions.state_at(minute)):
            return False
    return True


def reproduce(evaluator, stages, *, seconds):
    """用两份归档候选复现正式结果。拼接后重新从第 0 分钟算电量。"""
    from .retime import retime_events

    prefix = CandidateSchedules(evaluator, stages["relay_prefix"])
    donor = CandidateSchedules(evaluator, stages["configuration_donor"])

    splice_minute = RECORDED_SPLICE_MINUTE
    spliced = prefix.splice(splice_minute, donor, splice_minute)
    splice_score = verify_continuous_depletion(evaluator, spliced)
    refined, _, model = retime_events(evaluator, spliced, seconds=seconds, latest_minute=RECORDED_RETIME_HORIZON)
    return refined, spliced, {
        "mode": "frozen_search_candidates",
        "search_candidates": {name: verify_continuous_depletion(evaluator, plan)
                              for name, plan in stages.items()},
        "splice_minute": splice_minute,
        "spliced_replay": splice_score,
        "retiming": model,
    }


def solve(evaluator, seeds, *, seconds, constructor):
    """构造首解或读取起始解，在临界事件附近修复，最后联合调时。"""
    from ..cold_start import optimize_cold

    deadline = perf_counter() + seconds
    seeds = dict(seeds)
    stages = {"mode": "warm" if seeds else "cold"}
    if not seeds:
        # 空的第 0 分钟快照沿用全开默认状态。
        seeds["all_work"] = Schedule({0: {}})
        initial = optimize_cold(evaluator, seconds=COLD_CONSTRUCTION_SHARE * seconds, method=constructor)
        seeds["constructed"] = initial.schedule
        stages["cold_construction"] = initial.stats

    search_budget = CRITICAL_SEARCH_SHARE * max(0., deadline - perf_counter())
    current, search_details = improve_task(evaluator, seeds, 1, seconds=search_budget)
    stages["critical_event_search"] = search_details
    remaining = deadline - perf_counter()
    if remaining > .05:
        try:
            from .retime import retime_events

            current, _, retiming_details = retime_events(evaluator, current, seconds=remaining)
            stages["retiming"] = retiming_details
        except ModuleNotFoundError as exc:
            if exc.name != "highspy":
                raise
            stages["retiming"] = {"status": "highspy_unavailable"}
    return current, stages


def search_configurations(evaluator, seed, donors, *, seconds, width, radius, fix_prefix):
    """在起始调度附近联合选择设备配置和切换时刻，并复算实际续航。"""
    from ..joint_phase_milp import optimize_phase_profiles

    original = verify_continuous_depletion(evaluator, seed)
    failure = original["first_failure_minute"]
    if failure is None or failure == 0:
        return seed, {"status": "no_limiting_interval", "seed_replay": original}
    alternatives = [CandidateSchedules(evaluator, donor) for donor in donors]
    solution, model = optimize_phase_profiles(
        evaluator, seed, seconds=seconds, width=width, radius=radius, minimum=max(0., failure - .001),
        split_interval=0., cross_site=True, relax_outages=True, fix_prefix=fix_prefix,
        donors=alternatives, paired_edits=True, latest_minute=float(evaluator.horizon_minutes),
    )
    return solution, {"seed_replay": original, "configuration_milp": model}


def write_verified(evaluator, plan, output, *, claimed_minute=None):
    """保存调度 CSV，再用磁盘上的指令回放验收。"""
    path = output / "schedule.csv"
    write_schedule(path, plan, evaluator.hardware_names)
    report = replay(evaluator, read_schedule(path, evaluator.scenario), claimed_minute=claimed_minute)
    report["schedule_sha256"] = sha256(path.read_bytes()).hexdigest()
    return report
