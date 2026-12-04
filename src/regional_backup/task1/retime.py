"""固定 RRU 状态序列和掉电顺序，联合调整指令时刻。"""
from time import perf_counter

import numpy as np

from ..cold_milp import ModelRows
from ..policy_schedule import IndexedSchedule
from ..verification import verify_continuous_depletion


def retime_events(evaluator, schedule, *, seconds, latest_minute=None):
    """按逐站电量预算求解局部 MILP，经连续回放后才接纳改进。"""
    import highspy

    started = perf_counter()
    trace = []
    original = verify_continuous_depletion(evaluator, schedule, on_event=trace.append)
    if original["first_failure_minute"] is None:
        return schedule, original, {"status": "reached_horizon"}
    if len(trace) < 2:
        return schedule, original, {"status": "no_feasible_interval"}

    commands = evaluator.boundary_validator.normalize(schedule)
    times = np.array([frame["minute"] for frame in trace])
    event_count = len(times)
    horizon = float(evaluator.horizon_minutes)
    upper_end = horizon if latest_minute is None else min(horizon, latest_minute)
    latest_event_times = np.full(event_count, upper_end)
    latest_event_times[0] = 0.

    # 第 i 段持续 t[i + 1] − t[i] 分钟，该段功率由原轨迹提供。
    rows = ModelRows()
    for i in range(1, event_count):
        minimum_gap = 1e-6 if i < event_count - 1 else 0.
        rows.add([i - 1, i], [-1., 1.], lower=minimum_gap)

    # 中途掉电的站在掉电时恰好用完电量。其余站在最后一段仍须满足电量预算。
    rates_per_minute = np.stack([frame["snapshot"].rates_kw for frame in trace[:-1]]) / 60.
    for source, initial_energy in enumerate(evaluator.arrays.initial_energy_kwh):
        outage = next((i for i, frame in enumerate(trace) if not frame["alive"][source]), None)
        internal_outage = outage is not None and outage < event_count - 1
        stop = outage if internal_outage else event_count - 1
        rates = rates_per_minute[:stop, source]
        # 把每段的功率系数分别累加到两个端点上，得到时间变量的线性行。
        coefficients = np.r_[-rates, 0.] + np.r_[0., rates]
        lower = initial_energy if internal_outage else -np.inf
        upper_energy = initial_energy if internal_outage else initial_energy - 1e-8
        rows.add(np.arange(stop + 1), coefficients, lower=lower, upper=upper_energy)

    # 有指令的事件取整数分钟，纯掉电事件保留小数分钟。
    command_events = [i for i, minute in enumerate(times[:-1]) if minute in commands]
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("threads", 1)
    solver.setOptionValue("time_limit", max(.01, seconds - (perf_counter() - started)))
    solver.setOptionValue("mip_feasibility_tolerance", 1e-8)
    solver.addVars(event_count, np.zeros(event_count), latest_event_times)
    solver.changeColCost(event_count - 1, -1.)
    solver.changeColsIntegrality(len(command_events), np.array(command_events, dtype=np.int32),
                                 np.ones(len(command_events), dtype=np.uint8))
    rows.write(solver)
    solver.run()

    result = solver.getSolution()
    status = {"status": solver.modelStatusToString(solver.getModelStatus()),
              "event_count": event_count, "command_count": len(command_events),
              "seconds": perf_counter() - started}
    if not result.value_valid:
        return schedule, original, status

    new_minutes = [round(result.col_value[i]) for i in command_events]
    command_states = np.stack([trace[i]["states"] for i in command_events])
    names = evaluator.hardware_names
    index_by_name = {name: i for i, name in enumerate(names)}
    candidate = IndexedSchedule(new_minutes, command_states, names, index_by_name)
    try:
        checked = verify_continuous_depletion(evaluator, candidate)
    except ValueError as exc:
        status["invalid_schedule"] = str(exc)
        return schedule, original, status
    status.update(proposed_end=float(result.col_value[-1]), checked=checked,
                  command_changes=dict(zip((int(times[i]) for i in command_events), new_minutes)))
    candidate_end = checked["first_failure_minute"]
    if candidate_end is None or candidate_end > original["first_failure_minute"]:
        return candidate, checked, status
    return schedule, original, status
