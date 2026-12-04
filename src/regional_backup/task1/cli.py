"""Task 1 命令入口。读取输入、选择运行阶段、保存调度和验收报告。"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

from ..schedule_io import read_schedule, write_schedule
from .pipeline import (
    compare_commands,
    load_task1,
    replay,
    reproduce,
    search_configurations,
    solve,
    write_verified,
)


VERIFIED_MINUTE = 810


def _positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("秒数必须是有限正数")
    return seconds


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, description):
        entry = commands.add_parser(name, help=description, description=description)
        entry.add_argument("--inputs", type=Path, default=Path("data/input_snapshot"))
        entry.add_argument("--evidence", type=Path, default=Path("evidence"))
        return entry

    verify = add("verify", "连续回放一份调度，并交叉核对整数分钟结果。")
    verify.add_argument("--schedule", type=Path, help="调度 CSV，默认使用随包的验收方案。")
    verify.add_argument("--claim", type=int, help="检查指定整数分钟是否仍可服务。")
    verify.add_argument("--bound", action="store_true", help="同时复核全局上界证书。")
    verify.add_argument("--output", type=Path, help="保存验收 JSON 的新文件路径。")

    bound = add("bound", "用六份冻结输入重新核对上界证书。")
    bound.add_argument("--output", type=Path, help="保存证书复核 JSON 的新文件路径。")

    rebuild = add("reproduce", "拼接两份归档候选，再跑最终的调时 MILP。")
    rebuild.add_argument("--output", type=Path, required=True, help="保存调度和报告的新目录。")
    rebuild.add_argument("--seconds", type=_positive_seconds, default=20.)

    fresh = add("solve", "从全开构造调度，或沿传入的调度继续搜索。")
    fresh.add_argument("--output", type=Path, required=True)
    fresh.add_argument("--seconds", type=_positive_seconds, default=10.)
    fresh.add_argument("--constructor", choices=("auto", "milp", "greedy"), default="auto")
    fresh.add_argument("--seed", type=Path, action="append", default=[])
    fresh.add_argument("--horizon", type=int, default=900)

    relays = add("relay", "从归档阶段调度重跑原实例的末段接班搜索。")
    relays.add_argument("--output", type=Path, required=True)
    relays.add_argument("--seconds", type=_positive_seconds, default=24.)

    phase = add("phase", "从已有调度生成局部配置库并运行联合 MILP。")
    phase.add_argument("--output", type=Path, required=True)
    phase.add_argument("--seconds", type=_positive_seconds, default=30.)
    phase.add_argument("--seed", type=Path)
    phase.add_argument("--donor", type=Path, action="append")
    phase.add_argument("--width", type=int, default=32)
    phase.add_argument("--radius", type=_positive_seconds, default=24.)
    phase.add_argument("--fix-prefix", type=int, default=0,
                       help="固定此分钟之前的指令。")
    return parser


def _recheck_bound(args):
    from .proof import verify_upper

    return verify_upper(args.inputs, args.evidence / "condition_log.json", args.evidence / "prices.json")


def _write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _print_result(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


def _verify(args, evaluator, audit):
    path = args.schedule or args.evidence / "verified_schedule.csv"
    plan = read_schedule(path, evaluator.scenario)
    claim = args.claim
    if args.schedule is None and claim is None:
        claim = VERIFIED_MINUTE
    checked = replay(evaluator, plan, claimed_minute=claim)
    checked.update(input_files=audit["input_files"], rule_version=audit["rule_version"],
                   schedule_sha256=sha256(path.read_bytes()).hexdigest())
    if args.bound:
        upper = _recheck_bound(args)
        feasible = checked["continuous"]["first_failure_minute"]
        excluded = upper["target_excluded_minute"]
        if feasible is None or feasible >= excluded:
            raise ValueError("调度的回放终点与独立核验的上界矛盾")
        checked.update(upper_bound=upper, interval_minutes=[feasible, excluded], gap_minutes=excluded - feasible)
    return checked


def _reproduce_saved_run(args, evaluator):
    """加载正式复现所用的历史阶段，并核对生成的逐时刻指令。"""
    scenario = evaluator.scenario
    evidence = args.evidence
    stages = {
        "reference": read_schedule(evidence / "reference.csv", scenario),
        "relay_prefix": read_schedule(evidence / "route_a.csv", scenario),
        "configuration_donor": read_schedule(evidence / "phase_profile_donor.csv", scenario),
    }
    plan, spliced, details = reproduce(evaluator, stages, seconds=args.seconds)
    verified_plan = read_schedule(evidence / "verified_schedule.csv", scenario)
    matches = compare_commands(evaluator, plan, verified_plan)
    if not matches:
        raise ValueError("复现的指令与验收版不同，请检查依赖版本和 MILP 时限")
    details["matches_verified_commands"] = matches
    return plan, spliced, details


def _generate(args, evaluator, audit, *, load_seconds, started):
    """生成候选后统一导出、回读并验收。"""
    scenario = evaluator.scenario
    command = args.command
    claim = None
    spliced = None
    search_started = perf_counter()
    if command == "reproduce":
        plan, spliced, details = _reproduce_saved_run(args, evaluator)
        claim = VERIFIED_MINUTE
    elif command == "relay":
        from .reference_relays import optimize_reference_relays

        seed = read_schedule(args.evidence / "relay_seed.csv", scenario)
        plan, _, details = optimize_reference_relays(evaluator, seed, args.seconds)
    elif command == "phase":
        seed = read_schedule(args.seed or args.evidence / "phase_seed.csv", scenario)
        donor_paths = args.donor or [
            args.evidence / "relay_seed.csv",
            args.evidence / "phase_secondary_donor.csv",
        ]
        donors = [read_schedule(path, scenario) for path in donor_paths]
        plan, details = search_configurations(evaluator, seed, donors, seconds=args.seconds, width=args.width,
                                              radius=args.radius, fix_prefix=args.fix_prefix)
    else:
        seeds = {f"seed_{i}": read_schedule(path, scenario) for i, path in enumerate(args.seed, start=1)}
        plan, details = solve(evaluator, seeds, seconds=args.seconds, constructor=args.constructor)

    verification_started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    if spliced is not None:
        write_schedule(args.output / "spliced_schedule.csv", spliced, evaluator.hardware_names)
    checked = write_verified(evaluator, plan, args.output, claimed_minute=claim)
    finished = perf_counter()
    # 时钟从读输入开始，到回读验收完成为止，含求解阶段之外的开销。
    timing = {
        "load_and_prepare": load_seconds,
        "search": verification_started - search_started,
        "write_csv_and_verify": finished - verification_started,
        "to_verified_schedule": finished - started,
    }
    checked.update(input_files=audit["input_files"], rule_version=audit["rule_version"],
                   search=details, timing_seconds=timing)
    _write_json(args.output / "report.json", checked)
    return {"output": str(args.output), "continuous": checked["continuous"],
            "schedule_sha256": checked["schedule_sha256"], "timing_seconds": timing}


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    horizon = getattr(args, "horizon", 900)
    if horizon <= 0:
        parser.error("回放时长必须大于 0")
    if args.command == "phase" and (args.width <= 0 or args.fix_prefix < 0):
        parser.error("配置库宽度必须大于 0，固定前缀不得小于 0")
    if args.output is not None and args.output.exists():
        parser.error("输出路径已存在，请指定新路径")

    try:
        if args.command == "bound":
            checked = _recheck_bound(args)
        else:
            started = perf_counter()
            evaluator, audit = load_task1(args.inputs, horizon)
            load_seconds = perf_counter() - started
            if args.command != "verify":
                _print_result(_generate(args, evaluator, audit, load_seconds=load_seconds, started=started))
                return
            checked = _verify(args, evaluator, audit)
        if args.output is not None:
            _write_json(args.output, checked)
        _print_result({key: value for key, value in checked.items() if key != "events"})
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    except ModuleNotFoundError as exc:
        if exc.name != "highspy":
            raise
        parser.exit(1, "该命令需要 highspy，请按 requirements.txt 安装依赖。\n")
