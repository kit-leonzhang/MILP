"""评估已有调度，或运行热启动和冷启动优化。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time

from backup_optimizer.model_engine import Schedule

from .continuous_repair import continuous_score, repair_continuous_handoffs
from .evaluation import FrozenFlowEvaluator
from .inputs import load_inputs, RULE_VERSION
from .schedule_io import read_schedule, write_schedule
from .search import improve_schedule
from .verification import verify_continuous_depletion, verify_schedule


def _save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def _freeze_source(output_folder):
    """在每次运行的输出目录中保存源码副本和文件哈希。"""
    package = Path(__file__).parent
    target = output_folder / 'source_code'
    target.mkdir()
    files = {}
    for source in sorted(package.glob('*.py')):
        shutil.copyfile(source, target / source.name)
        files[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    project_root = Path(__file__).resolve().parents[2]
    for command in ('evaluate', 'benchmark', 'cold'):
        child = subparsers.add_parser(command)
        child.add_argument('--inputs', type=Path,
                           default=project_root / 'data/meeting_real_traffic_2026-11-18/inputs')
        if command != 'cold':
            child.add_argument('--schedule', type=Path, required=True,
                               help='Complete or incremental time_min,hardware,state CSV')
        child.add_argument('--prb-limit', default='250',
                           help='Raw PRB percentage, e.g. 250, or none for no capacity limit')
        child.add_argument('--horizon', type=int, default=1000)
        child.add_argument('--clock', choices=('continuous', 'minute'), default='continuous',
                           help='Verify real depletion times by default; minute reproduces legacy runs')
        child.add_argument('--check-continuous', dest='clock', action='store_const', const='continuous',
                           help='Use continuous depletion verification (the default)')
        if command == 'evaluate':
            child.add_argument('--repair-handoffs', action='store_true',
                               help='Try earlier wake-ups in the output copy of the CSV')
        child.add_argument('--output', type=Path, required=True)
        if command == 'benchmark':
            child.add_argument('--seconds', type=float, default=10)
            child.add_argument('--max-candidates', type=int)
            child.add_argument('--seed', type=int, default=20261119)
            child.add_argument('--method', choices=('retime', 'joint', 'portfolio'), default='retime')
        elif command == 'cold':
            from .cold_start import COLD_VARIANTS

            child.add_argument('--seconds', type=float, default=10)
            child.add_argument('--method', choices=('auto', 'greedy', 'milp'), default='auto')
            child.add_argument('--variant', choices=COLD_VARIANTS, default='adaptive')
            child.add_argument('--allocator', choices=('numpy', 'native'), default='numpy')
            child.add_argument('--compiled-verification', action='store_true',
                               help='Prepare reusable receiver indexes for independent validation')
            child.add_argument('--construct-only', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'benchmark' and args.method == 'portfolio' and args.max_candidates is not None:
        parser.error('The portfolio supports a shared wall-clock budget. Use --seconds without --max-candidates.')
    if args.clock == 'minute' and getattr(args, 'repair_handoffs', False):
        parser.error('--repair-handoffs requires continuous depletion verification')
    if args.output.exists():
        parser.error('Output folder already exists; choose a new folder to preserve the run')
    started = time.perf_counter()
    limit = None if args.prb_limit.lower() in {'none', 'inf'} else float(args.prb_limit)
    load_started = time.perf_counter()
    scenario, audit = load_inputs(args.inputs, prb_limit_percent=limit, project_root=project_root)
    input_schedule = getattr(args, 'schedule', None)
    schedule = read_schedule(input_schedule, scenario) if input_schedule is not None else None
    load_seconds = time.perf_counter() - load_started
    compile_started = time.perf_counter()
    allocator = getattr(args, 'allocator', 'numpy')
    if allocator == 'native':
        from .flow_native import NativeFrozenFlowAllocator

        evaluator = FrozenFlowEvaluator(scenario, args.horizon, allocator_factory=NativeFrozenFlowAllocator)
    else:
        evaluator = FrozenFlowEvaluator(scenario, args.horizon)
    compile_seconds = time.perf_counter() - compile_started
    args.output.mkdir(parents=True)
    if args.command == 'cold':
        from .cold_start import optimize_cold

        search = optimize_cold(evaluator, seconds=args.seconds, method=args.method,
                               repair=not args.construct_only, variant=args.variant)
    elif args.command == 'benchmark':
        if args.method == 'joint':
            from .joint_repair import repair_schedule

            search = repair_schedule(evaluator, schedule, seconds=args.seconds,
                                     max_candidates=args.max_candidates)
        elif args.method == 'portfolio':
            from .portfolio import optimize_schedule

            search = optimize_schedule(evaluator, schedule, seconds=args.seconds)
        else:
            search = improve_schedule(evaluator, schedule, seconds=args.seconds,
                                      seed=args.seed, max_candidates=args.max_candidates)
    if args.command in {'benchmark', 'cold'}:
        best_schedule = search.schedule
        best_result = search.best_result
        search_stats = {**search.stats, 'depletion_clock': 'minute'}
        initial_minutes = search.initial_result.last_feasible_minute
    else:
        best_schedule = schedule
        best_result = evaluator.evaluate(schedule)
        search_stats = None
        initial_minutes = best_result.last_feasible_minute
    continuous_repair_seconds = 0.
    handoff_moves = []
    if args.clock == 'continuous' and (search_stats is not None or getattr(args, 'repair_handoffs', False)):
        repair_started = time.perf_counter()
        chosen, candidate_check, handoff_moves = repair_continuous_handoffs(evaluator, best_schedule)
        if search_stats is not None:
            baseline = schedule if schedule is not None else Schedule()
            baseline_check = verify_continuous_depletion(evaluator, baseline)
            initial_minutes = baseline_check['last_feasible_integer_minute']
            alternatives = [(baseline, baseline_check, [])]
            constructed = search.constructed_schedule if args.command == 'cold' else None
            if constructed is not None and constructed is not best_schedule:
                alternatives.append(repair_continuous_handoffs(evaluator, constructed))
            for alternate, alternate_check, alternate_moves in alternatives:
                if continuous_score(alternate_check, args.horizon) > continuous_score(candidate_check, args.horizon):
                    chosen, candidate_check, handoff_moves = alternate, alternate_check, alternate_moves
        if chosen is not best_schedule:
            best_schedule = chosen
            best_result = evaluator.evaluate(best_schedule)
        continuous_repair_seconds = time.perf_counter() - repair_started

    schedule_path = args.output / 'schedule.csv'
    write_schedule(schedule_path, best_schedule, evaluator.hardware_names)
    verification_started = time.perf_counter()
    readback = read_schedule(schedule_path, scenario)
    compiled_verification = getattr(args, 'compiled_verification', False)
    verified = verify_schedule(scenario, readback, args.horizon, include_frames=not compiled_verification,
                               compiled_scalar=compiled_verification)
    if (best_result.last_feasible_minute != verified['last_feasible_minute']
            or best_result.first_failure_minute != verified['first_failure_minute']
            or abs(best_result.peak_raw_prb_percent - verified['peak_raw_prb_percent']) > 1e-7):
        raise AssertionError('Fast candidate screening and independent minute verification differ')
    minute_validation = {key: value for key, value in verified.items() if key != 'frames'}
    validated = dict(minute_validation, depletion_clock=args.clock)
    if args.clock == 'continuous':
        continuous = verify_continuous_depletion(
            evaluator, readback, claimed_minute=minute_validation['last_feasible_minute'])
        validated.update(continuous_depletion=continuous, integer_validation=minute_validation,
                         last_feasible_minute=continuous['last_feasible_integer_minute'],
                         first_failure_minute=continuous['first_failure_minute'],
                         failure_reason=continuous['failure_reason'],
                         peak_raw_prb_percent=continuous['peak_raw_prb_percent'],
                         minimum_good_grids=continuous['minimum_good_grids'],
                         minimum_working_sources=continuous['minimum_working_sources'])
        if args.command == 'evaluate':
            initial_minutes = (verify_continuous_depletion(evaluator, schedule)['last_feasible_integer_minute']
                               if handoff_moves else continuous['last_feasible_integer_minute'])
    verification_seconds = time.perf_counter() - verification_started
    _save_json(args.output / 'inputs_audit.json', audit)
    _save_json(args.output / 'validation.json', validated)
    source_hashes = _freeze_source(args.output)
    report = dict(command=args.command, method=getattr(args, 'method', None), rule_version=RULE_VERSION,
                  allocator=allocator,
                  compiled_verification=compiled_verification,
                  flow_policy='fixed_demand_retried_after_service_returns',
                  uses_warm_schedule=args.command == 'benchmark',
                  input_schedule=str(input_schedule.resolve()) if input_schedule is not None else None,
                  input_schedule_sha256=(hashlib.sha256(input_schedule.read_bytes()).hexdigest()
                                         if input_schedule is not None else None),
                  input_fingerprints=audit['input_files'], source_sha256=source_hashes,
                  initial_last_feasible_minute=initial_minutes,
                  depletion_clock=args.clock,
                  final_last_feasible_minute=validated['last_feasible_minute'],
                  first_failure_minute=validated['first_failure_minute'],
                  peak_raw_prb_percent=validated['peak_raw_prb_percent'],
                  timing=dict(input_and_schedule_seconds=load_seconds,
                              evaluator_compile_seconds=compile_seconds,
                              continuous_handoff_repair_seconds=continuous_repair_seconds,
                              independent_validation_seconds=verification_seconds,
                              total_wall_seconds=time.perf_counter() - started),
                  search=search_stats, evaluator=evaluator.statistics(),
                  globally_optimal=False)
    if args.clock == 'continuous':
        report['continuous_depletion'] = validated['continuous_depletion']
        report['handoff_moves'] = handoff_moves
    _save_json(args.output / 'report.json', report)
    summary_keys = ('initial_last_feasible_minute', 'final_last_feasible_minute',
                    'first_failure_minute', 'depletion_clock', 'timing', 'search')
    if args.clock == 'continuous':
        summary_keys += ('continuous_depletion', 'handoff_moves')
    print(json.dumps({key: report[key] for key in summary_keys}, ensure_ascii=False, indent=2))
    return report
