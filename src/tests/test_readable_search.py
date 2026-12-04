"""Behavioral checks for deterministic, group-aware time-neighborhood search."""
from pathlib import Path
import math
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from backup_optimizer.model_engine import Schedule, WORK, SLEEP_POWEROFF, CARRIER_SHUTDOWN
from regional_backup.search import (combine_group_policies, improve_schedule,
                                    split_group_policies)


def scenario():
    return SimpleNamespace(
        group_to_hardware={'group': ('r1', 'r2')},
        hardware_specs={'r1': SimpleNamespace(power='source'),
                        'r2': SimpleNamespace(power='source')},
        power_initial_kwh={'source': 10.0},
    )


def schedule_at(wake_minute=5):
    return Schedule({0: {'r1': SLEEP_POWEROFF, 'r2': SLEEP_POWEROFF},
                     wake_minute: {'r1': WORK, 'r2': WORK},
                     11: {'r1': CARRIER_SHUTDOWN, 'r2': CARRIER_SHUTDOWN},
                     12: {'r1': WORK, 'r2': WORK}})


class FakeEvaluator:
    """Known optimum at wake minute 7, so search quality is observable."""

    def __init__(self):
        self.scenario = scenario()
        self.hardware_names = ('r1', 'r2')
        self.source_names = ('source',)
        self.horizon_minutes = 20
        self.calls = []

    def evaluate(self, schedule):
        snapshots = schedule.snapshots()
        for values in snapshots.values():
            if values.get('r1', WORK) != values.get('r2', WORK):
                raise ValueError('Unsynchronized group')
        times = sorted(snapshots)
        if times[0] != 0 or any(b - a < 1 for a, b in zip(times, times[1:])):
            raise ValueError('No complete WORK checkpoint')
        wake = next(t for t in times if snapshots[t].get('r1', WORK) == WORK)
        score = 100 - abs(wake - 7)
        self.calls.append(schedule)
        return SimpleNamespace(last_feasible_minute=score, first_failure_minute=score + 1,
                               remaining_energy_kwh=(1.0,), failure_reason='synthetic')


class ReadableSearchTests(unittest.TestCase):
    def test_split_and_combine_preserve_snapshot_and_group_semantics(self):
        source = schedule_at()
        policies = split_group_policies(source, scenario())
        rebuilt = combine_group_policies(policies)
        for minute in range(21):
            for hardware in ('r1', 'r2'):
                self.assertEqual(source.state_at(minute, hardware), rebuilt.state_at(minute, hardware))

    def test_known_neighborhood_improves_and_preserves_group_work_bridge(self):
        evaluator = FakeEvaluator()
        result = improve_schedule(evaluator, schedule_at(), seconds=1, max_candidates=100)
        self.assertEqual(result.initial_result.last_feasible_minute, 98)
        self.assertEqual(result.best_result.last_feasible_minute, 100)
        self.assertGreaterEqual(result.stats['duration_improvements'], 1)
        self.assertEqual(result.stats['valid_candidates'], result.stats['evaluated_candidates'])
        self.assertEqual(result.stats['attempted_candidates'],
                         result.stats['structurally_invalid_candidates']
                         + result.stats['duplicate_candidates']
                         + result.stats['evaluated_candidates'])
        for candidate in evaluator.calls:
            for states in candidate.snapshots().values():
                self.assertEqual(states.get('r1', WORK), states.get('r2', WORK))

    def test_evaluated_candidate_budget_is_enforced_inside_round(self):
        evaluator = FakeEvaluator()
        result = improve_schedule(evaluator, schedule_at(), seconds=1, max_candidates=2)
        self.assertEqual(result.stats['evaluated_candidates'], 2)
        self.assertEqual(len(evaluator.calls), 3)  # Initial plus two candidates.
        self.assertEqual(result.stats['stop_reason'], 'candidate_limit')

    def test_zero_time_and_zero_candidate_limits_leave_parent_unchanged(self):
        for options in ({'seconds': 0}, {'seconds': 1, 'max_candidates': 0}):
            evaluator = FakeEvaluator()
            parent = schedule_at()
            result = improve_schedule(evaluator, parent, **options)
            self.assertIs(result.schedule, parent)
            self.assertEqual(result.stats['evaluated_candidates'], 0)
            self.assertEqual(len(evaluator.calls), 1)

    def test_invalid_budget_is_rejected_before_evaluation(self):
        for options in ({'seconds': -1}, {'seconds': math.nan},
                        {'seconds': math.inf}, {'max_candidates': -1},
                        {'max_candidates': 1.5}, {'max_candidates': True}):
            evaluator = FakeEvaluator()
            with self.assertRaises(ValueError):
                improve_schedule(evaluator, schedule_at(), **options)
            self.assertEqual(evaluator.calls, [])

    def test_empty_schedule_can_be_split_without_inventing_switches(self):
        policies = split_group_policies(Schedule(), scenario())
        self.assertEqual(policies[0].boundaries, ((0, (WORK, WORK)),))


if __name__ == '__main__':
    unittest.main()
