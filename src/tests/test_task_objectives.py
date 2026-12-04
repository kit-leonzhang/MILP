"""Regression tests for continuous peak, fixed-horizon and mean-PRB objectives."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from regional_backup.critical_event import CriticalEventRepair
from regional_backup.task_metrics import score_tasks


class ObjectiveBoundaryTests(unittest.TestCase):
    def evaluate(self, samples, *, endpoint=720, peak=(200,), mean=(200,)):
        frames = []
        for t, values, terminal in samples:
            values = np.asarray(values, dtype=float)
            frames.append({"minute": t, "snapshot": SimpleNamespace(active_cells=values,
                           failure_reason="coverage" if terminal else "")})

        def replay(_, __, *, on_event):
            for frame in frames:
                on_event(frame)
            return {"first_failure_minute": next((t for t, _, terminal in samples if terminal), None)}

        evaluator = SimpleNamespace(scenario=SimpleNamespace(prb_capacity_percent=None), horizon_minutes=900,
                                    flow=SimpleNamespace(profile=lambda values: SimpleNamespace(raw_prb_percent=values)))
        # All cells in this fixture are online. Keep the values as the profile's
        # input without replacing the actual PRB scoring code.
        for frame in frames:
            values = frame["snapshot"].active_cells
            frame["snapshot"].active_cells = np.ones(len(values), dtype=bool)
            frame["values"] = values
        data = iter(frame["values"] for frame in frames)
        evaluator.flow.profile = lambda _: SimpleNamespace(raw_prb_percent=next(data))
        with patch("regional_backup.task_metrics.verify_continuous_depletion", replay):
            return score_tasks(evaluator, None, peak_caps=peak, mean_caps=mean, task3_minutes=endpoint)

    def test_task2_counts_fractional_first_excess_and_keeps_service_running(self):
        score = self.evaluate([(0., [200.], False), (4.625, [201.], False), (7.25, [300.], True)])["task2"][200]
        self.assertEqual(score["controlled_duration_minutes"], 4.625)
        self.assertEqual(score["first_prb_breach_minute"], 4.625)
        self.assertEqual(score["service_duration_minutes"], 7.25)

    def test_task3_includes_closed_endpoint_and_rejects_failure_there(self):
        score = self.evaluate([(0., [100.], False), (720., [251.], False), (721., [999.], False),
                               (730., [999.], True)])["task3"]
        self.assertTrue(score["feasible"])
        self.assertEqual((score["peak_prb_minute"], score["peak_prb_pct"]), (720., 251.))
        score = self.evaluate([(0., [100.], False), (720., [251.], True)])["task3"]
        self.assertFalse(score["feasible"])

    def test_task4_allows_one_outlier_in_ten_and_checks_mean_separately(self):
        score = self.evaluate([(0., [9.] + [1.] * 9, False), (2.25, [9.] * 2 + [1.] * 8, False),
                               (7., [40.] * 10, False), (9., [40.] * 10, True)], mean=(20,))["task4"][20]
        self.assertEqual(score["first_outlier_fraction_breach_minute"], 2.25)
        self.assertEqual(score["first_mean_breach_minute"], 7.)
        self.assertEqual(score["controlled_duration_minutes"], 2.25)
        self.assertEqual(score["service_duration_minutes"], 9.)


class CriticalRepairTests(unittest.TestCase):
    def test_reactivation_uses_only_an_allowed_non_sleep_mode_after_sleep_is_used(self):
        repair = object.__new__(CriticalEventRepair)
        repair.standalone = True
        repair.caps = np.array([[True] * 5, [True, True, True, True, False]])
        plan = SimpleNamespace(minutes=(0, 1, 2, 3), states=np.array([[3, 3], [0, 0], [3, 3], [3, 3]]))
        context = SimpleNamespace(_candidate=lambda _, edits: edits)
        changed = repair.legal_pulse(context, plan, [0, 1])
        np.testing.assert_array_equal(changed, [[3, 3], [0, 0], [4, 0], [4, 0]])
        np.testing.assert_array_equal(plan.states, [[3, 3], [0, 0], [3, 3], [3, 3]])

    def test_synchronized_group_changes_do_not_split_a_sleeping_group(self):
        repair = object.__new__(CriticalEventRepair)
        repair.standalone = False
        repair.sources = np.array([0, 0])
        repair.caps = np.array([[True] * 5, [True, True, True, True, False]])
        repair.data = SimpleNamespace(nonwork_power_kw=np.array([[.1, .2, .3, .4], [.1, .2, .3, .4]]))
        repair.static_key = lambda *_: (0,)
        states = np.array([2, 2])
        context = SimpleNamespace(groups=[np.array([0, 1])], state_at=lambda _: states,
                                  times=(0,), matrix=states[None])
        frame = {"alive": np.array([True])}
        moves = list(repair.changes(context, [frame], 3, 250, (), wide=True))
        self.assertEqual({edits for edits, _ in moves}, {((0, 0), (1, 0)), ((0, 4), (1, 0))})

    def test_new_sleep_for_working_group_uses_one_common_mode(self):
        repair = object.__new__(CriticalEventRepair)
        repair.standalone = False
        repair.sources = np.array([0, 0])
        repair.caps = np.array([[True, False, True, True, True],
                                [True, True, True, False, False]])
        repair.data = SimpleNamespace(nonwork_power_kw=np.ones((2, 4)))
        repair.static_key = lambda *_: (0,)
        states = np.array([0, 0])
        context = SimpleNamespace(groups=[np.array([0, 1])], state_at=lambda _: states,
                                  times=(0,), matrix=states[None])
        frame = {"alive": np.array([True])}
        moves = list(repair.changes(context, [frame], 3, 250, (), wide=False))
        self.assertIn((((0, 2), (1, 2)), True), moves)

    def test_donor_context_is_never_read_before_time_zero(self):
        repair = object.__new__(CriticalEventRepair)
        repair.e = None
        repair.deadline = float("inf")
        source = SimpleNamespace(schedule="early", identifier=1, front=lambda _: 2.)
        donor = SimpleNamespace(schedule="donor", identifier=2)
        repair.by_floor = {(250, 0): source, (250, 800): donor}
        times = []
        fake_context = SimpleNamespace(times=(0, 2), splice=lambda _a, _d, t: times.append(t))
        repair.try_plan = lambda *_: None
        with patch("regional_backup.critical_event.CandidateSchedules", return_value=fake_context):
            repair.recombine([(250, source)])
        self.assertEqual(times, [2, 17])
