"""Boundary and conservation checks for the November receiver fallback rule.

Run with the bundled Python executable. The synthetic grids isolate the flow
rule while six guard sources keep the regional service constraints feasible.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import math
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / '.python_packages')]

import numpy as np

from backup_optimizer.data_loader import RruPowerRow
from backup_optimizer.independent_replay import MatrixReplay, compare_replays
from backup_optimizer.model_engine import (
    HardwareSpec, Scenario, Schedule, SimulationConfig, WORK, CARRIER_SHUTDOWN,
    _migrate, simulate,
)
from backup_optimizer.model_inputs import ModelInputPaths

FOCUS = (0, 0)
GUARDS = tuple(f'G{i}' for i in range(6))


def instance(*, rule='strongest_signal', signals=None, weights=None,
             threshold=None, loss='retain', frozen=True):
    cells = ('A', 'B', 'C', *GUARDS)
    grids = tuple((i, 0) for i in range(10))
    signals = signals or {'A': -80., 'B': -85., 'C': -90.}
    rsrp = {FOCUS: dict(signals)}
    initial = {FOCUS: {'C': 12.}}
    for grid in grids[1:]:
        rsrp[grid] = {g: -70. for g in GUARDS}
        initial[grid] = {GUARDS[0]: 1.}
    original = deepcopy(initial)
    if weights is not None:
        original[FOCUS] = weights
    specs = {c: HardwareSpec(c, c, c, (c,), (0, 0, 0, 1), None) for c in cells}
    powers = {}
    for c in cells:
        # DONOR is deliberately absent from the dynamic cell inventory. It is
        # still present in a reference power-model slot and must be ignored.
        slots = (c, 'DONOR') if c == 'A' else (c,)
        slopes = (.05, .03) if c == 'A' else (.05,)
        powers[c] = RruPowerRow(c, (.01, .01, .01, .01), slopes, .1, slots)
    masks = {c: sum(1 << i for i, g in enumerate(grids)
                    if rsrp[g].get(c, -math.inf) >= -100) for c in cells}
    return Scenario(
        project_root=ROOT, data_dir=ROOT,
        input_paths=ModelInputPaths(ROOT / 'unused.csv', ROOT / 'unused5.csv', ROOT / 'unused.json'),
        rsrp_threshold=-100., optimization_grids=grids, grid_rsrp=rsrp,
        cell_good_grid_masks=masks, initial_grid_traffic=initial,
        total_initial_traffic=21., ignored_initial_traffic=0., opt_cells=frozenset(cells),
        out_cells=frozenset(), cell_to_hardware={c: c for c in cells}, hardware_specs=specs,
        group_to_hardware={c: (c,) for c in cells}, power_to_hardware={c: (c,) for c in cells},
        power_initial_kwh={c: 100. for c in cells}, power_static_kw={c: .01 for c in cells},
        shutdown_time_h={}, table5_coefficients={c: (1., 0.) for c in cells},
        hardware_power_models=powers, warnings=(), migration_weight_basis='original',
        migration_rsrp_threshold=-math.inf, original_grid_traffic=original,
        redistribute_on_active_change=True, migration_zero_weight_rule=rule,
        migration_zero_weight_min_rsrp=threshold,
        frozen_grid_totals={g: sum(initial[g].values()) for g in grids} if frozen else None,
        unserved_traffic_policy=loss,
    )


def replay(scenario, focus_sets):
    states = {t: {c: WORK if c in active or c in GUARDS else CARRIER_SHUTDOWN
                  for c in scenario.hardware_specs} for t, active in enumerate(focus_sets)}
    schedule = Schedule(states)
    scalar = simulate(scenario, schedule, SimulationConfig(horizon_hours=(len(focus_sets) - 1) / 60,
                                                         rsrp_threshold=-100))
    if scenario.unserved_traffic_policy == 'drop':
        assert any('permanently dropped' in text for text in scalar.assumptions)
    kernel = MatrixReplay(scenario)
    frames = []
    matrix, stats = kernel.run(schedule, len(focus_sets) - 1, on_snapshot=frames.append,
                               include_grid_traffic=True)
    compare_replays(scalar, matrix)
    return kernel, frames, stats


def focus_values(kernel, frame):
    return {c: float(frame['grid_cell_traffic'][0, kernel.ci[c]]) for c in ('A', 'B', 'C')}


class StrongestFallbackTests(unittest.TestCase):
    def test_unique_strongest_gets_all(self):
        k, frames, stats = replay(instance(), [{'A', 'B'}])
        self.assertEqual(focus_values(k, frames[0]), {'A': 12., 'B': 0., 'C': 0.})
        self.assertAlmostEqual(stats['max_flow_error'], 0.)

    def test_only_tied_strongest_share(self):
        s = instance(signals={'A': -80., 'B': -80., 'C': -90.})
        k, frames, _ = replay(s, [{'A', 'B'}])
        self.assertEqual(focus_values(k, frames[0]), {'A': 6., 'B': 6., 'C': 0.})

    def test_historical_default_is_uniform(self):
        s = instance(rule='uniform', frozen=False)
        self.assertEqual(Scenario.__dataclass_fields__['migration_zero_weight_rule'].default, 'uniform')
        self.assertIsNone(Scenario.__dataclass_fields__['frozen_grid_totals'].default)
        k, frames, _ = replay(s, [{'A', 'B'}])
        self.assertEqual(focus_values(k, frames[0]), {'A': 6., 'B': 6., 'C': 0.})

    def test_qualifying_signal_cutoff_is_strict(self):
        s = instance(signals={'A': -100., 'B': -100.1, 'C': -90.}, threshold=-100.)
        k, frames, _ = replay(s, [{'A', 'B'}])
        self.assertEqual(focus_values(k, frames[0]), {'A': 0., 'B': 0., 'C': 0.})
        self.assertEqual(float(frames[0]['grid_suspended'][0]), 12.)
        s = instance(signals={'A': -99.99, 'B': -100., 'C': -90.}, threshold=-100.)
        k, frames, _ = replay(s, [{'A', 'B'}])
        self.assertEqual(focus_values(k, frames[0]), {'A': 12., 'B': 0., 'C': 0.})

    def test_positive_weight_has_priority_even_below_fallback_cutoff(self):
        s = instance(signals={'A': -110., 'B': -80., 'C': -90.},
                     weights={'A': 1e-14, 'B': 0., 'C': 12.}, threshold=-100.)
        k, frames, _ = replay(s, [{'A', 'B'}])
        self.assertEqual(focus_values(k, frames[0]), {'A': 12., 'B': 0., 'C': 0.})

    def test_positive_weights_use_ratio_instead_of_signal(self):
        s = instance(weights={'A': 1., 'B': 3., 'C': 12.})
        k, frames, _ = replay(s, [{'A', 'B'}])
        self.assertEqual(focus_values(k, frames[0]), {'A': 3., 'B': 9., 'C': 0.})

    def test_suspended_restores_from_frozen_total(self):
        k, frames, _ = replay(instance(), [set(), {'B'}, {'A', 'B'}])
        self.assertEqual(float(frames[0]['grid_suspended'][0]), 12.)
        self.assertEqual(focus_values(k, frames[1]), {'A': 0., 'B': 12., 'C': 0.})
        self.assertEqual(focus_values(k, frames[2]), {'A': 12., 'B': 0., 'C': 0.})

    def test_reordering_and_repeated_toggles_have_no_path_dependence(self):
        s = instance()
        k1, frames1, _ = replay(s, [{'A', 'B'}, {'B'}, {'A', 'B'}, {'B'}, {'A', 'B'}])
        k2, frames2, _ = replay(s, [{'A'}, {'A', 'B'}])
        self.assertEqual(focus_values(k1, frames1[-1]), focus_values(k2, frames2[-1]))
        for frame in frames1:
            self.assertAlmostEqual(float(frame['traffic'].sum() + frame['grid_suspended'].sum()), 21.)

    def test_permanent_loss_does_not_return_and_is_path_dependent(self):
        s = instance(loss='drop')
        k, frames, stats = replay(s, [set(), {'A', 'B'}])
        self.assertEqual(focus_values(k, frames[1]), {'A': 0., 'B': 0., 'C': 0.})
        self.assertEqual(float(frames[1]['grid_suspended'][0]), 0.)
        self.assertEqual(stats['cumulative_dropped_gb'], 12.)
        direct_k, direct_frames, _ = replay(s, [{'A', 'B'}])
        self.assertEqual(focus_values(direct_k, direct_frames[0])['A'], 12.)
        self.assertNotEqual(focus_values(k, frames[-1]), focus_values(direct_k, direct_frames[-1]))

    def test_permanent_loss_when_no_zero_weight_signal_qualifies(self):
        s = instance(signals={'A': -100., 'B': -101., 'C': -90.}, threshold=-100., loss='drop')
        k, frames, stats = replay(s, [{'A', 'B'}, {'A', 'B', 'C'}])
        self.assertEqual(stats['cumulative_dropped_gb'], 12.)
        self.assertEqual(focus_values(k, frames[-1]), {'A': 0., 'B': 0., 'C': 0.})

    def test_unaffected_grids_are_not_replaced_by_frozen_reference(self):
        s = instance()
        holdings = deepcopy(s.initial_grid_traffic)
        holdings[(1, 0)] = {GUARDS[1]: 1.}
        pending = {}
        _migrate(s, holdings, pending, set(s.opt_cells) - {'C'})
        self.assertEqual(holdings[(1, 0)], {GUARDS[1]: 1.})

    def test_invalid_policies_and_frozen_shapes_rejected(self):
        for s in (replace(instance(), migration_zero_weight_rule='bad'),
                  replace(instance(), unserved_traffic_policy='bad'),
                  replace(instance(), frozen_grid_totals={FOCUS: 12.}),
                  replace(instance(), migration_zero_weight_min_rsrp=float('nan'))):
            with self.subTest(s=s):
                with self.assertRaises(ValueError):
                    MatrixReplay(s)
                with self.assertRaises(ValueError):
                    _migrate(s, deepcopy(s.initial_grid_traffic), {}, set(s.opt_cells))


if __name__ == '__main__':
    unittest.main(verbosity=2)
