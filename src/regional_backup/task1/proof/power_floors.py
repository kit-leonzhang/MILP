"""用功耗下界和覆盖位图计算电源最乐观的可用区间。

放宽模型允许站内任意兼容的 RRU 工作组合，并让更多接收者共同分流。
实际可行轨迹也落在这个放宽模型内，所以放宽模型的不可行结论可以排除实际调度。
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np

# 功率与 kW·分钟电量都放大 10^9 倍后取整数。
# 功率向下取整，电量向上取整，并各留出一份用于覆盖浮点误差的裕度。
SCALE = 10**9
MARGIN = 10


def lower_kw(kilowatts):
    return math.floor(kilowatts * SCALE) - MARGIN


def combined_coverage_mask(masks):
    result = 0
    for mask in masks:
        result |= mask
    return result


def optimistic_availability(scenario, evaluator, *, refine_local, availability_caps=None):
    """按各站功耗下界推进，直到有电站数或最大可覆盖栅格数不足。"""
    data = evaluator.arrays
    if scenario.prb_capacity_percent is not None or scenario.out_cells:
        raise ValueError("This power floor applies to the no-cap, internal-cell scenario")
    if (scenario.min_active_rrus_per_working_power != 1
            or min(data.hardware_cell_count) < scenario.min_active_cells_per_working_rru):
        raise ValueError("The site and cell activity rules do not match the certificate")
    if any(not (values >= 0).all() for values in (
        data.entry_weight_gb, data.grid_total_gb, data.prb_slope_percent_per_gb, data.cell_power_slope_kw,
    )):
        raise ValueError("The optimistic allocation floor requires nonnegative demands, weights, and slopes")
    if max(data.initial_energy_kwh) >= 20 or max(data.static_power_kw) >= 2:
        raise ValueError("The instance exceeds the checked energy or static-power range")
    availability_caps = availability_caps or {}

    hardware_masks = [0] * data.hardware_count
    for cell_name, hardware in zip(sorted(scenario.opt_cells), data.cell_hardware):
        hardware_masks[hardware] |= scenario.cell_good_grid_masks.get(cell_name, 0)

    options = []
    source_masks = []
    source_hardware = []
    for source in range(len(evaluator.source_names)):
        hardware = np.flatnonzero(data.hardware_source == source)
        source_hardware.append(hardware)
        source_masks.append(combined_coverage_mask(hardware_masks[h] for h in hardware))
        flags = np.array([scenario.hardware_specs[evaluator.hardware_names[h]].energy_modes for h in hardware])
        off = np.min(np.where(flags, data.nonwork_power_kw[hardware], np.inf), axis=1)
        possible_off = np.flatnonzero(np.isfinite(off)).tolist()
        forced = np.flatnonzero(~np.isfinite(off)).tolist()
        choices = []
        for count in range(len(possible_off) + 1):
            for optional in combinations(possible_off, count):
                working = np.array(sorted(forced + list(optional)), dtype=int)
                active_hardware = np.zeros(hardware.size, dtype=bool)
                active_hardware[working] = True
                coverage = combined_coverage_mask(hardware_masks[h] for h in hardware[working])
                fixed = data.static_power_kw[source] + off[~active_hardware].sum()
                choices.append((coverage, active_hardware, working, fixed))
        options.append(choices)

    spent = [0] * len(options)
    # 上界使用 kW·分钟作为电量单位。只要余电为正，就保留该站。
    energies = [math.ceil(float(value) * 60 * SCALE) + MARGIN for value in data.initial_energy_kwh]
    stages = []
    previous = None
    rates = {}
    for minute in range(1201):
        possible = tuple(p for p, name in enumerate(evaluator.source_names)
                         if spent[p] < energies[p] and minute <= availability_caps.get(name, 1200))
        if possible != previous:
            previous = possible
            source_names = [evaluator.source_names[p] for p in possible]
            total_mask = combined_coverage_mask(source_masks[p] for p in possible)
            if len(possible) < evaluator.minimum_sources or total_mask.bit_count() < evaluator.coverage_required:
                return dict(upper=minute - 1, first_infeasible_checkpoint=minute,
                            possible_sources=source_names, possible_good_grids=total_mask.bit_count(),
                            required_sources=evaluator.minimum_sources, required_good_grids=evaluator.coverage_required,
                            failure='working_source_count' if len(possible) < evaluator.minimum_sources else 'coverage',
                            stages=stages, refine_local=refine_local,
                            energy_upper_kw_minutes=dict(zip(evaluator.source_names,
                                                            (value / SCALE for value in energies))))

            all_hardware_on = np.isin(data.hardware_source, possible)
            all_cells_on = all_hardware_on[data.cell_hardware]
            all_work = evaluator.flow.profile(all_cells_on).hardware_work_kw
            choices_used = {}
            rates = {}
            working_rates = {}
            for p in possible:
                other_coverage = combined_coverage_mask(source_masks[q] for q in possible if q != p)
                hardware = source_hardware[p]
                viable = [(lower_kw(fixed + all_work[hardware[working]].sum()), coverage,
                           active_hardware, working, fixed)
                          for coverage, active_hardware, working, fixed in options[p]
                          if (working.size or len(possible) > evaluator.minimum_sources)
                          and (coverage | other_coverage).bit_count() >= evaluator.coverage_required]
                viable.sort(key=lambda row: row[0])
                best = math.inf
                best_working = math.inf
                for floor, _, active_hardware, working, fixed in viable:
                    if floor >= best and floor >= best_working:
                        break
                    if refine_local and working.size and not active_hardware.all():
                        active = all_hardware_on.copy()
                        active[hardware] = active_hardware
                        work = evaluator.flow.profile(active[data.cell_hardware]).hardware_work_kw
                        floor = lower_kw(fixed + work[hardware[working]].sum())
                    if floor < best:
                        best = floor
                        choices_used[evaluator.source_names[p]] = [evaluator.hardware_names[h] for h in hardware[working]]
                    if working.size:
                        best_working = min(best_working, floor)
                if not 0 < best <= best_working < math.inf:
                    raise ValueError(f"Invalid power floors for station {evaluator.source_names[p]}")
                rates[p] = best
                working_rates[p] = best_working
            stages.append(dict(start_minute=minute, possible_sources=source_names,
                               possible_good_grids=total_mask.bit_count(),
                               spent_lower_kw_minutes={evaluator.source_names[p]: spent[p] / SCALE for p in possible},
                               rate_lower_kw={evaluator.source_names[p]: rates[p] / SCALE for p in possible},
                               working_rate_lower_kw={evaluator.source_names[p]: working_rates[p] / SCALE for p in possible},
                               optimistic_minimizer_rrus=choices_used))
        for p, rate in rates.items():
            spent[p] += rate
    raise RuntimeError('Proof horizon did not reach failure')


class LocalFloors:
    """枚举指定站点的联合 RRU 配置，估计各站工作功耗的下界。"""

    def __init__(self, evaluator):
        self.e = evaluator
        self.a = evaluator.arrays
        self.names = evaluator.source_names
        states = evaluator.boundary_validator.capabilities
        self.hardware_masks = [0] * self.a.hardware_count
        for cell, radio in zip(sorted(evaluator.scenario.opt_cells), self.a.cell_hardware):
            self.hardware_masks[radio] |= evaluator.scenario.cell_good_grid_masks.get(cell, 0)
        self.groups = {}
        self.source_masks = {}
        self.options = {}
        self.cache = {}
        self.fixed_cache = {}
        for p, name in enumerate(self.names):
            radios = np.flatnonzero(self.a.hardware_source == p)
            self.groups[name] = radios
            self.source_masks[name] = combined_coverage_mask(self.hardware_masks[i] for i in radios)
            off = np.min(np.where(states[radios, 1:], self.a.nonwork_power_kw[radios], np.inf), axis=1)
            selectable = np.flatnonzero(np.isfinite(off)).tolist()
            fixed_working = np.flatnonzero(~np.isfinite(off)).tolist()
            choices = []
            for count in range(len(selectable) + 1):
                for selected in combinations(selectable, count):
                    work = sorted([*fixed_working, *selected])
                    if not work:
                        continue
                    mask = np.zeros(radios.size, dtype=bool)
                    mask[work] = True
                    work = radios[mask]
                    coverage = combined_coverage_mask(self.hardware_masks[i] for i in work)
                    ordinary = float(self.a.static_power_kw[p] + off[~mask].sum())
                    choices.append((mask, work, coverage, ordinary))
            self.options[name] = choices


    def draw_when_others_idle(self, available, work_source):
        """固定工作站的设备组合，允许其余可用站点全部参与分流。"""
        key = tuple(available), work_source
        if key in self.cache:
            return self.cache[key]
        if len(available) < self.e.minimum_sources:
            return None
        others = combined_coverage_mask(self.source_masks[p] for p in available if p != work_source)
        radios = self.groups[work_source]
        optimistic = np.isin(self.a.hardware_source, [self.names.index(p) for p in available])
        optimistic_draw = self.e.flow.profile(optimistic[self.a.cell_hardware]).hardware_work_kw
        candidates = [(lower_kw(ordinary + optimistic_draw[work].sum()), mask, work, ordinary)
                      for mask, work, coverage, ordinary in self.options[work_source]
                      if (coverage | others).bit_count() >= self.e.coverage_required]
        best = math.inf
        for floor, mask, work, ordinary in sorted(candidates, key=lambda x: x[0]):
            if floor >= best:
                break
            active = optimistic.copy()
            active[radios] = mask
            power = self.e.flow.profile(active[self.a.cell_hardware]).hardware_work_kw
            best = min(best, lower_kw(ordinary + power[work].sum()))
        # 如果所有组合都无法覆盖足够栅格，则不为这个组合给出功耗下界。
        self.cache[key] = best if math.isfinite(best) else None
        return self.cache[key]


    def mask_draws(self, available, survivors, split_groups):
        """联立枚举指定站点的 RRU 配置，同时放宽其他站点的接收能力。"""
        from itertools import product

        key = (tuple(available), tuple(survivors), tuple(split_groups))
        if key in self.fixed_cache:
            return self.fixed_cache[key]
        groups = tuple(name for name in split_groups if name in available)
        superset = np.isin(self.a.hardware_source, [self.names.index(name) for name in available])
        group_work_rows = [self.options[name] for name in groups]
        portfolios = []
        for group_state in product(*group_work_rows):
            online = superset.copy()
            coverage_by_source = {name: self.source_masks[name] for name in available}
            selected_by_source = {}
            for name, (mask, work, coverage, ordinary) in zip(groups, group_state):
                online[self.groups[name]] = mask
                coverage_by_source[name] = coverage
                selected_by_source[name] = work, ordinary
            if combined_coverage_mask(coverage_by_source.values()).bit_count() < self.e.coverage_required:
                continue
            local_load = self.e.flow.profile(online[self.a.cell_hardware]).hardware_work_kw
            floors = []
            valid = True
            for name in survivors:
                if name not in available:
                    floors.append(None)
                    continue
                if name in selected_by_source:
                    work, ordinary = selected_by_source[name]
                    floors.append(lower_kw(ordinary + local_load[work].sum()))
                    continue
                other_coverage = combined_coverage_mask(mask for source, mask in coverage_by_source.items()
                                                        if source != name)
                candidates = [(lower_kw(ordinary + local_load[work].sum()), mask, work, ordinary)
                              for mask, work, coverage, ordinary in self.options[name]
                              if (coverage | other_coverage).bit_count() >= self.e.coverage_required]
                best = math.inf
                for floor, mask, work, ordinary in sorted(candidates, key=lambda row: row[0]):
                    if floor >= best:
                        break
                    live = online.copy()
                    live[self.groups[name]] = mask
                    power = self.e.flow.profile(live[self.a.cell_hardware]).hardware_work_kw
                    best = min(best, lower_kw(ordinary + power[work].sum()))
                if not math.isfinite(best):
                    valid = False
                    break
                floors.append(best)
            if valid:
                portfolios.append(tuple(floors))
        self.fixed_cache[key] = sorted(set(portfolios))
        return self.fixed_cache[key]
