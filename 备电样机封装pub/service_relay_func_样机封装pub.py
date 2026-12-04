'''
网络韧性-区域备电
g00633876, 2026.8.19
'''
import os
import numpy as np
import pandas as pd
import re
import random
import psutil
import threading
import time
import pickle
from datetime import datetime
from pyomo.environ import ConcreteModel, Var, Constraint, Objective, Binary, NonNegativeReals, maximize, NonNegativeIntegers
import pyomo.environ as env
from pyomo.opt import TerminationCondition
from pyproj import Transformer
import warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
import seaborn as sns
from tqdm import *
from contextlib import contextmanager
import sys
sys.stdout.reconfigure(line_buffering=True)
from itertools import product

def print_color(*values, color=None, background=None, style=None, end='\n', reset=True, print_log_flag=True):
    if print_log_flag:
        if color is not None or background is not None:
            if style is None:
                style = "bold"
        COLOR_CODES = {
            'black': 30, 'red': 31, 'green': 32, 'yellow': 33,
            'blue': 34, 'magenta': 35, 'cyan': 36, 'white': 37, 'default': 39,
            'k': 30, 'r': 31, 'g': 32, 'y': 33,
            'b': 34, 'm': 35, 'c': 36, 'w': 37,
        }
        BG_COLOR_CODES = {
            'black': 40, 'red': 41, 'green': 42, 'yellow': 43,
            'blue': 44, 'magenta': 45, 'cyan': 46, 'white': 47, 'default': 49,
            'k': 40, 'r': 41, 'g': 42, 'y': 43,
            'b': 44, 'm': 45, 'c': 46, 'w': 47,
        }
        STYLE_CODES = {
            'bold': 1, 'dim': 2, 'underline': 4, 'blink': 5,
            'reverse': 7, 'hidden': 8, 'default': 0
        }
        escape_codes = []
        if style and style in STYLE_CODES:
            escape_codes.append(str(STYLE_CODES[style]))
        if color and color in COLOR_CODES:
            escape_codes.append(str(COLOR_CODES[color]))
        if background and background in BG_COLOR_CODES:
            escape_codes.append(str(BG_COLOR_CODES[background]))
        start_code = '\033[' + ';'.join(escape_codes) + 'm' if escape_codes else ''
        reset_code = '\033[0m' if reset else ''
        text = ' '.join(map(str, values))
        print(f'{start_code}{text}{reset_code}', end=end)


#%% 默认参数，不需要改
use_rand_scip = False
shift_lvl = 200
use_given_grids_flag = True
presolving_maxrounds = 10
maximize_L_only = True
max_cellnum = -1
use_site_id_for_shutdown_flag = False
BigM = 10000
eps_time = 0.005
eps_kpi = 0.0001234
use_extra_cons = True

def func_read_csv(base_cell_csv_path,ep_csv_path,site_energy_csv_path,LTE_RPMS_folder_path,specific_grids_path, mode=''):
    site_energy_df = pd.read_csv(site_energy_csv_path)
    temp_ep_df = pd.read_csv(ep_csv_path)

    site_id_lst = [temp_ep_df['Site ID'].loc[temp_ep_df['Site Name']==site_energy_df['NENAME'].iloc[x]].values.reshape(-1)[0].item() for x in range(site_energy_df.shape[0])]

    preselected_cell_lst=[]
    df_a = pd.read_csv(base_cell_csv_path)
    df_a=df_a.loc[df_a['是否基础层小区']==1]
    df_b = pd.read_csv(ep_csv_path)
    for i in range(df_a.shape[0]):
        site_id = df_b.loc[df_b['Site Name']==df_a['网元ID'].iloc[i],'Site ID'].values[0].item()
        cell_id = df_a['小区ID'].iloc[i]
        preselected_cell_lst.append(str(site_id)+'-'+str(cell_id))

    common_settings ={
        'grid_step':50,
        'thr_weak_coverage':-100,
        'kpi_thr':0.92,
        'mip_solver_time_limit':900, # 15min
        'use_bounds':[28.83575674,28.84335205,40.99361169,40.99963777], # 根据lon和lat过滤栅格范围，取[]不过滤范围
        # 'use_bounds': [],
        'concurrent_num':2, # 取-1不设同时刻运行的站的数量
        'para_L_ub':-1, # 取-1不设截断备电时长
        'use_min_rsrp_in_grid_merge':False, # 超过50x50，建议设为True，取栅格内最小RSRP作为栅格RSRP
    }
    power_settings_lst = [
        {'sleep_mode': '下电',
         'Power': site_energy_df['整站电量（kwh）'].values.reshape(-1).tolist(),
         'P_work': site_energy_df['工作功耗-下电'].values.reshape(-1).tolist(),
         'P_sleep': site_energy_df['全ISDU下电'].values.reshape(-1).tolist(),},
        {'sleep_mode': '极致休眠',
         'Power': site_energy_df['整站电量（kwh）'].values.reshape(-1).tolist(),
         'P_work': site_energy_df['工作功耗-极致休眠'].values.reshape(-1).tolist(),
         'P_sleep': site_energy_df['全极致休眠'].values.reshape(-1).tolist(), },
        {'sleep_mode': '深度休眠',
         'Power': site_energy_df['整站电量（kwh）'].values.reshape(-1).tolist(),
         'P_work': site_energy_df['工作功耗-深度休眠'].values.reshape(-1).tolist(),
         'P_sleep': site_energy_df['全深度休眠'].values.reshape(-1).tolist(), },
        {'sleep_mode': '载波关断',
         'Power': site_energy_df['整站电量（kwh）'].values.reshape(-1).tolist(),
         'P_work': site_energy_df['工作功耗-载波关断'].values.reshape(-1).tolist(),
         'P_sleep': site_energy_df['全载波关断'].values.reshape(-1).tolist(), }
    ]
    if mode=='下电':
        power_settings = power_settings_lst[0]
    elif mode=='极致休眠':
        power_settings = power_settings_lst[1] 
    elif mode == '深度休眠':
        power_settings = power_settings_lst[2] 
    elif mode == '载波关断':
        power_settings = power_settings_lst[3]
    return site_id_lst, preselected_cell_lst, common_settings, power_settings


def func_sort_band_name(str_list):
    def get_sort_key(s):
        before_underline = s.split('_', 1)[0]
        letters = ''.join(re.findall(r'[a-zA-Z]', before_underline))
        numbers = re.findall(r'\d+', before_underline)
        num_value = int(numbers[0]) if numbers else 0
        has_underline = '_' in s
        return (letters.lower(), num_value, has_underline)

    return sorted(str_list, key=get_sort_key)


def func_transform_lon_lat(lon, lat, anchor_lon, anchor_lat):
    target_crs = "EPSG:3857"
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    if isinstance(lon, (list, np.ndarray)) and len(lon) != len(lat):
        lon, lat = np.meshgrid(lon, lat)
        x, y = transformer.transform(lon, lat)
        x = x[0, :]
        y = y[:, 0]
    else:
        x, y = transformer.transform(lon, lat)
    anchor_x, anchor_y = transformer.transform(anchor_lon, anchor_lat)
    return x - anchor_x, y - anchor_y


def func_gen_bounds(rpms_orig_arr_lst, use_given_grids_flag):
    if not use_given_grids_flag:
        lon_min = min([min(x[:, 0]) for x in rpms_orig_arr_lst])
        lon_max = max([max(x[:, 0]) for x in rpms_orig_arr_lst])
        lat_min = min([min(x[:, 1]) for x in rpms_orig_arr_lst])
        lat_max = max([max(x[:, 1]) for x in rpms_orig_arr_lst])

        x_min, y_min = func_transform_lon_lat(lon_min, lat_min, lon_min, lat_min)
        x_max, y_max = func_transform_lon_lat(lon_max, lat_max, lon_min, lat_min)
        return {'x_min': x_min, 'x_max': x_max, 'y_max': y_max, 'y_min': y_min, 'lon_min': lon_min, 'lon_max': lon_max,
                'lat_min': lat_min, 'lat_max': lat_max}

    else:
        print('len(rpms_orig_arr_lst)',len(rpms_orig_arr_lst))
        arr_vstack = np.vstack([x[:, :2] for x in rpms_orig_arr_lst])
        # grid_point_mapping_lst_tpl = [tuple(inner) for inner in np.unique(arr_vstack, axis=0)]
        print('len(arr_vstack)',len(arr_vstack))
        grid_point_mapping_lst_tpl = [tuple(float(x) for x in inner) for inner in np.unique(arr_vstack, axis=0)]
        x_all = grid_point_mapping_lst_tpl
        y_all = ['dummy']
        print('len(grid_point_mapping_lst_tpl)',len(grid_point_mapping_lst_tpl))
        return {'x_all': x_all, 'y_all': y_all}


def func_gen_empty_map_df(bounds_dict, use_given_grids_flag, grid_step):
    if use_given_grids_flag:
        map_df = pd.DataFrame(index=bounds_dict['y_all'][::-1], columns=bounds_dict['x_all'])
        print_color('empty_map_df.shape', map_df.shape)
        return map_df
    else:
        x_min, x_max, y_min, y_max = bounds_dict['x_min'], bounds_dict['x_max'], bounds_dict['y_min'], bounds_dict[
            'y_max']
        temp_index = [int(x * grid_step) for x in
                      range(round(y_min / grid_step) - 5, round(y_max / grid_step) + 1 + 5)]
        temp_index = temp_index[::-1]
        temp_columns = [int(x * grid_step) for x in
                        range(round(x_min / grid_step) - 5, round(x_max / grid_step) + 1 + 5)]
        map_df = pd.DataFrame(index=temp_index, columns=temp_columns)
        print_color('empty_map_df.shape', map_df.shape)
        return map_df.astype(float)


def func_convert_rpms_orig_arr_to_map_df(rpms_orig_arr, empty_map_df, bounds_dict, use_given_grids_flag,grid_step,use_min_rsrp_in_grid_merge):
    map_df = empty_map_df.copy()
    if not use_given_grids_flag:
        lon_min, lat_min = bounds_dict['lon_min'], bounds_dict['lat_min']
        rpms_x, rpms_y = func_transform_lon_lat(rpms_orig_arr[:, 0], rpms_orig_arr[:, 1], lon_min, lat_min)

        rpms_x = (np.round(rpms_x / grid_step) * grid_step).astype(int)
        rpms_y = (np.round(rpms_y / grid_step) * grid_step).astype(int)
    else:
        rpms_x = [tuple(inner) for inner in rpms_orig_arr[:, :2]]
        rpms_y = ['dummy'] * len(rpms_x)
    for i in range(rpms_orig_arr.shape[0]):
        if use_min_rsrp_in_grid_merge:
            if pd.isna(map_df.at[rpms_y[i], rpms_x[i]]):
                map_df.at[rpms_y[i], rpms_x[i]] = rpms_orig_arr[i, 2]
            else:
                if rpms_orig_arr[i, 2]<=map_df.at[rpms_y[i], rpms_x[i]]:
                    map_df.at[rpms_y[i], rpms_x[i]] = rpms_orig_arr[i, 2]
                else:
                    pass
        else:
            map_df.at[rpms_y[i], rpms_x[i]] = rpms_orig_arr[i, 2]
    return map_df.astype(float)


def func_multi_arr_max_skip_nan(arrays):
    return np.nanmax(np.stack(arrays), axis=0)


def func_multi_arr_min_skip_nan(arrays):
    return np.nanmin(np.stack(arrays), axis=0)


def func_gen_map_df_with_x_j_lst(x_j_lst, rpms_map_df_lst):
    temp_arr_lst = [rpms_map_df_lst[x].values for x in range(len(x_j_lst)) if x_j_lst[x] == 1]
    return pd.DataFrame(func_multi_arr_max_skip_nan(temp_arr_lst), index=rpms_map_df_lst[0].index,
                        columns=rpms_map_df_lst[0].columns)


def func_imshow_map_coverage_count(x_j_lst, rpms_map_df_lst, title=''):
    count_overlapping_df = sum(
        [rpms_map_df_lst[x] >= thr_weak_coverage for x in range(len(x_j_lst)) if x_j_lst[x] == 1])

    fig, ax = plt.subplots(dpi=150)
    im = ax.imshow(count_overlapping_df, cmap='magma', alpha=1)
    ax.set_xticks(np.arange(len(count_overlapping_df.columns))[::20], labels=count_overlapping_df.columns[::20])
    ax.set_yticks(np.arange(len(count_overlapping_df.index))[::20], labels=count_overlapping_df.index[::20])
    cbar = fig.colorbar(im, ax=ax)
    ax.text(
        x=0.5, y=1.06,
        s=title, fontsize=14, fontweight="bold",
        ha="center", va="bottom", transform=ax.transAxes
    )
    ax.text(
        x=0.5, y=1.02,
        s='已去弱覆盖，max=' + str(int(count_overlapping_df.values.max().max())), fontsize=9, color="k", ha="center",
        va="bottom", transform=ax.transAxes
    )
    plt.tight_layout()
    plt.show()

def func_cal_kpi_given_grid_step(rpms_orig_arr_lst, rpms_desc_lst, group_id_lst, grid_step, x_j_lst_lst,thr_weak_coverage,use_min_rsrp_in_grid_merge):
    print()
    print('grid_step',grid_step)
    bounds_dict = func_gen_bounds(rpms_orig_arr_lst, use_given_grids_flag)
    empty_map_df = func_gen_empty_map_df(bounds_dict, use_given_grids_flag, grid_step)
    rpms_map_df_lst = []
    for i in range(len(rpms_orig_arr_lst)):
        temp_df = func_convert_rpms_orig_arr_to_map_df(rpms_orig_arr_lst[i], empty_map_df, bounds_dict, use_given_grids_flag, grid_step, use_min_rsrp_in_grid_merge)
        rpms_map_df_lst.append(temp_df)

    temp = func_multi_arr_max_skip_nan([x.notna().astype(int).values for x in rpms_map_df_lst]).reshape(-1)
    considered_grid_idx_lst = [x for x in range(len(temp)) if temp[x] == 1]
    print('有效栅格数', len(considered_grid_idx_lst))

    kpi_lst = []
    for x_j_lst_site in x_j_lst_lst:
        x_j_lst_cell = np.array([1 if x_j_lst_site[group_id_lst.index(rpms_desc_lst[x][0])]==1 else 0 for x in range(len(rpms_desc_lst))])
        if sum(x_j_lst_cell)>0:
            sln_map_df_current = func_gen_map_df_with_x_j_lst(x_j_lst_cell, rpms_map_df_lst)
            kpi_current = func_cal_kpi(sln_map_df_current, considered_grid_idx_lst,thr_weak_coverage)
        else:
            kpi_current = 1
        kpi_lst.append(kpi_current)
    print_color('现网良好覆盖栅格占比', [np.round(1-float(x), 3).item() for x in kpi_lst])
    print_color('KPI满足约束', [int(np.round(x, 3)<1-kpi_thr) for x in kpi_lst])

    return


def func_cal_kpi(map_df, considered_grid_idx_lst,thr_weak_coverage):
    weak_coverage_grid_lst = [x for x in considered_grid_idx_lst if
                              map_df.values.reshape(-1)[x] < thr_weak_coverage or pd.isnull(map_df.values.reshape(-1)[x])]
    temp_kpi = len(weak_coverage_grid_lst) / len(considered_grid_idx_lst)

    return temp_kpi


def func_gen_key_vars(rpms_folder_path, ep_co_sector_df, complete_band_lst, lte_nr_str, grid_step, thr_weak_coverage, use_min_rsrp_in_grid_merge, max_cellnum=-1, use_bounds=[], fixed_grids=None, preselected_cell_lst=[]):

    set_15sites = list(dict.fromkeys(ep_co_sector_df['Site-ID'].values.tolist()))
    print_color('rpms_csv', len([x for x in os.listdir(rpms_folder_path) if x.split('-')[0] in set_15sites]))
    if max_cellnum == -1:
        rpms_csv_path_lst = [x for x in os.listdir(rpms_folder_path) if x.split('-')[0] in set_15sites]
    else:
        rng = random.Random()
        rpms_csv_path_lst = rng.sample(
            [x for x in os.listdir(rpms_folder_path) if x.split('-')[0] in set_15sites], max_cellnum)
    if preselected_cell_lst!=[]:
        print('根据基础层小区筛选数据，筛选前后小区数',len(rpms_csv_path_lst),end='/')
        rpms_csv_path_lst = [x for x in rpms_csv_path_lst if x.split('#')[0].strip('.csv') in preselected_cell_lst]
        print(len(rpms_csv_path_lst))
    rpms_orig_arr_lst = []
    rpms_desc_lst = []

    for i in range(len(rpms_csv_path_lst)):
        temp = pd.read_csv(rpms_folder_path + os.sep + rpms_csv_path_lst[i], encoding='gbk')
        if isinstance(fixed_grids,pd.DataFrame):
            temp = pd.merge(temp, fixed_grids[["Longitude", "Latitude"]], on=["Longitude", "Latitude"], how="inner")
        elif use_bounds!=[]:
            temp = temp.loc[(temp['Longitude']>=use_bounds[0]) & (temp['Longitude']<=use_bounds[1])
            & (temp['Latitude'] >= use_bounds[2]) & (temp['Latitude'] <= use_bounds[3])]
        temp= temp.values

        temp[:, 2] = temp[:, 2] + shift_lvl
        rpms_orig_arr_lst.append(temp)
        if True: # '#0' in rpms_csv_path_lst[i]:
            rpms_desc_lst.append(
                [rpms_csv_path_lst[i].split('-')[0], lte_nr_str + '@' + rpms_csv_path_lst[i].replace('-', '@').split('.csv')[0],
                 'current'])
        else:
            rpms_desc_lst.append(
                [rpms_csv_path_lst[i].split('-')[0], lte_nr_str + '@' + rpms_csv_path_lst[i].replace('-', '@').split('.csv')[0],
                 None])
        assert rpms_csv_path_lst[i].count('-') == 1

    rec_rmv = []
    for i in range(len(rpms_desc_lst)):
        if rpms_desc_lst[i][1] not in ep_co_sector_df.index:
            rec_rmv.append(i)
            print_color('因不在ep_co_sector_df的Cell Name中，移除', rpms_desc_lst[i])
        elif ep_co_sector_df.loc[rpms_desc_lst[i][1], 'Band'] not in complete_band_lst:
            rec_rmv.append(i)
            print_color('因不在complete_band_lst中，移除', rpms_desc_lst[i])

    rpms_orig_arr_lst = [rpms_orig_arr_lst[x] for x in range(len(rpms_orig_arr_lst)) if x not in rec_rmv]
    rpms_desc_lst = [rpms_desc_lst[x] for x in range(len(rpms_desc_lst)) if x not in rec_rmv]

    for i in range(len(rpms_desc_lst)):
        temp_idx = rpms_desc_lst[i][1]
        rpms_desc_lst[i].extend([ep_co_sector_df.loc[temp_idx, 'invalid_group_id']])
    bounds_dict = func_gen_bounds(rpms_orig_arr_lst, use_given_grids_flag)
    empty_map_df = func_gen_empty_map_df(bounds_dict, use_given_grids_flag,grid_step)

    rpms_map_df_lst = []
    for i in range(len(rpms_orig_arr_lst)):
        temp_df = func_convert_rpms_orig_arr_to_map_df(rpms_orig_arr_lst[i], empty_map_df, bounds_dict,
                                                       use_given_grids_flag,grid_step,use_min_rsrp_in_grid_merge)

        rpms_map_df_lst.append(temp_df)

    temp = func_multi_arr_max_skip_nan([x.notna().astype(int).values for x in rpms_map_df_lst]).reshape(-1)
    considered_grid_idx_lst = [x for x in range(len(temp)) if temp[x] == 1]
    print('有效栅格数', len(considered_grid_idx_lst))

    x_j_lst_current = [1 if rpms_desc_lst[x][2] == 'current' else 0 for x in range(len(rpms_desc_lst))]
    sln_map_df_current = func_gen_map_df_with_x_j_lst(x_j_lst_current, rpms_map_df_lst)

    if False:
        fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(14, 6))
        sns_df1 = sln_map_df_current.copy()
        sns_df1 = sns_df1 - shift_lvl
        sns.heatmap(sns_df1, annot=False, cmap="viridis", ax=ax1)
        ax1.set_title("栅格RSRP")
        sns_df2 = sln_map_df_current.copy()
        mask = sns_df2 >= thr_weak_coverage
        res_arr = np.where(sns_df2.isna(), np.nan, mask.astype(float))
        sns_df2 = pd.DataFrame(res_arr, index=sns_df2.index, columns=sns_df2.columns)
        sns.heatmap(sns_df2, annot=False, cmap="viridis", ax=ax2)
        ax2.set_title("栅格RSRP >= 良好覆盖阈值")

        plt.tight_layout()
        plt.show()

    kpi_current = func_cal_kpi(sln_map_df_current, considered_grid_idx_lst,thr_weak_coverage)
    print_color('[' + lte_nr_str + ']' + ' 现网弱覆盖栅格占比', np.round(kpi_current, 6))
    cell_count = sum(x_j_lst_current)
    print_color('cell_count', cell_count)
    rpms_map_1d_arr_lst_thr_bool = [((temp_df.values.reshape(-1) >= thr_weak_coverage) + 0).astype(int) for temp_df in rpms_map_df_lst]

    return (rpms_map_1d_arr_lst_thr_bool, rpms_map_df_lst, rpms_desc_lst, empty_map_df, considered_grid_idx_lst, kpi_current,
            x_j_lst_current, sln_map_df_current, cell_count, rpms_orig_arr_lst)


def func_gen_opt_mdl(lte_group_id_lst,lte_considered_grid_idx_lst,P_work,P_sleep,Power,
                         BigM,eps_time,eps_kpi,max_rf_combination_num,lte_map_1d_arr_lst_thr_bool_lst,
                         kpi_thr,use_extra_cons,para_L_ub,maximize_L_only,concurrent_num):
    mdl = ConcreteModel()
    n_battery = len(lte_group_id_lst)
    n_grid = len(lte_considered_grid_idx_lst)
    mdl.L = Var(domain=NonNegativeReals)
    mdl.S = Var(range(n_battery), domain=NonNegativeIntegers)
    mdl.F = Var(range(n_battery), domain=NonNegativeIntegers)

    for j in range(n_battery):
        setattr(mdl, f'cons_duration_min_{j}', Constraint(expr=mdl.S[j] + 1 <= mdl.F[j]))
        setattr(mdl, f'cons_duration_max_eq_{j}', Constraint(expr=P_work[j]*(mdl.F[j] - mdl.S[j]) + P_sleep[j]*mdl.S[j] <= Power[j]))

    mdl.x = Var(range(n_battery), range(n_battery), domain=Binary)
    mdl.y = Var(range(n_battery), range(n_battery), domain=Binary)
    mdl.z = Var(range(n_battery), range(n_battery), domain=Binary)

    for b in range(n_battery):
        for j in range(n_battery):
            if j == b:
                setattr(mdl, f'cons_x_self_{b}_{j}', Constraint(expr=mdl.x[b, j] == 0))
                setattr(mdl, f'cons_y_self_{b}_{j}', Constraint(expr=mdl.y[b, j] == 0))
                setattr(mdl, f'cons_z_self_{b}_{j}', Constraint(expr=mdl.z[b, j] == 0))
                continue
            setattr(mdl, f'cons_x_eq1_leq_{b}_{j}', Constraint(expr=mdl.S[j] <= mdl.F[b] + BigM * (1 - mdl.x[b, j])))
            setattr(mdl, f'cons_x_eq1_geq_{b}_{j}',
                    Constraint(expr=mdl.F[j] >= mdl.F[b] + eps_time - BigM * (1 - mdl.x[b, j])))
            setattr(mdl, f'cons_x_eq0_or_{b}_{j}', Constraint(expr=mdl.y[b, j] + mdl.z[b, j] >= 1 - mdl.x[b, j]))
            setattr(mdl, f'cons_y_geq_{b}_{j}', Constraint(expr=mdl.S[j] >= mdl.F[b] + eps_time - BigM * (1 - mdl.y[b, j])))
            setattr(mdl, f'cons_z_leq_{b}_{j}', Constraint(expr=mdl.F[j] <= mdl.F[b] + BigM * (1 - mdl.z[b, j])))

    mdl.kpi = Var(range(n_battery), bounds=(0, 1))
    mdl.grid = Var(range(n_battery), range(n_grid), domain=Binary)
    mdl.site_rf= Var(range(n_battery), range(max_rf_combination_num), domain=Binary)
    for j in range(n_battery):
        for k in range(len(lte_map_1d_arr_lst_thr_bool_lst[j]),max_rf_combination_num):
            setattr(mdl, f'cons_site_rf_0_{j}_{k}', Constraint(expr=mdl.site_rf[j,k]==0))

    mdl.site_rf_indicator = Var(range(n_battery), range(n_battery), range(max_rf_combination_num), domain=Binary)
    for b in range(n_battery):
        for j in range(n_battery):
            for k in range(len(lte_map_1d_arr_lst_thr_bool_lst[j]),max_rf_combination_num):
                setattr(mdl, f'cons_site_rf_indicator_0_{b}_{j}_{k}', Constraint(expr=mdl.site_rf_indicator[b,j,k]==0))
            for k in range(len(lte_map_1d_arr_lst_thr_bool_lst[j])):
                setattr(mdl, f'cons_site_rf_indicator_1_{b}_{j}_{k}', Constraint(expr=mdl.site_rf_indicator[b, j, k] <= mdl.x[b, j]))
                setattr(mdl, f'cons_site_rf_indicator_2_{b}_{j}_{k}', Constraint(expr=mdl.site_rf_indicator[b, j, k] <= mdl.site_rf[j, k]))
                setattr(mdl, f'cons_site_rf_indicator_3_{b}_{j}_{k}', Constraint(expr=mdl.site_rf_indicator[b, j, k] >= mdl.x[b, j]+mdl.site_rf[j, k]-1))

    for j in range(n_battery):
        setattr(mdl, f'cons_site_rf_sum_{j}', Constraint(expr=sum([mdl.site_rf[j, k] for k in range(max_rf_combination_num)])==1))

    for b in range(n_battery):
        for i in range(n_grid):
            jks = []
            for j in range(n_battery):
                if j==b:
                    continue
                if min([lte_map_1d_arr_lst_thr_bool_lst[j][k][lte_considered_grid_idx_lst[i]] for k in range(len(lte_map_1d_arr_lst_thr_bool_lst[j]))])==1:
                    setattr(mdl, f'cons_grid_geq_{b}_{i}_{j}', Constraint(expr=mdl.grid[b, i] >= mdl.x[b, j]))
                    jks.extend([(j,k) for k in range(len(lte_map_1d_arr_lst_thr_bool_lst[j]))])
                else:
                    for k in range(len(lte_map_1d_arr_lst_thr_bool_lst[j])):
                        if lte_map_1d_arr_lst_thr_bool_lst[j][k][lte_considered_grid_idx_lst[i]]:
                            setattr(mdl, f'cons_grid_geq_{b}_{i}_{j}_{k}', Constraint(expr=mdl.grid[b, i] >= mdl.site_rf_indicator[b,j,k]))
                            jks.append((j,k))
            if not jks:
                setattr(mdl, f'cons_grid_eq0_{b}_{i}', Constraint(expr=mdl.grid[b, i] == 0))
                continue
            setattr(mdl, f'cons_grid_leq_sum_{b}_{i}', Constraint(expr=mdl.grid[b, i] <= sum([mdl.site_rf_indicator[b,jk[0],jk[1]] for jk in jks])))

    mdl.check = Var(range(n_battery), domain=Binary)
    for b in range(n_battery):
        setattr(mdl, f'cons_kpi_{b}', Constraint(expr=mdl.kpi[b] == sum(mdl.grid[b, i] for i in range(n_grid)) / n_grid))
        setattr(mdl, f'cons_ok1_{b}', Constraint(expr=mdl.kpi[b] >= kpi_thr - BigM * (1 - mdl.check[b])))
        setattr(mdl, f'cons_ok2_{b}', Constraint(expr=mdl.kpi[b] <= kpi_thr - eps_kpi + BigM * mdl.check[b]))

    for b in range(n_battery):
        setattr(mdl, f'L_rule1_{b}', Constraint(expr=mdl.F[b] <= mdl.L + BigM * (1 - mdl.check[b])))
        setattr(mdl, f'L_rule2_{b}', Constraint(expr=mdl.F[b] >= mdl.L - BigM * mdl.check[b]))


    mdl.x_u = Var(range(n_battery), domain=Binary)
    for j in range(n_battery):
        setattr(mdl, f'cons_x_u_leq_{j}', Constraint(expr=mdl.S[j] >= eps_time - BigM * mdl.x_u[j]))
        setattr(mdl, f'cons_x_u_geq_{j}', Constraint(expr=mdl.S[j] <= BigM * (1 - mdl.x_u[j])))

    mdl.site_rf_indicator_u = Var(range(n_battery), range(max_rf_combination_num), domain=Binary)
    for j in range(n_battery):
        for k in range(len(lte_map_1d_arr_lst_thr_bool_lst[j]), max_rf_combination_num):
            setattr(mdl, f'cons_site_rf_indicator_u_0_{j}_{k}', Constraint(expr=mdl.site_rf_indicator_u[j, k] == 0))
        for k in range(len(lte_map_1d_arr_lst_thr_bool_lst[j])):
            setattr(mdl, f'cons_site_rf_indicator_u_1_{j}_{k}', Constraint(expr=mdl.site_rf_indicator_u[j, k] <= mdl.x_u[j]))
            setattr(mdl, f'cons_site_rf_indicator_u_2_{j}_{k}', Constraint(expr=mdl.site_rf_indicator_u[j, k] <= mdl.site_rf[j, k]))
            setattr(mdl, f'cons_site_rf_indicator_u_3_{j}_{k}', Constraint(expr=mdl.site_rf_indicator_u[j, k] >= mdl.x_u[j] + mdl.site_rf[j, k] - 1))

    mdl.grid_u = Var(range(n_grid), domain=Binary)
    for i in range(n_grid):
        jks = []
        for j in range(n_battery):
            if min([lte_map_1d_arr_lst_thr_bool_lst[j][k][lte_considered_grid_idx_lst[i]] for k in range(len(lte_map_1d_arr_lst_thr_bool_lst[j]))]) == 1:
                setattr(mdl, f'cons_grid_u_geq_{i}_{j}', Constraint(expr=mdl.grid_u[i] >= mdl.x_u[j]))
                jks.extend([(j, k) for k in range(len(lte_map_1d_arr_lst_thr_bool_lst[j]))])
            else:
                for k in range(len(lte_map_1d_arr_lst_thr_bool_lst[j])):
                    if lte_map_1d_arr_lst_thr_bool_lst[j][k][lte_considered_grid_idx_lst[i]]:
                        setattr(mdl, f'cons_grid_u_geq_{i}_{j}_{k}', Constraint(expr=mdl.grid_u[i] >= mdl.site_rf_indicator_u[j, k]))
                        jks.append((j,k))
        if not jks:
            setattr(mdl, f'cons_grid_u_eq0_{i}', Constraint(expr=mdl.grid_u[i] == 0))
            continue
        setattr(mdl, f'cons_grid_u_leq_sum_{i}', Constraint(expr=mdl.grid_u[i] <= sum([mdl.site_rf_indicator_u[jk[0],jk[1]] for jk in jks])))


    mdl.kpi_u = Var(bounds=(0, 1))
    mdl.cons_kpi_u = Constraint(expr=mdl.kpi_u == sum(mdl.grid_u[i] for i in range(n_grid)) / n_grid)
    mdl.cons_check_u = Constraint(expr=mdl.kpi_u >= kpi_thr)
    if use_extra_cons:
        mdl.cons_L_max = Constraint(expr=mdl.L <= sum([Power[b]/P_work[b] for b in range(n_battery)]))
        for j in range(n_battery):
            setattr(mdl, f'cons_S_leq_L_{j}', Constraint(expr=mdl.S[j] <= mdl.L))

    if para_L_ub != -1:
        mdl.cons_L_ub = Constraint(expr=mdl.L <= para_L_ub)

    if not maximize_L_only:
        mdl.obj = Objective(expr=mdl.L+0.5*sum([(mdl.F[b]-mdl.S[b]) for b in range(n_battery)])/sum([Power[b]/P_work[b] for b in range(n_battery)]),
                            sense=maximize)
    else:
        mdl.obj = Objective(expr=mdl.L, sense=maximize)

    if concurrent_num!=-1:
        mdl.cons_load_spliting_u = Constraint(expr=sum(mdl.x_u[i] for i in range(n_battery))>=concurrent_num)
        for b in range(n_battery):
            setattr(mdl, f'cons_load_spliting_{b}', Constraint(expr=sum([mdl.x[b,j] for j in range(n_battery)]) >= concurrent_num*mdl.check[b]))

    return mdl

def func_Grid_O_resilience(LTE_RPMS_folder_path, ep_csv_path, specific_grids_path, site_id_lst, common_settings, power_settings, preselected_cell_lst):

    grid_step = common_settings['grid_step']
    thr_weak_coverage = common_settings['thr_weak_coverage']
    kpi_thr = common_settings['kpi_thr']
    mip_solver_time_limit = common_settings['mip_solver_time_limit']
    use_bounds = common_settings['use_bounds']
    concurrent_num = common_settings['concurrent_num']
    para_L_ub = common_settings['para_L_ub']
    use_min_rsrp_in_grid_merge = common_settings['use_min_rsrp_in_grid_merge']

    sleep_mode = power_settings['sleep_mode']
    Power = power_settings['Power']
    P_work = power_settings['P_work']
    P_sleep = power_settings['P_sleep']

    thr_weak_coverage = thr_weak_coverage+shift_lvl

    print_color(' ', background='y', end='  ')
    print_color('良好覆盖阈值(dB): ' + str(thr_weak_coverage - shift_lvl))
    print_color(' ', background='y', end='  ')
    print_color('良好覆盖占比阈值: ' + str(kpi_thr))
    print_color(' ', background='y', end='  ')
    print_color('节能手段: ' + sleep_mode)
    print_color(' ', background='y', end='  ')
    print_color('para_L_ub: ' + str(para_L_ub))
    print_color(' ', background='y', end='  ')
    print_color('grid_step: ' + str(grid_step))
    print_color(' ', background='y', end='  ')
    print_color('concurrent_num: ' + str(concurrent_num))
    print_color(' ', background='y', end='  ')
    print_color('mip_solver_time_limit: ' + str(mip_solver_time_limit))
    print_color(' ', background='y', end='  ')
    print_color('maximize_L_only: ' + str(maximize_L_only))

    # EP的作用仅仅是把co_sector_list中没有的信息补充进来
    temp_ep_df = pd.read_csv(ep_csv_path,dtype=str)
    temp_co_df = pd.DataFrame()
    temp_co_df['ModuleId'] = temp_ep_df['Site ID']
    temp_co_df['SiteId']=temp_ep_df['Site ID']
    temp_co_df['CellId']=temp_ep_df['Cell ID']
    temp_co_df['Cell Name'] = temp_ep_df['Cell Name']
    temp_co_df['Band'] = 'no info'
    if site_id_lst!=[]:
        temp_co_df = temp_co_df.loc[temp_co_df['SiteId'].isin([str(x) for x in site_id_lst])]

    print_color()
    ep_co_sector_df = temp_co_df

    if 'CellName' in ep_co_sector_df.columns:
        ep_co_sector_df = ep_co_sector_df.rename(columns={'CellName': 'Cell Name'})
    if 'SiteId' in ep_co_sector_df.columns:
        ep_co_sector_df = ep_co_sector_df.rename(columns={'SiteId': 'Site-ID'})
    ep_co_sector_df = ep_co_sector_df.set_index('Cell Name', drop=False)
    ep_filter_df_lte = pd.read_csv(ep_csv_path, encoding='gbk', dtype=str).drop_duplicates(subset=['Cell Name']).set_index('Cell Name',
                                                                                                                drop=False)
    if 'Cell ID' in ep_filter_df_lte.columns:
        ep_filter_df_lte['Local Cell ID'] = ep_filter_df_lte['Cell ID']
        ep_filter_df_lte.drop(columns=['Cell ID'], inplace=True)

    ep_co_sector_df[['Local Cell ID', 'LTE/NR']] = np.nan
    temp = [x for x in ep_co_sector_df.index if x in ep_filter_df_lte.index]
    ep_co_sector_df['Local Cell ID'].loc[temp] = ep_filter_df_lte['Local Cell ID'].loc[temp].values
    ep_co_sector_df['LTE/NR'].loc[temp] = 'LTE'

    ep_co_sector_df = ep_co_sector_df.loc[ep_co_sector_df['LTE/NR'] == 'LTE']
    ep_co_sector_df.reset_index(inplace=True, drop=True)

    complete_band_lst = func_sort_band_name(set(ep_co_sector_df['Band'].values.reshape(-1)))
    ep_co_sector_df.index = ep_co_sector_df['LTE/NR'].values + '@' + ep_co_sector_df['Site-ID'].values + '@' + \
                            ep_co_sector_df['Local Cell ID'].astype(int).astype(str).values

    if specific_grids_path=='':
        fixed_grids=None
    else:
        fixed_grids = pd.read_csv(specific_grids_path, encoding='gbk')[['Longitude', 'Latitude']]

    if not use_site_id_for_shutdown_flag:
        # ep_co_sector_df['invalid_group_id'] = ['mod_' + str(x) for x in ep_co_sector_df['ModuleId'].values.reshape(-1)]
        ep_co_sector_df['invalid_group_id'] = ep_co_sector_df.index.values
    else:
        ep_co_sector_df['invalid_group_id'] = ep_co_sector_df['Site-ID'].values

    (lte_rpms_map_1d_arr_lst_thr_bool, lte_rpms_map_df_lst, lte_rpms_desc_lst, lte_empty_map_df, lte_considered_grid_idx_lst,
     lte_kpi_current, lte_x_j_lst_current, lte_sln_map_df_current, lte_cell_count, lte_rpms_orig_arr_lst) \
        = func_gen_key_vars(LTE_RPMS_folder_path, ep_co_sector_df, complete_band_lst, lte_nr_str='LTE', grid_step=grid_step,
                            thr_weak_coverage=thr_weak_coverage,use_min_rsrp_in_grid_merge=use_min_rsrp_in_grid_merge,max_cellnum=max_cellnum, use_bounds = use_bounds, fixed_grids=fixed_grids, preselected_cell_lst=preselected_cell_lst)

    lte_rpms_desc_df = pd.DataFrame(lte_rpms_desc_lst, columns=['site_id_str', 'file_name', 'label', 'group_info'])
    lte_rpms_desc_df['cell_id_str'] = [x.split('@')[2].split('#')[0] for x in lte_rpms_desc_df['file_name'].values.reshape(-1)]

    lte_map_1d_arr_lst_thr_bool_lst = []
    for i in range(len(site_id_lst)):
        rec = []
        temp = lte_rpms_desc_df.index[(lte_rpms_desc_df['site_id_str']==str(site_id_lst[i]))]
        print(temp, i)
        rec.append(func_multi_arr_max_skip_nan([lte_rpms_map_1d_arr_lst_thr_bool[x] for x in temp]))
        lte_map_1d_arr_lst_thr_bool_lst.append(rec)


    max_rf_combination_num = max([len(x) for x in lte_map_1d_arr_lst_thr_bool_lst])
    print_color('max_rf_combination_num',max_rf_combination_num,' '*50, color='k', background='y')

    lte_group_id_lst = site_id_lst
    print_color()
    print_color('构建优化模型'.ljust(80, ' '), background='m', color='k', )

    mdl = func_gen_opt_mdl(lte_group_id_lst,lte_considered_grid_idx_lst,P_work,P_sleep,Power,
                         BigM,eps_time,eps_kpi,max_rf_combination_num,lte_map_1d_arr_lst_thr_bool_lst,
                         kpi_thr,use_extra_cons,para_L_ub,maximize_L_only,concurrent_num)
    n_battery = len(lte_group_id_lst)


    if False:
        mdl.write('test27sites_gridsize'+str(grid_step)+'.mps', format="mps",
                  io_options={"symbolic_solver_labels": False})
        raise ValueError
    print_color()
    print_color('MIP求解'.ljust(80, ' '), background='m', color='k', )

    main_solver = env.SolverFactory('scip', executable=r"C:\Users\z00656484\.conda\envs\dt_energy\Library\bin\scip.exe")
    if use_rand_scip:
        main_solver.options = {
            'numerics/feastol': 1e-9,
            'presolving/maxrounds': presolving_maxrounds,
            'limits/time': mip_solver_time_limit,
            'display/verblevel': 3,
            'display/freq': 5,
            "randomization/permutationseed": random.Random().randint(1, 100),  # 随机打乱变量/约束顺序
        }
    else:
        main_solver.options = {
            'numerics/feastol': 1e-9,
            # 'presolving/maxrounds': presolving_maxrounds,
            'limits/time': mip_solver_time_limit,
            'display/verblevel': 3,
            'display/freq': 5,
            # 关闭全部预求解轮次
            "presolving/maxrounds": 0,
            # 关闭对称性检测（大模型卡住常见）
            "misc/usesymmetry": 0,
        }

    opt_rlt = main_solver.solve(mdl, tee=True, load_solutions=True)#, logfile=log_path

    print_color()
    if opt_rlt.solver.termination_condition == TerminationCondition.infeasible:
        raise ValueError("模型无解，无中继可能")
    elif opt_rlt.solver.termination_condition == TerminationCondition.optimal:
        print_color("找到最优解".center(60), background='g', color='k', )

    rlt_df = pd.DataFrame(index=range(n_battery), columns=['group_id','S', 'F', '停止时刻kpi', 'P_work', 'P_sleep', 'Power'])
    for b in range(n_battery):
        rlt_df.loc[b, 'group_id'] = lte_group_id_lst[b]
        rlt_df.loc[b, 'S'] = mdl.S[b].value
        rlt_df.loc[b, 'F'] = mdl.F[b].value
        rlt_df.loc[b, '停止时刻kpi'] = mdl.kpi[b].value
        rlt_df.loc[b, 'P_work'] = P_work[b]
        rlt_df.loc[b, 'P_sleep'] = P_sleep[b]
        rlt_df.loc[b, 'Power'] = Power[b]
    print(rlt_df)
    site_rf_df = pd.DataFrame(
        [[mdl.site_rf[i, j].value for j in range(max_rf_combination_num)] for i in range(n_battery)],
        index=site_id_lst,
        columns=list(range(max_rf_combination_num))
    )

    return mdl, opt_rlt, rlt_df, site_rf_df, lte_rpms_map_df_lst, lte_rpms_desc_df


def func_plot_rlt(mdl,opt_rlt,rlt_df,site_rf_df,common_settings,power_settings):
    grid_step = common_settings['grid_step']
    thr_weak_coverage = common_settings['thr_weak_coverage']
    kpi_thr = common_settings['kpi_thr']
    mip_solver_time_limit = common_settings['mip_solver_time_limit']
    use_bounds = common_settings['use_bounds']
    concurrent_num = common_settings['concurrent_num']
    para_L_ub = common_settings['para_L_ub']
    use_min_rsrp_in_grid_merge = common_settings['use_min_rsrp_in_grid_merge']

    sleep_mode = power_settings['sleep_mode']
    Power = power_settings['Power']
    P_work = power_settings['P_work']
    P_sleep = power_settings['P_sleep']

    data = [(mdl.S[b].value, mdl.F[b].value, mdl.kpi[b].value, mdl.check[b].value) for b in range(rlt_df.shape[0])]
    df = pd.DataFrame(data, columns=['S', 'F', 'kpi', 'check'])

    F2 = [mdl.S[b].value + (Power[b] - mdl.S[b].value * P_sleep[b]) / P_work[b] for b in range(rlt_df.shape[0])]
    data2 = [(mdl.S[b].value, F2[b], mdl.kpi[b].value, mdl.check[b].value) for b in range(rlt_df.shape[0])]
    t0 = 0.0
    kpi0 = mdl.kpi_u.value

    stations,F_list,F2_list = [],[],[]
    for idx, ((s, f, kpi, check), (s2, f2, kpi2, check2)) in enumerate(zip(data, data2)):
        st_item = {"id": idx,"S": round(s,2),"F": round(f,2),"F2": round(f2,2),"kpi_F": kpi,"check": int(check)}
        stations.append(st_item)
        F_list.append(round(f,2))
        F2_list.append(round(f2,2))
    all_time = sorted(set([t0] + F_list))
    time2kpi = {t0: kpi0}
    for st in stations:
        time2kpi[st["F"]] = st["kpi_F"]
    seg_color = {}
    for i in range(len(all_time)):
        t_curr = all_time[i]
        if i == 0:
            continue
        t_prev = all_time[i - 1]
        kpi_prev = time2kpi[t_prev]
        seg_color[t_curr] = "#2ecc71" if kpi_prev >= kpi_thr else "#e74c3c"

    plt.figure(figsize=(13, 6),dpi=200)
    ax = plt.gca()
    n = len(stations)
    y_list = list(range(n))
    L_val = mdl.L.value
    pre_box_width = 0.25
    for y, st in zip(y_list, stations):
        s = st["S"]
        f = st["F"]
        f2 = st["F2"]
        seg_len = f - s
        diff_len = f2 - f
        if s > 0:
            ax.barh(y, pre_box_width, left=s - pre_box_width, height=0.6, color="#7f8c8d", alpha=0.6)
        if f <= L_val:
            ax.barh(y, seg_len, left=s, height=0.6, color="#27ae60", alpha=0.75)
        elif s >= L_val:
            ax.barh(y, seg_len, left=s, height=0.6, color="#e74c3c", alpha=0.75)
        else:
            ax.barh(y, L_val - s, left=s, height=0.6, color="#27ae60", alpha=0.75)
            ax.barh(y, f - L_val, left=L_val, height=0.6, color="#e74c3c", alpha=0.75)
        if diff_len > 1e-9:
            ax.barh(y, diff_len, left=f, height=0.6, color="#3498db", alpha=0.65)
        ax.text(s + seg_len / 2, y, f'{rlt_df["group_id"].iloc[st["id"]]}',ha='center', va='center', fontweight='bold', color='#2c3e50')

    mid_y = (n - 1) / 2
    offset = 0.08
    for t in all_time:
        ax.axvline(x=t, color='#34495e', linestyle='--', alpha=0.6)
        kpi_val = time2kpi[t]
        ax.text(t + offset, mid_y, f'KPI ={kpi_val:.3f}',rotation=0,va='center',ha='left',fontsize=8.5, color='red')
    ax.axvline(x=L_val, color='gold', linewidth=2.5, linestyle='-')
    legend_elements = [
        plt.Line2D([], [], color='gold', lw=2.5, label=f'总服务时长(h) = {L_val:.0f}'),
        Patch(color="#27ae60", label="良好覆盖时段"),
        Patch(color="#e74c3c", label="无法达到覆盖要求时段"),
        Patch(color="#3498db", label="剩余时长")
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10, frameon=True, shadow=True)
    ax.set_yticks(y_list)
    ax.set_yticklabels([f'B{i}' for i in range(n)])
    ax.set_xlabel('时间', fontsize=13)
    ax.set_ylabel('启停基站', fontsize=13)
    ax.set_title(f'Grid-O 调度方案',fontsize=16, ha="center", pad=22)
    if para_L_ub == -1:
        para_L_ub_str = 'None'
    else:
        para_L_ub_str = str(para_L_ub)+'h'
    if use_given_grids_flag:
        grid_step_str = 'None'
    else:
        grid_step_str = f'{grid_step}x{grid_step}'
    if opt_rlt.solver.termination_condition == TerminationCondition.optimal:
        stop_str = '完全求解'
    elif opt_rlt.solver.termination_condition == TerminationCondition.maxTimeLimit:
        stop_str = '超时停止'
    ax.text(x=0.5,y=1.01,
        s=f'({sleep_mode}, 良好覆盖门限{thr_weak_coverage}dB, 栅格良好覆盖率阈值{kpi_thr}, 栅格大小{grid_step_str}, '
          f'最少工作基站数{concurrent_num}, 目标备电时长{para_L_ub_str}, '
          f'{stop_str}@{int(opt_rlt.solver.time)}s)',
        transform=ax.transAxes,
        horizontalalignment="center",
        verticalalignment="bottom",
        fontsize=12
    )
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    # plt.show()

    return plt






