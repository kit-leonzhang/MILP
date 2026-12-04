'''
网络韧性-区域备电
g00633876, 2026.8.19
'''
from service_relay_func_样机封装pub import *

# 该文件夹地址，改输出文件名称，改func.py中98,99行的弱覆盖阈值和覆盖率阈值


# base_cell_csv_path = r'D:\MAE\IMC\分批备电\VDF3_6站\cell_result_0724_new_0731修改版_Add_ID.csv'
# ep_csv_path = r'D:\MAE\IMC\分批备电\VDF3_6站\EP for Adaptive Network Resilience_4G - extend.csv'
# site_energy_csv_path = r'D:\MAE\IMC\分批备电\VDF3_6站\功耗仿真结果_0822.csv'
# LTE_RPMS_folder_path = r'D:\MAE\IMC\分批备电\VDF3_6站\grid_50m_LTE_calibrated3'
# specific_grids_path = r'D:\MAE\IMC\分批备电\VDF3_6站\6站栅格.csv'

folder_path = r'D:\\2026最优化大模型算法组\\技术项目_VDF备电\\最新样机代码\\0827实验数据\\output_0827\\'

data_path = r'D:\\2026最优化大模型算法组\\技术项目_VDF备电\\最新样机代码\\0827实验数据\\'
base_cell_csv_path = data_path + 'cell_result_0724_new_0731修改版_Add_ID.csv'
ep_csv_path = data_path + 'EP for Adaptive Network Resilience_4G - extend.csv'
site_energy_csv_path = data_path + '功耗仿真结果_0825_new.csv'
LTE_RPMS_folder_path = data_path + 'output_corrected'
specific_grids_path = data_path + '50m筛选栅格评估范围_new.csv'

output_file_name = '6站,-100,0.92'

# base_cell_csv_path = r'D:\MAE\IMC\分批备电\VDF3_7站\cell_result_0724_new_0731修改版_Add_ID.csv'
# ep_csv_path = r'D:\MAE\IMC\分批备电\VDF3_7站\EP for Adaptive Network Resilience_4G - extend.csv'
# site_energy_csv_path = r'D:\MAE\IMC\分批备电\VDF3_7站\功耗仿真结果_0822.csv'
# LTE_RPMS_folder_path = r'D:\MAE\IMC\分批备电\VDF3_7站\grid_50m_LTE_calibrated3'
# specific_grids_path = r'D:\MAE\IMC\分批备电\VDF3_7站\7站栅格.csv'

# mode可选{'下电','极致休眠','深度休眠','载波关断'}
site_id_lst, preselected_cell_lst, common_settings, power_settings \
    = func_read_csv(base_cell_csv_path,ep_csv_path,site_energy_csv_path,LTE_RPMS_folder_path,specific_grids_path, mode='下电')

mdl, opt_rlt, rlt_df, site_rf_df, lte_rpms_map_df_lst, lte_rpms_desc_df = func_Grid_O_resilience(LTE_RPMS_folder_path, ep_csv_path, specific_grids_path, site_id_lst, common_settings, power_settings, preselected_cell_lst)
plt = func_plot_rlt(mdl, opt_rlt, rlt_df, site_rf_df, common_settings, power_settings)
plt.savefig(folder_path+output_file_name+'.png')
rlt_df['蓝F']=rlt_df['S'].values+(rlt_df['Power'].values-rlt_df['S'].values*rlt_df['P_sleep'].values)/rlt_df['P_work'].values
rlt_df.to_csv(folder_path+output_file_name+'.csv',encoding='gbk',index=False)

# [site_id_lst[x] for x in range(len(site_id_lst)) if int(mdl.x_u[x].value)==1]
# [62504, 62243]
# for i in range(lte_rpms_desc_df.shape[0]):
#     if int(lte_rpms_desc_df['site_id_str'].iloc[i]) in [62504, 62243]:
#         print(lte_rpms_desc_df.iloc[i].values.reshape(-1).tolist())
