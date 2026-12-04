# Task 1 区域备电调度验收

Task 1 以区域服务时长为目标。至少 622/731 个栅格的 RSRP 达到 −100 dBm，至少 6 个电源下有 RRU 工作。PRB 仍由业务计算并用于功耗，工作功耗使用裁剪到 0–100% 的 PRB。

**发布方案在 810.081663 分钟首次失效，第 810 分钟可服务。** 独立上界证书排除了 815.550 分钟，当前连续上下界差 5.468337 分钟。末段 AM 电源耗尽使工作电源数低于 6。服务有效期间最低良好覆盖为 637/731 格。

## 从哪里开始

先读[算法说明的执行顺序](docs/algorithm.md#2-按命令追踪调用链)，每一步都列出了实际调用的函数。验收发布结果时，先运行 `verify --bound` 核对调度和上界，再运行 `reproduce` 从归档候选重建发布指令。移植到另一份数据时，使用 `solve --inputs 数据目录` 从全开计算新调度。

## 文件入口

- [完整算法和提升归因](docs/algorithm.md)按输入标定、连续回放、候选搜索、拼接、联合调时、验收和上界证明讲解。
- [正式指令 CSV](evidence/verified_schedule.csv)沿用 `time_min,hardware,state`。每个时刻的指令一起生效，实际电池耗尽由回放计算。
- [离线回放](evidence/replay.html)可查看初始参考态、RRU 操作及实际掉电。[逐事件逐小区明细](evidence/verified_trace.csv)含流量和 PRB。
- [输入和文件指纹](manifest.json)记录六份冻结输入及随包文件的 SHA-256。

## 输入文件

`solve` 从全开运行时，外部数据全部来自 `--inputs` 指定的目录，默认是 `data/input_snapshot/`。

| 文件 | 用途 |
| --- | --- |
| `table_1.csv` | 小区、RRU、电源和设备组关系，初始实测 PRB 与业务量 |
| `table_3.csv` | 栅格采样业务和信号强度 |
| `table_5.csv` | 业务量换算成原始 PRB 的系数 |
| `table_6.csv` | RRU 的工作和节能功耗参数 |
| `optimization_range.csv` | 优化范围内的 731 个栅格 |
| `config.json` | 冻结的验收口径，程序会校验支持的取值 |

初始电量和静态功耗由 Table 1、Table 6 标定。热启动时用 `--seed` 显式指定调度。历史复现和上界验收还会按各自命令读取 `evidence/` 下的归档候选、正式调度或证书。

## 安装与运行

先解压到普通目录，然后在包根目录运行。验收测试使用 Python 3.14、NumPy 2.4.6、HiGHS 1.16.0。复算和证书校验使用 NumPy，调时和配置 MILP 使用 `highspy`。

PowerShell：

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = 'src'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m regional_backup.task1 verify
python -m regional_backup.task1 reproduce --output reproduced
python -m regional_backup.task1 verify --bound --output acceptance.json
python -m unittest discover -s tests
```

在 bash 下，用 `export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` 设置环境变量，其余命令相同。命令的输出路径须为新路径。

如当前软件源没有 `requirements.txt` 中锁定的版本，可用 `python -m pip install --index-url https://pypi.org/simple -r requirements.txt` 从官方源安装，再运行上面的命令。

| 命令 | 六份模型输入之外还读取 | 如何判断本次运行完成 |
| --- | --- | --- |
| `verify` | 默认读取 `evidence/verified_schedule.csv`，也可以用 `--schedule` 指定其他调度。 | `continuous.first_failure_minute` 为 `810.0816631344219`，逐分钟核验第 810 分钟通过、第 811 分钟失效。 |
| `reproduce --output reproduced` | `route_a.csv` 与 `phase_profile_donor.csv` 用于重建，`reference.csv` 用于记录起点，`verified_schedule.csv` 用于指令对照。 | `reproduced/report.json` 的 `search.matches_verified_commands` 为 `true`，`schedule.csv` 的 SHA-256 与发布指令一致。`spliced_schedule.csv` 保留调时前的中间结果。 |
| `verify --bound --output acceptance.json` | 发布调度，以及 `evidence/condition_log.json` 和 `evidence/prices.json` 两份证书。 | `upper_bound.target_excluded_minute` 为 `815.55`，`upper_bound.exact_inequalities_verified` 为 `105`。`bound` 可单独运行。 |
| `solve --output cold_run` | 默认全开，现场生成候选。配置 `--seed` 时再读取指定调度。 | `cold_run/report.json` 的 `search.mode` 为 `cold`，包含可行时长和 `timing_seconds`。限时搜索的候选数和时长随机器及预算变化。 |

## 候选是怎么生成的

```powershell
# 从全开开始搜索，调度表和报告记录本次预算下的实际结果
python -m regional_backup.task1 solve --seconds 10 --output cold_run

# 用已有方案热启动临界事件修复
python -m regional_backup.task1 solve --seed evidence/reference.csv --seconds 15 --output warm_run

# 重跑已知实例的末段接班搜索，从冻结前序候选出发
python -m regional_backup.task1 relay --seconds 24 --output relay_run

# 查看局部配置库生成、MILP 求解和连续复算的过程
python -m regional_backup.task1 phase --seconds 30 --output configuration_run
```

`solve` 从输入推导候选和动作时刻。`relay` 重跑路线 A 原始实例的定向搜索，可复核 809.544518 分钟阶段方案。`phase` 从包内的原始阶段起点和两个备选调度出发，使用公开的配置宽度和搜索窗口。搜索时限、运行负载与候选数量会影响结果。发布方案的准确复现入口是 `reproduce`，它从验收时归档的候选重新拼接和调时。

要检查接班调度的归因，可用 `verify --schedule evidence/route_a_revert_ar_am.csv` 单独重放对照，首次失效应为 807.853909 分钟。对照来源和动作范围见[实际获胜路径](docs/algorithm.md#5-实际获胜路径与提升来源)。

## 本机端到端耗时

使用冻结输入，在同一台机器各运行一次。耗时单位为秒，模拟续航单位为分钟。

| 运行方式 | 读表和准备 | 搜索或复现 | 写 CSV 和回读验收 | 命令端到端 | 首次服务失效 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全开冷启动，搜索预算 10 秒 | 0.515 | 4.393 | 0.242 | **5.357** | 667.068 分钟 |
| 从归档阶段候选复现正式方案 | 0.532 | 0.111 | 0.362 | **1.194** | 810.082 分钟 |

命令端到端包含 Python 启动、输入读取、搜索、导出、回读验收和报告写入。10 秒是本次传入的搜索预算，搜索可以提前结束。全开冷启动和 810.082 分钟正式方案的复现分别计时。冷启动成功验收后的 `report.json` 会输出 `timing_seconds`，内部时钟从读表到调度验收结束。[计时原始记录](evidence/cold_start_timing.json) · [该次冷启动调度](evidence/cold_benchmark_schedule.csv)

## 源码阅读顺序

1. [`task1/cli.py`](src/regional_backup/task1/cli.py)处理输入、各阶段命令和输出。
2. [`task1/pipeline.py`](src/regional_backup/task1/pipeline.py)编排 Task 1 的构造、修复、拼接、调时和复算。
3. [`inputs.py`](src/regional_backup/inputs.py)、[`flow.py`](src/regional_backup/flow.py)和 [`verification.py`](src/regional_backup/verification.py)实现数据口径、分流、连续扣电与验收。
4. [`reference_relays.py`](src/regional_backup/task1/reference_relays.py)实现本实例的接班候选搜索。[`joint_phase_milp.py`](src/regional_backup/joint_phase_milp.py)生成与筛选各段配置，再联合优化配置和时刻。[`task1/retime.py`](src/regional_backup/task1/retime.py)实现最终固定状态序列的调时模型。
5. [`task1/proof/`](src/regional_backup/task1/proof/)读入证书、重算各阶段功率下界、核验逐步条件界和终端六站的联合约束。证书的功率、舍入方向和输入指纹一并检查。

事件时刻与整数检查点分别记录。发布方案的连续失败时刻是 810.081663 分钟，逐分钟评估也确认第 810 分钟通过。MILP 的 `Optimal` 状态对应给定配置与掉电次序的局部模型。全局上界来自独立证书。
