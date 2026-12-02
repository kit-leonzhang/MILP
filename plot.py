import pandas as pd
import matplotlib.pyplot as plt
import re

# ==========================
# 1. 读取 CSV 文件
# ==========================
df = pd.read_csv(r"D:\下载\gpt_plot\fixed_last.csv")

# 获取所有时间切片，并按时间排序
time_points = sorted(df["time_min"].unique())

# 建立时间、硬件与状态的映射
state_map = df.set_index(
    ["time_min", "hardware"]
)["state"].to_dict()


# ==========================
# 2. 提取每个硬件的所有工作时间段
# ==========================
# 每个硬件对应一个列表，列表中可以包含多个 (开始时间, 结束时间)
work_intervals = {}

for hardware in df["hardware"].unique():

    intervals = []
    start_time = None

    for i, t in enumerate(time_points):

        # 如果当前时间切片中没有该硬件，则 state 为 None
        state = state_map.get((t, hardware))

        if state == "work":

            # 当前没有正在进行的工作时间段，开始一个新时间段
            if start_time is None:
                start_time = t

        else:

            # 非 work 状态（包括 carrier_shutdown）或硬件缺失：
            # 如果之前正在工作，则结束当前工作时间段
            if start_time is not None:
                intervals.append((start_time, t))
                start_time = None

        # 最后一个时间切片仍为 work，则结束时间设为 800
        if i == len(time_points) - 1 and start_time is not None:
            intervals.append((start_time, 800))
            start_time = None

    # 只保留至少产生过一段工作时间的硬件
    if intervals:
        work_intervals[hardware] = intervals


# ==========================
# 3. 硬件名称自然排序
# ==========================
def natural_key(value):
    return [
        int(x) if x.isdigit() else x.lower()
        for x in re.split(r"(\d+)", str(value))
    ]


hardware_list = sorted(
    work_intervals.keys(),
    key=natural_key
)


# ==========================
# 4. 绘制水平甘特图
# ==========================
fig_height = max(6, len(hardware_list) * 0.28)

fig, ax = plt.subplots(
    figsize=(16, fig_height)
)

bar_height = 0.62

# 每个硬件占据一个纵坐标位置；同一硬件可以有多段横柱
for y, hardware in enumerate(hardware_list):

    for start, end in work_intervals[hardware]:

        ax.barh(
            y=y,
            width=end - start,
            left=start,
            height=bar_height,
            color="#55BE83",
            edgecolor="#369966",
            linewidth=0.5
        )


# ==========================
# 5. 设置坐标轴
# ==========================
ax.set_yticks(range(len(hardware_list)))
ax.set_yticklabels(hardware_list, fontsize=8)

# 硬件名称从上到下排列
ax.invert_yaxis()

# 时间范围：0 ~ 800 分钟
ax.set_xlim(0, 800)
ax.set_xticks(range(0, 801, 50))

ax.set_xlabel("Time (min)", fontsize=11)
ax.set_ylabel("Hardware", fontsize=11)
ax.set_title("Hardware Work Schedule", fontsize=14)

# 添加垂直网格线
ax.grid(
    axis="x",
    linestyle="--",
    alpha=0.55
)
ax.set_axisbelow(True)

plt.tight_layout()


# ==========================
# 6. 保存图片
# ==========================
plt.savefig(
    r"D:\下载\gpt_plot\last.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

# 统计参与工作的硬件数量和工作时间段总数
total_intervals = sum(
    len(intervals)
    for intervals in work_intervals.values()
)

print("参与工作的硬件数量：", len(hardware_list))
print("工作时间段总数：", total_intervals)
print("甘特图绘制完成！")
