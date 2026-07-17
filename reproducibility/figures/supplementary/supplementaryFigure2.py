import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

# 设置全局字体为Times New Roman
rcParams['font.family'] = 'Times New Roman'
rcParams['font.size'] = 16
rcParams['font.weight'] = 'bold'

# 数据解析
data_str = """SRR28341944	default+StringTie2	47.2	51.1	18.3	13.2
SRR28341944	EASTR+StringTie2	47.2	51.1	18.4	13.3
SRR28341944	GLASS+StringTie2	47.3	51	18.5	13.2
SRR28341944	default+Bambu	1.3	1.6	44.6	30.5
SRR28341944	EASTR+Bambu	1.3	1.6	44.5	30.8
SRR28341944	GLASS+Bambu	1.2	1.4	44.7	31
SRR28341944	default+IsoQuant	0.9	1.6	68.4	30.4
SRR28341944	EASTR+IsoQuant	0.9	1.6	68.4	30.5
SRR28341944	GLASS+IsoQuant	0.8	1.3	69.5	30.3
SRR17253008	default+StringTie2	57.7	52.3	10.8	3.5
SRR17253008	EASTR+StringTie2	55.7	50.6	12.2	3.5
SRR17253008	GLASS+StringTie2	56.6	51.4	11.5	3.4
SRR17253008	default+Bambu	7.7	5.3	37.5	6.4
SRR17253008	EASTR+Bambu	4.9	3.3	39.9	6.7
SRR17253008	GLASS+Bambu	7.1	4.8	37.8	6.5
SRR17253008	default+IsoQuant	7	4.5	52.1	7.1
SRR17253008	EASTR+IsoQuant	2.3	1.3	59.1	7.1
SRR17253008	GLASS+IsoQuant	4.3	2.8	56.6	7
SRR30692520	default+StringTie2	48.5	48.7	24.8	5.5
SRR30692520	EASTR+StringTie2	48.5	48.7	25.1	5.5
SRR30692520	GLASS+StringTie2	48.4	48.6	25.4	5.4
SRR30692520	default+Bambu	1.6	1.1	37.3	7.1
SRR30692520	EASTR+Bambu	1.4	1	37.4	7.2
SRR30692520	GLASS+Bambu	1.2	0.8	37.7	7.1
SRR30692520	default+IsoQuant	0.9	0.6	74.7	7.5
SRR30692520	EASTR+IsoQuant	0.9	0.6	74.9	7.5
SRR30692520	GLASS+IsoQuant	0.8	0.5	75.5	7.5
SRR20637410	default+StringTie2	61	49.3	12	3.5
SRR20637410	EASTR+StringTie2	61	49.3	12.1	3.5
SRR20637410	GLASS+StringTie2	61	49.2	12.4	3.5
SRR20637410	default+Bambu	6.7	4.3	46.7	5.4
SRR20637410	EASTR+Bambu	6.1	3.9	47.2	5.5
SRR20637410	GLASS+Bambu	5	3.2	48.5	5.5
SRR20637410	default+IsoQuant	2.4	1.6	60.1	6.4
SRR20637410	EASTR+IsoQuant	2.3	1.5	60.3	6.4
SRR20637410	GLASS+IsoQuant	2	1.3	61.4	6.4
ERR6053080	default+StringTie2	60.3	50.4	11.7	2.4
ERR6053080	EASTR+StringTie2	59.9	50.1	12	2.4
ERR6053080	GLASS+StringTie2	59.7	50	12.1	2.3
ERR6053080	default+Bambu	9.1	6.1	35.2	4.2
ERR6053080	EASTR+Bambu	8.2	5.5	35.8	4.2
ERR6053080	GLASS+Bambu	7.3	4.8	36.4	4.1
ERR6053080	default+IsoQuant	6.8	4.1	49.3	4
ERR6053080	EASTR+IsoQuant	6.6	3.9	49.5	4
ERR6053080	GLASS+IsoQuant	5.8	3.4	51.5	3.9
SRR23513619	default+StringTie2	58.5	50.9	9.6	4
SRR23513619	EASTR+StringTie2	58.3	50.7	9.8	4
SRR23513619	GLASS+StringTie2	57.5	50.3	10.2	4
SRR23513619	default+Bambu	9	5.8	42.8	5.4
SRR23513619	EASTR+Bambu	8.4	5.4	43.3	5.5
SRR23513619	GLASS+Bambu	5.6	3.5	46.7	5.4
SRR23513619	default+IsoQuant	5.9	3.3	44.8	7.1
SRR23513619	EASTR+IsoQuant	5.6	3.1	45.3	7.2
SRR23513619	GLASS+IsoQuant	4.5	2.4	47.6	7
"""

# 解析数据
samples = {}
lines = data_str.strip().split('\n')
current_sample = None

for line in lines:
    parts = line.split('\t')
    sample = parts[0]
    method_assembler = parts[1]
    values = list(map(float, parts[2:]))

    # 分离方法和组装器
    method, assembler = method_assembler.split('+')

    if sample not in samples:
        samples[sample] = {}

    if assembler not in samples[sample]:
        samples[sample][assembler] = {}

    samples[sample][assembler][method] = values

# 简写映射
metric_map = {
    0: 'NRER',  # Intron_Precision
    1: 'NRIR',  # Exon_Precision
    2: 'ICLR',  # Intron_Chain_Precision
    3: 'ICLS'  # Intron_Chain_Sensitivity
}

assembler_order = ['StringTie2', 'Bambu', 'IsoQuant']
method_order = ['default', 'EASTR', 'GLASS']

# 更新颜色映射：为每个组装器分配不同深浅的颜色
color_map = {
    'StringTie2': {
        'default': '#1f3c6d',  # 深蓝
        'EASTR': '#3b74a6',    # 中蓝
        'GLASS': '#a3c6e3'     # 浅蓝
    },
    'Bambu': {
        'default': '#1a4d1a',  # 深绿
        'EASTR': '#3d8b3d',    # 中绿
        'GLASS': '#99cc99'     # 浅绿
    },
    'IsoQuant': {
        'default': '#6b2d5c',  # 深粉
        'EASTR': '#b266a2',    # 中粉
        'GLASS': '#e6b3cc'     # 浅粉
    }
}

# 图例标签
legend_labels = [
    'StringTie2 with Raw alignments',
    'StringTie2 with EASTR-cleaned alignments',
    'StringTie2 with GLASS-cleaned alignments',
    'Bambu with Raw alignments',
    'Bambu with EASTR-cleaned alignments',
    'Bambu with GLASS-cleaned alignments',
    'IsoQuant with Raw alignments',
    'IsoQuant with EASTR-cleaned alignments',
    'IsoQuant with GLASS-cleaned alignments'
]

# 图例颜色
legend_colors = [
    color_map['StringTie2']['default'],
    color_map['StringTie2']['EASTR'],
    color_map['StringTie2']['GLASS'],
    color_map['Bambu']['default'],
    color_map['Bambu']['EASTR'],
    color_map['Bambu']['GLASS'],
    color_map['IsoQuant']['default'],
    color_map['IsoQuant']['EASTR'],
    color_map['IsoQuant']['GLASS']
]

# 创建图表
fig, axs = plt.subplots(
    len(samples), 12,
    figsize=(38, 6 * len(samples)),
    gridspec_kw={'wspace': 0.3, 'hspace': 0.4}
)

# 确保axs是二维数组
if len(samples) == 1:
    axs = np.array([axs])

# 遍历每个样本
for row_idx, (sample, assemblers) in enumerate(samples.items()):
    # 遍历每个组装器
    for col_idx, assembler in enumerate(assembler_order):
        assembler_data = assemblers[assembler]

        dis1 = [0.5, 0.5, 0.5, 2.0]
        dis2 = [0.3, 0.3, 0.3, 0.5]

        # 遍历每个指标
        for metric_idx in range(4):
            # 当前子图位置 (计算在行中的位置)
            ax_idx = col_idx * 4 + metric_idx
            ax = axs[row_idx, ax_idx]

            # 提取数据
            data = []
            for method in method_order:
                data.append(assembler_data[method][metric_idx])

            # 创建条形图，使用对应组装器的颜色
            bar_positions = np.arange(len(method_order))
            bars = ax.bar(bar_positions, data, color=[color_map[assembler][m] for m in method_order])

            # 设置标题和标签
            if row_idx == 0:
                ax.set_title(f"{metric_map[metric_idx]}(%)", fontsize=32, pad=20)

            # 设置Y轴范围
            y_min = min(data) - dis1[metric_idx]
            y_max = max(data) + dis2[metric_idx]
            ax.set_ylim(y_min, y_max)
            ax.tick_params(axis='y', direction='in', labelsize=20)  # y 轴刻度朝里

            # 设置刻度标签
            ax.set_xticks([])
            ax.tick_params(axis='y', labelsize=18)

            # 添加网格线
            ax.grid(axis='y', alpha=0.3)

    # 添加样本标签
    #fig.text(0.01, 0.93 - row_idx / len(samples) / 1.1, sample,
    #         fontsize=36, ha='left', va='top',
    #         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.5))
    # 添加样本标签
    for row_idx, (sample, assemblers) in enumerate(samples.items()):
        # 获取当前行第一个子图的位置信息
        ax_pos = axs[row_idx, 0].get_position()
        # 计算当前行的中心Y坐标（通过第一个子图的中心位置计算）
        center_y = (ax_pos.y0 + ax_pos.y1) / 2

        # 添加标签，使用计算出的中心位置
        fig.text(0.01, center_y, sample,
                 fontsize=36, ha='left', va='center',  # 垂直居中对齐
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.5))
# 添加图例
handles = [plt.Rectangle((0, 1), 1, 1, fc=color) for color in legend_colors]
fig.legend(handles, legend_labels,
           loc='lower center',
           bbox_to_anchor=(0.5, 0.03),
           ncol=3,
           fontsize=32,
           frameon=True,
           fancybox=True,
           shadow=True,
           facecolor='white')

# 添加全局标题
# plt.suptitle("Transcript Assembly Performance Metrics", fontsize=48, y=0.97)

# 调整布局并保存
plt.tight_layout()
# plt.subplots_adjust(top=0.92, bottom=0.10)
plt.savefig('../supplementaryFigure2.pdf', dpi=300)
plt.show()

