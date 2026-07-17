import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

# 设置全局字体为Times New Roman
rcParams['font.family'] = 'Times New Roman'
rcParams['font.size'] = 16
rcParams['font.weight'] = 'bold'

# 数据解析
data_str = """SRR30786404	default+StringTie2	4.6	1.4	52.7	12.3
SRR30786404	EASTR+StringTie2	4.5	1.4	52.8	12.3
SRR30786404	GLASS+StringTie2	3.9	1.1	54.2	12.1
SRR30786404	default+Bambu	2.3	1.3	50.9	7.9
SRR30786404	EASTR+Bambu	2.3	1.3	50.9	7.9
SRR30786404	GLASS+Bambu	1.6	0.9	52.3	7.8
SRR30786404	default+IsoQuant	1.5	0.7	74.5	7.3
SRR30786404	EASTR+IsoQuant	1.5	0.7	74.5	7.3
SRR30786404	GLASS+IsoQuant	1.3	0.6	75.7	7.2
ERR6053080	default+StringTie2	24.6	5.2	35.4	7.8
ERR6053080	EASTR+StringTie2	24.2	5.1	35.6	7.8
ERR6053080	GLASS+StringTie2	22.1	4	37.5	7.7
ERR6053080	default+Bambu	8.5	5.8	35	4.7
ERR6053080	EASTR+Bambu	8.3	5.7	35.2	4.7
ERR6053080	GLASS+Bambu	6.1	4	37.4	4.6
ERR6053080	default+IsoQuant	6.1	3.4	52.3	4.3
ERR6053080	EASTR+IsoQuant	6	3.4	52.4	4.3
ERR6053080	GLASS+IsoQuant	5.1	2.8	54.9	4.2
SRR30692516	default+StringTie2	9.6	3.4	40.2	14.6
SRR30692516	EASTR+StringTie2	9.4	3.3	40.4	14.5
SRR30692516	GLASS+StringTie2	8	2.6	42.2	14.3
SRR30692516	default+Bambu	5.3	3.2	39.7	7.9
SRR30692516	EASTR+Bambu	5.2	3.1	39.8	8
SRR30692516	GLASS+Bambu	3.7	2.2	41.5	7.8
SRR30692516	default+IsoQuant	3.5	1.6	62.3	8.4
SRR30692516	EASTR+IsoQuant	3.5	1.6	62.4	8.4
SRR30692516	GLASS+IsoQuant	2.8	1.3	64.5	8.3
SRR20637410	default+StringTie2	32.4	4.5	37.1	11.9
SRR20637410	EASTR+StringTie2	31.9	4.2	37.6	11.9
SRR20637410	GLASS+StringTie2	30.1	3.8	38.8	11.9
SRR20637410	default+Bambu	7.3	4.9	45.8	5.6
SRR20637410	EASTR+Bambu	7.1	4.8	45.7	5.8
SRR20637410	GLASS+Bambu	5.9	3.9	47.2	5.8
SRR20637410	default+IsoQuant	1.8	1.1	63.8	6.8
SRR20637410	EASTR+IsoQuant	1.8	1.1	63.8	6.8
SRR20637410	GLASS+IsoQuant	1.4	0.9	65.2	6.8
SRR23513619	default+StringTie2	27.2	8.4	26.8	12.9
SRR23513619	EASTR+StringTie2	26.1	7.5	27.6	12.9
SRR23513619	GLASS+StringTie2	23.2	6.1	29	12.8
SRR23513619	default+Bambu	12.3	8.4	40.2	5.3
SRR23513619	EASTR+Bambu	11.9	8.1	40.4	5.5
SRR23513619	GLASS+Bambu	9	6	43.8	5.5
SRR23513619	default+IsoQuant	6.9	3.8	45.7	7.7
SRR23513619	EASTR+IsoQuant	6.5	3.6	46.1	7.7
SRR23513619	GLASS+IsoQuant	5.1	2.7	48.9	7.6
SRR30692520	default+StringTie2	3.6	1.3	54.1	12.1
SRR30692520	EASTR+StringTie2	3.5	1.1	54.6	12.1
SRR30692520	GLASS+StringTie2	3	0.9	55.4	11.9
SRR30692520	default+Bambu	1.8	1.3	36.6	7.3
SRR30692520	EASTR+Bambu	1.7	1.2	36.7	7.4
SRR30692520	GLASS+Bambu	1.1	0.8	37.3	7.3
SRR30692520	default+IsoQuant	0.7	0.4	78.5	7.8
SRR30692520	EASTR+IsoQuant	0.7	0.4	78.7	7.9
SRR30692520	GLASS+IsoQuant	0.6	0.4	79.5	7.8
SRR17253008	default+StringTie2	13.7	3	38.9	11.5
SRR17253008	EASTR+StringTie2	12.8	2.3	39.8	11.5
SRR17253008	GLASS+StringTie2	11.5	1.4	41.6	11.3
SRR17253008	default+Bambu	5	3.5	40.3	6.8
SRR17253008	EASTR+Bambu	3.8	2.7	41.3	6.8
SRR17253008	GLASS+Bambu	2	1.4	43.4	6.8
SRR17253008	default+IsoQuant	1.4	0.6	63.1	7.4
SRR17253008	EASTR+IsoQuant	1.4	0.6	63.2	7.4
SRR17253008	GLASS+IsoQuant	1	0.5	64.8	7.3
SRR26545106	default+StringTie2	25.7	5.3	28.4	17
SRR26545106	EASTR+StringTie2	25.2	5	28.6	17
SRR26545106	GLASS+StringTie2	23.9	4.2	29.5	16.9
SRR26545106	default+Bambu	8.9	6.1	46.8	7.9
SRR26545106	EASTR+Bambu	8.6	5.9	47	8.1
SRR26545106	GLASS+Bambu	7.1	4.8	49.2	8.2
SRR26545106	default+IsoQuant	2.2	1.5	54.4	11.6
SRR26545106	EASTR+IsoQuant	2.2	1.4	54.4	11.6
SRR26545106	GLASS+IsoQuant	1.6	1.1	56	11.5
SRR28341944	default+StringTie2	2.8	3.7	48.1	37.1
SRR28341944	EASTR+StringTie2	2.8	3.6	48.2	37.1
SRR28341944	GLASS+StringTie2	2.3	3.2	49.2	37
SRR28341944	default+Bambu	2.3	2.4	44.2	31.2
SRR28341944	EASTR+Bambu	2.3	2.4	44.2	31.3
SRR28341944	GLASS+Bambu	1.7	1.9	44.6	31.7
SRR28341944	default+IsoQuant	0.8	1.5	70	32
SRR28341944	EASTR+IsoQuant	0.8	1.5	70	32
SRR28341944	GLASS+IsoQuant	0.6	1.2	71.4	31.9
DRR424742	default+StringTie2	2.9	3.8	42.5	42.4
DRR424742	EASTR+StringTie2	2.8	3.7	42.8	42.4
DRR424742	GLASS+StringTie2	2.2	3.2	43.4	42.2
DRR424742	default+Bambu	3	2.8	57.7	23.6
DRR424742	EASTR+Bambu	2.9	2.7	57.8	23.8
DRR424742	GLASS+Bambu	2.1	2.1	58.8	25.2
DRR424742	default+IsoQuant	0.9	1.4	67.5	36.6
DRR424742	EASTR+IsoQuant	0.8	1.3	67.7	36.6
DRR424742	GLASS+IsoQuant	0.7	1.2	68.2	36.6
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

        dis1 = [0.5, 0.5, 0.5, 4.0]
        dis2 = [0.3, 0.3, 0.3, 1.0]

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

                #ax.set_title(f"{assembler}\n{metric_map[metric_idx]}(%)", fontsize=24, pad=20)

            # 设置Y轴范围
            y_min = max(min(data) - dis1[metric_idx], 0)

            # y_min = min(data) - dis1[metric_idx]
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
           bbox_to_anchor=(0.5, 0.05),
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
plt.savefig('../Figure2.pdf', dpi=300)
plt.show()

