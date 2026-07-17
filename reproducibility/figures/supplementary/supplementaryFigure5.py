import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

# 设置全局字体为Times New Roman
rcParams['font.family'] = 'Times New Roman'
rcParams['font.size'] = 16
rcParams['font.weight'] = 'bold'

# 数据解析
data_str = """SRR30786404	default+StringTie2	3.3	1	69.6	16.4
SRR30786404	EASTR+StringTie2	3.2	1	69.7	16.4
SRR30786404	GLASS+StringTie2	2.7	0.8	71.7	15.9
SRR30786404	default+Bambu	0.7	0.4	97.9	100
SRR30786404	EASTR+Bambu	0.7	0.4	97.9	100
SRR30786404	GLASS+Bambu	0.5	0.3	98.3	100
SRR30786404	default+IsoQuant	0	0	0	0
SRR30786404	EASTR+IsoQuant	0	0	0	0
SRR30786404	GLASS+IsoQuant	0	0	0	0
ERR6053080	default+StringTie2	20.1	3.6	48.3	10.9
ERR6053080	EASTR+StringTie2	19.8	3.5	48.5	10.9
ERR6053080	GLASS+StringTie2	18.4	3	50.9	10.6
ERR6053080	default+Bambu	1.7	1	96.6	100
ERR6053080	EASTR+Bambu	1.6	1	96.6	100
ERR6053080	GLASS+Bambu	1.1	0.7	97.4	100
ERR6053080	default+IsoQuant	0	0	0	0
ERR6053080	EASTR+IsoQuant	0	0	0	0
ERR6053080	GLASS+IsoQuant	0	0	0	0
SRR30692516	default+StringTie2	7.4	2.7	57.9	19.7
SRR30692516	EASTR+StringTie2	7.3	2.6	58.1	19.7
SRR30692516	GLASS+StringTie2	6.2	2.1	60.8	19.1
SRR30692516	default+Bambu	1.7	1	96.1	100
SRR30692516	EASTR+Bambu	1.7	0.9	96.2	100
SRR30692516	GLASS+Bambu	1.2	0.7	97.1	100
SRR30692516	default+IsoQuant	0	0	0	0
SRR30692516	EASTR+IsoQuant	0	0	0	0
SRR30692516	GLASS+IsoQuant	0	0	0	0
SRR20637410	default+StringTie2	26.7	2.2	56.9	16.4
SRR20637410	EASTR+StringTie2	26.3	2.1	57.4	16.4
SRR20637410	GLASS+StringTie2	24.7	2	58.6	16.2
SRR20637410	default+Bambu	1.6	1	97	100
SRR20637410	EASTR+Bambu	1.6	1	97	100
SRR20637410	GLASS+Bambu	1.3	0.8	97.5	100
SRR20637410	default+IsoQuant	0	0	0	0
SRR20637410	EASTR+IsoQuant	0	0	0	0
SRR20637410	GLASS+IsoQuant	0	0	0	0
SRR23513619	default+StringTie2	21.2	5.2	45.4	18.5
SRR23513619	EASTR+StringTie2	20.3	4.7	46.4	18.5
SRR23513619	GLASS+StringTie2	18.1	3.9	48.2	18.2
SRR23513619	default+Bambu	2.9	1.8	94.7	100
SRR23513619	EASTR+Bambu	2.8	1.8	94.8	100
SRR23513619	GLASS+Bambu	2.1	1.3	96	100
SRR23513619	default+IsoQuant	0	0	0	0
SRR23513619	EASTR+IsoQuant	0	0	0	0
SRR23513619	GLASS+IsoQuant	0	0	0	0
SRR30692520	default+StringTie2	2.7	0.8	73.1	16.6
SRR30692520	EASTR+StringTie2	2.6	0.8	73.4	16.6
SRR30692520	GLASS+StringTie2	2.2	0.6	75.2	16.2
SRR30692520	default+Bambu	0.5	0.3	98.6	100
SRR30692520	EASTR+Bambu	0.5	0.3	98.6	100
SRR30692520	GLASS+Bambu	0.3	0.2	99	100
SRR30692520	default+IsoQuant	0	0	0	0
SRR30692520	EASTR+IsoQuant	0	0	0	0
SRR30692520	GLASS+IsoQuant	0	0	0	0
SRR17253008	default+StringTie2	11	1.8	59.8	16
SRR17253008	EASTR+StringTie2	10.4	1.4	60.9	16
SRR17253008	GLASS+StringTie2	9.6	0.9	63.4	15.6
SRR17253008	default+Bambu	1.3	0.9	97.1	100
SRR17253008	EASTR+Bambu	1	0.7	97.5	100
SRR17253008	GLASS+Bambu	0.5	0.3	98.5	100
SRR17253008	default+IsoQuant	0	0	0	0
SRR17253008	EASTR+IsoQuant	0	0	0	0
SRR17253008	GLASS+IsoQuant	0	0	0	0
SRR26545106	default+StringTie2	20.8	2.6	51.8	25.1
SRR26545106	EASTR+StringTie2	20.5	2.5	52.1	25.1
SRR26545106	GLASS+StringTie2	19.5	2.2	53.1	24.7
SRR26545106	default+Bambu	2.7	1.8	95	100
SRR26545106	EASTR+Bambu	2.6	1.7	95.1	100
SRR26545106	GLASS+Bambu	2.1	1.4	96.1	100
SRR26545106	default+IsoQuant	0	0	0	0
SRR26545106	EASTR+IsoQuant	0	0	0	0
SRR26545106	GLASS+IsoQuant	0	0	0	0
SRR28341944	default+StringTie2	1	1.2	73.8	45.8
SRR28341944	EASTR+StringTie2	1	1.2	73.8	45.8
SRR28341944	GLASS+StringTie2	1	1.1	74.7	45
SRR28341944	default+Bambu	0	0	0	0
SRR28341944	EASTR+Bambu	0	0	0	0
SRR28341944	GLASS+Bambu	0	0	0	0
SRR28341944	default+IsoQuant	0.5	1.1	82.9	45.4
SRR28341944	EASTR+IsoQuant	0.5	1.1	82.9	45.4
SRR28341944	GLASS+IsoQuant	0.4	0.9	83.7	44.5
DRR424742	default+StringTie2	1.3	1.6	72.1	53.2
DRR424742	EASTR+StringTie2	1.2	1.6	72.4	53.2
DRR424742	GLASS+StringTie2	1.1	1.5	73.1	52.4
DRR424742	default+IsoQuant	0.6	1.1	78.5	51.7
DRR424742	EASTR+IsoQuant	0.5	1	78.6	51.6
DRR424742	GLASS+IsoQuant	0.5	0.9	79	50.8
DRR424742	default+Bambu	0	0	0	0
DRR424742	EASTR+Bambu	0	0	0	0
DRR424742	GLASS+Bambu	0	0	0	0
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
plt.savefig('../supplementaryFigure5.pdf', dpi=300)
plt.show()

