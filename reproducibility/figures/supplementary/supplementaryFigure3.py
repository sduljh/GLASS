import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

# 设置全局字体为Times New Roman
rcParams['font.family'] = 'Times New Roman'
rcParams['font.size'] = 16
rcParams['font.weight'] = 'bold'

# 数据解析
data_str = """simulation_data	default+StringTie2	1.3	0.7	72.6	60	36794	26716
simulation_data	EASTR+StringTie2	1.3	0.7	72.6	60	36789	26715
simulation_data	GLASS+StringTie2	1.1	0.5	73	59.1	36061	26324
simulation_data	default+Bambu	0.7	0.5	65.9	46.8	31649	20844
simulation_data	EASTR+Bambu	0.7	0.5	65.9	46.8	31662	20854
simulation_data	GLASS+Bambu	0.5	0.3	66	46.4	31328	20667
simulation_data	default+IsoQuant	0.1	0.1	90.9	55.5	27207	24741
simulation_data	EASTR+IsoQuant	0.1	0.1	91	55.5	27210	24750
simulation_data	GLASS+IsoQuant	0.1	0.1	91	54.6	26749	24337
SIRV_data	default+StringTie2	1.5	1	44.4	45.9	63	28
SIRV_data	EASTR+StringTie2	1.5	1	44.4	45.9	63	28
SIRV_data	GLASS+StringTie2	0	0	45.2	45.9	62	28
SIRV_data	default+Bambu	10	9.1	71.4	57.4	49	35
SIRV_data	EASTR+Bambu	10	9.1	71.4	57.4	49	35
SIRV_data	GLASS+Bambu	10	9.1	71.4	57.4	49	35
SIRV_data	default+IsoQuant	0	0	79.3	37.7	29	23
SIRV_data	EASTR+IsoQuant	0	0	79.3	37.7	29	23
SIRV_data	GLASS+IsoQuant	0	0	82.1	37.7	28	23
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
    figsize=(38, 7 * len(samples)),
    gridspec_kw={'wspace': 0.3, 'hspace': 0.4}
)

# 确保axs是二维数组
if len(samples) == 1:
    axs = np.array([axs])
plt.subplots_adjust(bottom=0.20)
# 遍历每个样本
for row_idx, (sample, assemblers) in enumerate(samples.items()):
    # 遍历每个组装器
    for col_idx, assembler in enumerate(assembler_order):
        assembler_data = assemblers[assembler]

        dis1 = [0.1, 0.1, 0.5, 6.0]
        dis2 = [0.3, 0.3, 0.5, 2.0]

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
            y_min = max(min(data) - dis1[metric_idx], 0)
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
           bbox_to_anchor=(0.5, 0.01),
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
plt.savefig('../supplementaryFigure3.pdf', dpi=300)
plt.show()

