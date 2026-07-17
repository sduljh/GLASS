import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

# 设置全局字体为 Times New Roman
rcParams['font.family'] = 'Times New Roman'
rcParams['font.size'] = 14
rcParams['font.weight'] = 'bold'
# 数据解析
data_str = """SRR14286063	default+StringTie2	30.2	8.5	31	13.1	71497	22194
SRR14286063	EASTR+StringTie2	29.8	8.2	31.4	13.1	70646	22195
SRR14286063	GLASS+StringTie2	27.1	5.2	35.5	12.9	61711	21901
SRR14286063	default+Bambu	16.7	11.9	28.6	6.1	36018	10294
SRR14286063	EASTR+Bambu	16.3	11.6	28.9	6.1	35877	10357
SRR14286063	GLASS+Bambu	9.5	6.5	34.3	6	29718	10188
SRR14286063	default+IsoQuant	9.1	5.2	40.7	7.6	31402	12784
SRR14286063	EASTR+IsoQuant	9	5.2	40.8	7.6	31380	12793
SRR14286063	GLASS+IsoQuant	7.1	4	44.7	7.4	28195	12606
SRR14286063_10GB	default+StringTie2	17.3	4.2	40.5	10.1	42277	17121
SRR14286063_10GB	EASTR+StringTie2	17	4.1	40.7	10.1	42023	17103
SRR14286063_10GB	GLASS+StringTie2	15.1	2.7	43.8	9.9	38218	16724
SRR14286063_10GB	default+Bambu	7.5	4.9	34.8	5.8	28473	9897
SRR14286063_10GB	EASTR+Bambu	7.4	4.9	34.8	5.9	28459	9914
SRR14286063_10GB	GLASS+Bambu	4.5	2.8	37.8	5.7	25562	9667
SRR14286063_10GB	default+IsoQuant	4.6	2.4	55	5.9	18279	10052
SRR14286063_10GB	EASTR+IsoQuant	4.6	2.4	55.1	5.9	18260	10053
SRR14286063_10GB	GLASS+IsoQuant	3.3	1.7	58.6	5.9	16917	9908
SRR14286063_20GB	default+StringTie2	24.3	6.3	35.2	11.9	57071	20065
SRR14286063_20GB	EASTR+StringTie2	24	6	35.5	11.9	56587	20071
SRR14286063_20GB	GLASS+StringTie2	21.7	3.9	39.1	11.7	50599	19763
SRR14286063_20GB	default+Bambu	11.9	8.2	31.7	6	32139	10176
SRR14286063_20GB	EASTR+Bambu	11.7	8	31.9	6	32015	10203
SRR14286063_20GB	GLASS+Bambu	6.8	4.4	36.1	5.9	27788	10042
SRR14286063_20GB	default+IsoQuant	6.8	3.7	47.2	6.9	24571	11608
SRR14286063_20GB	EASTR+IsoQuant	6.8	3.7	47.3	6.9	24569	11611
SRR14286063_20GB	GLASS+IsoQuant	5.1	2.7	51.2	6.8	22380	11453
SRR14286063_30GB	default+StringTie2	28.7	7.9	32.1	12.8	67542	21687
SRR14286063_30GB	EASTR+StringTie2	28.3	7.6	32.4	12.8	66832	21685
SRR14286063_30GB	GLASS+StringTie2	25.7	4.9	36.5	12.7	58773	21428
SRR14286063_30GB	default+Bambu	15.4	10.9	29.3	6.1	35016	10258
SRR14286063_30GB	EASTR+Bambu	15	10.6	29.5	6.1	34902	10303
SRR14286063_30GB	GLASS+Bambu	8.8	5.9	34.7	6	29296	10156
SRR14286063_30GB	default+IsoQuant	8.4	4.8	42.4	7.4	29446	12471
SRR14286063_30GB	EASTR+IsoQuant	8.4	4.8	42.4	7.4	29419	12479
SRR14286063_30GB	GLASS+IsoQuant	6.5	3.6	46.3	7.3	26585	12305
SRR22522147	default+StringTie2	15.4	6.6	34	10	49836	16961
SRR22522147	EASTR+StringTie2	14.1	5.7	35.4	10	47921	16970
SRR22522147	GLASS+StringTie2	12.9	4.8	36.4	10	46447	16912
SRR22522147	default+Bambu	6.8	4.4	35.7	5.8	27435	9799
SRR22522147	EASTR+Bambu	6.1	4	36.2	6	28038	10156
SRR22522147	GLASS+Bambu	5.4	3.5	37.1	6.1	27762	10290
SRR22522147	default+IsoQuant	10.4	4	39.7	7.3	31144	12349
SRR22522147	EASTR+IsoQuant	9.7	3.5	41	7.3	30245	12402
SRR22522147	GLASS+IsoQuant	9.7	3.4	41.1	7.3	29955	12313
SRR22522147_10GB	default+StringTie2	10.8	3.8	39.6	9.2	39194	15531
SRR22522147_10GB	EASTR+StringTie2	10.2	3.3	40.6	9.2	38293	15528
SRR22522147_10GB	GLASS+StringTie2	9.4	2.9	41.2	9.1	37386	15420
SRR22522147_10GB	default+Bambu	4.5	2.8	37.1	6.7	30755	11418
SRR22522147_10GB	EASTR+Bambu	4.1	2.6	37.4	6.9	31045	11625
SRR22522147_10GB	GLASS+Bambu	3.6	2.2	38.1	6.8	30205	11507
SRR22522147_10GB	default+IsoQuant	8	2.8	44.9	7.4	27901	12533
SRR22522147_10GB	EASTR+IsoQuant	7.6	2.6	45.7	7.4	27470	12564
SRR22522147_10GB	GLASS+IsoQuant	7.4	2.4	46.3	7.4	26912	12458
SRR22522147_20GB	default+StringTie2	12.9	5	36.8	9.7	44574	16414
SRR22522147_20GB	EASTR+StringTie2	11.9	4.3	38	9.7	43137	16402
SRR22522147_20GB	GLASS+StringTie2	11.1	3.8	38.7	9.6	42204	16322
SRR22522147_20GB	default+Bambu	5.6	3.6	36.4	6.4	29823	10856
SRR22522147_20GB	EASTR+Bambu	5.1	3.2	36.8	6.6	30340	11163
SRR22522147_20GB	GLASS+Bambu	4.5	2.8	37.5	6.6	29618	11103
SRR22522147_20GB	default+IsoQuant	9.2	3.4	42.2	7.5	29913	12629
SRR22522147_20GB	EASTR+IsoQuant	8.6	3	43.3	7.5	29261	12665
SRR22522147_20GB	GLASS+IsoQuant	8.5	2.9	43.5	7.4	28875	12573
SRR22522147_30GB	default+StringTie2	14.2	5.8	35.2	9.9	47500	16724
SRR22522147_30GB	EASTR+StringTie2	13.1	5.1	36.5	9.9	45838	16733
SRR22522147_30GB	GLASS+StringTie2	12.1	4.4	37.4	9.9	44644	16676
SRR22522147_30GB	default+Bambu	6.3	4.1	36.1	6.1	28616	10326
SRR22522147_30GB	EASTR+Bambu	5.6	3.6	36.6	6.3	29105	10658
SRR22522147_30GB	GLASS+Bambu	5	3.1	37.4	6.3	28678	10715
SRR22522147_30GB	default+IsoQuant	9.9	3.7	40.7	7.4	30816	12556
SRR22522147_30GB	EASTR+IsoQuant	9.2	3.2	42	7.4	29950	12584
SRR22522147_30GB	GLASS+IsoQuant	9.2	3.2	42.1	7.4	29674	12502
"""

# 解析数据
samples = {}
lines = data_str.strip().split('\n')
for line in lines:
    parts = line.split('	')
    sample = parts[0]
    method_assembler = parts[1]
    values = list(map(float, parts[2:]))
    method, assembler = method_assembler.split('+')
    if sample not in samples:
        samples[sample] = {}
    if assembler not in samples[sample]:
        samples[sample][assembler] = {}
    samples[sample][assembler][method] = values
# 简写映射
metric_map = {
    0: 'NRER',
    1: 'NRIR',
    2: 'ICLR',
    3: 'ICLS'
}
assembler_order = ['StringTie2', 'Bambu', 'IsoQuant']
method_order = ['default', 'EASTR', 'GLASS']
metric_order = [0, 1, 2, 3]  # 对应NRER, NRIR, ICLR, ICLS
# 颜色和标记样式映射
color_map = {
    'default': 'tab:blue',
    'EASTR': 'tab:orange',
    'GLASS': 'tab:green'
}
marker_map = {
    'default': 'o',
    'EASTR': 's',
    'GLASS': 'd'
}
# 线型映射
linestyle_map = {
    'default': 'solid',
    'EASTR': 'dashed',
    'GLASS': 'dashdot'
}

legend_labels = [
    'Assembler with Raw alignments',
    'Assembler with EASTR-cleaned alignments',
    'Assembler with GLASS-cleaned alignments',
]
# 下采样顺序（手动排序）
def parse_size(sample):
    if "_10GB" in sample:
        return 10
    elif "_20GB" in sample:
        return 20
    elif "_30GB" in sample:
        return 30
    else:
        return 40  # 原始数据，设为40


# 获取所有sample名字并排序
sample_order = sorted(samples.keys(), key=lambda x: (x.split('_')[0], parse_size(x)))
x_ticks = sorted(set(parse_size(s) for s in sample_order))
# 创建6行（两组数据）4列（评估指标）的图表
fig, axs = plt.subplots(6, 4, figsize=(20, 20), sharex=True, sharey=False)
plt.subplots_adjust(hspace=0.25, wspace=0.25)  # 增加子图间距
# 设置大标题
# plt.suptitle('Assembly Performance Comparison', fontsize=20, fontweight='bold')
# 设置列的标题
for ax, metric in zip(axs[0], ['NRER', 'NRIR', 'ICLR', 'ICLS']):
    ax.set_title(metric, fontsize=18, fontweight='bold')
# 行标题
group_names = ['Group 1', 'Group 2']
assembler_labels = assembler_order * 2  # 两组数据的拼接软件标签
# 行标注映射
row_labels = {
    0: 'SRR22522147', 1: 'SRR22522147', 2: 'SRR22522147',
    3: 'SRR14286063', 4: 'SRR14286063', 5: 'SRR14286063'
}
# Y轴范围边距设置（根据不同指标微调）
dis1 = [1.0, 1.0, 1.0, 1.0]  # 下边距
dis2 = [1.0, 1.0, 1.0, 1.0]  # 上边距
# 标签背景样式
label_bbox_props = dict(
    boxstyle="round,pad=0.3",
    facecolor="#DDDDDD",
    edgecolor="none",
    alpha=1.0
)
label_bbox_props2 = dict(
    boxstyle="round,pad=0.3",
    facecolor="grey",
    edgecolor="none",
    alpha=1.0
)
# 绘制每个子图
for row_idx in range(6):
    for col_idx, metric_idx in enumerate(metric_order):
        ax = axs[row_idx, col_idx]
        ax.grid(alpha=0.3)
        # 确定当前行对应的数据集和拼接软件
        dataset_group = 1 if row_idx < 3 else 2
        assembler = assembler_order[row_idx % 3]  # 0-2: StringTie2, Bambu, IsoQuant
        # 收集当前子图所有数据点
        all_y_vals = []
        for method in method_order:
            x_vals = []
            y_vals = []
            for sample in sample_order:
                # 只处理当前数据集的数据
                if (dataset_group == 1 and 'SRR22522147' in sample) or \
                        (dataset_group == 2 and 'SRR14286063' in sample):
                    if assembler in samples[sample] and method in samples[sample][assembler]:
                        value = samples[sample][assembler][method][metric_idx]
                        x_vals.append(parse_size(sample))
                        y_vals.append(value)
                        all_y_vals.append(value)
            # 绘制线条和数据点
            ax.plot(x_vals, y_vals,
                    marker=marker_map[method],
                    markersize=8,
                    linestyle=linestyle_map[method],
                    color=color_map[method],
                    label=method,
                    linewidth=2)
            # 添加数据点标签
            # for x, y in zip(x_vals, y_vals):
            #     ax.text(x, y, f'{y:.1f}', fontsize=10, ha='center', va='bottom', bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
        # 设置Y轴范围（基于所有方法的数据点）
        if all_y_vals:  # 确保有数据
            min_val = min(all_y_vals) - dis1[col_idx]
            max_val = max(all_y_vals) + dis2[col_idx]
            ax.set_ylim(min_val, max_val)
            ax.tick_params(axis='y', direction='in', labelsize=16)  # y 轴刻度朝里

        # 设置X轴刻度和标签（用"Original"代替40）
        x_labels = [f"{size}GB" if size != 40 else "Original" for size in x_ticks]
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels, fontweight='bold')
        # 只在最后一行添加X轴标题
        if row_idx == 5:
            ax.set_xlabel('Subsampling Size', fontsize=20, fontweight='bold')
        # 添加行标签（左侧数据编号） - 只显示在中间行
        if col_idx == 0 and row_idx % 3 == 1:  # 每组数据的第二行
            ax.annotate(row_labels[row_idx],
                        xy=(0.1, 0.5),
                        xytext=(-0.45, 0.5),
                        xycoords='axes fraction',
                        textcoords='axes fraction',
                        fontsize=20,
                        fontweight='bold',
                        ha='center',
                        va='center',
                        bbox=label_bbox_props)
        # 添加右侧拼接软件标签（带背景）
        if col_idx == 3:
            ax.annotate(assembler_labels[row_idx],
                        xy=(1, 0.5),
                        xytext=(1.25, 0.5),
                        xycoords='axes fraction',
                        textcoords='axes fraction',
                        fontsize=20,
                        fontweight='bold',
                        ha='center',
                        va='center',
                        color='white',
                        bbox=label_bbox_props2)
# 添加大括号
brace_kwargs = dict(color='#DDDDDD', lw=8, clip_on=False, zorder=10)
axs[2, 0].annotate('', xy=(-0.16, 0.2), xytext=(-0.16, 3.3),
                   xycoords='axes fraction', textcoords='axes fraction',
                   arrowprops=dict(arrowstyle='<->', **brace_kwargs))
axs[5, 0].annotate('', xy=(-0.16, 0.2), xytext=(-0.16, 3.3),
                   xycoords='axes fraction', textcoords='axes fraction',
                   arrowprops=dict(arrowstyle='<->', **brace_kwargs))
# 在大括号旁边添加文本
# axs[1, 0].text(-0.25, 1.5, 'Dataset 1', transform=axs[1, 0].transAxes, fontsize=16, fontweight='bold', rotation=90, ha='right', va='center')
# axs[4, 0].text(-0.25, 1.5, 'Dataset 2', transform=axs[4, 0].transAxes, fontsize=16, fontweight='bold', rotation=90, ha='right', va='center')
# 添加图例（单独在左下角位置）
handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc='center',
           bbox_to_anchor=(0.5, 0.02),
           ncol=3, fontsize=20,
           #title='Method',
           title_fontsize=20)
# 调整布局
plt.subplots_adjust(top=0.95, bottom=0.08, left=0.13, right=0.92)
# 保存和显示
plt.savefig("../Figure3.pdf", dpi=300, bbox_inches='tight')
plt.show()
