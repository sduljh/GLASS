import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from io import StringIO

# Set global font settings
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams['font.size'] = 20
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['axes.labelsize'] = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
plt.rcParams['legend.fontsize'] = 20
plt.rcParams['legend.title_fontsize'] = 20

# Create DataFrame from the provided data
data = """Sample	Method	Intron_Chain_Precision
SRR30786404	default+StringTie2	52.7
SRR30786404	2passtools+StringTie2	53.3
SRR30786404	2passtools+GLASS+StringTie2	55
SRR30786404	default+Bambu	50.9
SRR30786404	2passtools+Bambu	51.2
SRR30786404	2passtools+GLASS+Bambu	52.4
SRR30786404	default+IsoQuant	74.5
SRR30786404	2passtools+IsoQuant	74.7
SRR30786404	2passtools+GLASS+IsoQuant	76
ERR6053080	default+StringTie2	35.4
ERR6053080	2passtools+StringTie2	35.3
ERR6053080	2passtools+GLASS+StringTie2	37.6
ERR6053080	default+Bambu	35
ERR6053080	2passtools+Bambu	35.4
ERR6053080	2passtools+GLASS+Bambu	37.3
ERR6053080	default+IsoQuant	52.3
ERR6053080	2passtools+IsoQuant	52.8
ERR6053080	2passtools+GLASS+IsoQuant	55.2
SRR30692516	default+StringTie2	40.2
SRR30692516	2passtools+StringTie2	41.1
SRR30692516	2passtools+GLASS+StringTie2	43.4
SRR30692516	default+Bambu	39.7
SRR30692516	2passtools+Bambu	40.2
SRR30692516	2passtools+GLASS+Bambu	41.8
SRR30692516	default+IsoQuant	62.3
SRR30692516	2passtools+IsoQuant	62.6
SRR30692516	2passtools+GLASS+IsoQuant	64.9
SRR20637410	default+StringTie2	37.1
SRR20637410	2passtools+StringTie2	36.7
SRR20637410	2passtools+GLASS+StringTie2	38.5
SRR20637410	default+Bambu	45.8
SRR20637410	2passtools+Bambu	45.9
SRR20637410	2passtools+GLASS+Bambu	47.3
SRR20637410	default+IsoQuant	63.8
SRR20637410	2passtools+IsoQuant	64
SRR20637410	2passtools+GLASS+IsoQuant	65.4
SRR23513619	default+StringTie2	26.8
SRR23513619	2passtools+StringTie2	26.6
SRR23513619	2passtools+GLASS+StringTie2	29.1
SRR23513619	default+Bambu	40.2
SRR23513619	2passtools+Bambu	40.7
SRR23513619	2passtools+GLASS+Bambu	44.4
SRR23513619	default+IsoQuant	45.7
SRR23513619	2passtools+IsoQuant	46.1
SRR23513619	2passtools+GLASS+IsoQuant	49.1
SRR30692520	default+StringTie2	54.1
SRR30692520	2passtools+StringTie2	55.6
SRR30692520	2passtools+GLASS+StringTie2	57.1
SRR30692520	default+Bambu	36.6
SRR30692520	2passtools+Bambu	36.9
SRR30692520	2passtools+GLASS+Bambu	37.3
SRR30692520	default+IsoQuant	78.5
SRR30692520	2passtools+IsoQuant	78.7
SRR30692520	2passtools+GLASS+IsoQuant	79.7
SRR17253008	default+StringTie2	38.9
SRR17253008	2passtools+StringTie2	39.7
SRR17253008	2passtools+GLASS+StringTie2	42.5
SRR17253008	default+Bambu	40.3
SRR17253008	2passtools+Bambu	40.5
SRR17253008	2passtools+GLASS+Bambu	43.4
SRR17253008	default+IsoQuant	63.1
SRR17253008	2passtools+IsoQuant	63.1
SRR17253008	2passtools+GLASS+IsoQuant	64.6
SRR26545106	default+StringTie2	28.4
SRR26545106	2passtools+StringTie2	28.2
SRR26545106	2passtools+GLASS+StringTie2	29.7
SRR26545106	default+Bambu	46.8
SRR26545106	2passtools+Bambu	47.1
SRR26545106	2passtools+GLASS+Bambu	49.6
SRR26545106	default+IsoQuant	54.4
SRR26545106	2passtools+IsoQuant	54.8
SRR26545106	2passtools+GLASS+IsoQuant	56.2
SRR28341944	default+StringTie2	48.1
SRR28341944	2passtools+StringTie2	50.5
SRR28341944	2passtools+GLASS+StringTie2	51.3
SRR28341944	default+Bambu	44.2
SRR28341944	2passtools+Bambu	44.3
SRR28341944	2passtools+GLASS+Bambu	44.4
SRR28341944	default+IsoQuant	70
SRR28341944	2passtools+IsoQuant	69.5
SRR28341944	2passtools+GLASS+IsoQuant	70.7
DRR424742	default+StringTie2	42.5
DRR424742	2passtools+StringTie2	45.1
DRR424742	2passtools+GLASS+StringTie2	45.8
DRR424742	default+Bambu	57.7
DRR424742	2passtools+Bambu	58.8
DRR424742	2passtools+GLASS+Bambu	59.3
DRR424742	default+IsoQuant	67.5
DRR424742	2passtools+IsoQuant	67.3
DRR424742	2passtools+GLASS+IsoQuant	67.8"""

df = pd.read_csv(StringIO(data), sep='\t')

# Add Tool and Pipeline columns
df['Tool'] = df['Method'].apply(lambda x: x.split('+')[-1])
df['Pipeline'] = df['Method'].apply(lambda x: '+'.join(x.split('+')[:-1]))
df['Pipeline_Code'] = df['Pipeline'].map({
    'default': 0,
    '2passtools': 1,
    '2passtools+GLASS': 2
})

# Create figure with increased width for the legend space
fig, axes = plt.subplots(1, 3, figsize=(20, 12), dpi=100)  # Increased width for legend space
tools = ['StringTie2', 'Bambu', 'IsoQuant']  # Three assemblers to compare
colors = plt.cm.tab20(np.linspace(0, 1, len(df['Sample'].unique())))  # Distinct colors per sample
assemblers = ['Assembler - StringTie2', 'Assembler - Bambu', 'Assembler - IsoQuant']

# Pipeline markers: 0=square, 1=circle, 2=triangle
pipeline_markers = {0: 's', 1: 'o', 2: '^'}

# Individual y-axis limits for each assembler
y_limits = {
    'StringTie2': (26, 58),
    'Bambu': (34, 60),
    'IsoQuant': (45, 80)
}

# Plot each tool
for ax_idx, tool in enumerate(tools):
    ax = axes[ax_idx]
    ax.set_title(assemblers[ax_idx], fontsize=20)
    df_tool = df[df['Tool'] == tool]

    for sample_idx, sample in enumerate(df_tool['Sample'].unique()):
        sample_data = df_tool[df_tool['Sample'] == sample].sort_values('Pipeline_Code')

        # Plot connecting lines
        ax.plot(
            sample_data['Pipeline_Code'],
            sample_data['Intron_Chain_Precision'],
            marker='',
            linewidth=1.5,
            color=colors[sample_idx],
            alpha=0.7
        )

        # Plot points with pipeline-specific markers
        for _, row in sample_data.iterrows():
            ax.plot(
                row['Pipeline_Code'],
                row['Intron_Chain_Precision'],
                marker=pipeline_markers[row['Pipeline_Code']],
                markersize=12,
                color=colors[sample_idx],
                alpha=1.0
            )

            # Add value labels
            # ax.text(
            #     row['Pipeline_Code'],
            #     row['Intron_Chain_Precision'] + 0.4,
            #     f"{row['Intron_Chain_Precision']:.1f}",
            #     ha='center',
            #     fontsize=11,
            #     fontfamily='Times New Roman'
            # )

    # Set subplot properties
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['', '', ''])  # Remove x-axis labels as requested
    ax.set_ylim(y_limits[tool])
    ax.set_xlim(-0.3, 2.3)  # Add padding on x-axis

    # Add y-axis label only to the leftmost plot
    if ax_idx == 0:
        ax.set_ylabel('Matching Intron Chain Precision (%)', fontsize=20, labelpad=15)

    # Customize y-ticks
    y_ticks = np.linspace(y_limits[tool][0], y_limits[tool][1], 5)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{val:.0f}" for val in y_ticks], fontsize=20)



# 调整布局：右侧留出25%空间放样本图例
plt.subplots_adjust(left=0.07, right=0.75)

# 创建流水线图例（放在底部）
pipeline_labels = ['default', '2passtools+Assembler', '2passtools+GLASS+Assembler']
pipeline_markers = {'s': 'default', 'o': '2passtools+Assembler', '^': '2passtools+GLASS+Assembler'}
pipeline_legend = [
    plt.Line2D([0], [0], marker=marker, color='k', linestyle='',
               markersize=10, label=label)
    for marker, label in pipeline_markers.items()
]

pipe_legend = fig.legend(
    handles=pipeline_legend,
    loc='center right',
    bbox_to_anchor=(0.98, 0.3),  # 中心底部位置
    ncol=1,
    frameon=False,
    fontsize=20
)
pipe_legend.get_title().set_fontsize(20)

# 创建样本图例（放在右侧）
sample_names = sorted(df['Sample'].unique())
sample_handles = [
    plt.Line2D([0], [0], marker='o', color=colors[i], linestyle='-',
               markersize=0, linewidth=3, label=sample_names[i])  # 用线条表示颜色
    for i in range(len(sample_names))
]

# 将样本图例放在图形右侧中央
sample_legend = fig.legend(
    handles=sample_handles,
    loc='center right',
    bbox_to_anchor=(0.9, 0.7),  # 右侧中心位置
    frameon=False,
    fontsize=20
)
sample_legend.get_title().set_fontsize(20)

# 保存和显示
plt.savefig('pipeline_comparison1.pdf', bbox_inches='tight')
plt.show()