import matplotlib.pyplot as plt
import numpy as np


def plot_benchmark_subplot(ax, x, y, title, xlabel, ylabel, labels, markers, idx, colors):
    # 绘制每个点
    for i in range(len(x)):
        # ax.scatter(x[i], y[i], marker=markers[i], color=colors[i], label=labels[i], s=350)  # s=150 设置点的大小
        ax.scatter(x[i], y[i], marker=markers[i], label=labels[i], s=350)  # s=150 设置点的大小
    # 设置标题和坐标轴标签
    ax.set_title(title, fontsize=36)
    dis = 0.05

    if idx == 0 or idx == 5:
        dis = 0.08  # 添加百分比单位

    if idx == 7:
        dis = 0.02  # 添加百分比单位
    # if idx == 0:
    #     ax.set_ylabel(ylabel, fontsize=36, labelpad=20)  # 添加百分比单位
    #     ax.yaxis.label.set_position((-0.3, 0))  # 将标签往下挪，调整X轴和Y轴的位置

    # 设置x轴范围，使起点和终点为整数，并且x轴间隔为0.2
    # x_avg = (min(x) + max(x)) / 2
    # x_start = np.floor(100 * (x_avg - 0.5)) / 100
    # x_end = np.floor(100 * (x_avg + 0.5)) / 100
    x_start = np.floor(100 * (min(x) - 0.05)) / 100
    x_end = np.ceil(100 * (max(x) + 0.05)) / 100

    # 设置y轴范围，使起点和终点为整数，并且y轴间隔为1
    # y_avg = (min(y) + max(y)) / 2
    # y_start = np.floor(10 * (y_avg - 0.2)) / 10
    # y_end = np.floor(10 * (y_avg + 0.4)) / 10
    y_start = np.floor(100 * (min(y))) / 100
    y_end = np.ceil(100 * (max(y))) / 100

    # 设置x轴刻度间隔为0.2
    x_ticks = np.arange(x_start, x_end, 0.05)
    ax.set_xticks(x_ticks)
    ax.tick_params(axis='x', direction='in', labelsize=20, pad=10)  # x 轴刻度朝里
    # 设置y轴刻度间隔为1
    y_ticks = np.arange(y_start, y_end, dis)
    ax.set_yticks(y_ticks)
    ax.tick_params(axis='y', direction='in', labelsize=20, pad=10)  # y 轴刻度朝里
    # 显示图例，并设置图例的字体大小
    if idx == 5:
        ax.legend(fontsize=36, bbox_to_anchor=(0.5, -0.15), loc='upper center')

    # 显示网格
    ax.grid(False)


def main():
    """
    主函数：定义数据并调用绘图函数，合并为一个图。
    """
    # 定义数据
    data = {
        'SRR23513619': {
            'x': [50.920241, 50.798698, 50.911764],
            'y': [4.39485, 4.156768, 3.94491]
        },
        'ERR6053080': {
            'x': [17.62018, 17.614592, 17.615218],
            'y': [1.596941, 1.58215, 1.433506]
        },
        'SRR20637410': {
            'x': [22.71755, 22.702713, 22.714168],
            'y': [1.607789, 1.546749, 1.318458]
        },
        'SRR30692516': {
            'x': [35.32317, 35.312688, 35.310839],
            'y': [1.320907, 1.310882, 1.242165]
        },
        'SRR30786404': {
            'x': [32.440312, 32.432468, 32.431575],
            'y': [0.797758, 0.790432, 0.753822]
        },
        'DRR424742': {
            'x': [45.499338, 45.460143, 45.495645],
            'y': [2.023527, 1.987928, 1.826636]
        },
        'SRR28341944': {
            'x': [20.355721, 20.352055, 20.352852],
            'y': [1.063556, 1.058839, 0.959858]
        },
        'SRR26545106': {
            'x': [26.679666, 26.66146, 26.675311],
            'y': [1.933378, 1.876675, 1.571949]
        },
        'SRR17253008': {
            'x': [22.843873, 22.824748, 22.836916],
            'y': [1.143399, 1.116316, 1.032923]
        },
        'SRR30692520': {
            'x': [21.117107, 21.09806, 21.110322],
            'y': [0.588039, 0.575563, 0.550357]
        }
    }

    markers = ['o', '^', 's']  # 圆形、三角形、正方形
    labels = ['Minimap2', 'Minimap2+EASTR', 'Minimap2+GLASS']
    colors = ['#1f3c6d', '#3b74a6', '#a3c6e3']

    xlabel = r"Number of Reference AS Events($\times 10^6$)"
    ylabel = r"Number of Non-Reference AS Events($\times 10^6$)"

    # 设置全局字体为Times New Roman
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['text.usetex'] = True

    # 创建一个包含 2 行 5 列子图的画布
    fig, axes = plt.subplots(2, 5, figsize=(36, 16))
    # 通过 subplots_adjust 调整空间，确保文字能显示出来
    plt.subplots_adjust(left=0.2, right=0.9, hspace=0.3, wspace=0.3)
    # 使用 for 循环遍历每个数据集并绘制到相应的子图中
    for idx, (key, value) in enumerate(data.items()):
        row = idx // 5  # 计算行索引
        col = idx % 5  # 计算列索引
        plot_benchmark_subplot(axes[row, col], value['x'], value['y'],
                               f'{key}', xlabel, ylabel, labels, markers, idx, colors)

    fig.text(0.013, 0.6, ylabel, ha='center', va='center', fontsize=36, rotation=90)
    fig.text(0.52, 0.18, xlabel, ha='center', va='center', fontsize=36)
    # 在保存图表前添加以下代码
    # 创建一个覆盖全图的透明坐标轴用于绘制箭头
    ax_arrows = fig.add_axes([0, 0, 1, 1], facecolor='none', zorder=-1)
    ax_arrows.axis('off')

    # 水平箭头（从左到右，位置在x轴标签附近）
    ax_arrows.arrow(
        0.022, 0.21,  # 箭头起点（figure相对坐标）
        0.96, 0,  # 水平方向移动40%图宽
        head_width=0.01,
        head_length=0.01,
        fc='black',
        ec='black',
        linewidth=0.5,
        transform=fig.transFigure
    )

    # 竖直箭头（从下到上，位置在y轴标签附近）
    ax_arrows.arrow(
        0.022, 0.21,  # 箭头起点
        0, 0.75,  # 竖直方向移动50%图高
        head_width=0.01,
        head_length=0.01,
        fc='black',
        ec='black',
        linewidth=0.5,
        transform=fig.transFigure
    )
    # 调整布局
    plt.tight_layout(pad=5.0)
    # 保存图表为PDF文件
    output_path = '../Figure1_1.pdf'
    plt.savefig(output_path, bbox_inches='tight')

    # 显示图形
    plt.show()


# 调用主函数
if __name__ == "__main__":
    main()
