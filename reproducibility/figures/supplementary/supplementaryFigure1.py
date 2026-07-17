import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'

# Data
feature_names = [
    '1: Number of Introns',
    '2: Proportion of Introns Appearing Only Once',
    '3: Right-End Soft Clipping/Read Length Ratio',
    '4: Average Intron Occurrence Frequency',
    '5: Left-End Soft Clipping/Read Length Ratio',
    '6: Mapping Length/Read Length Ratio',
    '7: Chaining-Score',
    '8: CIGAR Evaluation Score',
    '9: Proportion of Introns with Identical Start and End Points in the Same End Group',
    '10: Proportion of Introns with Identical Start and End Points in the Same Start Group'
]

normalized_importance = [
    0.2953, 0.1454, 0.0955, 0.0900, 0.0752,
    0.0694, 0.0666, 0.0564, 0.0535, 0.0527
]

# Create labels with just numbers
labels = [str(i+1) for i in range(len(feature_names))]

# Color palette (从亮到柔和的颜色)
colors = plt.cm.tab20c.colors[:len(feature_names)]

plt.figure(figsize=(14, 10))

# 突出最重要的特征（index=0）
explode = [0.08 if i == 0 else 0 for i in range(len(feature_names))]

wedges, texts, autotexts = plt.pie(
    normalized_importance,
    labels=labels,
    autopct='%1.1f%%',
    startangle=90,
    textprops={'fontsize': 12, 'weight': 'bold'},
    pctdistance=0.8,
    labeldistance=1.05,
    explode=explode,
    colors=colors
)

# 调整百分比文字格式
for autotext in autotexts:
    autotext.set_color("white")
    autotext.set_fontsize(11)

# 图例放在右边，避免拥挤
plt.legend(
    wedges,
    feature_names,
    title="Feature Index and Description",
    loc="center left",
    bbox_to_anchor=(1, 0, 0.8, 1),
    fontsize=14
)

# 中心留白效果（做成“甜甜圈图”更美观）
centre_circle = plt.Circle((0, 0), 0.60, fc='white')
fig = plt.gcf()
fig.gca().add_artist(centre_circle)

# 标题
# plt.title('Normalized Feature Importance Distribution', fontsize=18, weight='bold')

plt.axis('equal')
plt.tight_layout()
plt.savefig('../supplementaryFigure1.pdf', dpi=300)

plt.show()
