import ast
import math
import re
import textwrap
from collections import OrderedDict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = BASE_DIR.parent
PDF_DIR = PACKAGE_DIR / "figures_pdf"
PNG_DIR = PACKAGE_DIR / "figures_png" / "beautified"

PDF_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)

METHOD_ORDER = ["default", "EASTR", "GLASS"]
METHOD_LABELS = {
    "default": "Raw alignments",
    "EASTR": "EASTR-cleaned",
    "GLASS": "GLASS-cleaned",
}
METHOD_COLORS = {
    "default": "#4D4D4D",
    "EASTR": "#2F80B7",
    "GLASS": "#2CA25F",
}
METHOD_MARKERS = {
    "default": "o",
    "EASTR": "s",
    "GLASS": "^",
}
ASSEMBLERS = ["StringTie2", "Bambu", "IsoQuant"]
METRICS = ["NRER", "NRIR", "ICLP", "ICLS"]


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#333333",
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save_figure(fig, name):
    pdf_path = PDF_DIR / f"{name}.pdf"
    png_path = PNG_DIR / f"{name}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    return pdf_path, png_path


def extract_triple_quoted_data(script_name):
    text = (BASE_DIR / script_name).read_text(encoding="utf-8", errors="ignore")
    match = re.search(r'data_str\s*=\s*"""(.*?)"""', text, re.S)
    if not match:
        match = re.search(r'data\s*=\s*"""(.*?)"""', text, re.S)
    if not match:
        raise ValueError(f"No data string found in {script_name}")
    return match.group(1).strip()


def parse_metric_rows(script_name):
    rows = []
    for line in extract_triple_quoted_data(script_name).splitlines():
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        sample = parts[0]
        method, assembler = parts[1].split("+", 1)
        values = [float(x) for x in parts[2:6]]
        rows.append((sample, method, assembler, values))
    return rows


def sample_order_from_rows(rows):
    seen = OrderedDict()
    for sample, *_ in rows:
        seen.setdefault(sample, None)
    return list(seen.keys())


def data_lookup(rows):
    lookup = {}
    for sample, method, assembler, values in rows:
        lookup[(sample, assembler, method)] = values
    return lookup


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, alpha=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.6, colors="#333333")


def plot_metric_bar_grid(script_name, output_name, note_missing_zero=False):
    rows = parse_metric_rows(script_name)
    samples = sample_order_from_rows(rows)
    lookup = data_lookup(rows)
    n_rows = len(samples)
    fig_h = max(4.8, 0.62 * n_rows + 2.0)
    fig, axes = plt.subplots(
        n_rows,
        len(ASSEMBLERS) * len(METRICS),
        figsize=(16.2, fig_h),
        squeeze=False,
    )

    x = np.arange(len(METHOD_ORDER))
    for r, sample in enumerate(samples):
        for a_idx, assembler in enumerate(ASSEMBLERS):
            for m_idx, metric in enumerate(METRICS):
                c = a_idx * len(METRICS) + m_idx
                ax = axes[r, c]
                values = []
                for method in METHOD_ORDER:
                    vals = lookup.get((sample, assembler, method))
                    values.append(np.nan if vals is None else vals[m_idx])

                all_missing = all(np.isnan(v) or v == 0 for v in values)
                if note_missing_zero and all_missing:
                    ax.text(0.5, 0.5, "n/a", ha="center", va="center",
                            transform=ax.transAxes, color="#888888", fontsize=7)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_color("#E6E6E6")
                    continue

                ax.bar(
                    x,
                    values,
                    width=0.72,
                    color=[METHOD_COLORS[m] for m in METHOD_ORDER],
                    edgecolor="white",
                    linewidth=0.35,
                )
                clean_axis(ax)
                ymin = min(values)
                ymax = max(values)
                pad = max((ymax - ymin) * 0.35, 0.35)
                ax.set_ylim(max(0, ymin - pad), ymax + pad)
                ax.set_xticks([])
                ax.set_yticks([round(max(0, ymin), 1), round(ymax, 1)])
                ax.set_yticklabels([f"{max(0, ymin):.1f}", f"{ymax:.1f}"])

                if r == 0:
                    ax.set_title(metric, pad=6)

    fig.subplots_adjust(left=0.075, right=0.995, top=0.86, bottom=0.105,
                        wspace=0.35, hspace=0.72)

    for r, sample in enumerate(samples):
        pos = axes[r, 0].get_position()
        fig.text(0.012, (pos.y0 + pos.y1) / 2, sample,
                 ha="left", va="center", fontsize=8, color="#1F2933")

    for a_idx, assembler in enumerate(ASSEMBLERS):
        first = axes[0, a_idx * len(METRICS)].get_position()
        last = axes[0, a_idx * len(METRICS) + len(METRICS) - 1].get_position()
        fig.text((first.x0 + last.x1) / 2, 0.925, assembler,
                 ha="center", va="center", fontsize=10, fontweight="bold",
                 color="#1F2933")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=METHOD_COLORS[m], label=METHOD_LABELS[m])
        for m in METHOD_ORDER
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.52, 0.02))
    return save_figure(fig, output_name)


def plot_downsampling_figure():
    rows = parse_metric_rows("Figure3.py")
    lookup = data_lookup(rows)

    def parse_depth(sample):
        if "_10GB" in sample:
            return 10
        if "_20GB" in sample:
            return 20
        if "_30GB" in sample:
            return 30
        return 40

    bases = ["SRR22522147", "SRR14286063"]
    fig, axes = plt.subplots(6, 4, figsize=(11.4, 13.0), squeeze=False)

    for row_idx, (base, assembler) in enumerate(
        [(b, a) for b in bases for a in ASSEMBLERS]
    ):
        samples = sorted(
            [s for s, *_ in rows if s == base or s.startswith(base + "_")],
            key=parse_depth,
        )
        samples = list(OrderedDict((s, None) for s in samples).keys())
        x_vals = [parse_depth(s) for s in samples]
        x_labels = ["10GB" if x == 10 else "20GB" if x == 20 else "30GB" if x == 30 else "Original" for x in x_vals]

        for metric_idx, metric in enumerate(METRICS):
            ax = axes[row_idx, metric_idx]
            all_y = []
            for method in METHOD_ORDER:
                y = [lookup[(sample, assembler, method)][metric_idx] for sample in samples]
                all_y.extend(y)
                ax.plot(
                    x_vals,
                    y,
                    color=METHOD_COLORS[method],
                    marker=METHOD_MARKERS[method],
                    markersize=4.2,
                    linewidth=1.4,
                    label=METHOD_LABELS[method],
                )
            clean_axis(ax)
            pad = max((max(all_y) - min(all_y)) * 0.18, 0.5)
            ax.set_ylim(min(all_y) - pad, max(all_y) + pad)
            ax.set_xticks(x_vals)
            ax.set_xticklabels(x_labels, rotation=0)
            if row_idx == 0:
                ax.set_title(metric, pad=7)
            if metric_idx == 0:
                ax.set_ylabel(f"{base}\n{assembler}", fontsize=8, labelpad=10)

    fig.subplots_adjust(left=0.13, right=0.985, top=0.93, bottom=0.075,
                        wspace=0.28, hspace=0.45)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.55, 0.012))
    return save_figure(fig, "Figure3")


def plot_figure1():
    text = (BASE_DIR / "Figure1.py").read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"data\s*=\s*(\{.*?\})\s*markers\s*=", text, re.S)
    if not match:
        raise ValueError("Could not parse Figure1 data")
    data = ast.literal_eval(match.group(1))
    labels = ["Minimap2", "Minimap2+EASTR", "Minimap2+GLASS"]
    colors = ["#4D4D4D", "#2F80B7", "#2CA25F"]
    markers = ["o", "s", "^"]

    fig, axes = plt.subplots(2, 5, figsize=(15.8, 6.8), squeeze=False)
    for idx, (sample, values) in enumerate(data.items()):
        ax = axes[idx // 5, idx % 5]
        for i, label in enumerate(labels):
            ax.scatter(values["x"][i], values["y"][i], s=48,
                       marker=markers[i], color=colors[i],
                       edgecolor="white", linewidth=0.45, label=label)
        clean_axis(ax)
        ax.set_title(sample, pad=5)
        xpad = max((max(values["x"]) - min(values["x"])) * 0.4, 0.02)
        ypad = max((max(values["y"]) - min(values["y"])) * 0.35, 0.05)
        ax.set_xlim(min(values["x"]) - xpad, max(values["x"]) + xpad)
        ax.set_ylim(min(values["y"]) - ypad, max(values["y"]) + ypad)
        ax.tick_params(labelsize=6)

    fig.subplots_adjust(left=0.08, right=0.995, top=0.90, bottom=0.17,
                        wspace=0.34, hspace=0.45)
    fig.text(0.52, 0.075, r"Number of reference AS events ($\times 10^6$)",
             ha="center", va="center", fontsize=9)
    fig.text(0.018, 0.54, r"Number of non-reference AS events ($\times 10^6$)",
             ha="center", va="center", rotation=90, fontsize=9)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.53, 0.005))
    return save_figure(fig, "Figure1")


def plot_figure4():
    rows = []
    for line in extract_triple_quoted_data("Figure4.py").splitlines()[1:]:
        sample, method_full, value = line.split("\t")
        pieces = method_full.split("+")
        assembler = pieces[-1]
        pipeline = "+".join(pieces[:-1])
        rows.append((sample, pipeline, assembler, float(value)))

    samples = list(OrderedDict((r[0], None) for r in rows).keys())
    sample_colors = plt.cm.tab20(np.linspace(0, 1, len(samples)))
    pipeline_order = ["default", "2passtools", "2passtools+GLASS"]
    pipeline_labels = ["Raw", "2passtools", "2passtools+GLASS"]
    pipeline_markers = ["s", "o", "^"]
    y_limits = {"StringTie2": (26, 58), "Bambu": (34, 60), "IsoQuant": (45, 80)}

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 4.55), squeeze=False)
    axes = axes[0]
    for a_idx, assembler in enumerate(ASSEMBLERS):
        ax = axes[a_idx]
        ax.set_title(assembler, pad=6, fontsize=9.8)
        for s_idx, sample in enumerate(samples):
            y = []
            for pipe in pipeline_order:
                match = [v for smp, p, asm, v in rows if smp == sample and p == pipe and asm == assembler]
                y.append(match[0])
            ax.plot(range(3), y, color=sample_colors[s_idx], linewidth=1.25, alpha=0.78)
            for x, yy, mk in zip(range(3), y, pipeline_markers):
                ax.scatter(x, yy, marker=mk, s=33, color=sample_colors[s_idx],
                           edgecolor="white", linewidth=0.30)
        clean_axis(ax)
        ax.set_xlim(-0.35, 2.35)
        ax.set_ylim(*y_limits[assembler])
        ax.set_xticks(range(3))
        ax.set_xticklabels(["", "", ""])
        ax.tick_params(labelsize=7.8, pad=2.0)
        if a_idx == 0:
            ax.set_ylabel("Matching intron-chain precision (%)", fontsize=8.8)

    fig.subplots_adjust(left=0.095, right=0.790, top=0.90, bottom=0.135, wspace=0.24)
    sample_handles = [
        plt.Line2D([0], [0], color=sample_colors[i], lw=2, label=samples[i])
        for i in range(len(samples))
    ]
    marker_handles = [
        plt.Line2D([0], [0], marker=m, color="black", linestyle="", markersize=5.8, label=l)
        for m, l in zip(pipeline_markers, pipeline_labels)
    ]
    fig.legend(sample_handles, samples, loc="center right", bbox_to_anchor=(0.965, 0.62),
               frameon=False, fontsize=7.4, handlelength=1.55, labelspacing=0.55)
    fig.legend(marker_handles, pipeline_labels, loc="center right", bbox_to_anchor=(0.965, 0.22),
               frameon=False, fontsize=7.4, handletextpad=0.55, labelspacing=0.60)
    return save_figure(fig, "Figure4")


def plot_supplementary_feature_importance():
    text = (BASE_DIR / "supplementaryFigure1.py").read_text(encoding="utf-8", errors="ignore")
    feature_names = ast.literal_eval(re.search(r"feature_names\s*=\s*(\[.*?\])", text, re.S).group(1))
    importances = ast.literal_eval(re.search(r"normalized_importance\s*=\s*(\[.*?\])", text, re.S).group(1))
    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1])
    labels = ["\n".join(textwrap.wrap(name, 42)) for name, _ in pairs]
    values = [v for _, v in pairs]

    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    y = np.arange(len(values))
    colors = ["#B7D7EA"] * len(values)
    colors[-1] = "#2F80B7"
    ax.barh(y, values, color=colors, edgecolor="white", linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Normalized feature importance")
    clean_axis(ax)
    for yi, val in enumerate(values):
        ax.text(val + 0.006, yi, f"{val * 100:.1f}%", va="center", fontsize=7)
    ax.set_xlim(0, max(values) * 1.22)
    fig.subplots_adjust(left=0.39, right=0.98, top=0.96, bottom=0.11)
    return save_figure(fig, "supplementaryFigure1")


def plot_supplementary_model_performance():
    text = (BASE_DIR / "supplementaryFigure4.py").read_text(encoding="utf-8", errors="ignore")
    data_sets = ast.literal_eval(re.search(r"data_sets\s*=\s*(\[.*?\])", text, re.S).group(1))
    accuracy = ast.literal_eval(re.search(r"accuracy\s*=\s*(\[.*?\])", text, re.S).group(1))
    f1_scores = ast.literal_eval(re.search(r"f1_scores\s*=\s*(\[.*?\])", text, re.S).group(1))

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(data_sets, accuracy, marker="o", color="#2F80B7", linewidth=1.7, label="Accuracy")
    ax.plot(data_sets, f1_scores, marker="s", color="#2CA25F", linewidth=1.7, label="F1 score")
    clean_axis(ax)
    ax.set_ylabel("Score")
    ax.set_xlabel("Dataset")
    ax.set_ylim(min(min(accuracy), min(f1_scores)) - 0.002, max(max(accuracy), max(f1_scores)) + 0.002)
    ax.legend(frameon=False, loc="lower right")
    fig.subplots_adjust(left=0.12, right=0.98, top=0.95, bottom=0.18)
    return save_figure(fig, "supplementaryFigure4")


def main():
    apply_style()
    plot_figure1()
    plot_metric_bar_grid("Figure2.py", "Figure2")
    plot_downsampling_figure()
    plot_figure4()
    plot_supplementary_feature_importance()
    plot_metric_bar_grid("supplementaryFigure2.py", "supplementaryFigure2")
    plot_metric_bar_grid("supplementaryFigure3.py", "supplementaryFigure3")
    plot_supplementary_model_performance()
    plot_metric_bar_grid("supplementaryFigure5.py", "supplementaryFigure5", note_missing_zero=True)


if __name__ == "__main__":
    main()
