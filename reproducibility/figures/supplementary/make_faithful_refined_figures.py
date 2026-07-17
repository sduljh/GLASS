import ast
import csv
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import make_beautified_figures as base


PACKAGE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = PACKAGE_DIR / "faithful_refined_pdf"
PNG_DIR = PACKAGE_DIR / "figures_png" / "faithful_refined"
PDF_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig, name):
    pdf_path = PDF_DIR / f"{name}.pdf"
    png_path = PNG_DIR / f"{name}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    return pdf_path, png_path


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.spines["left"].set_linewidth(0.45)
    ax.spines["bottom"].set_linewidth(0.45)
    ax.tick_params(length=1.8, width=0.45, pad=1.5, colors="#333333")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.35, alpha=0.9)
    ax.set_axisbelow(True)


def apply_faithful_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def plot_metric_matrix_original_style(script_name, output_name, missing_as_na=False, figsize=None):
    rows = base.parse_metric_rows(script_name)
    samples = base.sample_order_from_rows(rows)
    lookup = base.data_lookup(rows)

    fig_w, fig_h = figsize or (10.35, max(3.85, 0.62 * len(samples) + 1.85))
    fig = plt.figure(figsize=(fig_w, fig_h))
    col_map = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13]
    grid = fig.add_gridspec(
        len(samples),
        14,
        width_ratios=[1, 1, 1, 1, 0.42, 1, 1, 1, 1, 0.42, 1, 1, 1, 1],
    )
    axes = np.empty((len(samples), len(base.ASSEMBLERS) * len(base.METRICS)), dtype=object)
    for rr in range(len(samples)):
        for cc, grid_col in enumerate(col_map):
            axes[rr, cc] = fig.add_subplot(grid[rr, grid_col])

    x = np.array([0.0, 0.62, 1.24])
    for r, sample in enumerate(samples):
        for a_idx, assembler in enumerate(base.ASSEMBLERS):
            for m_idx, metric in enumerate(base.METRICS):
                c = a_idx * len(base.METRICS) + m_idx
                ax = axes[r, c]
                values = []
                for method in base.METHOD_ORDER:
                    vals = lookup.get((sample, assembler, method))
                    values.append(np.nan if vals is None else vals[m_idx])

                no_result = all(np.isnan(v) or abs(v) < 1e-12 for v in values)
                if missing_as_na and no_result:
                    ax.text(0.5, 0.5, "n/a", ha="center", va="center",
                            transform=ax.transAxes, color="#888888", fontsize=6.0)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_color("#E5E7EB")
                        spine.set_linewidth(0.35)
                    if r == 0:
                        ax.set_title(f"{metric} (%)", pad=4, fontsize=7.5)
                    continue

                ax.bar(
                    x,
                    values,
                    width=0.44,
                    color=[base.METHOD_COLORS[m] for m in base.METHOD_ORDER],
                    edgecolor="white",
                    linewidth=0.22,
                    zorder=3,
                )
                ax.set_xlim(-0.31, 1.55)
                style_axes(ax)
                ax.grid(axis="y", color="#E5E7EB", linewidth=0.32, alpha=0.85)
                ax.grid(axis="x", visible=False)
                ymin = min(values)
                ymax = max(values)
                value_range = ymax - ymin
                if metric == "ICLS":
                    pad = max(value_range * 2.8, ymax * 0.035, 0.35)
                else:
                    pad = max(value_range * 0.42, 0.18)
                axis_min = max(0, ymin - pad)
                axis_max = ymax + pad
                ax.set_ylim(axis_min, axis_max)
                ax.set_xticks([])
                ax.set_yticks([axis_min, axis_max])
                ax.set_yticklabels([f"{axis_min:.1f}", f"{axis_max:.1f}"], fontsize=6.0)
                ax.tick_params(axis="y", length=1.2, pad=0.9)
                if r == 0:
                    ax.set_title(f"{metric} (%)", pad=4, fontsize=7.5)

    top = 0.895
    bottom = 0.105
    assembler_y = 0.940
    if len(samples) <= 3:
        top = 0.805
        bottom = 0.175
        assembler_y = 0.935
    elif len(samples) <= 6:
        top = 0.870
        bottom = 0.125
        assembler_y = 0.940

    fig.subplots_adjust(
        left=0.088,
        right=0.996,
        top=top,
        bottom=bottom,
        wspace=0.24,
        hspace=0.60,
    )

    for r, sample in enumerate(samples):
        pos = axes[r, 0].get_position()
        fig.text(0.012, (pos.y0 + pos.y1) / 2, sample,
                 ha="left", va="center", fontsize=7.5, color="#111827")

    for a_idx, assembler in enumerate(base.ASSEMBLERS):
        first = axes[0, a_idx * len(base.METRICS)].get_position()
        last = axes[0, a_idx * len(base.METRICS) + len(base.METRICS) - 1].get_position()
        fig.text((first.x0 + last.x1) / 2, assembler_y, assembler,
                 ha="center", va="center", fontsize=9.1, fontweight="bold")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=base.METHOD_COLORS[m], label=label)
        for m, label in zip(
            base.METHOD_ORDER,
            [
                "Assembler with Raw alignments",
                "Assembler with EASTR-cleaned alignments",
                "Assembler with GLASS-cleaned alignments",
            ],
        )
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.56, 0.020), fontsize=8.0,
               handlelength=1.35, columnspacing=1.20)
    return save_figure(fig, output_name)


def plot_metric_bar_grid_one_figure(script_name, output_name, missing_as_na=False):
    return plot_metric_matrix_original_style(script_name, output_name, missing_as_na=missing_as_na)


def plot_figure1_original_structure():
    # Preserve the original 2 x 5 layout, but make the physical canvas closer
    # to journal column size so text remains legible after LaTeX scaling.
    text = (base.BASE_DIR / "Figure1.py").read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"data\s*=\s*(\{.*?\})\s*markers\s*=", text, re.S)
    if not match:
        raise ValueError("Could not parse Figure1 data")
    data = ast.literal_eval(match.group(1))
    labels = ["Minimap2", "Minimap2+EASTR", "Minimap2+GLASS"]
    colors = ["#4D4D4D", "#2F80B7", "#2CA25F"]
    markers = ["o", "s", "^"]

    fig, axes = plt.subplots(2, 5, figsize=(10.2, 4.9), squeeze=False)
    for idx, (sample, values) in enumerate(data.items()):
        ax = axes[idx // 5, idx % 5]
        for i, label in enumerate(labels):
            ax.scatter(
                values["x"][i],
                values["y"][i],
                s=32,
                marker=markers[i],
                color=colors[i],
                edgecolor="white",
                linewidth=0.35,
                label=label,
            )
        style_axes(ax)
        ax.set_title(sample, pad=4, fontsize=7.8)
        xpad = max((max(values["x"]) - min(values["x"])) * 0.24, 0.006)
        ypad = max((max(values["y"]) - min(values["y"])) * 0.22, 0.018)
        ax.set_xlim(min(values["x"]) - xpad, max(values["x"]) + xpad)
        ax.set_ylim(min(values["y"]) - ypad, max(values["y"]) + ypad)
        ax.set_xticks([min(values["x"]) - xpad, max(values["x"]) + xpad])
        ax.set_yticks([min(values["y"]) - ypad, max(values["y"]) + ypad])
        ax.set_xticklabels([f"{min(values['x']) - xpad:.2f}", f"{max(values['x']) + xpad:.2f}"])
        ax.set_yticklabels([f"{min(values['y']) - ypad:.2f}", f"{max(values['y']) + ypad:.2f}"])
        ax.tick_params(labelsize=6.4)

    fig.subplots_adjust(left=0.085, right=0.995, top=0.885, bottom=0.205,
                        wspace=0.44, hspace=0.47)
    fig.text(0.52, 0.090, r"Number of reference AS events ($\times 10^6$)",
             ha="center", va="center", fontsize=8.4)
    fig.text(0.022, 0.54, r"Number of non-reference AS events ($\times 10^6$)",
             ha="center", va="center", rotation=90, fontsize=8.4)
    ax_arrows = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ax_arrows.axis("off")
    ax_arrows.annotate(
        "",
        xy=(0.982, 0.168),
        xytext=(0.056, 0.168),
        xycoords="figure fraction",
        arrowprops=dict(arrowstyle="-|>", lw=0.55, color="#111111", shrinkA=0, shrinkB=0),
    )
    ax_arrows.annotate(
        "",
        xy=(0.056, 0.915),
        xytext=(0.056, 0.168),
        xycoords="figure fraction",
        arrowprops=dict(arrowstyle="-|>", lw=0.55, color="#111111", shrinkA=0, shrinkB=0),
    )
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.53, 0.015), fontsize=7.8)
    return save_figure(fig, "Figure1")


def plot_metric_bar_grid_stacked_assemblers(script_name, output_name, missing_as_na=False):
    rows = base.parse_metric_rows(script_name)
    samples = base.sample_order_from_rows(rows)
    lookup = base.data_lookup(rows)

    # One figure, all data retained. The assembler dimension is stacked
    # vertically so the manuscript can use four readable metric columns rather
    # than twelve very small columns.
    n_rows = len(samples) * len(base.ASSEMBLERS)
    fig_h = max(9.8, 0.31 * n_rows + 1.75)
    fig, axes = plt.subplots(n_rows, len(base.METRICS), figsize=(8.1, fig_h), squeeze=False)

    x = np.arange(len(base.METHOD_ORDER))
    for a_idx, assembler in enumerate(base.ASSEMBLERS):
        for s_idx, sample in enumerate(samples):
            r = a_idx * len(samples) + s_idx
            for m_idx, metric in enumerate(base.METRICS):
                ax = axes[r, m_idx]
                values = []
                for method in base.METHOD_ORDER:
                    vals = lookup.get((sample, assembler, method))
                    values.append(np.nan if vals is None else vals[m_idx])

                no_result = all(np.isnan(v) or abs(v) < 1e-12 for v in values)
                if missing_as_na and no_result:
                    ax.text(0.5, 0.5, "n/a", ha="center", va="center",
                            transform=ax.transAxes, color="#888888", fontsize=6.7)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_color("#E5E7EB")
                        spine.set_linewidth(0.35)
                else:
                    ax.bar(
                        x,
                        values,
                        width=0.48,
                        color=[base.METHOD_COLORS[m] for m in base.METHOD_ORDER],
                        edgecolor="white",
                        linewidth=0.22,
                    )
                    style_axes(ax)
                    ymin = min(values)
                    ymax = max(values)
                    pad = max((ymax - ymin) * 0.35, 0.18)
                    ax.set_ylim(max(0, ymin - pad), ymax + pad)
                    ax.set_yticks([max(0, ymin), ymax])
                    ax.set_yticklabels([f"{max(0, ymin):.1f}", f"{ymax:.1f}"], fontsize=5.8)
                    ax.set_xticks([])

                if r == 0:
                    ax.set_title(metric, pad=5, fontsize=8.8)

    fig.subplots_adjust(
        left=0.185,
        right=0.992,
        top=0.930,
        bottom=0.070,
        wspace=0.30,
        hspace=0.50,
    )

    for a_idx, assembler in enumerate(base.ASSEMBLERS):
        start = a_idx * len(samples)
        end = start + len(samples) - 1
        first_pos = axes[start, 0].get_position()
        last_pos = axes[end, 0].get_position()
        y_mid = (first_pos.y1 + last_pos.y0) / 2
        fig.text(0.018, y_mid, assembler, ha="left", va="center",
                 rotation=90, fontsize=9.2, fontweight="bold", color="#111827")
        if a_idx > 0:
            sep_y = axes[start, 0].get_position().y1 + 0.006
            fig.lines.append(
                plt.Line2D([0.055, 0.992], [sep_y, sep_y], transform=fig.transFigure,
                           color="#D1D5DB", lw=0.55)
            )
        for s_idx, sample in enumerate(samples):
            r = start + s_idx
            pos = axes[r, 0].get_position()
            fig.text(0.058, (pos.y0 + pos.y1) / 2, sample, ha="left", va="center",
                     fontsize=6.6, color="#111827")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=base.METHOD_COLORS[m], label=base.METHOD_LABELS[m])
        for m in base.METHOD_ORDER
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.58, 0.016), fontsize=7.4)
    return save_figure(fig, output_name)


def plot_figure2_metric_dot_panels():
    rows = base.parse_metric_rows("Figure2.py")
    samples = base.sample_order_from_rows(rows)
    lookup = base.data_lookup(rows)

    fig, axes = plt.subplots(
        len(base.METRICS),
        len(base.ASSEMBLERS),
        figsize=(8.3, 8.45),
        squeeze=False,
    )

    y_base = np.arange(len(samples))[::-1]
    y_offsets = {
        base.METHOD_ORDER[0]: 0.20,
        base.METHOD_ORDER[1]: 0.00,
        base.METHOD_ORDER[2]: -0.20,
    }
    marker_sizes = {
        base.METHOD_ORDER[0]: 15,
        base.METHOD_ORDER[1]: 14,
        base.METHOD_ORDER[2]: 17,
    }

    for m_idx, metric in enumerate(base.METRICS):
        for a_idx, assembler in enumerate(base.ASSEMBLERS):
            ax = axes[m_idx, a_idx]
            panel_values = []
            for sample in samples:
                for method in base.METHOD_ORDER:
                    panel_values.append(lookup[(sample, assembler, method)][m_idx])

            xmin = min(panel_values)
            xmax = max(panel_values)
            pad = max((xmax - xmin) * 0.14, 0.22)
            ax.set_xlim(max(0, xmin - pad), xmax + pad)
            ax.set_ylim(-0.7, len(samples) - 0.3)

            for y in y_base:
                ax.axhline(y, color="#EEF2F7", linewidth=0.45, zorder=0)

            for s_idx, sample in enumerate(samples):
                y = y_base[s_idx]
                values = [lookup[(sample, assembler, method)][m_idx] for method in base.METHOD_ORDER]
                ax.plot(
                    [min(values), max(values)],
                    [y, y],
                    color="#D1D5DB",
                    linewidth=0.55,
                    zorder=1,
                )
                for method, value in zip(base.METHOD_ORDER, values):
                    ax.scatter(
                        value,
                        y + y_offsets[method],
                        s=marker_sizes[method],
                        color=base.METHOD_COLORS[method],
                        marker=base.METHOD_MARKERS.get(method, "o"),
                        edgecolor="white",
                        linewidth=0.35,
                        zorder=3,
                    )

            style_axes(ax)
            ax.grid(axis="x", color="#E5E7EB", linewidth=0.42, alpha=0.8)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="x", labelsize=5.8, pad=1.3)
            ax.tick_params(axis="y", length=0, pad=2)
            if a_idx == 0:
                ax.set_yticks(y_base)
                ax.set_yticklabels(samples, fontsize=5.8)
            else:
                ax.set_yticks(y_base)
                ax.set_yticklabels([])

            if m_idx == 0:
                ax.set_title(assembler, fontsize=8.8, fontweight="bold", pad=6)
            ax.set_ylabel("")

    fig.subplots_adjust(
        left=0.170,
        right=0.990,
        top=0.915,
        bottom=0.083,
        wspace=0.185,
        hspace=0.220,
    )
    for m_idx, metric in enumerate(base.METRICS):
        pos = axes[m_idx, 0].get_position()
        fig.text(
            0.030,
            (pos.y0 + pos.y1) / 2,
            metric,
            ha="center",
            va="center",
            rotation=90,
            fontsize=8.8,
            fontweight="bold",
            color="#111827",
        )

    handles = [
        plt.Line2D(
            [0], [0],
            marker=base.METHOD_MARKERS.get(method, "o"),
            linestyle="",
            color=base.METHOD_COLORS[method],
            markerfacecolor=base.METHOD_COLORS[method],
            markeredgecolor="white",
            markeredgewidth=0.35,
            markersize=5.5,
            label=base.METHOD_LABELS[method],
        )
        for method in base.METHOD_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.585, 0.022),
        fontsize=7.1,
        handletextpad=0.45,
        columnspacing=1.5,
    )
    fig.text(0.585, 0.049, "Metric value (%)", ha="center", va="center", fontsize=7.2)
    return save_figure(fig, "Figure2")


def plot_figure2_advantage_bars():
    rows = base.parse_metric_rows("Figure2.py")
    samples = base.sample_order_from_rows(rows)
    lookup = base.data_lookup(rows)

    fig, axes = plt.subplots(
        len(base.METRICS),
        len(base.ASSEMBLERS),
        figsize=(8.45, 8.65),
        squeeze=False,
    )

    y_base = np.arange(len(samples))[::-1]
    offsets = {
        base.METHOD_ORDER[0]: 0.20,
        base.METHOD_ORDER[1]: 0.00,
        base.METHOD_ORDER[2]: -0.20,
    }
    bar_h = 0.15

    for m_idx, metric in enumerate(base.METRICS):
        lower_is_better = metric in {"NRER", "NRIR"}
        for a_idx, assembler in enumerate(base.ASSEMBLERS):
            ax = axes[m_idx, a_idx]
            panel_values = [
                lookup[(sample, assembler, method)][m_idx]
                for sample in samples
                for method in base.METHOD_ORDER
            ]
            xmax = max(panel_values)
            ax.set_xlim(0, xmax * 1.14 if xmax > 0 else 1)
            ax.set_ylim(-0.7, len(samples) - 0.3)

            for y in y_base:
                ax.axhline(y, color="#EEF2F7", linewidth=0.45, zorder=0)

            for s_idx, sample in enumerate(samples):
                y = y_base[s_idx]
                for method in base.METHOD_ORDER:
                    value = lookup[(sample, assembler, method)][m_idx]
                    ax.barh(
                        y + offsets[method],
                        value,
                        height=bar_h,
                        color=base.METHOD_COLORS[method],
                        edgecolor="white",
                        linewidth=0.25,
                        alpha=0.96 if method == "2passtools+GLASS" else 0.86,
                        zorder=3,
                    )

            style_axes(ax)
            ax.grid(axis="x", color="#E5E7EB", linewidth=0.42, alpha=0.8)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="x", labelsize=5.8, pad=1.3)
            ax.tick_params(axis="y", length=0, pad=2)
            if a_idx == 0:
                ax.set_yticks(y_base)
                ax.set_yticklabels(samples, fontsize=5.8)
            else:
                ax.set_yticks(y_base)
                ax.set_yticklabels([])

            if m_idx == 0:
                ax.set_title(assembler, fontsize=8.8, fontweight="bold", pad=6)
            ax.set_ylabel("")

    fig.subplots_adjust(
        left=0.168,
        right=0.990,
        top=0.915,
        bottom=0.088,
        wspace=0.185,
        hspace=0.220,
    )

    for m_idx, metric in enumerate(base.METRICS):
        pos = axes[m_idx, 0].get_position()
        fig.text(
            0.032,
            (pos.y0 + pos.y1) / 2,
            metric,
            ha="center",
            va="center",
            rotation=90,
            fontsize=8.8,
            fontweight="bold",
            color="#111827",
        )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=base.METHOD_COLORS[method], label=base.METHOD_LABELS[method])
        for method in base.METHOD_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.585, 0.022),
        fontsize=7.1,
        handlelength=1.5,
        handletextpad=0.45,
        columnspacing=1.5,
    )
    fig.text(0.585, 0.051, "Metric value (%)", ha="center", va="center", fontsize=7.2)
    return save_figure(fig, "Figure2")


def plot_figure2_original_matrix_refined():
    return plot_metric_matrix_original_style("Figure2.py", "Figure2", figsize=(10.35, 8.05))


def plot_figure3_original_structure():
    rows = base.parse_metric_rows("Figure3.py")
    lookup = base.data_lookup(rows)

    def parse_depth(sample):
        if "_10GB" in sample:
            return 10
        if "_20GB" in sample:
            return 20
        if "_30GB" in sample:
            return 30
        return 40

    datasets = ["SRR22522147", "SRR14286063"]
    fig, axes = plt.subplots(6, 4, figsize=(10.2, 13.2), squeeze=False)
    for row_idx, (dataset, assembler) in enumerate(
        [(d, a) for d in datasets for a in base.ASSEMBLERS]
    ):
        samples = sorted(
            [s for s, *_ in rows if s == dataset or s.startswith(dataset + "_")],
            key=parse_depth,
        )
        samples = list(dict.fromkeys(samples))
        x_vals = [parse_depth(s) for s in samples]
        x_labels = ["10GB" if x == 10 else "20GB" if x == 20 else "30GB" if x == 30 else "Original" for x in x_vals]
        for metric_idx, metric in enumerate(base.METRICS):
            ax = axes[row_idx, metric_idx]
            all_y = []
            for method in base.METHOD_ORDER:
                y = [lookup[(sample, assembler, method)][metric_idx] for sample in samples]
                all_y.extend(y)
                ax.plot(
                    x_vals, y,
                    color=base.METHOD_COLORS[method],
                    marker=base.METHOD_MARKERS[method],
                    markersize=3.4,
                    linewidth=1.15,
                    label={
                        "default": "Assembler with Raw alignments",
                        "EASTR": "Assembler with EASTR-cleaned alignments",
                        "GLASS": "Assembler with GLASS-cleaned alignments",
                    }[method],
                )
            style_axes(ax)
            pad = max((max(all_y) - min(all_y)) * 0.18, 0.45)
            ax.set_ylim(min(all_y) - pad, max(all_y) + pad)
            ax.set_xticks(x_vals)
            ax.set_xticklabels(x_labels, fontsize=5.7)
            if row_idx == 0:
                ax.set_title(metric, pad=6, fontsize=8)
            if metric_idx == 0:
                ax.set_ylabel(f"{dataset}\n{assembler}", fontsize=6.7, labelpad=8)

    fig.subplots_adjust(left=0.145, right=0.99, top=0.94, bottom=0.075, wspace=0.34, hspace=0.48)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.56, 0.018), fontsize=7)
    return save_figure(fig, "Figure3")


def plot_supplementary_feature_importance_donut():
    text = (base.BASE_DIR / "supplementaryFigure1.py").read_text(encoding="utf-8", errors="ignore")
    feature_names = ast.literal_eval(re.search(r"feature_names\s*=\s*(\[.*?\])", text, re.S).group(1))
    importances = ast.literal_eval(re.search(r"normalized_importance\s*=\s*(\[.*?\])", text, re.S).group(1))

    labels = [str(i + 1) for i in range(len(feature_names))]
    legend_labels = [
        f"{i + 1}: " + "\n".join(textwrap.wrap(name.split(": ", 1)[-1], 48))
        for i, name in enumerate(feature_names)
    ]
    colors = [
        "#2F80B7", "#66A9CF", "#9ECAE1", "#2CA25F", "#74C476",
        "#A1D99B", "#756BB1", "#9E9AC8", "#F28E2B", "#F6B36B",
    ]
    explode = [0.055] + [0] * (len(feature_names) - 1)

    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    wedges, _, autotexts = ax.pie(
        importances,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        pctdistance=0.77,
        labeldistance=1.06,
        explode=explode,
        colors=colors,
        wedgeprops={"width": 0.43, "edgecolor": "white", "linewidth": 0.75},
        textprops={"fontsize": 8, "fontweight": "bold", "color": "#111827"},
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontsize(7.1)
        autotext.set_fontweight("bold")

    ax.legend(
        wedges,
        legend_labels,
        title="Feature index and description",
        loc="center left",
        bbox_to_anchor=(0.90, 0.50),
        frameon=False,
        fontsize=7.2,
        title_fontsize=8.2,
        handlelength=1.0,
        handletextpad=0.55,
        labelspacing=0.72,
    )
    ax.set(aspect="equal")
    fig.subplots_adjust(left=0.02, right=0.72, top=0.97, bottom=0.04)
    return save_figure(fig, "supplementaryFigure1")


def plot_supplementary_loss_curves():
    loss_dir = Path(__file__).resolve().parent / "loss"
    datasets = ["SRR25180684", "ERR4706159", "SRR23347361", "DRR228524", "ERR9286493"]

    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.5), squeeze=False)
    flat_axes = axes.ravel()
    for idx, dataset in enumerate(datasets):
        ax = flat_axes[idx]
        csv_path = loss_dir / f"{dataset}_losses_20250908.csv"
        epochs, train_loss, val_loss = [], [], []
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                epochs.append(float(row["Epoch"]))
                train_loss.append(float(row["Train_Loss"]))
                val_loss.append(float(row["Val_Loss"]))

        ax.plot(epochs, train_loss, color="#2CA25F", marker="x", markersize=3.2,
                linewidth=1.15, label="Training Loss")
        ax.plot(epochs, val_loss, color="#2F80B7", marker="o", markersize=3.0,
                linewidth=1.15, label="Validation Loss")
        style_axes(ax)
        ax.grid(axis="both", color="#E5E7EB", linewidth=0.38, alpha=0.85)
        ax.set_title(f"{dataset} - Loss Curve", fontsize=8.0, pad=5)
        ax.tick_params(labelsize=6.2)
        if idx in [3, 4]:
            ax.set_xlabel("Epochs", fontsize=7.2)
        if idx in [0, 3]:
            ax.set_ylabel("Loss", fontsize=7.2)

    flat_axes[-1].axis("off")
    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.825, 0.285),
               frameon=False, fontsize=8.2)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.925, bottom=0.100,
                        wspace=0.255, hspace=0.360)
    return save_figure(fig, "supplementaryFigure5")


def copy_from_beautified(name):
    src_pdf = base.PDF_DIR / f"{name}.pdf"
    src_png = base.PNG_DIR / f"{name}.png"
    if src_pdf.exists():
        (PDF_DIR / src_pdf.name).write_bytes(src_pdf.read_bytes())
    if src_png.exists():
        (PNG_DIR / src_png.name).write_bytes(src_png.read_bytes())


def main():
    apply_faithful_style()

    # Use the existing refined one-piece versions when they already preserve
    # the original one-figure structure.
    base.apply_style()
    base.plot_figure4()
    for name in ["Figure4"]:
        copy_from_beautified(name)

    apply_faithful_style()
    plot_figure1_original_structure()
    plot_supplementary_feature_importance_donut()
    plot_figure2_original_matrix_refined()
    plot_figure3_original_structure()
    plot_metric_bar_grid_one_figure("supplementaryFigure2.py", "supplementaryFigure2")
    plot_metric_bar_grid_one_figure("supplementaryFigure3.py", "supplementaryFigure3")
    plot_metric_bar_grid_one_figure("supplementaryFigure5.py", "supplementaryFigure4", missing_as_na=True)
    plot_supplementary_loss_curves()


if __name__ == "__main__":
    main()
