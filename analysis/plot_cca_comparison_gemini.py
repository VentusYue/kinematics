#!/usr/bin/env python3
"""
绘制多组CCA相关性对比折线图 (Line / Lollipop)

- 参考 `plot_cca_comparison.py`：mode 1-10 折线 + 点（可选竖线）
- legend 形式参考用户附图：同色系“实心/空心”表示 with / w/o
- 配色参考 Nature palette（来自此前 gemini 版本）
"""

import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


def plot_cca_lines(
    data_dict,
    output_path_no_ext,
    figsize=(18, 9.2),
    *,
    lollipop=True,
):
    """
    绘制多条 CCA 相关性曲线，并同时输出 PNG + PDF。

    - data_dict: {label -> list[float]}，每条曲线对应 mode 1..len(scores)
    - output_path_no_ext: 不带扩展名的输出路径（例如 "cca_comparison_lines"）
    - lollipop: 是否绘制从 0 到点的竖线（参考 `plot_cca_comparison.py`）
    """
    sns.set_context("paper", font_scale=1.9)
    sns.set_style("ticks")

    # Font: request Calibri everywhere (falls back if missing)
    mpl.rcParams.update(
        {
            "font.family": "Calibri",
            "font.sans-serif": ["Calibri"],
            "font.size": 22,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    def _parse_group_label(k: str):
        """
        Normalize legend label to: task-method-arch

        Supported input formats:
        - arch/method/task  (legacy)
        - task-method-arch  (current)
        """
        if "/" in k:
            parts = k.split("/")
            if len(parts) == 3:
                arch, method, task = parts
                return task, method, arch
            return k, "", ""
        if "-" in k:
            parts = k.split("-")
            if len(parts) == 3:
                task, method, arch = parts
                return task, method, arch
            return k, "", ""
        return k, "", ""

    def _format_label(task: str, method: str, arch: str) -> str:
        t = task.strip()
        t = t[:1].upper() + t[1:] if t else t
        m = method.strip()
        m = m.upper() if m.lower() in {"ppo", "es"} else (m[:1].upper() + m[1:] if m else m)
        a = arch.strip()
        if m and a:
            return f"{t}-{m}-{a}"
        return t or f"{task}-{method}-{arch}".strip("-")

    keys = sorted(list(data_dict.keys()), key=lambda k: tuple(s.casefold() for s in _parse_group_label(k)))

    # Nature Publishing Group (NPG) palette
    nature_palette = [
        "#E64B35",  # Red
        "#4DBBD5",  # Blue
        "#00A087",  # Green
        "#3C5488",  # Dark Blue
        "#F39B7F",  # Orange
        "#8491B4",  # Light Blue/Grey
    ]
    if len(keys) > len(nature_palette):
        nature_palette += sns.color_palette("deep", len(keys) - len(nature_palette))

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axisbelow(True)

    # --- helper: detect "with / w/o" style for legend & markers ---
    def _variant_from_label(label: str) -> str:
        s = label.casefold()
        # common variants: "w/o", "wo", "without", "no", "wout"
        if "w/o" in s or "without" in s or "wout" in s or " w/o " in s:
            return "wo"
        if "w/" in s or "with" in s:
            return "with"
        return "unknown"

    def _method_from_label(label: str) -> str:
        # Try to extract method name from label head, e.g. "TD3+BC(...)" -> "TD3+BC"
        head = label.split("(")[0].strip()
        if head:
            return head
        task, method, arch = _parse_group_label(label)
        return method or label

    # Map each method to a stable color (first-appearance order)
    method_order = []
    for k in keys:
        m = _method_from_label(k)
        if m not in method_order:
            method_order.append(m)
    method_to_color = {m: nature_palette[i % len(nature_palette)] for i, m in enumerate(method_order)}

    # --- color swaps requested by user ---
    def _swap_colors(label_a: str, label_b: str):
        a = next((k for k in method_to_color.keys() if k.casefold() == label_a.casefold()), None)
        b = next((k for k in method_to_color.keys() if k.casefold() == label_b.casefold()), None)
        if a is not None and b is not None:
            method_to_color[a], method_to_color[b] = method_to_color[b], method_to_color[a]

    _swap_colors("Heist-PPO-Mamba", "Maze-ES-GRU")
    _swap_colors("Jumper-PPO-Mamba", "CoinRun-PPO-GRU")

    # Black & white friendly style cycles (line + marker)
    linestyles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]

    # Pre-assign per-key styles so we can do explicit swaps.
    per_key_style = {}
    for i, key in enumerate(keys):
        per_key_style[key] = {
            "linestyle": linestyles[i % len(linestyles)],
            "marker": markers[i % len(markers)],
        }

    # --- linestyle swap requested by user ---
    def _swap_linestyle(key_a: str, key_b: str):
        a = next((k for k in per_key_style.keys() if k.casefold() == key_a.casefold()), None)
        b = next((k for k in per_key_style.keys() if k.casefold() == key_b.casefold()), None)
        if a is not None and b is not None:
            per_key_style[a]["linestyle"], per_key_style[b]["linestyle"] = (
                per_key_style[b]["linestyle"],
                per_key_style[a]["linestyle"],
            )

    _swap_linestyle("Maze-ES-GRU", "Jumper-PPO-Mamba")

    # Plot lines
    plotted = []  # list[dict]
    for i, key in enumerate(keys):
        scores = np.array(data_dict[key], dtype=float)
        x = np.arange(1, len(scores) + 1)

        task, method, arch = _parse_group_label(key)
        legend_label = _format_label(task, method, arch)

        method_name = _method_from_label(key)
        is_random = ("random" in key.casefold()) or (method.casefold() == "random")

        # Color: keep palette, but random in gray for extra separation
        if is_random:
            color = "#4D4D4D"
        else:
            color = method_to_color[method_name]

        # Line/marker style: distinct across curves for B/W printing
        linestyle = per_key_style[key]["linestyle"]
        marker = per_key_style[key]["marker"]
        if is_random:
            linestyle = "--"
        variant = _variant_from_label(key)

        is_wo = variant == "wo"
        markerface = "none" if is_wo else color
        markeredge = color
        alpha = 0.95 if not is_wo else 0.95

        # 所有数据线条统一加粗（背景网格线不变）
        line_width = 5.0

        if lollipop:
            ax.vlines(x, 0.2, scores, colors=color, lw=1.2, alpha=0.18, zorder=1)

        ax.plot(
            x,
            scores,
            color=color,
            marker=marker,
            markersize=10.0,
            markerfacecolor=markerface,
            markeredgecolor=markeredge,
            markeredgewidth=1.8,
            linestyle=linestyle,
            linewidth=line_width,
            alpha=alpha,
            label=legend_label,
            zorder=2,
        )
        plotted.append(
            {
                "key": key,
                "legend_label": legend_label,
                "color": color,
                "linestyle": linestyle,
                "marker": marker,
                "markerfacecolor": markerface,
                "markeredgecolor": markeredge,
                "markeredgewidth": 1.8,
                "linewidth": line_width,
            }
        )

    # x ticks (modes)
    if keys:
        max_len = max(len(data_dict[k]) for k in keys)
        modes = np.arange(1, max_len + 1)
        ax.set_xticks(modes)
        ax.set_xticklabels(modes)

    # y range (requested): 0.2 .. 1.0
    ax.set_ylim(0.2, 1.0)

    # 不显示坐标轴标签（Canonical Mode / Correlation）
    ax.set_xlabel("")
    ax.set_ylabel("")

    sns.despine(ax=ax, top=True, right=True)

    # y ticks and guide lines (requested): 0.2, 0.4, 0.6, 0.8, 1.0
    y_ticks = [0.2, 0.4, 0.6, 0.8, 1.0]
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))

    def _yfmt(y, _pos):
        if abs(y - 1.0) < 1e-9:
            return "1"
        return f"{y:g}"

    ax.yaxis.set_major_formatter(FuncFormatter(_yfmt))

    # 网格线：x/y 都画，并放到最上层（不被曲线/点遮住）
    ax.set_axisbelow(False)
    ax.grid(True, axis="both", which="major", color="0.75", linewidth=1.0, alpha=0.9)
    for gl in ax.get_xgridlines() + ax.get_ygridlines():
        gl.set_zorder(10)

    # ticks font
    ax.tick_params(axis="both", labelsize=28)

    # legend: 单独画一张图（形式参考用户附图）
    def _build_legend_handles():
        # Line legend for each curve (B/W printable: linestyle + marker)
        handles = []
        labels = []
        for p in plotted:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=p["color"],
                    marker=p["marker"],
                    markersize=10,
                    markerfacecolor=p["markerfacecolor"],
                    markeredgecolor=p["markeredgecolor"],
                    markeredgewidth=p["markeredgewidth"],
                    linewidth=p["linewidth"],
                    linestyle=p["linestyle"],
                )
            )
            labels.append(p["legend_label"])
        return handles, labels, 3

    legend_handles, legend_labels, legend_ncol = _build_legend_handles()
    fig_leg, ax_leg = plt.subplots(figsize=(12.5, 3.0))
    ax_leg.axis("off")
    ax_leg.legend(
        handles=legend_handles,
        labels=legend_labels,
        loc="center",
        ncol=legend_ncol,
        frameon=True,
        fontsize=26,
        handlelength=1.8,
        columnspacing=1.8,
        handletextpad=0.8,
    )

    # Save main figure (no legend)
    fig.tight_layout()

    for ext in ["png", "pdf"]:
        out = f"{output_path_no_ext}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")

    # Save an extra version with legend below
    leg = ax.legend(
        handles=legend_handles,
        labels=legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=legend_ncol,
        frameon=True,
        fontsize=24,
        handlelength=1.8,
        columnspacing=1.8,
        handletextpad=0.8,
    )
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        out = f"{output_path_no_ext}_with_legend.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")
    leg.remove()

    plt.close(fig)
    fig_leg.tight_layout()
    for ext in ["png", "pdf"]:
        out = f"{output_path_no_ext}_legend.{ext}"
        fig_leg.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig_leg)
    print(
        f"Saved line chart to {output_path_no_ext}.png/.pdf, "
        f"with-legend to {output_path_no_ext}_with_legend.png/.pdf, "
        f"and legend-only to {output_path_no_ext}_legend.png/.pdf"
    )


if __name__ == "__main__":
    cca_data = {
        "CoinRun-PPO-GRU": [1.0, 0.96, 0.94, 0.92, 0.90, 0.90, 0.88, 0.87, 0.86, 0.85],
        "Jumper-PPO-GRU": [0.97, 0.95, 0.91, 0.86, 0.86, 0.83, 0.77, 0.75, 0.74, 0.70],
        "Heist-PPO-Mamba": [0.97, 0.93, 0.93, 0.89, 0.85, 0.82, 0.80, 0.73, 0.71, 0.70],
        "Jumper-PPO-Mamba": [0.98, 0.98, 0.96, 0.94, 0.94, 0.93, 0.91, 0.89, 0.88, 0.87],
        "Maze-ES-GRU": [0.99, 0.99, 0.98, 0.97, 0.94, 0.92, 0.87, 0.85, 0.79, 0.74],
        "Maze-Random-GRU": [0.99, 0.98, 0.96, 0.45, 0.44, 0.43, 0.42, 0.42, 0.42, 0.42],
    }

    out_base = os.path.join(os.path.dirname(__file__), "cca_comparison_lines_nature_v1")
    plot_cca_lines(cca_data, out_base)

