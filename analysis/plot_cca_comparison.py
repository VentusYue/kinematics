#!/usr/bin/env python3
"""绘制多组CCA相关性曲线对比图"""

import numpy as np
import matplotlib.pyplot as plt

def plot_multi_lollipop(data_dict, title="CCA Correlation Comparison", xlabel="Canonical Mode", ylabel="Correlation", figsize=(12, 6), random_key=None):
    """
    绘制多条CCA相关性曲线到同一个图表中
    
    参数:
    data_dict : dict
        键为曲线名称，值为数据列表
    title : str
        图表标题
    xlabel : str
        x轴标签
    ylabel : str
        y轴标签
    figsize : tuple
        图表大小
    random_key : str
        随机对照组的键名（将用虚线绘制）
    """
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # 定义颜色
    colors = plt.cm.tab10(np.linspace(0, 1, len(data_dict)))
    
    x = np.arange(1, 11)  # 从1到10
    
    for idx, (name, scores) in enumerate(data_dict.items()):
        scores = np.array(scores)
        color = colors[idx]
        
        # 判断是否为随机对照组
        is_random = (random_key and name == random_key)
        linestyle = '--' if is_random else '-'
        alpha = 0.6 if is_random else 0.9
        
        # 绘制垂直线
        ax.vlines(x, 0, scores, colors=color, lw=1, alpha=0.3)
        
        # 绘制数据点并连线
        ax.plot(x, scores, color=color, marker='o', markersize=6, 
                linestyle=linestyle, linewidth=2, alpha=alpha, label=name)
    
    # 设置坐标轴范围
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 1.1)
    
    # 去掉标题和标签文字
    ax.set_title('')
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    # 设置x轴刻度，字体放大4倍
    ax.set_xticks(x)
    ax.tick_params(axis='both', labelsize=24)
    
    # 移除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # 添加网格线
    ax.grid(True, alpha=0.3, axis='y')
    
    # 不添加图例（图例单独保存）
    
    plt.tight_layout()
    return fig, ax


if __name__ == "__main__":
    
    # CCA 数据
    cca_data = {
        "GRU/PPO/coinrun": [1.0, 0.96, 0.94, 0.92, 0.90, 0.90, 0.88, 0.87, 0.86, 0.85],
        "GRU/PPO/jumper": [0.97, 0.95, 0.91, 0.86, 0.86, 0.83, 0.77, 0.75, 0.74, 0.70],
        "Mamba/PPO/heist": [0.97, 0.93, 0.93, 0.89, 0.85, 0.82, 0.80, 0.73, 0.71, 0.70],
        "Mamba/PPO/jumper": [0.98, 0.98, 0.96, 0.94, 0.94, 0.93, 0.91, 0.89, 0.88, 0.87],
        "GRU/ES/maze": [0.99, 0.99, 0.98, 0.97, 0.94, 0.92, 0.87, 0.85, 0.79, 0.74],
        "GRU/random/maze": [0.99, 0.98, 0.96, 0.45, 0.44, 0.43, 0.42, 0.42, 0.42, 0.42],
    }
    
    # 绘制并保存主图
    fig, ax = plot_multi_lollipop(
        cca_data, 
        title="CCA Correlation Comparison Across Models",
        random_key="GRU/random/maze"
    )
    
    fig.savefig('cca_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("已保存: cca_comparison.png")
    
    # 单独保存图例
    fig_legend, ax_legend = plt.subplots(figsize=(3, 2))
    ax_legend.axis('off')
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(cca_data)))
    from matplotlib.lines import Line2D
    
    legend_elements = []
    for idx, name in enumerate(cca_data.keys()):
        is_random = (name == "GRU/random/maze")
        linestyle = '--' if is_random else '-'
        legend_elements.append(
            Line2D([0], [0], color=colors[idx], marker='o', markersize=6, 
                   linestyle=linestyle, linewidth=2, label=name)
        )
    
    ax_legend.legend(handles=legend_elements, loc='center', frameon=True, fontsize=9)
    fig_legend.savefig('cca_comparison_legend.png', dpi=150, bbox_inches='tight')
    plt.close(fig_legend)
    print("已保存: cca_comparison_legend.png")
