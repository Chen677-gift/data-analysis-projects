# -*- coding: utf-8 -*-
"""
专业可视化统一配置模块
所有项目共享，确保图表风格一致、美观、不拥挤
"""

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

# ========== 字体设置 ==========
fm._load_fontmanager(try_read_cache=False)
plt.rcParams['font.family'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ========== 全局图表样式（专业级）==========
# 图表尺寸：足够大，确保文字不拥挤
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['figure.dpi'] = 120

# 字体大小体系
plt.rcParams['font.size'] = 11          # 基础字体
plt.rcParams['axes.titlesize'] = 16     # 标题
plt.rcParams['axes.labelsize'] = 12     # 轴标签
plt.rcParams['xtick.labelsize'] = 10    # X轴刻度
plt.rcParams['ytick.labelsize'] = 10    # Y轴刻度
plt.rcParams['legend.fontsize'] = 10    # 图例

# 间距与布局
plt.rcParams['figure.constrained_layout.use'] = True  # 自动防重叠
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

# 配色方案（专业级）
COLORS = {
    'primary':   '#2E86AB',  # 主色-深蓝
    'secondary': '#A23B72',  # 辅助-紫红
    'accent':    '#F18F01',  # 强调-橙色
    'success':   '#4CAF50',  # 成功-绿色
    'danger':    '#E94F37',  # 危险-红色
    'neutral':   '#6C757D',  # 中性-灰色
    'bg_light':  '#F8F9FA',  # 背景-浅灰
}

COLOR_SEQUENCE = [
    '#2E86AB', '#E94F37', '#F18F01', '#4CAF50',
    '#A23B72', '#6C5CE7', '#00B894', '#FD79A8',
    '#E17055', '#74B9FF', '#A29BFE', '#55EFC4'
]

def apply_style():
    """应用全局样式，在每个可视化脚本开头调用"""
    plt.rcParams['axes.prop_cycle'] = plt.cycler(color=COLOR_SEQUENCE)

def save_fig(fig, path, dpi=150):
    """统一保存函数，确保边距合适"""
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)

def rotate_xlabels(ax, rotation=30, ha='right'):
    """统一X轴标签旋转，防止重叠"""
    ax.tick_params(axis='x', rotation=rotation)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment(ha)

def add_value_labels(ax, fmt='{:.0f}', offset=3):
    """在柱状图顶部添加数值标签"""
    for bar in ax.patches:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height + offset,
                    fmt.format(height), ha='center', va='bottom', fontsize=9)
