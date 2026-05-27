# -*- coding: utf-8 -*-
"""
Matplotlib 中文字体统一配置模块
用法: 在 run.py 或 visualization.py 开头 import 即可
"""

import matplotlib
import matplotlib.font_manager as fm

# 强制刷新字体缓存（关键！否则新字体无法生效）
fm._load_fontmanager(try_read_cache=False)

# 设置中文字体
matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
