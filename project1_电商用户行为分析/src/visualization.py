# -*- coding: utf-8 -*-
"""
Visualization module
"""

# ========== 中文字体设置（必须在最前面）==========
import matplotlib
import matplotlib.font_manager as fm
fm._load_fontmanager(try_read_cache=False)  # 强制刷新字体缓存
matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
# ==================================================

matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# # 图表列表:
#   1. dau_trend.png          - DAU近30天趋势图
#   2. conversion_funnel.png   - 转化漏斗图
#   3. retention_heatmap.png   - 留存率热力图(cohort分析)
#   4. rfm_distribution.png    - RFM用户分群分布图
#   5. category_pie.png        - 品类偏好饼图
#   6. hourly_distribution.png - 24小时行为分布图

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.ticker import FuncFormatter

# ========== seaborn 兼容性导入 ==========
try:
    import seaborn as sns
    sns.set_style("whitegrid")
    sns.set_palette("husl")
except ImportError as e:
    print(f"[警告] seaborn 导入失败: {e}")
    print("  请尝试以下方案之一:")
    print("    pip install 'seaborn<0.13'")
    print("    或 pip install 'matplotlib>=3.8' --upgrade")
    sns = None
# ========================================

# 中文字体设置
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['figure.dpi'] = 100

# 全局样式设置（兼容无seaborn的情况）
if sns is not None:
    sns.set_style("whitegrid")
    sns.set_palette("husl")
else:
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['grid.linestyle'] = '-'
# set_style 会覆盖字体，需要重新设置
matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# 输出目录
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 统一配色方案
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'accent': '#F18F01',
    'success': '#C73E1D',
    'info': '#3B1F2B',
    'light': '#E8F4F8',
    'funnel': ['#2E86AB', '#48A9A6', '#F18F01', '#C73E1D']
}


def plot_dau_trend(logs_df, save_path=None):
    """
    图1: DAU近30天趋势图
    带7日移动平均线,标注周末
    """
    print("\n  [图表1/6] 生成 DAU趋势图...")
    
    logs_df = logs_df.copy()
    logs_df['date'] = pd.to_datetime(logs_df['timestamp']).dt.date
    logs_df['datetime'] = pd.to_datetime(logs_df['timestamp'])
    
    # 计算每日DAU
    dau = logs_df.groupby('date')['user_id'].nunique().reset_index()
    dau.columns = ['date', 'dau']
    dau['date'] = pd.to_datetime(dau['date'])
    
    # 取最近30天
    last_30 = dau.tail(30).copy()
    
    # 7日移动平均
    last_30['ma7'] = last_30['dau'].rolling(window=7, min_periods=1).mean()
    
    # 标记周末
    last_30['weekday'] = last_30['date'].dt.weekday
    last_30['is_weekend'] = last_30['weekday'] >= 5
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # 绘制柱状图
    bars = ax.bar(last_30['date'], last_30['dau'], 
                   color=[COLORS['accent'] if w else COLORS['primary'] 
                          for w in last_30['is_weekend']],
                   alpha=0.7, width=0.8, label='DAU')
    
    # 绘制7日移动平均线
    ax.plot(last_30['date'], last_30['ma7'], 
            color=COLORS['success'], linewidth=2.5, marker='o', 
            markersize=4, label='7日移动平均')
    
    # 标注最大值和最小值
    max_idx = last_30['dau'].idxmax()
    min_idx = last_30['dau'].idxmin()
    ax.annotate(f'最高: {last_30.loc[max_idx, "dau"]}', 
                xy=(last_30.loc[max_idx, 'date'], last_30.loc[max_idx, 'dau']),
                xytext=(10, 20), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5),
                arrowprops=dict(arrowstyle='->', color='red'))
    ax.annotate(f'最低: {last_30.loc[min_idx, "dau"]}', 
                xy=(last_30.loc[min_idx, 'date'], last_30.loc[min_idx, 'dau']),
                xytext=(10, -25), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.5),
                arrowprops=dict(arrowstyle='->', color='blue'))
    
    # 格式化
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('活跃用户数', fontsize=12)
#     ax.set_title('近30天DAU趋势图(橙色柱为周末)', fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='upper left', fontsize=10)
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%m-%d'))
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout(pad=2.5)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"    已保存: {save_path}")
    plt.close()


def plot_conversion_funnel(logs_df, save_path=None):
    """
    图2: 转化漏斗图
    从view -> click -> cart -> pay的各环节转化
    """
    print("  [图表2/6] 生成 转化漏斗图...")
    
    event_counts = logs_df['event_type'].value_counts()
    funnel_data = {
        '浏览\n(view)': event_counts.get('view', 0),
        '点击\n(click)': event_counts.get('click', 0),
        '加购\n(cart)': event_counts.get('cart', 0),
        '支付\n(pay)': event_counts.get('pay', 0)
    }
    
    stages = list(funnel_data.keys())
    values = list(funnel_data.values())
    
    # 计算转化率
    conversion_rates = [100]
    for i in range(1, len(values)):
        rate = values[i] / values[i-1] * 100 if values[i-1] > 0 else 0
        conversion_rates.append(rate)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # 绘制漏斗(倒梯形效果用水平条形图模拟)
    max_val = max(values)
    y_positions = range(len(stages) - 1, -1, -1)
    
    for i, (stage, val, y) in enumerate(zip(stages, values, y_positions)):
        width = val / max_val * 0.9
        left = (1 - width) / 2
        color = COLORS['funnel'][i] if i < len(COLORS['funnel']) else COLORS['primary']
        
        ax.barh(y, width, left=left, height=0.6, color=color, alpha=0.85, 
                edgecolor='white', linewidth=2)
        
        # 中间显示数值
        ax.text(0.5, y, f'{val:,}\n({val/max(values)*100:.1f}%)',
                ha='center', va='center', fontsize=13, fontweight='bold', color='white')
    
    # 右侧显示环节转化率
    for i in range(len(stages) - 1):
        y_mid = (y_positions[i] + y_positions[i+1]) / 2
        rate = conversion_rates[i+1]
        ax.annotate(f'转化率: {rate:.1f}%',
                    xy=(0.92, y_mid), fontsize=11, color=COLORS['success'],
                    fontweight='bold', ha='left', va='center',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.7))
    
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels(stages, fontsize=12)
    ax.set_xlim(0, 1.3)
    ax.set_xticks([])
    ax.set_title('用户转化漏斗分析', fontsize=14, fontweight='bold', pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    plt.tight_layout(pad=2.5)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"    已保存: {save_path}")
    plt.close()


def plot_retention_heatmap(logs_df, users_df, save_path=None):
    """
    图3: 留存率热力图
#     按注册日期(cohort)分组,展示次日/7日/30日留存率
    """
    print("  [图表3/6] 生成 留存率热力图...")
    
    logs_df = logs_df.copy()
    users_df = users_df.copy()
    
    logs_df['date'] = pd.to_datetime(logs_df['timestamp']).dt.date
    users_df['register_date'] = pd.to_datetime(users_df['register_date']).dt.date
    
    # 按周分组cohort(避免日期太多)
    users_df['cohort_week'] = pd.to_datetime(users_df['register_date']).dt.to_period('W')
    
    # 合并注册信息和活跃信息
    user_activity = logs_df.groupby('user_id')['date'].apply(set).reset_index()
    user_activity.columns = ['user_id', 'active_dates']
    
    merged = pd.merge(users_df[['user_id', 'cohort_week', 'register_date']], 
                       user_activity, on='user_id', how='inner')
    
    # 按cohort计算留存率
    cohorts = merged.groupby('cohort_week')
    retention_data = []
    
    for cohort, group in cohorts:
        total = len(group)
        if total < 5:
            continue
        
        row = {'cohort': str(cohort)}
        for day in [1, 2, 3, 4, 5, 6, 7, 14, 21, 30]:
            retained = 0
            for _, r in group.iterrows():
                target_date = (pd.Timestamp(cohort.start_time) + pd.Timedelta(days=day)).date()
                if target_date in r['active_dates']:
                    retained += 1
            row[f'D{day}'] = retained / total if total > 0 else 0
        
        row['total_users'] = total
        retention_data.append(row)
    
    retention_df = pd.DataFrame(retention_data)
    if len(retention_df) == 0:
#         print("    留存数据不足,跳过热力图")
        return
    
    # 选取最近10个cohort展示
    plot_df = retention_df.tail(10).set_index('cohort')
    if 'total_users' in plot_df.columns:
        plot_df = plot_df.drop(columns=['total_users'])
    
    # 选择关键列展示
    key_cols = ['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D14', 'D30']
    plot_cols = [c for c in key_cols if c in plot_df.columns]
    plot_df = plot_df[plot_cols]
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 绘制热力图（兼容无seaborn的情况）
    if sns is not None:
        sns.heatmap(plot_df, annot=True, fmt='.1%', cmap='RdYlGn',
                    linewidths=0.5, ax=ax, vmin=0, vmax=0.6,
                    cbar_kws={'label': '留存率'})
    else:
        # 纯matplotlib替代方案
        im = ax.imshow(plot_df.values, cmap='RdYlGn', vmin=0, vmax=0.6, aspect='auto')
        # 添加数值标注
        for i in range(len(plot_df.index)):
            for j in range(len(plot_df.columns)):
                val = plot_df.values[i, j]
                ax.text(j, i, f'{val:.1%}', ha='center', va='center',
                       fontsize=9, color='white' if val < 0.3 or val > 0.5 else 'black')
        plt.colorbar(im, ax=ax, label='留存率')
        ax.set_xticks(range(len(plot_df.columns)))
        ax.set_xticklabels(plot_df.columns)
        ax.set_yticks(range(len(plot_df.index)))
        ax.set_yticklabels(plot_df.index)
    
    ax.set_xlabel('注册后天数', fontsize=12)
    plt.tight_layout(pad=2.5)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"    已保存: {save_path}")
    plt.close()


def plot_rfm_distribution(segment_df, save_path=None):
    """
    图4: RFM用户分群分布图
    展示各分群的人数和占比
    """
    print("  [图表4/6] 生成 RFM分群分布图...")
    
    # 统计各群体人数
    seg_counts = segment_df['user_segment'].value_counts()
    seg_pct = (seg_counts / seg_counts.sum() * 100).round(1)
    
    # 配色映射
    color_map = {
        '重要价值客户': '#C73E1D',
        '重要发展客户': '#F18F01',
        '重要保持客户': '#A23B72',
        '重要挽留客户': '#6A4C93',
        '沉默唤醒潜力': '#2E86AB',
        '一般价值客户': '#48A9A6',
        '一般发展客户': '#52B788',
        '一般保持客户': '#95D5B2',
        '一般活跃用户': '#D8F3DC',
        '沉睡用户': '#B7B7A4'
    }
    
    colors = [color_map.get(seg, '#888888') for seg in seg_counts.index]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 左图:横向柱状图
    bars = ax1.barh(range(len(seg_counts)), seg_counts.values, color=colors, alpha=0.85)
    ax1.set_yticks(range(len(seg_counts)))
    ax1.set_yticklabels(seg_counts.index, fontsize=11)
    ax1.set_xlabel('用户人数', fontsize=12)
    ax1.set_title('各群体用户人数', fontsize=13, fontweight='bold')
    
    # 添加数值标签
    for i, (count, pct) in enumerate(zip(seg_counts.values, seg_pct.values)):
        ax1.text(count + 20, i, f'{count}人 ({pct}%)', 
                 va='center', fontsize=10, fontweight='bold')
    
    # 右图:饼图
    # 把较小群体合并为"其他"
    threshold = 3  # 小于3%合并
    main_segs = seg_pct[seg_pct >= threshold]
    other_pct = seg_pct[seg_pct < threshold].sum()
    other_count = seg_counts[seg_counts.index.isin(seg_pct[seg_pct < threshold].index)].sum()
    
    if other_pct > 0:
        main_segs['其他小群体'] = other_pct
    
    pie_colors = [color_map.get(seg, '#888888') for seg in main_segs.index]
    
    wedges, texts, autotexts = ax2.pie(
        main_segs.values, labels=main_segs.index, autopct='%1.1f%%',
        colors=pie_colors, startangle=90, textprops={'fontsize': 10}
    )
    
    # 高亮高价值用户
    for i, label in enumerate(main_segs.index):
        if label == '重要价值客户':
            wedges[i].set_edgecolor('red')
            wedges[i].set_linewidth(3)
        if label == '沉默唤醒潜力':
            wedges[i].set_edgecolor('blue')
            wedges[i].set_linewidth(2)
    
#     ax2.set_title('用户群体分布(高价值红色高亮)', fontsize=13, fontweight='bold')
    
    plt.suptitle('RFM用户价值分群分析', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout(pad=2.5)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"    已保存: {save_path}")
    plt.close()


def _group_small_categories(series, threshold=0.03):
    """将占比低于threshold的类别合并为'其他'，避免饼图拥挤"""
    total = series.sum()
    pct = series / total
    # 保留大于阈值的类别
    keep = series[pct >= threshold].copy()
    # 合并小于阈值的类别
    other = series[pct < threshold].sum()
    if other > 0:
        keep['其他'] = other
    return keep


def plot_category_pie(logs_df, items_df, save_path=None):
    """
    图5: 品类偏好饼图
    展示各品类在行为中的占比（小类别自动合并为"其他"，防止标签拥挤）
    """
    print("  [图表5/6] 生成 品类偏好饼图...")
    
    # 合并日志和商品信息
    merged = pd.merge(logs_df, items_df[['item_id', 'category_name']], 
                       on='item_id', how='left')
    
    # 各品类浏览量（合并小类别）
    cat_view_raw = merged[merged['event_type'] == 'view']['category_name'].value_counts()
    cat_view = _group_small_categories(cat_view_raw, threshold=0.03)
    
    # 各品类销量（合并小类别）
    cat_pay_raw = merged[merged['event_type'] == 'pay']['category_name'].value_counts()
    cat_pay = _group_small_categories(cat_pay_raw, threshold=0.03)
    
    # 增大画布，给标签留足空间
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(1, 2, wspace=0.35)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    
    # 统一配色方案
    pie_colors = ['#2E86AB', '#E94F37', '#F18F01', '#4CAF50', '#A23B72',
                  '#6C5CE7', '#00B894', '#FD79A8', '#E17055', '#74B9FF']
    
    def draw_pie(ax, data, colors, title):
        """绘制单个饼图，带explode拉开小类别"""
        # 计算explode：最大类别不拉，其余按大小拉开
        max_val = data.max()
        explode = [0.08 if v < max_val * 0.3 else 0.02 for v in data.values]
        
        wedges, texts, autotexts = ax.pie(
            data.values,
            labels=data.index,
            autopct='%1.1f%%',
            colors=colors[:len(data)],
            startangle=90,
            explode=explode,
            pctdistance=0.75,       # 百分比文字位置（更靠近中心）
            labeldistance=1.15,     # 标签位置（远离饼图，避免重叠）
            textprops={'fontsize': 11, 'fontweight': 'bold'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2}
        )
        # 百分比文字样式
        for t in autotexts:
            t.set_fontsize(10)
            t.set_fontweight('normal')
            t.set_color('#333333')
        # 标签文字样式
        for t in texts:
            t.set_fontsize(11)
        
        ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    
    # 左图:浏览量分布
    draw_pie(ax1, cat_view, pie_colors, '各品类浏览量占比')
    # 右图:销量分布
    draw_pie(ax2, cat_pay, pie_colors, '各品类销量占比')
    
    fig.suptitle('用户品类偏好分析', fontsize=16, fontweight='bold', y=0.98)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"    已保存: {save_path}")
    plt.close()


def plot_hourly_distribution(logs_df, save_path=None):
    """
    图6: 24小时行为分布图
    展示一天中各时段的用户活跃度
    """
    print("  [图表6/6] 生成 24小时行为分布图...")
    
    logs_df = logs_df.copy()
    logs_df['hour'] = pd.to_datetime(logs_df['timestamp']).dt.hour
    logs_df['weekday'] = pd.to_datetime(logs_df['timestamp']).dt.weekday
    
    # 区分工作日和周末
    logs_df['day_type'] = logs_df['weekday'].apply(lambda x: '周末' if x >= 5 else '工作日')
    
    # 每小时的事件数
    hourly = logs_df.groupby(['hour', 'day_type']).size().reset_index(name='count')
    hourly_pivot = hourly.pivot(index='hour', columns='day_type', values='count').fillna(0)
    
    # 每种事件类型的24小时分布
    hourly_event = logs_df.groupby(['hour', 'event_type']).size().reset_index(name='count')
    hourly_event_pivot = hourly_event.pivot(index='hour', columns='event_type', values='count').fillna(0)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # 上图:工作日 vs 周末
    if '工作日' in hourly_pivot.columns:
        ax1.plot(hourly_pivot.index, hourly_pivot['工作日'], 
                marker='o', linewidth=2.5, markersize=6, 
                color=COLORS['primary'], label='工作日')
    if '周末' in hourly_pivot.columns:
        ax1.plot(hourly_pivot.index, hourly_pivot['周末'], 
                marker='s', linewidth=2.5, markersize=6, 
                color=COLORS['accent'], label='周末')
    
    # 标注高峰时段
    peak_hour = hourly_pivot.sum(axis=1).idxmax()
    peak_val = hourly_pivot.sum(axis=1).max()
    ax1.axvline(x=peak_hour, color='red', linestyle='--', alpha=0.5)
    ax1.annotate(f'高峰时段: {peak_hour}:00\n({peak_val:.0f}次)',
                xy=(peak_hour, peak_val), xytext=(peak_hour+2, peak_val*0.9),
                fontsize=10, color='red',
                arrowprops=dict(arrowstyle='->', color='red'))
    
    ax1.set_xlabel('小时', fontsize=12)
    ax1.set_ylabel('事件次数', fontsize=12)
#     ax1.set_title('24小时行为分布(工作日 vs 周末)', fontsize=13, fontweight='bold')
    ax1.set_xticks(range(0, 24))
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 下图:各事件类型的24小时分布(堆叠面积图)
    event_cols = ['view', 'click', 'cart', 'pay']
    colors_events = ['#2E86AB', '#48A9A6', '#F18F01', '#C73E1D']
    
    # 确保24小时索引完整
    hourly_event_pivot = hourly_event_pivot.reindex(range(24), fill_value=0)
    
    bottom = np.zeros(24)
    for col, color in zip(event_cols, colors_events):
        if col in hourly_event_pivot.columns:
            values = hourly_event_pivot[col].values
            ax2.fill_between(range(24), bottom, bottom + values, 
                            alpha=0.7, label=col, color=color)
            bottom += values
    
    ax2.set_xlabel('小时', fontsize=12)
    ax2.set_ylabel('事件次数', fontsize=12)
#     ax2.set_title('各行为类型的24小时分布(堆叠面积图)', fontsize=13, fontweight='bold')
    ax2.set_xticks(range(0, 24))
    ax2.legend(fontsize=10, loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('用户24小时活跃行为分析', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout(pad=2.5)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"    已保存: {save_path}")
    plt.close()


def generate_all_visualizations(logs_df, users_df, items_df, metrics_result, rfm_result):
    """
    生成所有可视化图表的主入口
    """
    print("\n" + "=" * 50)
    print("开始生成可视化图表")
    print("=" * 50)
    
    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. DAU趋势图
    plot_dau_trend(logs_df, save_path=os.path.join(OUTPUT_DIR, 'dau_trend.png'))
    
    # 2. 转化漏斗图
    plot_conversion_funnel(logs_df, save_path=os.path.join(OUTPUT_DIR, 'conversion_funnel.png'))
    
    # 3. 留存率热力图
    plot_retention_heatmap(logs_df, users_df, save_path=os.path.join(OUTPUT_DIR, 'retention_heatmap.png'))
    
    # 4. RFM分群分布图
    plot_rfm_distribution(rfm_result, save_path=os.path.join(OUTPUT_DIR, 'rfm_distribution.png'))
    
    # 5. 品类偏好饼图
    plot_category_pie(logs_df, items_df, save_path=os.path.join(OUTPUT_DIR, 'category_pie.png'))
    
    # 6. 24小时分布图
    plot_hourly_distribution(logs_df, save_path=os.path.join(OUTPUT_DIR, 'hourly_distribution.png'))
    
    print("\n" + "=" * 50)
    print("全部图表生成完成!")
    print(f"图表保存在: {OUTPUT_DIR}/")
    print("=" * 50)


if __name__ == '__main__':
    # 测试用
    import os
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output')
    
    logs = pd.read_csv(os.path.join(data_dir, 'user_behavior_log_cleaned.csv'))
    users = pd.read_csv(os.path.join(data_dir, 'users_cleaned.csv'))
    items = pd.read_csv(os.path.join(data_dir, 'items_cleaned.csv'))
    
    from metrics_engine import calculate_all_metrics
    metrics = calculate_all_metrics(logs, users, items)
    
    from rfm_analysis import run_rfm_analysis
    rfm_result, _ = run_rfm_analysis(logs, users)
    
    generate_all_visualizations(logs, users, items, metrics, rfm_result)
