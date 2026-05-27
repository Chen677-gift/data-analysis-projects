# -*- coding: utf-8 -*-
"""
Visualization module
"""

# ========== 中文字体设置（必须在最前面）==========
import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
fm._load_fontmanager(try_read_cache=False)  # 强制刷新字体缓存
matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
# ==================================================

matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

"""
可视化模块
===========
# 生成专业的数据分析图表,共6张:
"""

# # 1. hourly_distribution.png - 24小时学习分布
# # 2. completion_rate.png - 各课程完课率排序
# # 3. stuck_vs_completion.png - 卡顿率与完课率散点图
# # 4. study_duration_dist.png - 单次学习时长分布
# # 5. device_preference.png - 设备偏好分析
# # 6. weekly_trend.png - 周学习趋势

import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 路径配置
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

# 配色方案
COLORS = {
    'primary': '#2E86C1',
    'secondary': '#E74C3C',
    'accent': '#F39C12',
    'success': '#27AE60',
    'purple': '#8E44AD',
    'gray': '#7F8C8D',
    'light_blue': '#85C1E9',
    'light_red': '#F1948A',
    'light_green': '#82E0AA'
}

# Seaborn 样式
sns.set_style("whitegrid")
# set_style会覆盖字体
matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150


def ensure_output_dir():
    """确保输出目录存在"""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)


def load_data():
    """加载数据"""
    df_logs = pd.read_csv(os.path.join(DATA_DIR, 'study_logs_clean.csv'))
    df_users = pd.read_csv(os.path.join(DATA_DIR, 'users.csv'))
    df_courses = pd.read_csv(os.path.join(DATA_DIR, 'courses.csv'))
    df_logs['timestamp'] = pd.to_datetime(df_logs['timestamp'])
    return df_logs, df_users, df_courses


def plot_hourly_distribution(df_logs):
    """图表1: 24小时学习分布(20-22点高峰明显)"""
    print("  📊 生成图表1: 24小时学习分布...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图: 24小时柱状图
    hourly = df_logs['hour'].value_counts().sort_index()
    hours = list(range(24))
    counts = [hourly.get(h, 0) for h in hours]
    
    # 普通时段用蓝色,高峰用红色
    bar_colors = [COLORS['secondary'] if h in [20, 21] else COLORS['primary'] for h in hours]
    
    bars = ax1.bar(hours, counts, color=bar_colors, edgecolor='white', linewidth=0.5, alpha=0.85)
    
    # 标注高峰
    peak_count = sum(counts[20:22])
    peak_pct = peak_count / sum(counts) * 100
    ax1.axvspan(19.5, 21.5, alpha=0.1, color='red', zorder=0)
    ax1.text(20.5, max(counts) * 0.9, f'学习高峰\n{peak_pct:.1f}%\n{peak_count}条', 
             ha='center', fontsize=10, color=COLORS['secondary'],
             bbox=dict(boxstyle='round', facecolor='white', edgecolor=COLORS['secondary'], alpha=0.9))
    
    ax1.set_xlabel('小时', fontsize=11)
    ax1.set_ylabel('学习记录数', fontsize=11)
    ax1.set_title('24小时学习分布', fontsize=13, fontweight='bold')
    ax1.set_xticks(range(0, 24, 2))
    ax1.set_xlim(-0.5, 23.5)
    
    # 右图: 时段热力图(周几 x 小时)
    df_logs['weekday'] = df_logs['timestamp'].dt.weekday
    pivot = df_logs.groupby(['weekday', 'hour']).size().unstack(fill_value=0)
    
    weekday_labels = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    if len(pivot) == 7:
        pivot.index = weekday_labels
    
    # 使用matplotlib imshow代替seaborn heatmap,避免字体问题
    im = ax2.imshow(pivot.values, cmap='YlOrRd', aspect='auto')
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_xticklabels(range(0, 24, 2))
    ax2.set_yticks(range(len(weekday_labels)))
    ax2.set_yticklabels(weekday_labels)
    plt.colorbar(im, ax=ax2, label='学习记录数')
    ax2.set_xlabel('小时', fontsize=11)
    ax2.set_ylabel('星期', fontsize=11)
    ax2.set_title('学习时段热力图', fontsize=13, fontweight='bold')
    
    plt.tight_layout(pad=2.5)
    plt.savefig(os.path.join(OUTPUT_DIR, 'hourly_distribution.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"     ✓ 已保存: hourly_distribution.png")


def plot_completion_rate(df_logs, df_courses):
    """图表2: 各课程完课率排序"""
    print("  📊 生成图表2: 各课程完课率排序...")
    
    # 计算各课程完课率
    course_stats = []
    for _, course in df_courses.iterrows():
        cid = course['course_id']
        course_logs = df_logs[df_logs['course_id'] == cid]
        
        play_events = (course_logs['event_type'] == 'play').sum()
        complete_events = (course_logs['event_type'] == 'complete').sum()
        completion_rate = complete_events / (play_events + complete_events) * 100 if (play_events + complete_events) > 0 else 0
        
        course_stats.append({
            'course_name': course['course_name'],
            'category': course['category'],
            'completion_rate': completion_rate
        })
    
    df_stats = pd.DataFrame(course_stats)
    df_stats = df_stats.sort_values('completion_rate', ascending=True)
    
    # 类别颜色映射
    cat_colors = {'编程': '#E74C3C', '数据': '#2E86C1', '设计': '#27AE60', '语言': '#F39C12'}
    bar_colors = [cat_colors.get(cat, '#7F8C8D') for cat in df_stats['category']]
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    bars = ax.barh(range(len(df_stats)), df_stats['completion_rate'], color=bar_colors, 
                   edgecolor='white', linewidth=0.5, alpha=0.85, height=0.7)
    
    # 课程名称截断
    labels = [name[:12] + '...' if len(name) > 12 else name for name in df_stats['course_name']]
    ax.set_yticks(range(len(df_stats)))
    ax.set_yticklabels(labels, fontsize=9)
    
    # 数值标注
    for i, (bar, val) in enumerate(zip(bars, df_stats['completion_rate'])):
        ax.text(val + 0.5, bar.get_y() + bar.get_height()/2, f'{val:.1f}%', 
                va='center', fontsize=8, color='#333')
    
    ax.set_xlabel('完课率 (%)', fontsize=11)
    ax.set_title('各课程完课率排名', fontsize=13, fontweight='bold', pad=15)
    ax.set_xlim(0, max(df_stats['completion_rate']) * 1.15)
    
    # 图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=cat, alpha=0.85) for cat, c in cat_colors.items()]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9, title='课程类别')
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout(pad=2.5)
    plt.savefig(os.path.join(OUTPUT_DIR, 'completion_rate.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"     ✓ 已保存: completion_rate.png")


def plot_stuck_vs_completion(df_logs, df_courses):
    """图表3: 卡顿率与完课率散点图(负相关)"""
    print("  📊 生成图表3: 卡顿率与完课率散点图...")
    
    course_stats = []
    for _, course in df_courses.iterrows():
        cid = course['course_id']
        cname = course['course_name']
        cat = course['category']
        
        course_logs = df_logs[df_logs['course_id'] == cid]
        if len(course_logs) < 10:
            continue
        
        total_events = len(course_logs)
        stuck_events = (course_logs['event_type'] == 'stuck').sum()
        stuck_rate = stuck_events / total_events * 100
        
        play_events = (course_logs['event_type'] == 'play').sum()
        complete_events = (course_logs['event_type'] == 'complete').sum()
        completion_rate = complete_events / (play_events + complete_events) * 100 if (play_events + complete_events) > 0 else 0
        
        course_stats.append({
            'course_name': cname,
            'category': cat,
            'stuck_rate': stuck_rate,
            'completion_rate': completion_rate
        })
    
    df_stats = pd.DataFrame(course_stats)
    
    # 计算相关系数
    corr = df_stats['stuck_rate'].corr(df_stats['completion_rate'])
    
    fig, ax = plt.subplots(figsize=(9, 6))
    
    # 类别颜色
    cat_colors = {'编程': '#E74C3C', '数据': '#2E86C1', '设计': '#27AE60', '语言': '#F39C12'}
    colors = [cat_colors.get(cat, '#7F8C8D') for cat in df_stats['category']]
    
    # 散点大小根据课程记录数(这里没有,用固定大小+微调)
    sizes = [80] * len(df_stats)
    
    scatter = ax.scatter(df_stats['stuck_rate'], df_stats['completion_rate'], 
                        c=colors, s=sizes, alpha=0.7, edgecolors='white', linewidth=1)
    
    # 回归线
    z = np.polyfit(df_stats['stuck_rate'], df_stats['completion_rate'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df_stats['stuck_rate'].min(), df_stats['stuck_rate'].max(), 100)
    ax.plot(x_line, p(x_line), '--', color='#E74C3C', linewidth=2, alpha=0.8, label=f'回归线 (r={corr:.3f})')
    
    # 标注相关系数
    ax.text(0.95, 0.95, f'皮尔逊相关系数\nr = {corr:.4f}\n{"显著负相关" if corr < -0.4 else "中等负相关"}', 
            transform=ax.transAxes, fontsize=11, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='white', edgecolor=COLORS['secondary'], alpha=0.95))
    
    # 标注极端点
    max_stuck = df_stats.loc[df_stats['stuck_rate'].idxmax()]
    ax.annotate(f'{max_stuck["course_name"][:10]}', 
                xy=(max_stuck['stuck_rate'], max_stuck['completion_rate']),
                xytext=(10, -15), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.8),
                fontsize=8, color='#666')
    
    ax.set_xlabel('视频卡顿率 (%)', fontsize=12)
    ax.set_ylabel('完课率 (%)', fontsize=12)
#     ax.set_title('视频卡顿率 vs 完课率\n(负相关:卡顿越严重,完课率越低)', fontsize=13, fontweight='bold')
    
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=cat, alpha=0.7) for cat, c in cat_colors.items()]
    legend_elements.append(plt.Line2D([0], [0], linestyle='--', color='#E74C3C', label=f'回归线 (r={corr:.3f})'))
    ax.legend(handles=legend_elements, loc='lower left', fontsize=9)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout(pad=2.5)
    plt.savefig(os.path.join(OUTPUT_DIR, 'stuck_vs_completion.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"     ✓ 已保存: stuck_vs_completion.png")


def plot_study_duration_dist(df_logs):
    """图表4: 单次学习时长分布"""
    print("  📊 生成图表4: 单次学习时长分布...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    durations = df_logs['watch_duration']
    
    # 左图: 直方图+密度曲线
    ax1.hist(durations, bins=50, color=COLORS['primary'], alpha=0.7, edgecolor='white', density=True)
    ax1.axvline(durations.mean(), color=COLORS['secondary'], linestyle='--', linewidth=2, label=f'均值: {durations.mean():.1f}分')
    ax1.axvline(durations.median(), color=COLORS['accent'], linestyle='--', linewidth=2, label=f'中位数: {durations.median():.1f}分')
    
    ax1.set_xlabel('观看时长 (分钟)', fontsize=11)
    ax1.set_ylabel('概率密度', fontsize=11)
    ax1.set_title('单次学习时长分布', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # 右图: 箱线图(按事件类型)
    event_order = ['play', 'pause', 'complete', 'buffer', 'stuck', 'quit']
    event_data = [df_logs[df_logs['event_type'] == et]['watch_duration'].values for et in event_order if et in df_logs['event_type'].values]
    event_labels = [et for et in event_order if et in df_logs['event_type'].values]
    
    bp = ax2.boxplot(event_data, labels=event_labels, patch_artist=True, showfliers=False)
    for patch, color in zip(bp['boxes'], [COLORS['primary'], COLORS['accent'], COLORS['success'], 
                                          COLORS['purple'], COLORS['secondary'], COLORS['gray']]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_xlabel('事件类型', fontsize=11)
    ax2.set_ylabel('观看时长 (分钟)', fontsize=11)
    ax2.set_title('各事件类型的时长分布', fontsize=13, fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    plt.tight_layout(pad=2.5)
    plt.savefig(os.path.join(OUTPUT_DIR, 'study_duration_dist.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"     ✓ 已保存: study_duration_dist.png")


def plot_device_preference(df_logs, df_users):
    """图表5: 设备偏好分析"""
    print("  📊 生成图表5: 设备偏好分析...")
    
    df_merged = df_logs.merge(df_users[['user_id', 'device']], on='user_id', how='left')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图: 设备使用占比(饼图)
    device_counts = df_merged['device'].value_counts()
    device_colors = {'Android': '#2E86C1', 'iOS': '#8E44AD', 'PC': '#27AE60'}
    colors = [device_colors.get(d, '#7F8C8D') for d in device_counts.index]
    
    wedges, texts, autotexts = ax1.pie(device_counts.values, labels=device_counts.index,
                                        autopct='%1.1f%%', startangle=90, colors=colors,
                                        explode=[0.02]*len(device_counts), shadow=False)
    ax1.set_title('设备使用分布', fontsize=13, fontweight='bold')
    
    # 右图: 各设备完课率对比
    device_stats = []
    for device in ['Android', 'iOS', 'PC']:
        dev_logs = df_merged[df_merged['device'] == device]
        play_events = (dev_logs['event_type'] == 'play').sum()
        complete_events = (dev_logs['event_type'] == 'complete').sum()
        completion_rate = complete_events / (play_events + complete_events) * 100 if (play_events + complete_events) > 0 else 0
        device_stats.append({'device': device, 'rate': completion_rate})
    
    df_device = pd.DataFrame(device_stats)
    bar_colors = [device_colors.get(d, '#7F8C8D') for d in df_device['device']]
    
    bars = ax2.bar(df_device['device'], df_device['rate'], color=bar_colors, alpha=0.85,
                   edgecolor='white', linewidth=1)
    
    # 数值标注
    for bar, val in zip(bars, df_device['rate']):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold', color='#333')
    
    ax2.set_ylabel('完课率 (%)', fontsize=11)
    ax2.set_title('各设备完课率对比', fontsize=13, fontweight='bold')
    ax2.set_ylim(0, max(df_device['rate']) * 1.2)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    plt.tight_layout(pad=2.5)
    plt.savefig(os.path.join(OUTPUT_DIR, 'device_preference.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"     ✓ 已保存: device_preference.png")


def plot_weekly_trend(df_logs):
    """图表6: 周学习趋势"""
    print("  📊 生成图表6: 周学习趋势...")
    
    df_logs['date'] = df_logs['timestamp'].dt.date
    df_logs['year_week'] = df_logs['timestamp'].dt.to_period('W').astype(str)
    
    # 按周统计
    weekly = df_logs.groupby('year_week').agg({
        'log_id': 'count',
        'user_id': 'nunique',
        'watch_duration': 'sum'
    }).reset_index()
    weekly.columns = ['year_week', 'study_count', 'active_users', 'total_minutes']
    weekly['total_hours'] = weekly['total_minutes'] / 60
    
    # 取最近20周
    weekly = weekly.tail(20)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    # 上图: 学习记录数趋势
    ax1.plot(range(len(weekly)), weekly['study_count'], marker='o', color=COLORS['primary'], 
             linewidth=2, markersize=5, label='学习记录数')
    ax1.fill_between(range(len(weekly)), weekly['study_count'], alpha=0.2, color=COLORS['primary'])
    ax1.set_ylabel('学习记录数', fontsize=11)
    ax1.set_title('周学习趋势', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(True, alpha=0.3)
    
    # 下图: 活跃用户数 + 总学习时长(双Y轴)
    ax2_twin = ax2.twinx()
    
    bars = ax2.bar(range(len(weekly)), weekly['active_users'], color=COLORS['success'], 
                   alpha=0.6, label='活跃用户数')
    line = ax2_twin.plot(range(len(weekly)), weekly['total_hours'], color=COLORS['secondary'], 
                         marker='s', linewidth=2, markersize=4, label='总学习时长(小时)')
    
    ax2.set_xlabel('周次', fontsize=11)
    ax2.set_ylabel('活跃用户数', fontsize=11, color=COLORS['success'])
    ax2_twin.set_ylabel('总学习时长(小时)', fontsize=11, color=COLORS['secondary'])
    ax2.spines['top'].set_visible(False)
    ax2.grid(True, alpha=0.3)
    
    # X轴标签(简写)
    x_labels = [w[:7] + '...' if len(str(w)) > 10 else str(w) for w in weekly['year_week']]
    ax2.set_xticks(range(0, len(weekly), max(1, len(weekly)//8)))
    ax2.set_xticklabels([x_labels[i] for i in range(0, len(weekly), max(1, len(weekly)//8))], 
                        rotation=30, ha='right', fontsize=8)
    
    # 合并图例
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    plt.tight_layout(pad=2.5)
    plt.savefig(os.path.join(OUTPUT_DIR, 'weekly_trend.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"     ✓ 已保存: weekly_trend.png")


def main():
    """主函数:生成所有图表"""
    print("\n" + "=" * 50)
    print("🎨 可视化模块启动")
    print("=" * 50)
    
    ensure_output_dir()
    df_logs, df_users, df_courses = load_data()
    
    # 生成6张图表
    plot_hourly_distribution(df_logs)
    plot_completion_rate(df_logs, df_courses)
    plot_stuck_vs_completion(df_logs, df_courses)
    plot_study_duration_dist(df_logs)
    plot_device_preference(df_logs, df_users)
    plot_weekly_trend(df_logs)
    
    print("\n" + "=" * 50)
    print("所有图表生成完毕!")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 50)


if __name__ == '__main__':
    main()
