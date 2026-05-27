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
# ==================================================

# -*- coding: utf-8 -*-
"""可视化模块 - 用matplotlib模拟Power BI看板风格"""

import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import os

plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'output')
DB_PATH = os.path.join(DATA_DIR, 'warehouse.db')


def query(sql):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(sql, conn)
    conn.close()
    return df


def save_fig(fig, filename):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filepath = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ {filename} 已保存")


def draw_gmv_dashboard():
    print("  正在生成 GMV趋势看板...")
    df_daily = query("SELECT * FROM ads_gmv_daily ORDER BY dt")
    df_daily['dt'] = pd.to_datetime(df_daily['dt'])
    df_monthly = query("SELECT * FROM ads_gmv_monthly ORDER BY ym")
    df_monthly['month_date'] = pd.to_datetime(df_monthly['yr'].astype(str) + '-' + df_monthly['mth'].astype(str) + '-01')
    df_newold = query("SELECT * FROM dws_newold_user ORDER BY dt")
    df_newold['dt'] = pd.to_datetime(df_newold['dt'])

    fig = plt.figure(figsize=(20, 12))
    fig.suptitle('GMV 趋势分析看板', fontsize=18, fontweight='bold', y=0.98)
    fig.patch.set_facecolor('white')
    color_main, color_sec = '#4472C4', '#ED7D31'

    # 1. 日GMV趋势
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.fill_between(df_daily['dt'], df_daily['gmv'], alpha=0.3, color=color_main)
    ax1.plot(df_daily['dt'], df_daily['gmv'], color=color_main, linewidth=0.8)
    ax1.plot(df_daily['dt'], df_daily['gmv_7d_ma'], color=color_sec, linewidth=1.5, label='7日移动平均')
    ax1.set_title('日GMV趋势', fontweight='bold')
    ax1.set_ylabel('GMV（元）')
    ax1.legend(loc='upper left')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
    ax1.grid(True, alpha=0.3)

    # 2. 月GMV趋势
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.bar(df_monthly['month_date'], df_monthly['gmv'], color=color_main, alpha=0.8, width=20)
    ax2.set_title('月GMV趋势', fontweight='bold')
    ax2.set_ylabel('GMV（元）')
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
    ax2.grid(True, alpha=0.3, axis='y')
    max_idx = df_monthly['gmv'].idxmax()
    ax2.annotate(f"峰值\n{df_monthly.loc[max_idx, 'gmv']/1e4:.0f}万",
                xy=(df_monthly.loc[max_idx, 'month_date'], df_monthly.loc[max_idx, 'gmv']),
                xytext=(10, 30), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color='red'), fontsize=9, color='red', fontweight='bold')

    # 3. 月度同比环比
    ax3 = fig.add_subplot(2, 3, 3)
    df_m = df_monthly.dropna(subset=['mom_pct', 'yoy_pct'])
    x = np.arange(len(df_m))
    ax3.bar(x - 0.175, df_m['mom_pct'], 0.35, label='环比%', color=color_main)
    ax3.bar(x + 0.175, df_m['yoy_pct'], 0.35, label='同比%', color=color_sec)
    ax3.set_title('月度GMV增长率', fontweight='bold')
    ax3.set_ylabel('增长率（%）')
    ax3.set_xticks(x)
    ax3.set_xticklabels([str(ym)[4:6]+'月' for ym in df_m['ym']], fontsize=8)
    ax3.axhline(y=0, color='black', linewidth=0.5)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. 新老客GMV占比
    ax4 = fig.add_subplot(2, 3, 4)
    df_no = df_newold[df_newold['dt'] >= '2024-03-01']
    pivot = df_no.pivot_table(index='dt', columns='user_type', values='gmv', aggfunc='sum').fillna(0)
    if '新客' in pivot.columns and '老客' in pivot.columns:
        ax4.stackplot(pivot.index, pivot['新客'], pivot['老客'], labels=['新客', '老客'], colors=[color_sec, color_main], alpha=0.8)
    ax4.set_title('新老客GMV贡献（2024年3月）', fontweight='bold')
    ax4.set_ylabel('GMV（元）')
    ax4.legend(loc='upper left')
    ax4.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
    ax4.grid(True, alpha=0.3)

    # 5. 日订单数 & 客单价
    ax5 = fig.add_subplot(2, 3, 5)
    ax5_twin = ax5.twinx()
    ax5.bar(df_daily['dt'], df_daily['order_cnt'], color=color_main, alpha=0.5, label='订单数')
    ax5_twin.plot(df_daily['dt'], df_daily['avg_order_amount'], color=color_sec, linewidth=1.2, label='客单价')
    ax5.set_title('订单量与客单价', fontweight='bold')
    ax5.set_ylabel('订单数', color=color_main)
    ax5_twin.set_ylabel('客单价（元）', color=color_sec)
    ax5.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax5.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
    ax5.grid(True, alpha=0.3)
    ax5.legend(loc='upper left')
    ax5_twin.legend(loc='upper right')

    # 6. KPI卡片
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    kpi = query("SELECT * FROM ads_kpi_overview").iloc[0]
    kpis = [f"总GMV: {kpi['total_gmv']/1e4:.0f}万", f"总订单: {kpi['total_orders']:,} 单",
            f"支付用户: {kpi['total_paid_users']:,} 人", f"客单价: {kpi['avg_order_value']:.0f} 元",
            f"复购率: {kpi['repurchase_rate']}%", f"30日留存: {kpi['avg_d30_retention']}%"]
    for i, text in enumerate(kpis):
        ax6.text(0.1, 0.9 - i*0.15, text, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='#E7E6E6', alpha=0.8))

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, 'gmv_dashboard.png')


def draw_conversion_dashboard():
    print("  正在生成 转化漏斗看板...")
    df_overall = query("SELECT * FROM ads_funnel_overall").iloc[0]
    df_monthly = query("SELECT * FROM ads_funnel_monthly ORDER BY ym")

    fig = plt.figure(figsize=(20, 12))
    fig.suptitle('订单转化漏斗分析看板', fontsize=18, fontweight='bold', y=0.98)
    fig.patch.set_facecolor('white')
    colors_funnel = ['#4472C4', '#5B9BD5', '#ED7D31', '#A5A5A5', '#70AD47']

    # 1. 转化漏斗图
    ax1 = fig.add_subplot(2, 3, 1)
    funnel_labels = ['总访客(UV)', '点击商品', '加入购物车', '下单支付', '完成交易']
    funnel_values = [df_overall['total_uv'], df_overall['total_click_uv'], df_overall['total_cart_uv'],
                     df_overall['total_order_uv'], df_overall['total_order_uv'] * 0.85]
    funnel_widths = [v / max(funnel_values) * 0.9 for v in funnel_values]
    y_pos = np.arange(len(funnel_labels))
    for i, (w, v) in enumerate(zip(funnel_widths, funnel_values)):
        ax1.barh(y_pos[i], w, left=(1-w)/2, height=0.6, color=colors_funnel[i], alpha=0.8, edgecolor='white')
        ax1.text(0.5, y_pos[i], f'{v:,.0f}', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(funnel_labels, fontsize=9)
    ax1.set_xlim(0, 1)
    ax1.set_title('转化漏斗', fontweight='bold')
    ax1.axis('off')

    # 2. 各环节转化率
    ax2 = fig.add_subplot(2, 3, 2)
    rates = [df_overall['uv_to_click_rate'], df_overall['click_to_cart_rate'],
             df_overall['cart_to_order_rate'], df_overall['overall_conversion_rate']]
    bars = ax2.bar(['UV->点击', '点击->加购', '加购->下单', 'UV->下单'], rates, color=colors_funnel[:4], alpha=0.8)
    ax2.set_title('各环节转化率（%）', fontweight='bold')
    ax2.set_ylabel('转化率（%）')
    for bar, rate in zip(bars, rates):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.2, f'{rate:.1f}%', ha='center', fontweight='bold', fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')

    # 3. 月度转化率趋势
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(df_monthly['ym'], df_monthly['uv_to_click_rate'], marker='o', label='UV->点击', color=colors_funnel[0])
    ax3.plot(df_monthly['ym'], df_monthly['click_to_cart_rate'], marker='s', label='点击->加购', color=colors_funnel[1])
    ax3.plot(df_monthly['ym'], df_monthly['cart_to_order_rate'], marker='^', label='加购->下单', color=colors_funnel[2])
    ax3.plot(df_monthly['ym'], df_monthly['overall_conversion_rate'], marker='D', label='总转化率', color=colors_funnel[4], linewidth=2)
    ax3.set_title('月度转化率趋势', fontweight='bold')
    ax3.set_ylabel('转化率（%）')
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)

    # 4. UV、转化率、客单价
    ax4 = fig.add_subplot(2, 3, 4)
    ax4_twin1, ax4_twin2 = ax4.twinx(), ax4.twinx()
    ax4_twin2.spines['right'].set_position(('outward', 60))
    l1 = ax4.plot(df_monthly['ym'], df_monthly['uv'], color='#4472C4', marker='o', label='UV')
    l2 = ax4_twin1.plot(df_monthly['ym'], df_monthly['overall_conversion_rate'], color='#ED7D31', marker='s', label='转化率%')
    l3 = ax4_twin2.plot(df_monthly['ym'], df_monthly['avg_order_value'], color='#70AD47', marker='^', label='客单价')
    ax4.set_title('GMV三因子分解', fontweight='bold')
    ax4.set_xlabel('月份')
    ax4.set_ylabel('UV', color='#4472C4')
    ax4_twin1.set_ylabel('转化率%', color='#ED7D31')
    ax4_twin2.set_ylabel('客单价（元）', color='#70AD47')
    ax4.grid(True, alpha=0.3)
    ax4.legend(l1+l2+l3, [l.get_label() for l in (l1+l2+l3)], loc='upper left')

    # 5. GMV公式
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.axis('off')
    lines = ['GMV拆解公式：', '', f'总UV: {df_overall["total_uv"]:,.0f}',
             f'x 总转化率: {df_overall["overall_conversion_rate"]:.2f}%',
             f'x 客单价: {df_overall["avg_order_value"]:.0f}元',
             f'_________________________',
             f'= GMV: {df_overall["total_gmv"]/1e4:.0f}万元', '',
             f'UV价值: {df_overall["uv_value"]:.4f}元']
    ax5.text(0.1, 0.5, '\n'.join(lines), fontsize=14, fontweight='bold', family='monospace',
            bbox=dict(boxstyle='round', facecolor='#E7E6E6', alpha=0.8), verticalalignment='center')

    # 6. 支付方式饼图
    ax6 = fig.add_subplot(2, 3, 6)
    df_payment = query("SELECT pay_method, SUM(pay_amount) AS gmv FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY pay_method ORDER BY gmv DESC")
    wedges, texts, autotexts = ax6.pie(df_payment['gmv'], labels=df_payment['pay_method'], autopct='%1.1f%%', startangle=90)
    ax6.set_title('支付方式GMV占比', fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, 'conversion_dashboard.png')


def draw_user_active_dashboard():
    print("  正在生成 用户活跃看板...")
    df_dau = query("SELECT * FROM ads_dau ORDER BY dt")
    df_dau['dt'] = pd.to_datetime(df_dau['dt'])
    df_retention = query("SELECT * FROM ads_retention_avg ORDER BY cohort_date")
    df_retention['cohort_date'] = pd.to_datetime(df_retention['cohort_date'])
    df_segment = query("SELECT * FROM ads_user_segment")
    df_rfm = query("SELECT * FROM ads_rfm_dashboard ORDER BY user_cnt DESC")

    fig = plt.figure(figsize=(20, 12))
    fig.suptitle('用户活跃分析看板', fontsize=18, fontweight='bold', y=0.98)
    fig.patch.set_facecolor('white')
    colors = ['#4472C4', '#5B9BD5', '#ED7D31', '#A5A5A5', '#70AD47', '#264478']

    # 1. DAU趋势
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.fill_between(df_dau['dt'], df_dau['dau'], alpha=0.3, color='#4472C4')
    ax1.plot(df_dau['dt'], df_dau['dau'], color='#4472C4', linewidth=0.8, label='DAU')
    ax1.plot(df_dau['dt'], df_dau['wau_7d'], color='#ED7D31', linewidth=1.2, label='WAU(7日)')
    ax1.set_title('DAU/WAU趋势', fontweight='bold')
    ax1.set_ylabel('活跃用户数')
    ax1.legend(loc='upper left')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
    ax1.grid(True, alpha=0.3)

    # 2. 留存曲线
    ax2 = fig.add_subplot(2, 3, 2)
    df_r = df_retention.dropna()
    rp = {'次日': df_r['d1_rate'].mean(), '3日': df_r['d3_rate'].mean(),
          '7日': df_r['d7_rate'].mean(), '14日': df_r['d14_rate'].mean(), '30日': df_r['d30_rate'].mean()}
    ax2.plot(list(rp.keys()), list(rp.values()), marker='o', linewidth=2.5, markersize=10, color='#4472C4')
    ax2.fill_between(range(len(rp)), list(rp.values()), alpha=0.2, color='#4472C4')
    for i, (k, v) in enumerate(rp.items()):
        ax2.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=10)
    ax2.set_title('用户留存曲线', fontweight='bold')
    ax2.set_ylabel('留存率（%）')
    ax2.set_ylim(0, max(rp.values()) * 1.2)
    ax2.grid(True, alpha=0.3)

    # 3. 活跃度分布
    ax3 = fig.add_subplot(2, 3, 3)
    bars = ax3.bar(df_segment['active_level'], df_segment['user_cnt'], color=colors[:len(df_segment)], alpha=0.8)
    ax3.set_title('用户活跃度分布', fontweight='bold')
    ax3.set_ylabel('用户数')
    for bar, pct in zip(bars, df_segment['user_pct']):
        ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(df_segment['user_cnt'])*0.01, f'{pct:.1f}%', ha='center', fontweight='bold', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. RFM饼图
    ax4 = fig.add_subplot(2, 3, 4)
    wedges, texts, autotexts = ax4.pie(df_rfm['user_cnt'], labels=df_rfm['rfm_segment'], autopct='%1.1f%%', startangle=90, colors=colors[:len(df_rfm)])
    ax4.set_title('RFM用户价值分布', fontweight='bold')

    # 5. 新老客趋势
    ax5 = fig.add_subplot(2, 3, 5)
    df_newold = query("SELECT * FROM dws_newold_user WHERE dt >= '2024-01-01' ORDER BY dt")
    df_newold['dt'] = pd.to_datetime(df_newold['dt'])
    pivot = df_newold.pivot_table(index='dt', columns='user_type', values='user_cnt', aggfunc='sum').fillna(0)
    total_by_day = pivot.sum(axis=1)
    if '新客' in pivot.columns:
        new_pct = pivot['新客'] / total_by_day * 100
        ax5.fill_between(pivot.index, 0, new_pct, alpha=0.7, label='新客%', color='#ED7D31')
        ax5.fill_between(pivot.index, new_pct, 100, alpha=0.7, label='老客%', color='#4472C4')
    ax5.set_title('新老客占比趋势', fontweight='bold')
    ax5.set_ylabel('占比（%）')
    ax5.set_ylim(0, 100)
    ax5.legend(loc='upper right')
    ax5.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax5.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
    ax5.grid(True, alpha=0.3)

    # 6. KPI卡片
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    kpi = query("SELECT * FROM ads_kpi_overview").iloc[0]
    kpis = [f"注册用户: {kpi['total_reg_users']:,} 人", f"最新DAU: {kpi['latest_dau']:,} 人",
            f"30日留存: {kpi['avg_d30_retention']:.1f}%", f"7日留存: {kpi['avg_d7_retention']:.1f}%",
            f"次日留存: {kpi['avg_d1_retention']:.1f}%", f"复购率: {kpi['repurchase_rate']:.1f}%"]
    for i, text in enumerate(kpis):
        ax6.text(0.1, 0.9 - i*0.15, text, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='#E7E6E6', alpha=0.8))

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, 'user_active_dashboard.png')


def run_visualization():
    print("\n" + "=" * 60)
    print("【可视化看板生成】模拟Power BI风格图表")
    print("=" * 60)
    draw_gmv_dashboard()
    draw_conversion_dashboard()
    draw_user_active_dashboard()
    print(f"\n  看板图片已保存到: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    run_visualization()
