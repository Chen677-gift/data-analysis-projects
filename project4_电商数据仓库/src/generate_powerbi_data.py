# -*- coding: utf-8 -*-
"""
从源数据直接生成Power BI所需的CSV文件
不经过SQLite，避免数据库损坏问题
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
POWERBI_DIR = os.path.join(DATA_DIR, 'powerbi')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

os.makedirs(POWERBI_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("  生成Power BI数据文件（直接从源数据计算）")
print("=" * 60)

# 加载源数据
print("\n[1/6] 加载源数据...")
orders = pd.read_csv(os.path.join(DATA_DIR, 'ods_orders.csv'))
users = pd.read_csv(os.path.join(DATA_DIR, 'ods_users.csv'))
behavior = pd.read_csv(os.path.join(DATA_DIR, 'ods_user_behavior.csv'))
items = pd.read_csv(os.path.join(DATA_DIR, 'ods_order_items.csv'))

orders['order_date'] = pd.to_datetime(orders['order_date'])
behavior['event_date'] = pd.to_datetime(behavior['event_date'])
users['register_date'] = pd.to_datetime(users['register_date'])

print(f"  订单: {len(orders):,} 条")
print(f"  用户: {len(users):,} 条")
print(f"  行为: {len(behavior):,} 条")

# ===== 1. GMV趋势数据 pb_gmv_trend.csv =====
print("\n[2/6] 生成 GMV趋势数据...")
daily = orders.groupby('order_date').agg(
    gmv=('pay_amount', 'sum'),
    order_cnt=('order_id', 'nunique'),
    paid_user_cnt=('user_id', 'nunique'),
    avg_order_amount=('pay_amount', 'mean')
).reset_index()
daily['gmv_last_day'] = daily['gmv'].shift(1)
daily['gmv_mom_pct'] = ((daily['gmv'] - daily['gmv_last_day']) / daily['gmv_last_day']).round(4)
daily['gmv_7d_ma'] = daily['gmv'].rolling(7, min_periods=1).mean().round(2)
daily['yr'] = daily['order_date'].dt.year
daily['mth'] = daily['order_date'].dt.month
daily['wk'] = daily['order_date'].dt.isocalendar().week
daily['weekday'] = daily['order_date'].dt.weekday + 1
daily.columns = ['日期', 'GMV', '订单量', '支付人数', '客单价', '昨日GMV', 'GMV环比', '7日移动平均', '年', '月', '周', '星期']
daily.to_csv(os.path.join(POWERBI_DIR, 'pb_gmv_trend.csv'), index=False, encoding='utf-8-sig')
print(f"  ✓ pb_gmv_trend.csv: {len(daily)} 行")

# ===== 2. 每日漏斗数据 pb_funnel_daily.csv =====
print("\n[3/6] 生成 漏斗数据...")
# 每日各行为UV
behavior['event_date'] = pd.to_datetime(behavior['event_date'])
event_daily = behavior.groupby(['event_date', 'event_type'])['user_id'].nunique().unstack(fill_value=0).reset_index()

# 确保列存在（实际event_type为: page_view, search, click, add_cart, order）
all_events = ['page_view', 'search', 'click', 'add_cart', 'order']
for col in all_events:
    if col not in event_daily.columns:
        event_daily[col] = 0
event_daily = event_daily.fillna(0)

# 重命名
event_daily = event_daily.rename(columns={
    'event_date': '日期',
    'page_view': '浏览人数',
    'search': '搜索人数',
    'click': '点击人数',
    'add_cart': '加购人数',
    'order': '下单人数'
})
event_daily = event_daily[['日期', '浏览人数', '搜索人数', '点击人数', '加购人数', '下单人数']].copy()

# 计算转化率
event_daily['UV→点击%'] = (event_daily['点击人数'] / event_daily['浏览人数'] * 100).round(2)
event_daily['点击→加购%'] = (event_daily['加购人数'] / event_daily['点击人数'] * 100).round(2)
event_daily['加购→下单%'] = (event_daily['下单人数'] / event_daily['加购人数'] * 100).round(2)
event_daily['总转化率%'] = (event_daily['下单人数'] / event_daily['浏览人数'] * 100).round(2)

# 每日GMV和客单价
daily_gmv = orders.groupby(orders['order_date'].dt.date).agg(
    gmv=('pay_amount', 'sum'),
    order_cnt=('order_id', 'nunique')
).reset_index()
daily_gmv['order_date'] = pd.to_datetime(daily_gmv['order_date'])
event_daily['日期'] = pd.to_datetime(event_daily['日期'])
event_daily = event_daily.merge(daily_gmv, left_on='日期', right_on='order_date', how='left')
event_daily = event_daily.rename(columns={'gmv': '成交额', 'order_cnt': '订单数'})
event_daily['客单价'] = (event_daily['成交额'] / event_daily['订单数']).round(2)
event_daily = event_daily.drop(columns=['order_date'])
event_daily.to_csv(os.path.join(POWERBI_DIR, 'pb_funnel_daily.csv'), index=False, encoding='utf-8-sig')
print(f"  ✓ pb_funnel_daily.csv: {len(event_daily)} 行 (每日漏斗，含日期)")

# 静态漏斗 - 取最新一天数据
latest_day = behavior['event_date'].max()
latest_behavior = behavior[behavior['event_date'] == latest_day]
latest_orders = orders[orders['order_date'].dt.date == latest_day.date()]

browse_uv = int(latest_behavior[latest_behavior['event_type'] == 'page_view']['user_id'].nunique()) if 'page_view' in latest_behavior['event_type'].values else int(latest_behavior['user_id'].nunique())
search_uv = int(latest_behavior[latest_behavior['event_type'] == 'search']['user_id'].nunique()) if 'search' in latest_behavior['event_type'].values else 0
click_uv = int(latest_behavior[latest_behavior['event_type'] == 'click']['user_id'].nunique()) if 'click' in latest_behavior['event_type'].values else 0
cart_uv = int(latest_behavior[latest_behavior['event_type'] == 'add_cart']['user_id'].nunique()) if 'add_cart' in latest_behavior['event_type'].values else 0
order_uv = int(latest_behavior[latest_behavior['event_type'] == 'order']['user_id'].nunique()) if 'order' in latest_behavior['event_type'].values else 0
pay_uv = int(latest_orders['user_id'].nunique()) if len(latest_orders) > 0 else 0

funnel_static = pd.DataFrame({
    '漏斗环节': ['浏览商品', '搜索商品', '点击详情', '加入购物车', '生成订单', '完成支付'],
    '用户数': [browse_uv, search_uv, click_uv, cart_uv, order_uv, pay_uv],
    '整体转化率': [100.0, round(search_uv/browse_uv*100, 2) if browse_uv>0 else 0, round(click_uv/browse_uv*100, 2) if browse_uv>0 else 0,
                 round(cart_uv/browse_uv*100, 2) if browse_uv>0 else 0, round(order_uv/browse_uv*100, 2) if browse_uv>0 else 0, round(pay_uv/browse_uv*100, 2) if browse_uv>0 else 0],
    '环节转化率': [100.0, round(search_uv/browse_uv*100, 2) if browse_uv>0 else 0, round(click_uv/search_uv*100, 2) if search_uv>0 else 0,
                 round(cart_uv/click_uv*100, 2) if click_uv>0 else 0, round(order_uv/cart_uv*100, 2) if cart_uv>0 else 0, round(pay_uv/order_uv*100, 2) if order_uv>0 else 0]
})
funnel_static.to_csv(os.path.join(POWERBI_DIR, 'pb_conversion_funnel.csv'), index=False, encoding='utf-8-sig')
print(f"  ✓ pb_conversion_funnel.csv: {len(funnel_static)} 行 (静态漏斗，{latest_day.date()}数据)")

# ===== 3. 用户活跃数据 pb_user_active.csv =====
print("\n[4/6] 生成 用户活跃数据...")
dau = behavior.groupby('event_date')['user_id'].nunique().reset_index()
dau.columns = ['日期', 'DAU']
# WAU (7日滚动窗口取最大值)
dau['WAU'] = dau['DAU'].rolling(7, min_periods=1).max().astype(int)
# MAU (30日滚动窗口取最大值)
dau['MAU'] = dau['DAU'].rolling(30, min_periods=1).max().astype(int)
# 会话数
session_daily = behavior.groupby('event_date')['session_id'].nunique().reset_index()
session_daily.columns = ['日期', '会话数']
dau = dau.merge(session_daily, on='日期', how='left')
dau.to_csv(os.path.join(POWERBI_DIR, 'pb_user_active.csv'), index=False, encoding='utf-8-sig')
print(f"  ✓ pb_user_active.csv: {len(dau)} 行 (含DAU/WAU/MAU)")

# ===== 4. 留存热力图数据 pb_retention_cohort.csv =====
print("\n[5/6] 生成 留存热力图数据...")
users['cohort_week'] = users['register_date'].dt.to_period('W').astype(str)

# 用户活跃日期集合
user_activity = behavior.groupby('user_id')['event_date'].apply(set).reset_index()
user_activity.columns = ['user_id', 'active_dates']
merged = users[['user_id', 'register_date', 'cohort_week']].merge(user_activity, on='user_id', how='inner')

retention_rows = []
for cohort, group in merged.groupby('cohort_week'):
    total = len(group)
    if total < 10:
        continue
    row = {'注册周(Cohort)': str(cohort)}
    try:
        cohort_start = pd.Period(cohort).start_time
    except:
        continue
    active_sets = group['active_dates'].values
    for day in [1, 3, 7, 14, 30]:
        target_end = cohort_start + timedelta(days=day)
        retained = sum(1 for dates in active_sets if any(cohort_start <= d <= target_end for d in dates))
        row[f'D{day}留存率'] = round(retained / total * 100, 2)
    row['cohort人数'] = total
    retention_rows.append(row)

retention_df = pd.DataFrame(retention_rows)
if len(retention_df) > 0:
    retention_df = retention_df.tail(12)  # 取最近12个cohort
    retention_df.to_csv(os.path.join(POWERBI_DIR, 'pb_retention_cohort.csv'), index=False, encoding='utf-8-sig')
    print(f"  ✓ pb_retention_cohort.csv: {len(retention_df)} 行 (留存热力图)")
else:
    print("  ! 留存数据不足")

# ===== 5. GMV拆解数据 pb_gmv_decomposition.csv =====
print("\n[6/6] 生成 GMV拆解数据...")
dec = daily[['日期', 'GMV', '订单量', '支付人数', '客单价']].copy()
dec['日期'] = pd.to_datetime(dec['日期'])
dec = dec.merge(dau[['日期', 'DAU']].rename(columns={'DAU': '流量(UV)'}), on='日期', how='left')
dec['支付转化率%'] = (dec['支付人数'] / dec['流量(UV)'] * 100).round(2)
dec = dec[['日期', '流量(UV)', '支付转化率%', '客单价', 'GMV']]
dec.to_csv(os.path.join(POWERBI_DIR, 'pb_gmv_decomposition.csv'), index=False, encoding='utf-8-sig')
print(f"  ✓ pb_gmv_decomposition.csv: {len(dec)} 行")

# ===== 6. 用户价值分层数据 pb_user_value.csv =====
print("\n[7/6] 生成 用户价值数据...")
user_stats = orders.groupby('user_id').agg(
    frequency=('order_id', 'nunique'),
    monetary=('pay_amount', 'sum'),
    last_order=('order_date', 'max')
).reset_index()
max_date = orders['order_date'].max()
user_stats['recency'] = (max_date - user_stats['last_order']).dt.days
user_stats = user_stats.merge(users[['user_id', 'register_date']], on='user_id', how='left')
user_stats['tenure_days'] = (max_date - user_stats['register_date']).dt.days

# RFM分层
user_stats['r_score'] = pd.qcut(user_stats['recency'], 5, labels=[5,4,3,2,1]).astype(int)
user_stats['f_score'] = pd.qcut(user_stats['frequency'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)
user_stats['m_score'] = pd.qcut(user_stats['monetary'], 5, labels=[1,2,3,4,5]).astype(int)
user_stats['rfm_total'] = user_stats['r_score'] + user_stats['f_score'] + user_stats['m_score']

bins = [0, 6, 9, 12, 15]
labels = ['低价值', '中低价值', '中高价值', '高价值']
user_stats['价值分层'] = pd.cut(user_stats['rfm_total'], bins=bins, labels=labels)

segment_summary = user_stats.groupby('价值分层').agg(
    人数=('user_id', 'nunique'),
    平均消费=('monetary', 'mean'),
    平均订单=('frequency', 'mean'),
    平均活跃天数=('tenure_days', 'mean')
).reset_index()
segment_summary['占比'] = (segment_summary['人数'] / segment_summary['人数'].sum() * 100).round(1)
segment_summary = segment_summary.sort_values('人数', ascending=False)
segment_summary.to_csv(os.path.join(POWERBI_DIR, 'pb_user_value.csv'), index=False, encoding='utf-8-sig')
print(f"  ✓ pb_user_value.csv: {len(segment_summary)} 行")

# ===== 重新生成3张可视化看板 =====
print("\n[8/6] 重新生成可视化图表...")
import matplotlib
import matplotlib.font_manager as fm
fm._load_fontmanager(try_read_cache=False)
matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def save_fig(fig, filename):
    filepath = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ {filename}")

plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
color_main, color_sec = '#4472C4', '#ED7D31'

# GMV看板
fig = plt.figure(figsize=(20, 12))
fig.suptitle('GMV 趋势分析看板', fontsize=18, fontweight='bold', y=0.98)
fig.patch.set_facecolor('white')
dau['日期'] = pd.to_datetime(dau['日期'])
daily['日期'] = pd.to_datetime(daily['日期'])

ax1 = fig.add_subplot(2, 3, 1)
ax1.fill_between(daily['日期'], daily['GMV'], alpha=0.3, color=color_main)
ax1.plot(daily['日期'], daily['GMV'], color=color_main, linewidth=0.8)
ax1.plot(daily['日期'], daily['7日移动平均'], color=color_sec, linewidth=1.5, label='7日移动平均')
ax1.set_title('日GMV趋势', fontweight='bold')
ax1.legend(loc='upper left')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
ax1.grid(True, alpha=0.3)

# 月GMV
monthly = orders.groupby([orders['order_date'].dt.year.rename('yr'), orders['order_date'].dt.month.rename('mth')]).agg(
    gmv=('pay_amount', 'sum'),
    order_cnt=('order_id', 'nunique')
).reset_index()
monthly['month_date'] = pd.to_datetime(monthly['yr'].astype(str) + '-' + monthly['mth'].astype(str) + '-01')

ax2 = fig.add_subplot(2, 3, 2)
ax2.bar(monthly['month_date'], monthly['gmv'], color=color_main, alpha=0.8, width=20)
ax2.set_title('月GMV趋势', fontweight='bold')
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
ax2.grid(True, alpha=0.3, axis='y')

# 支付方式
ax3 = fig.add_subplot(2, 3, 3)
pay_method = orders.groupby('pay_method')['pay_amount'].sum().sort_values(ascending=False)
ax3.pie(pay_method.values, labels=pay_method.index, autopct='%1.1f%%', startangle=90)
ax3.set_title('支付方式GMV占比', fontweight='bold')

# 省份排行
ax4 = fig.add_subplot(2, 3, 4)
province = orders.groupby('province')['pay_amount'].sum().sort_values(ascending=True).tail(8)
ax4.barh(range(len(province)), province.values, color=color_main, alpha=0.8)
ax4.set_yticks(range(len(province)))
ax4.set_yticklabels(province.index, fontsize=9)
ax4.set_title('省份GMV TOP8', fontweight='bold')
ax4.grid(True, alpha=0.3, axis='x')

# 新老客
ax5 = fig.add_subplot(2, 3, 5)
# 判断新老客: 注册日期最早的30%为新客
user_first_order = orders.groupby('user_id')['order_date'].min().reset_index()
user_first_order = user_first_order.merge(users[['user_id', 'register_date']], on='user_id', how='left')
user_first_order['days_to_first'] = (user_first_order['order_date'] - user_first_order['register_date']).dt.days
orders['is_new'] = orders['user_id'].isin(user_first_order[user_first_order['days_to_first'] <= 7]['user_id'])
newold = orders.groupby('is_new')['pay_amount'].sum()
labels_newold = ['老客', '新客']
ax5.pie(newold.values, labels=labels_newold, autopct='%1.1f%%', startangle=90, colors=[color_main, color_sec])
ax5.set_title('新老客GMV占比', fontweight='bold')

# 设备
ax6 = fig.add_subplot(2, 3, 6)
device = orders.groupby('device_type')['pay_amount'].sum().sort_values(ascending=False).head(5)
ax6.bar(range(len(device)), device.values, color=color_main, alpha=0.8)
ax6.set_xticks(range(len(device)))
ax6.set_xticklabels(device.index, fontsize=9)
ax6.set_title('设备类型GMV', fontweight='bold')
ax6.grid(True, alpha=0.3, axis='y')

plt.tight_layout(rect=[0, 0, 1, 0.95])
save_fig(fig, 'gmv_dashboard.png')

# 转化看板
fig = plt.figure(figsize=(20, 12))
fig.suptitle('转化漏斗分析看板', fontsize=18, fontweight='bold', y=0.98)
fig.patch.set_facecolor('white')
colors_funnel = ['#4472C4', '#5B9BD5', '#ED7D31', '#A5A5A5', '#70AD47']

ax1 = fig.add_subplot(2, 3, 1)
funnel_v = funnel_static['用户数'].values[:5]
funnel_l = funnel_static['漏斗环节'].values[:5]
fw = [v / max(funnel_v) * 0.9 for v in funnel_v]
for i, (w, v, l) in enumerate(zip(fw, funnel_v, funnel_l)):
    ax1.barh(len(funnel_v)-1-i, w, left=(1-w)/2, height=0.6, color=colors_funnel[i], alpha=0.8, edgecolor='white')
    ax1.text(0.5, len(funnel_v)-1-i, f'{v:,.0f}', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
ax1.set_yticks(range(len(funnel_v)))
ax1.set_yticklabels(list(reversed(funnel_l)), fontsize=9)
ax1.set_title('转化漏斗', fontweight='bold')
ax1.axis('off')

ax2 = fig.add_subplot(2, 3, 2)
step_rates = funnel_static['环节转化率'].values[1:5]
step_labels = ['搜索→点击', '点击→加购', '加购→下单', '下单→支付']
for i in range(len(step_rates)):
    ax2.bar(i, step_rates[i], color=colors_funnel[i], alpha=0.8)
    ax2.text(i, step_rates[i] + 2, f'{step_rates[i]:.1f}%', ha='center', fontweight='bold', fontsize=11)
ax2.set_xticks(range(len(step_labels)))
ax2.set_xticklabels(step_labels, fontsize=9)
ax2.set_title('各环节转化率（%）', fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')

ax3 = fig.add_subplot(2, 3, 3)
monthly_funnel = behavior.groupby([behavior['event_date'].dt.to_period('M')])['event_type'].value_counts().unstack(fill_value=0)
monthly_funnel.index = monthly_funnel.index.astype(str)
if 'page_view' in monthly_funnel.columns and 'click' in monthly_funnel.columns and 'add_cart' in monthly_funnel.columns:
    monthly_funnel['uv_click'] = (monthly_funnel['click'] / monthly_funnel['page_view'] * 100).round(2)
    if 'search' in monthly_funnel.columns:
        monthly_funnel['search_click'] = (monthly_funnel['click'] / monthly_funnel['search'] * 100).round(2)
    monthly_funnel['click_cart'] = (monthly_funnel['add_cart'] / monthly_funnel['click'] * 100).round(2)
    ax3.plot(monthly_funnel.index, monthly_funnel['uv_click'], marker='o', label='浏览→点击', color=colors_funnel[0])
    if 'search_click' in monthly_funnel.columns:
        ax3.plot(monthly_funnel.index, monthly_funnel['search_click'], marker='s', label='搜索→点击', color=colors_funnel[1])
    ax3.plot(monthly_funnel.index, monthly_funnel['click_cart'], marker='^', label='点击→加购', color=colors_funnel[2])
    ax3.set_title('月度转化率趋势', fontweight='bold')
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, fontsize=8)

ax4 = fig.add_subplot(2, 3, 4)
total_uv = funnel_static.iloc[0]['用户数']
total_rate = funnel_static.iloc[-1]['整体转化率']
avg_order = int(orders['pay_amount'].mean())
total_gmv = int(orders['pay_amount'].sum())
ax4.text(0.1, 0.5, f"GMV拆解公式：\n\n总UV: {total_uv:,}\nx 总转化率: {total_rate:.2f}%\nx 客单价: {avg_order}元\n_________________________\n= GMV: {total_gmv/1e4:.1f}万元\n\nUV价值: {total_gmv/total_uv:.4f}元",
         fontsize=14, fontweight='bold', family='monospace',
         bbox=dict(boxstyle='round', facecolor='#E7E6E6', alpha=0.8), verticalalignment='center', transform=ax4.transAxes)
ax4.set_xlim(0, 1)
ax4.set_ylim(0, 1)
ax4.axis('off')
ax4.set_title('GMV拆解公式', fontweight='bold')

ax5 = fig.add_subplot(2, 3, 5)
pay = orders.groupby('pay_method')['pay_amount'].sum().sort_values(ascending=False)
ax5.pie(pay.values, labels=pay.index, autopct='%1.1f%%', startangle=90)
ax5.set_title('支付方式GMV占比', fontweight='bold')

ax6 = fig.add_subplot(2, 3, 6)
dev = orders.groupby('device_type')['pay_amount'].sum().sort_values(ascending=False)
ax6.pie(dev.values, labels=dev.index, autopct='%1.1f%%', startangle=90)
ax6.set_title('设备类型GMV占比', fontweight='bold')

plt.tight_layout(rect=[0, 0, 1, 0.95])
save_fig(fig, 'conversion_dashboard.png')

# 用户活跃看板
fig = plt.figure(figsize=(20, 12))
fig.suptitle('用户活跃分析看板', fontsize=18, fontweight='bold', y=0.98)
fig.patch.set_facecolor('white')

ax1 = fig.add_subplot(2, 3, 1)
ax1.fill_between(dau['日期'], dau['DAU'], alpha=0.3, color='#4472C4')
ax1.plot(dau['日期'], dau['DAU'], color='#4472C4', linewidth=0.8, label='DAU')
ax1.plot(dau['日期'], dau['WAU'], color='#ED7D31', linewidth=1.5, label='WAU')
ax1.plot(dau['日期'], dau['MAU'], color='#70AD47', linewidth=1.5, label='MAU')
ax1.set_title('DAU/WAU/MAU趋势', fontweight='bold')
ax1.legend(loc='upper left')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
ax1.grid(True, alpha=0.3)

ax2 = fig.add_subplot(2, 3, 2)
if len(retention_df) > 0:
    rp_cols = [c for c in retention_df.columns if '留存率' in c]
    rp_means = {c.replace('留存率', ''): retention_df[c].mean() for c in rp_cols}
    days_order = sorted(rp_means.keys(), key=lambda x: int(x.replace('D', '')))
    vals = [rp_means[d] for d in days_order]
    ax2.plot(days_order, vals, marker='o', linewidth=2.5, markersize=10, color='#4472C4')
    for i, (k, v) in enumerate(zip(days_order, vals)):
        ax2.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=10)
    ax2.set_title('用户留存曲线', fontweight='bold')
    ax2.set_ylabel('留存率（%）')
    ax2.grid(True, alpha=0.3)

ax3 = fig.add_subplot(2, 3, 3)
orders_per_user = orders.groupby('user_id')['order_id'].nunique()
active_level = pd.cut(orders_per_user, bins=[0, 1, 3, 5, 10, 999], labels=['1单', '2-3单', '4-5单', '6-10单', '10单+'])
active_dist = active_level.value_counts()
ax3.bar(active_dist.index.astype(str), active_dist.values, color=['#4472C4', '#5B9BD5', '#ED7D31', '#A5A5A5', '#70AD47'][:len(active_dist)], alpha=0.8)
ax3.set_title('用户购买频次分布', fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')

ax4 = fig.add_subplot(2, 3, 4)
seg = segment_summary.set_index('价值分层')['人数']
ax4.pie(seg.values, labels=seg.index, autopct='%1.1f%%', startangle=90, colors=['#A5A5A5', '#ED7D31', '#5B9BD5', '#4472C4'][:len(seg)])
ax4.set_title('RFM用户价值分布', fontweight='bold')

ax5 = fig.add_subplot(2, 3, 5)
province_users = users['province'].value_counts().head(8)
ax5.barh(range(len(province_users)), province_users.values, color='#4472C4', alpha=0.8)
ax5.set_yticks(range(len(province_users)))
ax5.set_yticklabels(province_users.index, fontsize=9)
ax5.invert_yaxis()
ax5.set_title('省份用户分布 TOP8', fontweight='bold')
ax5.grid(True, alpha=0.3, axis='x')

ax6 = fig.add_subplot(2, 3, 6)
ax6.axis('off')
total_reg = len(users)
total_gmv_all = orders['pay_amount'].sum()
avg_d30 = retention_df['D30留存率'].mean() if len(retention_df) > 0 and 'D30留存率' in retention_df.columns else 0
avg_d7 = retention_df['D7留存率'].mean() if len(retention_df) > 0 and 'D7留存率' in retention_df.columns else 0
avg_d1 = retention_df['D1留存率'].mean() if len(retention_df) > 0 and 'D1留存率' in retention_df.columns else 0
repurchase = (orders_per_user > 1).mean() * 100
kpis = [f"注册用户: {total_reg:,} 人", f"总GMV: {total_gmv_all/1e4:.1f}万",
        f"30日留存: {avg_d30:.1f}%", f"7日留存: {avg_d7:.1f}%",
        f"次日留存: {avg_d1:.1f}%", f"复购率: {repurchase:.1f}%"]
for i, text in enumerate(kpis):
    ax6.text(0.1, 0.9 - i*0.15, text, fontsize=14, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#E7E6E6', alpha=0.8))

plt.tight_layout(rect=[0, 0, 1, 0.95])
save_fig(fig, 'user_active_dashboard.png')

print("\n" + "=" * 60)
print("  Power BI数据文件生成完成！")
print(f"  目录: {POWERBI_DIR}/")
print("=" * 60)
for f in sorted(os.listdir(POWERBI_DIR)):
    if f.endswith('.csv'):
        fpath = os.path.join(POWERBI_DIR, f)
        fsize = os.path.getsize(fpath) / 1024
        df_check = pd.read_csv(fpath, nrows=1)
        print(f"  ✓ {f} ({fsize:.0f}KB) - 列: {list(df_check.columns)}")
print("\n  图表:")
for f in ['gmv_dashboard.png', 'conversion_dashboard.png', 'user_active_dashboard.png']:
    fpath = os.path.join(OUTPUT_DIR, f)
    if os.path.exists(fpath):
        fsize = os.path.getsize(fpath) / 1024
        print(f"  ✓ {f} ({fsize:.0f}KB)")
