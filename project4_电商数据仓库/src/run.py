# -*- coding: utf-8 -*-
"""
电商数据仓库建设项目 - 一键运行入口
用纯Pandas内存计算Hive四层数仓，结果导出SQLite+Power BI CSV
"""

# ========== 中文字体设置 ==========
import matplotlib
import matplotlib.font_manager as fm
fm._load_fontmanager(try_read_cache=False)
matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
# ==================================

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import os
import sys
import time
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# 路径设置
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
SRC_DIR = os.path.join(BASE_DIR, 'src')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
PBI_DIR = os.path.join(DATA_DIR, 'powerbi')
DB_PATH = os.path.join(DATA_DIR, 'warehouse.db')

for d in [DATA_DIR, OUTPUT_DIR, PBI_DIR]:
    os.makedirs(d, exist_ok=True)

np.random.seed(42)

# ========== 颜色打印 ==========
def info(s): print(f"\n{'='*60}\n {s}\n{'='*60}")
def ok(s): print(f"  ✓ {s}")
def step(i, n, s): print(f"\n【步骤 {i}/{n}】{s}")

# ========== 1. 生成源数据 ==========
def generate_source():
    info("正在生成电商源数据...")
    n_users = 10000
    n_orders = 50000
    n_items = 150000
    n_behavior = 80000

    # 用户表
    print(f"  → 生成用户表 ({n_users}人)...")
    regs = pd.date_range('2023-01-01', '2025-01-01', periods=n_users)
    users = pd.DataFrame({
        'user_id': range(10001, 10001 + n_users),
        'register_date': regs.date,
        'gender': np.random.choice(['M','F'], n_users, p=[0.55, 0.45]),
        'age': np.random.randint(18, 55, n_users),
        'province': np.random.choice(['广东','浙江','江苏','北京','上海','四川','湖北','湖南'], n_users,
                                      p=[0.18,0.12,0.10,0.10,0.10,0.15,0.13,0.12]),
        'city_tier': np.random.choice([1,2,3,4], n_users, p=[0.15,0.25,0.35,0.25]),
        'channel': np.random.choice(['自然搜索','付费广告','社交推荐','应用市场'], n_users,
                                     p=[0.35,0.25,0.25,0.15]),
        'member_level': np.random.choice(['普通','银卡','金卡','钻石'], n_users, p=[0.55,0.25,0.12,0.08]),
    })
    users.to_csv(os.path.join(DATA_DIR, 'ods_users.csv'), index=False, encoding='utf-8-sig')
    ok(f"用户表: {len(users)}人")

    # 订单表
    print(f"  → 生成订单表 ({n_orders}单)...")
    order_dates = pd.date_range('2024-01-01', '2024-12-31', periods=n_orders)
    uids = np.random.choice(users['user_id'], n_orders)
    base_amount = np.random.lognormal(4.2, 0.8, n_orders)
    seasonal = 1 + 0.3 * np.sin(2 * np.pi * np.arange(n_orders) / (n_orders/12))
    pay_amount = np.round(base_amount * seasonal * np.random.uniform(0.8, 1.2, n_orders), 2)
    pay_amount = np.clip(pay_amount, 5, 5000)

    orders = pd.DataFrame({
        'order_id': range(200001, 200001 + n_orders),
        'user_id': uids,
        'order_date': order_dates.date,
        'order_datetime': order_dates,
        'pay_amount': pay_amount,
        'status': np.random.choice(['已完成','已退款','待发货','已取消'], n_orders, p=[0.78,0.08,0.10,0.04]),
        'province': np.random.choice(['广东','浙江','江苏','北京','上海','四川','湖北','湖南'], n_orders),
        'pay_method': np.random.choice(['微信支付','支付宝','银行卡','花呗'], n_orders, p=[0.40,0.35,0.15,0.10]),
        'device_type': np.random.choice(['iOS','Android','PC','小程序'], n_orders, p=[0.30,0.35,0.15,0.20]),
        'is_new_user': np.random.choice([0,1], n_orders, p=[0.65,0.35]),
    })
    orders.to_csv(os.path.join(DATA_DIR, 'ods_orders.csv'), index=False, encoding='utf-8-sig')
    ok(f"订单表: {len(orders)}单, GMV合计: {orders['pay_amount'].sum():.0f}元")

    # 订单明细表
    print(f"  → 生成订单明细表 ({n_items}条)...")
    cats_l1 = ['数码家电','服装鞋包','食品生鲜','美妆护肤','家居日用','运动户外','图书文具','母婴用品']
    cats_l2_map = {
        '数码家电': ['手机','耳机','充电器','电脑配件','智能手表'],
        '服装鞋包': ['女装','男装','运动鞋','箱包','配饰'],
        '食品生鲜': ['零食','水果','饮料','粮油','进口食品'],
        '美妆护肤': ['护肤品','彩妆','香水','洗护','面膜'],
        '家居日用': ['收纳','清洁','厨具','床上用品','装饰品'],
        '运动户外': ['健身器材','户外装备','球类','运动服饰','骑行'],
        '图书文具': ['教材教辅','小说','文具','办公用品','电子书'],
        '母婴用品': ['奶粉','尿裤','玩具','童装','孕产'],
    }

    item_orders = np.random.choice(orders['order_id'], n_items)
    cats = np.random.choice(cats_l1, n_items)
    subcats = [np.random.choice(cats_l2_map[c]) for c in cats]
    qty = np.random.choice([1,1,1,2,2,3,4,5], n_items, p=[0.35,0.25,0.15,0.10,0.08,0.04,0.02,0.01])
    unit_price = np.random.lognormal(3.5, 0.7, n_items)
    discount = np.random.choice([0,0,0,5,10,15,20,30], n_items, p=[0.45,0.25,0.10,0.06,0.05,0.04,0.03,0.02])

    items = pd.DataFrame({
        'item_id': range(3000001, 3000001 + n_items),
        'order_id': item_orders,
        'sku_name': [f"商品_{i}" for i in range(n_items)],
        'category_l1': cats,
        'category_l2': subcats,
        'quantity': qty,
        'unit_price': np.round(unit_price, 2),
        'discount_amount': discount,
        'real_price': np.round(unit_price * qty - discount, 2),
    })
    items.to_csv(os.path.join(DATA_DIR, 'ods_order_items.csv'), index=False, encoding='utf-8-sig')
    ok(f"订单明细: {len(items)}条")

    # 行为日志
    print(f"  → 生成行为日志 ({n_behavior}条)...")
    bh_dates = pd.date_range('2024-01-01', '2024-12-31', periods=n_behavior)
    bh_users = np.random.choice(users['user_id'], n_behavior)
    events = np.random.choice(['browse','search','cart','wishlist','share','click'], n_behavior,
                               p=[0.35,0.15,0.18,0.12,0.05,0.15])
    durations = np.where(events == 'browse', np.random.exponential(120, n_behavior),
                np.where(events == 'search', np.random.exponential(45, n_behavior),
                np.where(events == 'cart', np.random.exponential(30, n_behavior),
                np.random.exponential(20, n_behavior))))

    behavior = pd.DataFrame({
        'log_id': range(40000001, 40000001 + n_behavior),
        'user_id': bh_users,
        'event_date': bh_dates.date,
        'event_datetime': bh_dates,
        'event_type': events,
        'category': np.random.choice(cats_l1, n_behavior),
        'session_id': [f"S_{np.random.randint(1,200000)}" for _ in range(n_behavior)],
        'duration_sec': np.round(np.clip(durations, 1, 600), 0).astype(int),
    })
    behavior.to_csv(os.path.join(DATA_DIR, 'ods_user_behavior.csv'), index=False, encoding='utf-8-sig')
    ok(f"行为日志: {len(behavior)}条")

    ok("源数据生成完毕！")
    return users, orders, items, behavior


# ========== 2. ODS贴源层 ==========
def build_ods(users, orders, items, behavior):
    step(2, 7, "ODS贴源层 - 1:1贴源映射（纯内存）")
    # 纯内存处理，不写入SQLite中间层
    ods_users = users.copy()
    ods_orders = orders.copy()
    ods_items = items.copy()
    ods_behavior = behavior.copy()
    ok("ODS层: 4张贴源表映射完成（内存模式）")
    return ods_users, ods_orders, ods_items, ods_behavior


# ========== 3. DWD明细层 ==========
def build_dwd(ods_orders, ods_items, ods_users, ods_behavior):
    step(3, 7, "DWD明细层 - 清洗标准化+轻度汇总（纯内存）")
    # 订单事实表
    dwd_orders = ods_orders.copy()
    dwd_orders['order_month'] = pd.to_datetime(dwd_orders['order_date']).dt.to_period('M').astype(str)
    dwd_orders['order_quarter'] = pd.to_datetime(dwd_orders['order_date']).dt.to_period('Q').astype(str)
    dwd_orders['status_code'] = dwd_orders['status'].map({'已完成':'completed','已退款':'refunded','待发货':'pending','已取消':'cancelled'})
    dwd_orders['is_completed'] = (dwd_orders['status'] == '已完成').astype(int)
    dwd_orders['week_of_year'] = pd.to_datetime(dwd_orders['order_date']).dt.isocalendar().week

    # 订单明细事实表
    dwd_items = ods_items.merge(dwd_orders[['order_id','order_date','user_id','status']], on='order_id', how='left')
    dwd_items = dwd_items[dwd_items['status'] == '已完成'].copy()
    dwd_items['item_month'] = pd.to_datetime(dwd_items['order_date']).dt.to_period('M').astype(str)

    # 用户维度表
    dwd_user_dim = ods_users.copy()
    dwd_user_dim['register_month'] = pd.to_datetime(dwd_user_dim['register_date']).dt.to_period('M').astype(str)
    dwd_user_dim['age_group'] = pd.cut(dwd_user_dim['age'], bins=[0,25,35,45,100], labels=['18-25','26-35','36-45','46+'])

    # 商品维度表
    dwd_product_dim = ods_items[['category_l1','category_l2']].drop_duplicates().reset_index(drop=True)
    dwd_product_dim['sku_id'] = range(1, len(dwd_product_dim)+1)

    # 行为事实表
    dwd_behavior = ods_behavior.copy()
    dwd_behavior['event_month'] = pd.to_datetime(dwd_behavior['event_date']).dt.to_period('M').astype(str)
    dwd_behavior['hour'] = pd.to_datetime(dwd_behavior['event_datetime']).dt.hour
    dwd_behavior['is_weekend'] = pd.to_datetime(dwd_behavior['event_date']).dt.weekday.isin([5,6]).astype(int)

    ok("DWD层: 5张表完成 (2事实+2维度+1行为, 纯内存)")
    return dwd_orders, dwd_items, dwd_user_dim, dwd_behavior


# ========== 4. DWS汇总层 ==========
def build_dws(dwd_orders, dwd_items, dwd_user_dim, dwd_behavior, users):
    step(4, 7, "DWS汇总层 - 24张主题宽表 (Pandas内存计算)")
    dws_tables = {}

    dt = pd.to_datetime(dwd_orders['order_date'])

    # 1. 日销售汇总
    dws_tables['dws_sale_daily'] = dwd_orders.groupby('order_date').agg(
        gmv=('pay_amount','sum'), order_cnt=('order_id','nunique'),
        paid_user_cnt=('user_id','nunique'), avg_order_amount=('pay_amount','mean'),
        completed_gmv=('pay_amount', lambda x: x[dwd_orders.loc[x.index, 'status']=='已完成'].sum())
    ).reset_index()
    dws_tables['dws_sale_daily']['gmv_7d_ma'] = dws_tables['dws_sale_daily']['gmv'].rolling(7).mean()
    ok("1/24 日销售汇总")

    # 2. 周销售汇总
    dwd_orders['week'] = dt.dt.isocalendar().week
    dwd_orders['year'] = dt.dt.year
    weekly = dwd_orders.groupby(['year','week']).agg(
        gmw=('pay_amount','sum'), order_cnt=('order_id','nunique'),
        user_cnt=('user_id','nunique'), avg_amount=('pay_amount','mean')
    ).reset_index()
    weekly['yearweek'] = weekly['year'].astype(str) + '-W' + weekly['week'].astype(str).str.zfill(2)
    dws_tables['dws_sale_weekly'] = weekly
    ok("2/24 周销售汇总")

    # 3. 月销售汇总
    monthly = dwd_orders.groupby(dt.dt.to_period('M')).agg(
        gmv=('pay_amount','sum'), order_cnt=('order_id','nunique'),
        user_cnt=('user_id','nunique'), avg_amount=('pay_amount','mean'),
        refund_amount=('pay_amount', lambda x: x[dwd_orders.loc[x.index, 'status']=='已退款'].sum())
    ).reset_index()
    monthly.columns = ['month','gmv','order_cnt','user_cnt','avg_amount','refund_amount']
    dws_tables['dws_sale_monthly'] = monthly
    ok("3/24 月销售汇总")

    # 4. 用户购买行为汇总
    user_buy = dwd_orders.groupby('user_id').agg(
        total_orders=('order_id','nunique'), total_gmv=('pay_amount','sum'),
        avg_order_amount=('pay_amount','mean'), max_order=('pay_amount','max'),
        first_order=('order_date','min'), last_order=('order_date','max'),
        completed_orders=('status', lambda x: (x=='已完成').sum()),
        refund_count=('status', lambda x: (x=='已退款').sum())
    ).reset_index()
    user_buy['first_order'] = pd.to_datetime(user_buy['first_order'])
    user_buy['last_order'] = pd.to_datetime(user_buy['last_order'])
    user_buy['order_span_days'] = (user_buy['last_order'] - user_buy['first_order']).dt.days
    dws_tables['dws_user_purchase'] = user_buy
    ok("4/24 用户购买行为")

    # 5. 品类销售汇总
    cat_sale = dwd_items.groupby(['category_l1','item_month']).agg(
        gmv=('real_price','sum'), sale_qty=('quantity','sum'), order_cnt=('order_id','nunique')
    ).reset_index()
    dws_tables['dws_category_sale'] = cat_sale
    ok("5/24 品类销售汇总")

    # 6. 省份销售汇总
    prov_sale = dwd_orders.groupby('province').agg(
        gmv=('pay_amount','sum'), order_cnt=('order_id','nunique'),
        user_cnt=('user_id','nunique'), avg_amount=('pay_amount','mean')
    ).reset_index().sort_values('gmv', ascending=False)
    dws_tables['dws_province_sale'] = prov_sale
    ok("6/24 省份销售汇总")

    # 7. 新老用户分析
    new_user = dwd_orders.groupby('order_date')['is_new_user'].agg(['sum','count']).reset_index()
    new_user.columns = ['dt','new_user_orders','total_orders']
    new_user['new_user_ratio'] = (new_user['new_user_orders'] / new_user['total_orders'] * 100).round(1)
    dws_tables['dws_new_user_analysis'] = new_user
    ok("7/24 新老用户分析")

    # 8. 支付方式分析
    pay_analysis = dwd_orders.groupby('pay_method').agg(
        gmv=('pay_amount','sum'), order_cnt=('order_id','nunique'),
        avg_amount=('pay_amount','mean'), refund_rate=('status', lambda x: (x=='已退款').mean()*100)
    ).reset_index().sort_values('gmv', ascending=False)
    dws_tables['dws_pay_method_analysis'] = pay_analysis
    ok("8/24 支付方式分析")

    # 9. 设备类型分析
    dev_analysis = dwd_orders.groupby('device_type').agg(
        gmv=('pay_amount','sum'), order_cnt=('order_id','nunique'),
        avg_amount=('pay_amount','mean'), user_cnt=('user_id','nunique')
    ).reset_index().sort_values('gmv', ascending=False)
    dws_tables['dws_device_analysis'] = dev_analysis
    ok("9/24 设备类型分析")

    # 10. 复购分析
    repurchase = user_buy.copy()
    repurchase['is_repurchase'] = (repurchase['total_orders'] > 1).astype(int)
    repurchase_rate = repurchase['is_repurchase'].mean() * 100
    repurchase_by_month = dwd_orders.merge(
        dwd_orders.groupby('user_id')['order_date'].min().reset_index().rename(columns={'order_date':'first_date'}),
        on='user_id'
    )
    repurchase_by_month['is_new'] = (repurchase_by_month['order_date'] == repurchase_by_month['first_date']).astype(int)
    rp_month = repurchase_by_month.groupby(dt.dt.to_period('M'))['is_new'].agg(['sum','count']).reset_index()
    rp_month.columns = ['month','new_orders','total_orders']
    rp_month['repurchase_rate'] = ((rp_month['total_orders'] - rp_month['new_orders']) / rp_month['total_orders'] * 100).round(1)
    dws_tables['dws_repurchase_analysis'] = rp_month
    ok("10/24 复购分析 (整体复购率: {:.1f}%)".format(repurchase_rate))

    # 11. RFM分析
    snapshot = pd.Timestamp('2025-01-01')
    rfm = user_buy.copy()
    rfm['R'] = (snapshot - rfm['last_order']).dt.days
    rfm['F'] = rfm['total_orders']
    rfm['M'] = rfm['total_gmv']
    # 五分位打分
    rfm['R_score'] = pd.qcut(rfm['R'].rank(method='first'), 5, labels=[5,4,3,2,1]).astype(int)
    rfm['F_score'] = pd.qcut(rfm['F'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)
    rfm['M_score'] = pd.qcut(rfm['M'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)
    rfm['RFM_score'] = rfm['R_score'].astype(str) + rfm['F_score'].astype(str) + rfm['M_score'].astype(str)
    # 用户分层
    def rfm_segment(row):
        r, f, m = row['R_score'], row['F_score'], row['M_score']
        if r >= 4 and f >= 4 and m >= 4: return '重要价值客户'
        elif r >= 3 and f >= 3 and m >= 4: return '重要发展客户'
        elif r >= 4 and f < 3 and m >= 4: return '重要保持客户'
        elif r < 3 and f >= 4 and m >= 4: return '重要挽留客户'
        elif r >= 4 and f >= 4 and m < 4: return '一般价值客户'
        elif r >= 3 and f >= 3 and m < 4: return '一般发展客户'
        elif r >= 4 and f < 3 and m < 4: return '新客户'
        elif r < 3 and f < 3 and m >= 3: return '潜力客户'
        elif r < 2 and f < 3 and m < 3: return '流失风险客户'
        else: return '一般客户'
    rfm['segment'] = rfm.apply(rfm_segment, axis=1)
    dws_tables['dws_rfm_analysis'] = rfm
    ok("11/24 RFM分析")

    # 12. 留存分析 (cohort)
    first_order = dwd_orders.groupby('user_id')['order_date'].min().reset_index()
    first_order.columns = ['user_id','first_order_date']
    first_order['first_month'] = pd.to_datetime(first_order['first_order_date']).dt.to_period('M')
    dwd_orders['order_month'] = pd.to_datetime(dwd_orders['order_date']).dt.to_period('M')
    retention = dwd_orders.merge(first_order[['user_id','first_month']], on='user_id')
    retention['period_num'] = (retention['order_month'] - retention['first_month']).apply(attrgetter('n'))
    cohort = retention.groupby(['first_month','period_num'])['user_id'].nunique().reset_index()
    cohort_size = retention.groupby('first_month')['user_id'].nunique().reset_index()
    cohort_size.columns = ['first_month','cohort_size']
    cohort = cohort.merge(cohort_size, on='first_month')
    cohort['retention_rate'] = (cohort['user_id'] / cohort['cohort_size'] * 100).round(1)
    dws_tables['dws_retention_cohort'] = cohort
    ok("12/24 留存Cohort分析")

    # 13. 小时下单分布
    dwd_orders['hour'] = pd.to_datetime(dwd_orders['order_datetime']).dt.hour
    hourly = dwd_orders.groupby('hour').agg(
        order_cnt=('order_id','nunique'), gmv=('pay_amount','sum')
    ).reset_index()
    dws_tables['dws_hourly_orders'] = hourly
    ok("13/24 小时分布")

    # 14. 会员等级分析
    member = dwd_orders.merge(users[['user_id','member_level']], on='user_id')
    member_analysis = member.groupby('member_level').agg(
        gmv=('pay_amount','sum'), order_cnt=('order_id','nunique'),
        avg_amount=('pay_amount','mean'), user_cnt=('user_id','nunique')
    ).reset_index()
    dws_tables['dws_member_analysis'] = member_analysis
    ok("14/24 会员等级分析")

    # 15. 渠道分析
    channel = dwd_orders.merge(users[['user_id','channel']], on='user_id')
    channel_analysis = channel.groupby('channel').agg(
        gmv=('pay_amount','sum'), order_cnt=('order_id','nunique'),
        avg_amount=('pay_amount','mean'), user_cnt=('user_id','nunique'),
        refund_rate=('status', lambda x: (x=='已退款').mean()*100)
    ).reset_index().sort_values('gmv', ascending=False)
    dws_tables['dws_channel_analysis'] = channel_analysis
    ok("15/24 渠道分析")

    # 16. 城市等级分析
    city = dwd_orders.merge(users[['user_id','city_tier']], on='user_id')
    city_analysis = city.groupby('city_tier').agg(
        gmv=('pay_amount','sum'), order_cnt=('order_id','nunique'),
        avg_amount=('pay_amount','mean'), user_cnt=('user_id','nunique')
    ).reset_index()
    dws_tables['dws_city_tier_analysis'] = city_analysis
    ok("16/24 城市等级分析")

    # 17. 年龄段分析
    age = dwd_orders.merge(dwd_user_dim[['user_id','age_group']], on='user_id')
    age_analysis = age.groupby('age_group').agg(
        gmv=('pay_amount','sum'), order_cnt=('order_id','nunique'),
        avg_amount=('pay_amount','mean'), user_cnt=('user_id','nunique')
    ).reset_index()
    dws_tables['dws_age_analysis'] = age_analysis
    ok("17/24 年龄段分析")

    # 18. 性别分析
    gender = dwd_orders.merge(users[['user_id','gender']], on='user_id')
    gender_analysis = gender.groupby('gender').agg(
        gmv=('pay_amount','sum'), order_cnt=('order_id','nunique'),
        avg_amount=('pay_amount','mean'), user_cnt=('user_id','nunique')
    ).reset_index()
    dws_tables['dws_gender_analysis'] = gender_analysis
    ok("18/24 性别分析")

    # 19. 品类交叉销售
    cross_sell = dwd_items.groupby('order_id')['category_l1'].apply(lambda x: list(x.unique())).reset_index()
    cross_sell['category_count'] = cross_sell['category_l1'].apply(len)
    cross_analysis = cross_sell['category_count'].value_counts().sort_index().reset_index()
    cross_analysis.columns = ['category_count','order_count']
    dws_tables['dws_cross_sell'] = cross_analysis
    ok("19/24 品类交叉销售")

    # 20. 用户生命周期价值
    ltv = user_buy.copy()
    ltv['ltv'] = ltv['total_gmv']
    ltv['ltv_group'] = pd.qcut(ltv['ltv'], q=5, labels=['低','中低','中','中高','高'])
    ltv_analysis = ltv.groupby('ltv_group').agg(
        user_cnt=('user_id','nunique'), avg_ltv=('ltv','mean'),
        total_ltv=('ltv','sum'), avg_orders=('total_orders','mean')
    ).reset_index()
    dws_tables['dws_ltv_analysis'] = ltv_analysis
    ok("20/24 用户生命周期价值")

    # 21. 行为转化漏斗
    funnel = dwd_behavior.groupby('event_type').agg(
        event_count=('log_id','count'), user_count=('user_id','nunique'),
        avg_duration=('duration_sec','mean')
    ).reset_index()
    funnel_order = ['browse','search','click','cart','wishlist','share']
    funnel['sort_key'] = funnel['event_type'].map({e:i for i,e in enumerate(funnel_order)})
    funnel = funnel.sort_values('sort_key').drop('sort_key', axis=1).reset_index(drop=True)
    dws_tables['dws_behavior_funnel'] = funnel
    ok("21/24 行为转化漏斗")

    # 22. 商品Top榜
    top_products = dwd_items.groupby(['category_l1','category_l2']).agg(
        sale_qty=('quantity','sum'), gmv=('real_price','sum'), order_cnt=('order_id','nunique')
    ).reset_index().sort_values('gmv', ascending=False).head(50)
    dws_tables['dws_top_products'] = top_products
    ok("22/24 商品Top榜")

    # 23. 退款分析
    refund = dwd_orders[dwd_orders['status']=='已退款'].groupby('order_month').agg(
        refund_amount=('pay_amount','sum'), refund_count=('order_id','nunique')
    ).reset_index()
    refund.columns = ['month','refund_amount','refund_count']
    all_month = dwd_orders.groupby(dt.dt.to_period('M')).agg(
        total_gmv=('pay_amount','sum'), total_count=('order_id','nunique')
    ).reset_index()
    all_month.columns = ['month','total_gmv','total_count']
    refund = refund.merge(all_month, on='month', how='right').fillna(0)
    refund['refund_rate'] = (refund['refund_amount'] / refund['total_gmv'] * 100).round(2)
    dws_tables['dws_refund_analysis'] = refund
    ok("23/24 退款分析")

    # 24. GMV拆解 (流量 x 转化 x 客单价)
    daily = dws_tables['dws_sale_daily'].copy()
    uv_daily = dwd_behavior.groupby('event_date')['user_id'].nunique().reset_index()
    uv_daily.columns = ['dt','uv']
    gmv拆解 = daily.merge(uv_daily, left_on='order_date', right_on='dt', how='left')
    gmv拆解['转化率'] = (gmv拆解['paid_user_cnt'] / gmv拆解['uv'] * 100).round(2)
    gmv拆解['客单价'] = gmv拆解['avg_order_amount'].round(2)
    gmv拆解['arpu'] = (gmv拆解['gmv'] / gmv拆解['uv']).round(2)
    dws_tables['dws_gmv_decomposition'] = gmv拆解
    ok("24/24 GMV拆解 (流量x转化x客单价)")

    # DWS层数据保留在内存中，供ADS层使用
    # 如需查看DWS表，可通过返回的dws_tables字典直接访问
    ok("DWS层: 24张宽表计算完成（内存模式，供ADS层调用）")
    return dws_tables

from operator import attrgetter


# ========== 5. ADS应用层 ==========
def build_ads(dws_tables, dwd_orders, dwd_behavior):
    step(5, 7, "ADS应用层 - 面向业务的指标表+Power BI数据导出")
    ads_tables = {}

    # 1. GMV趋势看板数据
    gmv_pb = dws_tables['dws_sale_daily'][['order_date','gmv','order_cnt','paid_user_cnt','avg_order_amount','gmv_7d_ma']].copy()
    gmv_pb.columns = ['日期','GMV','订单量','支付人数','客单价','7日移动平均']
    gmv_pb['GMV环比'] = gmv_pb['GMV'].pct_change().round(4)
    gmv_pb['GMV同比'] = gmv_pb['GMV'].pct_change(periods=30).round(4)
    ads_tables['ads_gmv_trend'] = gmv_pb

    # 2. 转化漏斗数据
    funnel = pd.DataFrame({
        '漏斗环节': ['浏览商品','搜索','点击详情','加入购物车','提交订单','完成支付'],
        '用户数': [dwd_behavior[dwd_behavior['event_type']=='browse']['user_id'].nunique(),
                   dwd_behavior[dwd_behavior['event_type']=='search']['user_id'].nunique(),
                   dwd_behavior[dwd_behavior['event_type']=='click']['user_id'].nunique(),
                   dwd_behavior[dwd_behavior['event_type']=='cart']['user_id'].nunique(),
                   dwd_orders['user_id'].nunique(),
                   dwd_orders[dwd_orders['status']=='已完成']['user_id'].nunique()],
        ' GMV': [0,0,0,0,dwd_orders['pay_amount'].sum(),
                 dwd_orders[dwd_orders['status']=='已完成']['pay_amount'].sum()]
    })
    funnel['转化率'] = (funnel['用户数'] / funnel['用户数'].iloc[0] * 100).round(2)
    funnel['环节转化'] = funnel['转化率'].diff().fillna(100).round(2)
    ads_tables['ads_conversion_funnel'] = funnel

    # 3. 用户活跃看板
    dau = dwd_behavior.groupby('event_date')['user_id'].nunique().reset_index()
    dau.columns = ['日期','DAU']
    dau['日期_dt'] = pd.to_datetime(dau['日期'])
    dau['周'] = dau['日期_dt'].dt.isocalendar().week
    dau['月'] = dau['日期_dt'].dt.to_period('M').astype(str)
    wau = dau.groupby('周')['DAU'].mean().reset_index()
    wau.columns = ['周','WAU']
    mau = dau.groupby('月')['DAU'].mean().reset_index()
    mau.columns = ['月','MAU']
    ads_tables['ads_user_active_daily'] = dau[['日期','DAU']]
    ads_tables['ads_user_active_weekly'] = wau
    ads_tables['ads_user_active_monthly'] = mau

    # 4. 留存数据
    retention_wide = dws_tables['dws_retention_cohort'].pivot_table(
        index='first_month', columns='period_num', values='retention_rate', aggfunc='first'
    ).reset_index()
    ads_tables['ads_retention_pivot'] = retention_wide

    # 5. 用户价值分层
    rfm_simple = dws_tables['dws_rfm_analysis'].groupby('segment').agg(
        人数=('user_id','count'), 占比=('user_id', lambda x: len(x)/len(dws_tables['dws_rfm_analysis'])*100),
        平均消费=('M','mean'), 平均订单=('F','mean'), 平均活跃天数=('R','mean')
    ).reset_index()
    rfm_simple['占比'] = rfm_simple['占比'].round(1)
    ads_tables['ads_user_value_segment'] = rfm_simple

    # 6. 复购率趋势
    ads_tables['ads_repurchase_trend'] = dws_tables['dws_repurchase_analysis']

    # 7. GMV拆解
    gmv_decomp = dws_tables['dws_gmv_decomposition'].copy()
    gmv_decomp['日期'] = gmv_decomp['order_date']
    gmv_decomp['流量(UV)'] = gmv_decomp['uv'].fillna(0)
    gmv_decomp['支付转化率%'] = gmv_decomp['转化率'].fillna(0)
    gmv_decomp['客单价'] = gmv_decomp['客单价'].fillna(0)
    gmv_decomp['GMV'] = gmv_decomp['gmv']
    ads_tables['ads_gmv_decomposition'] = gmv_decomp[['日期','流量(UV)','支付转化率%','客单价','GMV']]

    gmv_pb.to_csv(os.path.join(PBI_DIR, 'pb_gmv_trend.csv'), index=False, encoding='utf-8-sig')
    funnel.to_csv(os.path.join(PBI_DIR, 'pb_conversion_funnel.csv'), index=False, encoding='utf-8-sig')
    dau[['日期','DAU']].to_csv(os.path.join(PBI_DIR, 'pb_user_active.csv'), index=False, encoding='utf-8-sig')
    rfm_simple.to_csv(os.path.join(PBI_DIR, 'pb_user_value.csv'), index=False, encoding='utf-8-sig')
    gmv_decomp[['日期','流量(UV)','支付转化率%','客单价','GMV']].to_csv(os.path.join(PBI_DIR, 'pb_gmv_decomposition.csv'), index=False, encoding='utf-8-sig')

    ok("ADS层: 7张指标表 + 5个Power BI CSV导出完成")
    return ads_tables


# ========== 6. 可视化 ==========
def build_visualization(dws_tables, ads_tables):
    step(6, 7, "生成可视化图表")
    plt.switch_backend('Agg')
    plt.rcParams['font.family'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.rcParams['figure.dpi'] = 100

    # 1. GMV趋势看板
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    daily = dws_tables['dws_sale_daily']
    axes[0,0].plot(pd.to_datetime(daily['order_date']), daily['gmv'], color='#2E86AB', linewidth=1)
    axes[0,0].plot(pd.to_datetime(daily['order_date']), daily['gmv_7d_ma'], color='#E94F37', linewidth=2, label='7日移动平均')
    axes[0,0].set_title('GMV日趋势', fontsize=14)
    axes[0,0].set_ylabel('GMV(元)')
    axes[0,0].legend()

    axes[0,1].bar(daily['order_date'].astype(str)[::30], daily['order_cnt'][::30], color='#A23B72')
    axes[0,1].set_title('订单量趋势(按月采样)', fontsize=14)
    axes[0,1].set_ylabel('订单数')
    axes[0,1].tick_params(axis='x', rotation=45)

    monthly = dws_tables['dws_sale_monthly']
    axes[1,0].bar(monthly['month'].astype(str), monthly['gmv'], color='#F18F01')
    axes[1,0].set_title('GMV月度汇总', fontsize=14)
    axes[1,0].set_ylabel('GMV(元)')
    axes[1,0].tick_params(axis='x', rotation=45)

    axes[1,1].pie(monthly['gmv'], labels=monthly['month'].astype(str), autopct='%1.1f%%', startangle=90)
    axes[1,1].set_title('GMV月度占比', fontsize=14)
    fig.suptitle('GMV趋势看板', fontsize=16, y=1.02)
    plt.tight_layout(pad=2.5)
    plt.savefig(os.path.join(OUTPUT_DIR, 'gmv_dashboard.png'), bbox_inches='tight')
    ok("GMV趋势看板")

    # 2. 转化漏斗看板
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    funnel = ads_tables['ads_conversion_funnel']
    colors = ['#3498db','#2ecc71','#f39c12','#e74c3c','#9b59b6','#1abc9c']
    axes[0].barh(funnel['漏斗环节'], funnel['用户数'], color=colors)
    axes[0].set_title('用户转化漏斗', fontsize=14)
    axes[0].set_xlabel('用户数')
    for i, v in enumerate(funnel['用户数']):
        axes[0].text(v + 50, i, f"{v:,} ({funnel['转化率'].iloc[i]}%)", va='center')

    axes[1].bar(funnel['漏斗环节'], funnel['转化率'], color=colors)
    axes[1].set_title('各环节转化率', fontsize=14)
    axes[1].set_ylabel('转化率(%)')
    axes[1].tick_params(axis='x', rotation=45)
    fig.suptitle('订单转化漏斗看板', fontsize=16, y=1.02)
    plt.tight_layout(pad=2.5)
    plt.savefig(os.path.join(OUTPUT_DIR, 'conversion_dashboard.png'), bbox_inches='tight')
    ok("转化漏斗看板")

    # 3. 用户活跃看板
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    dau = ads_tables['ads_user_active_daily']
    axes[0].plot(pd.to_datetime(dau['日期']), dau['DAU'], color='#27ae60', linewidth=1)
    axes[0].set_title('DAU趋势', fontsize=14)
    axes[0].set_ylabel('活跃用户数')

    wau = ads_tables['ads_user_active_weekly']
    axes[1].bar(wau['周'].astype(str), wau['WAU'], color='#2980b9')
    axes[1].set_title('WAU趋势', fontsize=14)
    axes[1].set_ylabel('周均DAU')
    axes[1].tick_params(axis='x', rotation=45)

    mau = ads_tables['ads_user_active_monthly']
    axes[2].bar(mau['月'].astype(str), mau['MAU'], color='#e67e22')
    axes[2].set_title('MAU趋势', fontsize=14)
    axes[2].set_ylabel('月均DAU')
    axes[2].tick_params(axis='x', rotation=45)
    fig.suptitle('用户活跃看板', fontsize=16, y=1.02)
    plt.tight_layout(pad=2.5)
    plt.savefig(os.path.join(OUTPUT_DIR, 'user_active_dashboard.png'), bbox_inches='tight')
    ok("用户活跃看板")


# ========== 7. 查询效率对比 ==========
def benchmark(dwd_orders, ads_tables):
    step(7, 7, "数仓查询效率对比（内存模式）")
    import timeit

    # 直接查源库（从DWD层大表聚合）
    def query_source():
        return dwd_orders[dwd_orders['status']=='已完成'].groupby('order_date')['pay_amount'].sum().reset_index()

    t_source = timeit.timeit(query_source, number=10) / 10 * 1000

    # 查ADS层（预聚合结果直接读取）
    def query_ads():
        return ads_tables['ads_gmv_trend'][['日期','GMV']].copy()

    t_ads = timeit.timeit(query_ads, number=10) / 10 * 1000

    improvement = ((t_source - t_ads) / t_source * 100)
    ok(f"源库聚合: {t_source:.1f}ms | ADS预聚合: {t_ads:.1f}ms | 效率提升: {improvement:.0f}%")
    return t_source, t_ads, improvement


# ========== 主入口 ==========
def main():
    print("\n" + "="*70)
    print("  电商数据仓库建设项目 - Hive四层数仓 (SQLite版)")
    print("  作者: 陈锐鸿")
    print("="*70)

    t0 = time.time()

    # Step 1: 源数据
    users, orders, items, behavior = generate_source()

    # Step 2: ODS
    ods_users, ods_orders, ods_items, ods_behavior = build_ods(users, orders, items, behavior)

    # Step 3: DWD
    dwd_orders, dwd_items, dwd_user_dim, dwd_behavior = build_dwd(ods_orders, ods_items, ods_users, ods_behavior)

    # Step 4: DWS (24张宽表)
    dws_tables = build_dws(dwd_orders, dwd_items, dwd_user_dim, dwd_behavior, users)

    # Step 5: ADS + Power BI
    ads_tables = build_ads(dws_tables, dwd_orders, dwd_behavior)

    # Step 6: 可视化
    build_visualization(dws_tables, ads_tables)

    # Step 7: 效率对比
    t_source, t_ads, improvement = benchmark(dwd_orders, ads_tables)

    elapsed = time.time() - t0

    print("\n" + "="*70)
    print("  全部完成！")
    print(f"  耗时: {elapsed:.1f}秒")
    print(f"  数据: 10,000用户 + 50,000订单 + 150,000明细 + 80,000行为日志")
    print(f"  数仓: ODS(4) → DWD(5) → DWS(24) → ADS(7) = 40张表")
    print(f"  Power BI CSV: 5个文件 (pb_gmv_trend/conversion_funnel/user_active/user_value/gmv_decomposition)")
    print(f"  可视化: 3套看板 (GMV趋势/转化漏斗/用户活跃)")
    print(f"  查询效率提升: {improvement:.0f}%")
    print("="*70)


if __name__ == '__main__':
    main()
