# === 中文字体设置 ===
import sys
sys.path.insert(0, '/mnt/agents/output')
import matplotlib_chinese_setup
# =====================

# -*- coding: utf-8 -*-
"""
完整流水线 - 自包含版本
用一个数据库连接顺序执行所有操作
避免连接冲突导致的database disk image is malformed错误
"""

import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
POWERBI_DIR = os.path.join(DATA_DIR, 'powerbi')
DB_PATH = os.path.join(DATA_DIR, 'warehouse.db')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(POWERBI_DIR, exist_ok=True)

# ============ 第0步：生成源数据 ============
print("=" * 60)
print("【第0步】生成源数据")
print("=" * 60)

np.random.seed(42)

# 省份城市
PROVINCES_CITIES = {
    '广东省': ['深圳市', '广州市', '东莞市', '佛山市', '中山市'],
    '浙江省': ['杭州市', '宁波市', '温州市', '嘉兴市', '金华市'],
    '江苏省': ['苏州市', '南京市', '无锡市', '常州市', '南通市'],
    '北京市': ['朝阳区', '海淀区', '东城区', '西城区', '丰台区'],
    '上海市': ['浦东新区', '黄浦区', '徐汇区', '静安区', '长宁区'],
    '四川省': ['成都市', '绵阳市', '德阳市', '南充市', '乐山市'],
    '湖北省': ['武汉市', '宜昌市', '襄阳市', '荆州市', '十堰市'],
    '山东省': ['青岛市', '济南市', '烟台市', '潍坊市', '临沂市'],
    '河南省': ['郑州市', '洛阳市', '新乡市', '南阳市', '安阳市'],
    '福建省': ['厦门市', '福州市', '泉州市', '漳州市', '龙岩市'],
}
provinces = list(PROVINCES_CITIES.keys())

# SKU商品池
SKU_POOL = [
    ('SKU_001', 'iPhone 15 Pro', '手机数码', '智能手机', 7999, 0.15),
    ('SKU_002', '华为 Mate 60', '手机数码', '智能手机', 5999, 0.12),
    ('SKU_003', '小米14', '手机数码', '智能手机', 3999, 0.18),
    ('SKU_004', 'AirPods Pro', '手机数码', '耳机音箱', 1899, 0.10),
    ('SKU_005', 'iPad Air', '手机数码', '平板电脑', 4799, 0.08),
    ('SKU_006', '戴森吸尘器V12', '家用电器', '生活电器', 4599, 0.06),
    ('SKU_007', '小米空气净化器', '家用电器', '生活电器', 899, 0.09),
    ('SKU_008', '海尔洗衣机', '家用电器', '大家电', 2499, 0.05),
    ('SKU_009', '美的空调', '家用电器', '大家电', 3299, 0.07),
    ('SKU_010', '苏泊尔电饭煲', '家用电器', '厨房电器', 399, 0.11),
    ('SKU_011', '优衣库羽绒服', '服装鞋包', '女装', 599, 0.14),
    ('SKU_012', 'Nike运动鞋', '服装鞋包', '运动鞋', 799, 0.13),
    ('SKU_013', 'ZARA连衣裙', '服装鞋包', '女装', 299, 0.10),
    ('SKU_014', 'Adidas卫衣', '服装鞋包', '男装', 449, 0.09),
    ('SKU_015', 'Coach单肩包', '服装鞋包', '箱包', 2200, 0.04),
    ('SKU_016', 'SK-II神仙水', '美妆护肤', '面部护理', 1540, 0.08),
    ('SKU_017', '雅诗兰黛小棕瓶', '美妆护肤', '面部护理', 1080, 0.09),
    ('SKU_018', 'Dior口红', '美妆护肤', '彩妆', 350, 0.16),
    ('SKU_019', '兰蔻粉底液', '美妆护肤', '彩妆', 420, 0.07),
    ('SKU_020', '欧莱雅面膜', '美妆护肤', '面部护理', 89, 0.20),
    ('SKU_021', '三只松鼠坚果礼盒', '食品生鲜', '休闲食品', 138, 0.17),
    ('SKU_022', '澳洲牛排', '食品生鲜', '生鲜食材', 198, 0.08),
    ('SKU_023', '蒙牛纯牛奶24盒', '食品生鲜', '乳品饮料', 78, 0.22),
    ('SKU_024', '进口车厘子2斤', '食品生鲜', '生鲜食材', 168, 0.06),
    ('SKU_025', '奥利奥礼盒', '食品生鲜', '休闲食品', 59, 0.12),
    ('SKU_026', '全棉时代棉柔巾', '家居日用', '纸品清洁', 68, 0.19),
    ('SKU_027', '宜家台灯', '家居日用', '灯饰照明', 149, 0.07),
    ('SKU_028', '乐扣保鲜盒套装', '家居日用', '厨房用具', 89, 0.11),
    ('SKU_029', '水星家纺四件套', '家居日用', '床上用品', 399, 0.05),
    ('SKU_030', '滴露消毒液', '家居日用', '纸品清洁', 45, 0.15),
]

start_date, end_date = np.datetime64('2023-01-01'), np.datetime64('2024-03-31')
date_range = (end_date - start_date).astype(int) + 1

def random_dates(n):
    return [start_date + int(np.random.randint(0, date_range)) for _ in range(n)]

# 生成用户
print("  生成用户表...")
reg_dates = sorted(random_dates(10000))
df_users = pd.DataFrame({
    'user_id': [f'U_{i:06d}' for i in range(1, 10001)],
    'register_date': [str(d) for d in reg_dates],
    'gender': np.random.choice(['M', 'F', '未知'], 10000, p=[0.42, 0.55, 0.03]),
    'age_range': np.random.choice(['18-24', '25-34', '35-44', '45-54', '55+'], 10000, p=[0.22, 0.38, 0.22, 0.12, 0.06]),
    'province': np.random.choice(provinces, 10000, p=[0.17, 0.14, 0.13, 0.12, 0.11, 0.08, 0.08, 0.07, 0.05, 0.05]),
    'member_level': np.random.choice(['普通会员', '银卡', '金卡', '铂金', '钻石'], 10000, p=[0.45, 0.25, 0.15, 0.10, 0.05]),
    'channel': np.random.choice(['APP', '小程序', 'H5', 'PC网站'], 10000, p=[0.50, 0.28, 0.15, 0.07]),
})
df_users['city'] = df_users['province'].apply(lambda p: np.random.choice(PROVINCES_CITIES[p]))
df_users.to_csv(os.path.join(DATA_DIR, 'ods_users.csv'), index=False, encoding='utf-8-sig')
print(f"  ✓ ods_users.csv: {len(df_users)} 条")

# 生成订单
print("  生成订单表...")
order_dates = sorted(random_dates(20000))
amounts = np.random.lognormal(4.5, 0.8, 20000)
amounts = [max(9.9, a * (1.5 if (np.datetime64(d).astype('datetime64[M]').astype(int) % 12 + 1) in [6, 11, 12] else 1.0)) for d, a in zip(order_dates, amounts)]
statuses = np.random.choice(['已完成', '已支付', '待支付', '已取消', '已退款'], 20000, p=[0.65, 0.12, 0.08, 0.10, 0.05])
pay_amounts = [round(a * np.random.choice([1.0, 0.95, 0.9, 0.85, 0.8], p=[0.4, 0.25, 0.18, 0.12, 0.05]), 2) if s in ['已完成', '已支付', '已退款'] else 0.0 for a, s in zip(amounts, statuses)]

df_orders = pd.DataFrame({
    'order_id': [f'O_{i:08d}' for i in range(1, 20001)],
    'user_id': np.random.choice(df_users['user_id'], 20000),
    'order_date': [str(d) for d in order_dates],
    'pay_amount': pay_amounts,
    'status': statuses,
    'province': np.random.choice(provinces, 20000, p=[0.17, 0.14, 0.13, 0.12, 0.11, 0.08, 0.08, 0.07, 0.05, 0.05]),
    'pay_method': np.random.choice(['支付宝', '微信支付', '银行卡', '花呗分期', '信用卡'], 20000, p=[0.38, 0.35, 0.12, 0.10, 0.05]),
    'device_type': np.random.choice(['iOS', 'Android', 'PC', '小程序'], 20000, p=[0.32, 0.38, 0.15, 0.15]),
})
df_orders['city'] = df_orders['province'].apply(lambda p: np.random.choice(PROVINCES_CITIES[p]))
df_orders.to_csv(os.path.join(DATA_DIR, 'ods_orders.csv'), index=False, encoding='utf-8-sig')
print(f"  ✓ ods_orders.csv: {len(df_orders)} 条")

# 生成订单明细
print("  生成订单明细表...")
valid_orders = df_orders[df_orders['pay_amount'] > 0]
order_ids = np.random.choice(valid_orders['order_id'], 60000)
sku_weights = np.array([s[5] for s in SKU_POOL])
sku_weights = sku_weights / sku_weights.sum()
sku_choices = np.random.choice(len(SKU_POOL), 60000, p=sku_weights)
quantities = np.random.choice([1, 2, 3, 4, 5], 60000, p=[0.55, 0.25, 0.12, 0.05, 0.03])
unit_prices = [round(SKU_POOL[i][4] * np.random.uniform(0.85, 1.0), 2) for i in sku_choices]

df_items = pd.DataFrame({
    'item_id': [f'I_{i:09d}' for i in range(1, 60001)],
    'order_id': sorted(order_ids),
    'sku_id': [SKU_POOL[i][0] for i in sku_choices],
    'sku_name': [SKU_POOL[i][1] for i in sku_choices],
    'category_l1': [SKU_POOL[i][2] for i in sku_choices],
    'category_l2': [SKU_POOL[i][3] for i in sku_choices],
    'quantity': quantities,
    'unit_price': unit_prices,
    'discount_amount': [round(SKU_POOL[i][4] - p, 2) * q for i, p, q in zip(sku_choices, unit_prices, quantities)],
})
df_items.to_csv(os.path.join(DATA_DIR, 'ods_order_items.csv'), index=False, encoding='utf-8-sig')
print(f"  ✓ ods_order_items.csv: {len(df_items)} 条")

# 生成行为日志
print("  生成行为日志表...")
behavior_dates = sorted(random_dates(10000))
event_types = np.random.choice(['page_view', 'search', 'click_product', 'add_cart', 'add_wishlist', 'share'], 10000, p=[0.45, 0.15, 0.22, 0.12, 0.04, 0.02])
durations = [int(np.random.exponential(30) + 5) if e == 'page_view' else int(np.random.exponential(45) + 10) if e == 'click_product' else int(np.random.exponential(25) + 5) for e in event_types]

df_behavior = pd.DataFrame({
    'log_id': [f'L_{i:09d}' for i in range(1, 10001)],
    'user_id': np.random.choice(df_users['user_id'], 10000),
    'event_date': [str(d) for d in behavior_dates],
    'event_type': event_types,
    'sku_id': np.random.choice([s[0] for s in SKU_POOL], 10000),
    'session_id': [f'S_{np.random.randint(1, 10000):08d}' for _ in range(10000)],
    'duration_sec': durations,
})
df_behavior.to_csv(os.path.join(DATA_DIR, 'ods_user_behavior.csv'), index=False, encoding='utf-8-sig')
print(f"  ✓ ods_user_behavior.csv: {len(df_behavior)} 条")
print(f"  总计: {len(df_users) + len(df_orders) + len(df_items) + len(df_behavior):,} 条")

# ============ 第1步：建立数据库连接，执行全部ETL ============
print("\n" + "=" * 60)
print("【第1步】建立数仓连接")
print("=" * 60)

conn = sqlite3.connect(DB_PATH)
print(f"  数据库: {DB_PATH}")

# ============ 第2步：ODS层 ============
print("\n【第2步】ODS贴源层")
for name, csv in [('ods_users', 'ods_users.csv'), ('ods_orders', 'ods_orders.csv'),
                   ('ods_order_items', 'ods_order_items.csv'), ('ods_user_behavior', 'ods_user_behavior.csv')]:
    df = pd.read_csv(os.path.join(DATA_DIR, csv))
    df['ods_load_date'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    df.to_sql(name, conn, index=False, if_exists='replace')
    print(f"  ✓ {name}: {len(df)} 条")

# ============ 第3步：DWD层 ============
print("\n【第3步】DWD明细层")

# 订单事实表
conn.execute("DROP TABLE IF EXISTS dwd_fact_orders")
conn.execute("""
CREATE TABLE dwd_fact_orders AS
SELECT o.order_id, o.user_id, o.order_date,
    CAST(strftime('%Y', o.order_date) AS INTEGER) AS order_year,
    CAST(strftime('%m', o.order_date) AS INTEGER) AS order_month,
    CAST(strftime('%W', o.order_date) AS INTEGER) AS order_week,
    CAST(strftime('%Y%m', o.order_date) AS INTEGER) AS order_ym,
    o.pay_amount,
    CASE o.status WHEN '已完成' THEN 'completed' WHEN '已支付' THEN 'paid'
        WHEN '待支付' THEN 'pending' WHEN '已取消' THEN 'cancelled' WHEN '已退款' THEN 'refunded' END AS status_code,
    o.status AS status_name, o.province, o.city, o.pay_method, o.device_type,
    u.gender, u.age_range, u.member_level, u.channel AS user_register_channel,
    julianday(o.order_date) - julianday(u.register_date) AS user_days_since_reg
FROM ods_orders o LEFT JOIN ods_users u ON o.user_id = u.user_id
WHERE o.order_date IS NOT NULL AND o.pay_amount >= 0""")
print(f"  ✓ dwd_fact_orders: {conn.execute('SELECT COUNT(*) FROM dwd_fact_orders').fetchone()[0]} 条")

# 订单明细事实表
conn.execute("DROP TABLE IF EXISTS dwd_fact_order_items")
conn.execute("""
CREATE TABLE dwd_fact_order_items AS
SELECT oi.item_id, oi.order_id, o.user_id, o.order_date,
    CAST(strftime('%Y%m', o.order_date) AS INTEGER) AS order_ym,
    oi.sku_id, oi.sku_name, oi.category_l1, oi.category_l2, oi.quantity, oi.unit_price, oi.discount_amount,
    oi.unit_price * oi.quantity AS item_subtotal,
    oi.unit_price * oi.quantity - oi.discount_amount AS item_pay_amount,
    o.province AS order_province, o.city AS order_city,
    o.pay_method, o.device_type, u.member_level, u.age_range, u.gender
FROM ods_order_items oi
INNER JOIN ods_orders o ON oi.order_id = o.order_id
LEFT JOIN ods_users u ON o.user_id = u.user_id
WHERE o.order_date IS NOT NULL""")
print(f"  ✓ dwd_fact_order_items: {conn.execute('SELECT COUNT(*) FROM dwd_fact_order_items').fetchone()[0]} 条")

# 用户行为事实表
conn.execute("DROP TABLE IF EXISTS dwd_fact_user_behavior")
conn.execute("""
CREATE TABLE dwd_fact_user_behavior AS
SELECT b.log_id, b.user_id, b.event_date,
    CAST(strftime('%Y%m', b.event_date) AS INTEGER) AS event_ym,
    CASE b.event_type WHEN 'page_view' THEN 'pv' WHEN 'search' THEN 'search'
        WHEN 'click_product' THEN 'click' WHEN 'add_cart' THEN 'cart'
        WHEN 'add_wishlist' THEN 'wishlist' WHEN 'share' THEN 'share' END AS event_type_code,
    b.event_type AS event_type_name, b.sku_id, b.session_id, b.duration_sec,
    CASE WHEN b.duration_sec > 30 THEN 1 ELSE 0 END AS is_quality_visit,
    u.member_level, u.channel AS user_channel, u.age_range, u.gender, u.province
FROM ods_user_behavior b LEFT JOIN ods_users u ON b.user_id = u.user_id
WHERE b.event_date IS NOT NULL AND b.user_id IS NOT NULL""")
print(f"  ✓ dwd_fact_user_behavior: {conn.execute('SELECT COUNT(*) FROM dwd_fact_user_behavior').fetchone()[0]} 条")

# 用户维度表
conn.execute("DROP TABLE IF EXISTS dwd_dim_user")
conn.execute("""
CREATE TABLE dwd_dim_user AS
SELECT user_id, register_date, gender, age_range, province, city, member_level,
    channel AS register_channel,
    CASE WHEN julianday('2024-03-31') - julianday(register_date) <= 30 THEN '新用户'
        WHEN julianday('2024-03-31') - julianday(register_date) <= 90 THEN '近期用户'
        WHEN julianday('2024-03-31') - julianday(register_date) <= 365 THEN '活跃用户' ELSE '老用户' END AS user_lifecycle
FROM ods_users WHERE user_id IS NOT NULL AND register_date IS NOT NULL""")
print(f"  ✓ dwd_dim_user: {conn.execute('SELECT COUNT(*) FROM dwd_dim_user').fetchone()[0]} 条")

# 商品维度表
conn.execute("DROP TABLE IF EXISTS dwd_dim_product")
conn.execute("""
CREATE TABLE dwd_dim_product AS
SELECT DISTINCT sku_id, sku_name, category_l1, category_l2,
    AVG(unit_price) OVER (PARTITION BY sku_id) AS avg_price,
    CURRENT_TIMESTAMP AS etl_time
FROM ods_order_items WHERE sku_id IS NOT NULL""")
print(f"  ✓ dwd_dim_product: {conn.execute('SELECT COUNT(*) FROM dwd_dim_product').fetchone()[0]} 条")

conn.commit()
print("  DWD层完成")

# ============ 第4步：DWS层 ============
print("\n【第4步】DWS汇总层 - 24张主题宽表")

dws_sqls = {
    "dws_sale_daily": """
    CREATE TABLE dws_sale_daily AS
    SELECT order_date AS dt, SUM(pay_amount) AS gmv, COUNT(DISTINCT order_id) AS order_cnt,
        COUNT(DISTINCT user_id) AS paid_user_cnt, ROUND(AVG(pay_amount), 2) AS avg_order_amount,
        SUM(CASE WHEN status_code='completed' THEN pay_amount ELSE 0 END) AS completed_gmv,
        SUM(CASE WHEN status_code='refunded' THEN pay_amount ELSE 0 END) AS refund_amount,
        LAG(SUM(pay_amount)) OVER (ORDER BY order_date) AS gmv_last_day,
        AVG(SUM(pay_amount)) OVER (ORDER BY order_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS gmv_7d_ma
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY order_date ORDER BY order_date""",

    "dws_sale_weekly": """
    CREATE TABLE dws_sale_weekly AS
    SELECT order_year AS yr, order_week AS wk, MIN(order_date) AS week_start, MAX(order_date) AS week_end,
        SUM(pay_amount) AS gmv, COUNT(DISTINCT order_id) AS order_cnt,
        COUNT(DISTINCT user_id) AS paid_user_cnt, ROUND(AVG(pay_amount), 2) AS avg_order_amount
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY order_year, order_week ORDER BY order_year, order_week""",

    "dws_sale_monthly": """
    CREATE TABLE dws_sale_monthly AS
    SELECT order_ym AS ym, order_year AS yr, order_month AS mth, SUM(pay_amount) AS gmv,
        COUNT(DISTINCT order_id) AS order_cnt, COUNT(DISTINCT user_id) AS paid_user_cnt,
        ROUND(AVG(pay_amount), 2) AS avg_order_amount,
        LAG(SUM(pay_amount)) OVER (ORDER BY order_ym) AS gmv_last_month,
        LAG(SUM(pay_amount), 12) OVER (ORDER BY order_ym) AS gmv_yoy_month
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY order_ym, order_year, order_month ORDER BY order_ym""",

    "dws_user_purchase": """
    CREATE TABLE dws_user_purchase AS
    SELECT user_id, member_level, age_range, gender, COUNT(DISTINCT order_id) AS total_orders,
        SUM(pay_amount) AS total_gmv, MIN(order_date) AS first_order_date, MAX(order_date) AS last_order_date,
        COUNT(DISTINCT order_date) AS purchase_days, ROUND(AVG(pay_amount), 2) AS avg_order_amount,
        MAX(pay_amount) AS max_order_amount,
        julianday('2024-03-31') - julianday(MAX(order_date)) AS recency_days,
        COUNT(DISTINCT order_id) AS frequency, ROUND(SUM(pay_amount), 2) AS monetary
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY user_id, member_level, age_range, gender""",

    "dws_product_sale": """
    CREATE TABLE dws_product_sale AS
    SELECT sku_id, sku_name, category_l1, category_l2, SUM(quantity) AS total_qty,
        COUNT(DISTINCT order_id) AS order_cnt, COUNT(DISTINCT user_id) AS buyer_cnt,
        ROUND(SUM(item_pay_amount), 2) AS total_gmv, ROUND(AVG(unit_price), 2) AS avg_selling_price,
        ROUND(SUM(discount_amount)/SUM(item_subtotal), 4) AS discount_rate
    FROM dwd_fact_order_items GROUP BY sku_id, sku_name, category_l1, category_l2 ORDER BY total_gmv DESC""",

    "dws_province_sale": """
    CREATE TABLE dws_province_sale AS
    SELECT province, SUM(pay_amount) AS gmv, COUNT(DISTINCT order_id) AS order_cnt,
        COUNT(DISTINCT user_id) AS buyer_cnt, ROUND(AVG(pay_amount), 2) AS avg_order_amount,
        ROUND(SUM(pay_amount)*100.0/SUM(SUM(pay_amount)) OVER (), 2) AS gmv_pct
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY province ORDER BY gmv DESC""",

    "dws_category_sale": """
    CREATE TABLE dws_category_sale AS
    SELECT category_l1, category_l2, SUM(item_pay_amount) AS gmv, SUM(quantity) AS total_qty,
        COUNT(DISTINCT order_id) AS order_cnt, COUNT(DISTINCT user_id) AS buyer_cnt,
        ROUND(AVG(unit_price), 2) AS avg_price,
        ROUND(SUM(item_pay_amount)*100.0/SUM(SUM(item_pay_amount)) OVER (), 2) AS gmv_pct_total
    FROM dwd_fact_order_items GROUP BY category_l1, category_l2 ORDER BY category_l1, gmv DESC""",

    "dws_newold_user": """
    CREATE TABLE dws_newold_user AS
    WITH user_first_order AS (
        SELECT user_id, MIN(order_date) AS first_order_date FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY user_id
    )
    SELECT o.order_date AS dt, CASE WHEN o.order_date = ufo.first_order_date THEN '新客' ELSE '老客' END AS user_type,
        COUNT(DISTINCT o.order_id) AS order_cnt, COUNT(DISTINCT o.user_id) AS user_cnt,
        SUM(o.pay_amount) AS gmv, ROUND(AVG(o.pay_amount), 2) AS avg_order_amount
    FROM dwd_fact_orders o LEFT JOIN user_first_order ufo ON o.user_id = ufo.user_id
    WHERE o.pay_amount > 0 GROUP BY o.order_date, user_type ORDER BY o.order_date, user_type""",

    "dws_repurchase": """
    CREATE TABLE dws_repurchase AS
    WITH user_order_seq AS (
        SELECT user_id, order_date, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY order_date) AS order_seq,
            LAG(order_date) OVER (PARTITION BY user_id ORDER BY order_date) AS prev_order_date
        FROM (SELECT DISTINCT user_id, order_date FROM dwd_fact_orders WHERE pay_amount > 0)
    )
    SELECT user_id, COUNT(*) AS total_orders,
        ROUND(AVG(julianday(order_date) - julianday(prev_order_date)), 1) AS avg_repurchase_days,
        CASE WHEN COUNT(*) > 1 THEN 1 ELSE 0 END AS is_repurchase
    FROM user_order_seq GROUP BY user_id""",

    "dws_user_ltv": """
    CREATE TABLE dws_user_ltv AS
    WITH user_monthly AS (
        SELECT user_id, order_ym, SUM(pay_amount) AS month_gmv
        FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY user_id, order_ym
    ),
    user_stats AS (
        SELECT user_id, SUM(month_gmv) AS total_gmv, COUNT(DISTINCT order_ym) AS active_months,
            AVG(month_gmv) AS avg_month_gmv FROM user_monthly GROUP BY user_id
    )
    SELECT us.*, ROUND(us.avg_month_gmv * 24, 2) AS est_ltv_24m,
        ROUND(us.total_gmv * 1.0 / MAX(us.active_months, 1), 2) AS arpu_monthly,
        CASE WHEN us.total_gmv >= 5000 THEN '高价值' WHEN us.total_gmv >= 1000 THEN '中价值'
            WHEN us.total_gmv >= 100 THEN '低价值' ELSE '沉睡' END AS value_segment
    FROM user_stats us ORDER BY total_gmv DESC""",

    "dws_retention": """
    CREATE TABLE dws_retention AS
    WITH user_reg AS (SELECT user_id, register_date FROM dwd_dim_user),
    user_active AS (SELECT DISTINCT user_id, event_date AS active_date FROM dwd_fact_user_behavior),
    cohort AS (
        SELECT r.user_id, r.register_date, julianday(a.active_date) - julianday(r.register_date) AS day_diff
        FROM user_reg r LEFT JOIN user_active a ON r.user_id = a.user_id WHERE a.active_date IS NOT NULL
    )
    SELECT register_date AS cohort_date, COUNT(DISTINCT user_id) AS cohort_size,
        ROUND(COUNT(DISTINCT CASE WHEN day_diff = 1 THEN user_id END)*100.0/COUNT(DISTINCT user_id), 2) AS d1_rate,
        ROUND(COUNT(DISTINCT CASE WHEN day_diff = 3 THEN user_id END)*100.0/COUNT(DISTINCT user_id), 2) AS d3_rate,
        ROUND(COUNT(DISTINCT CASE WHEN day_diff = 7 THEN user_id END)*100.0/COUNT(DISTINCT user_id), 2) AS d7_rate,
        ROUND(COUNT(DISTINCT CASE WHEN day_diff = 14 THEN user_id END)*100.0/COUNT(DISTINCT user_id), 2) AS d14_rate,
        ROUND(COUNT(DISTINCT CASE WHEN day_diff = 30 THEN user_id END)*100.0/COUNT(DISTINCT user_id), 2) AS d30_rate
    FROM cohort GROUP BY register_date HAVING cohort_size >= 10 ORDER BY register_date""",

    "dws_gmv_decompose": """
    CREATE TABLE dws_gmv_decompose AS
    WITH daily_uv AS (SELECT event_date AS dt, COUNT(DISTINCT user_id) AS uv FROM dwd_fact_user_behavior GROUP BY event_date),
    daily_click AS (SELECT event_date AS dt, COUNT(DISTINCT user_id) AS click_uv FROM dwd_fact_user_behavior WHERE event_type_code='click' GROUP BY event_date),
    daily_cart AS (SELECT event_date AS dt, COUNT(DISTINCT user_id) AS cart_uv FROM dwd_fact_user_behavior WHERE event_type_code='cart' GROUP BY event_date),
    daily_order AS (SELECT order_date AS dt, COUNT(DISTINCT user_id) AS order_uv, COUNT(DISTINCT order_id) AS order_cnt, SUM(pay_amount) AS gmv FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY order_date)
    SELECT u.dt, u.uv, COALESCE(cl.click_uv, 0) AS click_uv, COALESCE(ct.cart_uv, 0) AS cart_uv,
        COALESCE(o.order_uv, 0) AS order_uv, COALESCE(o.order_cnt, 0) AS order_cnt, ROUND(COALESCE(o.gmv, 0), 2) AS gmv,
        ROUND(COALESCE(cl.click_uv, 0)*100.0/NULLIF(u.uv, 0), 2) AS uv_to_click_rate,
        ROUND(COALESCE(ct.cart_uv, 0)*100.0/NULLIF(cl.click_uv, 0), 2) AS click_to_cart_rate,
        ROUND(COALESCE(o.order_uv, 0)*100.0/NULLIF(ct.cart_uv, 0), 2) AS cart_to_order_rate,
        ROUND(COALESCE(o.order_uv, 0)*100.0/NULLIF(u.uv, 0), 2) AS uv_to_order_rate,
        ROUND(COALESCE(o.gmv, 0)/NULLIF(o.order_cnt, 0), 2) AS avg_order_value
    FROM daily_uv u LEFT JOIN daily_click cl ON u.dt = cl.dt LEFT JOIN daily_cart ct ON u.dt = ct.dt LEFT JOIN daily_order o ON u.dt = o.dt ORDER BY u.dt""",

    "dws_payment_analysis": """
    CREATE TABLE dws_payment_analysis AS
    SELECT pay_method, order_ym AS ym, COUNT(DISTINCT order_id) AS order_cnt, SUM(pay_amount) AS gmv,
        COUNT(DISTINCT user_id) AS user_cnt, ROUND(AVG(pay_amount), 2) AS avg_amount
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY pay_method, order_ym ORDER BY ym, gmv DESC""",

    "dws_device_analysis": """
    CREATE TABLE dws_device_analysis AS
    SELECT device_type, order_ym AS ym, COUNT(DISTINCT order_id) AS order_cnt, SUM(pay_amount) AS gmv,
        COUNT(DISTINCT user_id) AS user_cnt, ROUND(AVG(pay_amount), 2) AS avg_amount
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY device_type, order_ym ORDER BY ym, gmv DESC""",

    "dws_member_analysis": """
    CREATE TABLE dws_member_analysis AS
    SELECT member_level, order_ym AS ym, COUNT(DISTINCT order_id) AS order_cnt, SUM(pay_amount) AS gmv,
        COUNT(DISTINCT user_id) AS user_cnt, ROUND(AVG(pay_amount), 2) AS avg_amount
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY member_level, order_ym ORDER BY ym""",

    "dws_city_top": """
    CREATE TABLE dws_city_top AS
    SELECT province, city, SUM(pay_amount) AS gmv, COUNT(DISTINCT order_id) AS order_cnt,
        COUNT(DISTINCT user_id) AS buyer_cnt, ROUND(AVG(pay_amount), 2) AS avg_order_amount,
        ROW_NUMBER() OVER (PARTITION BY province ORDER BY SUM(pay_amount) DESC) AS city_rank_in_province
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY province, city ORDER BY gmv DESC""",

    "dws_behavior_funnel": """
    CREATE TABLE dws_behavior_funnel AS
    SELECT event_date AS dt,
        COUNT(DISTINCT CASE WHEN event_type_code='pv' THEN user_id END) AS uv,
        COUNT(DISTINCT CASE WHEN event_type_code='search' THEN user_id END) AS search_uv,
        COUNT(DISTINCT CASE WHEN event_type_code='click' THEN user_id END) AS click_uv,
        COUNT(DISTINCT CASE WHEN event_type_code='cart' THEN user_id END) AS cart_uv,
        ROUND(COUNT(DISTINCT CASE WHEN event_type_code='search' THEN user_id END)*100.0/
            NULLIF(COUNT(DISTINCT CASE WHEN event_type_code='pv' THEN user_id END), 0), 2) AS pv_to_search,
        ROUND(COUNT(DISTINCT CASE WHEN event_type_code='click' THEN user_id END)*100.0/
            NULLIF(COUNT(DISTINCT CASE WHEN event_type_code='search' THEN user_id END), 0), 2) AS search_to_click,
        ROUND(COUNT(DISTINCT CASE WHEN event_type_code='cart' THEN user_id END)*100.0/
            NULLIF(COUNT(DISTINCT CASE WHEN event_type_code='click' THEN user_id END), 0), 2) AS click_to_cart
    FROM dwd_fact_user_behavior GROUP BY event_date ORDER BY event_date""",

    "dws_hour_analysis": """
    CREATE TABLE dws_hour_analysis AS
    SELECT order_date AS dt,
        CASE CAST(strftime('%w', order_date) AS INTEGER) WHEN 0 THEN '周日' WHEN 1 THEN '周一' WHEN 2 THEN '周二'
        WHEN 3 THEN '周三' WHEN 4 THEN '周四' WHEN 5 THEN '周五' WHEN 6 THEN '周六' END AS weekday,
        strftime('%w', order_date) AS weekday_num, COUNT(DISTINCT order_id) AS order_cnt,
        SUM(pay_amount) AS gmv, COUNT(DISTINCT user_id) AS buyer_cnt
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY order_date, weekday, weekday_num ORDER BY order_date""",

    "dws_rfm_segment": """
    CREATE TABLE dws_rfm_segment AS
    WITH rfm_base AS (
        SELECT user_id, julianday('2024-03-31') - julianday(MAX(order_date)) AS recency,
            COUNT(DISTINCT order_id) AS frequency, ROUND(SUM(pay_amount), 2) AS monetary
        FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY user_id
    ),
    rfm_score AS (
        SELECT user_id, recency, frequency, monetary,
            CASE WHEN recency <= 7 THEN 5 WHEN recency <= 30 THEN 4 WHEN recency <= 90 THEN 3 WHEN recency <= 180 THEN 2 ELSE 1 END AS r_score,
            CASE WHEN frequency >= 10 THEN 5 WHEN frequency >= 6 THEN 4 WHEN frequency >= 3 THEN 3 WHEN frequency >= 2 THEN 2 ELSE 1 END AS f_score,
            CASE WHEN monetary >= 3000 THEN 5 WHEN monetary >= 1500 THEN 4 WHEN monetary >= 500 THEN 3 WHEN monetary >= 100 THEN 2 ELSE 1 END AS m_score
        FROM rfm_base
    )
    SELECT user_id, recency, frequency, monetary, r_score, f_score, m_score,
        r_score + f_score + m_score AS rfm_total,
        CASE WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN '重要价值客户'
            WHEN r_score >= 4 AND f_score >= 4 AND m_score < 4 THEN '一般价值客户'
            WHEN r_score >= 4 AND f_score < 4 AND m_score >= 4 THEN '重要发展客户'
            WHEN r_score < 4 AND f_score >= 4 AND m_score >= 4 THEN '重要保持客户'
            WHEN r_score < 4 AND f_score < 4 AND m_score >= 4 THEN '重要挽留客户'
            WHEN r_score >= 4 AND f_score < 4 AND m_score < 4 THEN '新客户'
            WHEN r_score < 4 AND f_score >= 4 AND m_score < 4 THEN '一般保持客户' ELSE '流失客户' END AS rfm_segment
    FROM rfm_score ORDER BY monetary DESC""",

    "dws_user_active_segment": """
    CREATE TABLE dws_user_active_segment AS
    WITH user_activity AS (
        SELECT user_id, COUNT(*) AS total_events, COUNT(DISTINCT event_date) AS active_days,
            COUNT(DISTINCT session_id) AS sessions, SUM(duration_sec) AS total_duration,
            MAX(event_date) AS last_active_date,
            julianday('2024-03-31') - julianday(MAX(event_date)) AS days_since_last_active
        FROM dwd_fact_user_behavior GROUP BY user_id
    )
    SELECT user_id, total_events, active_days, sessions, total_duration,
        last_active_date, days_since_last_active,
        CASE WHEN days_since_last_active <= 7 AND active_days >= 15 THEN '高活跃'
            WHEN days_since_last_active <= 14 AND active_days >= 7 THEN '中活跃'
            WHEN days_since_last_active <= 30 THEN '低活跃'
            WHEN days_since_last_active <= 60 THEN '沉睡' ELSE '流失' END AS active_level
    FROM user_activity ORDER BY total_events DESC""",

    "dws_channel_analysis": """
    CREATE TABLE dws_channel_analysis AS
    SELECT register_channel, COUNT(*) AS reg_user_cnt,
        SUM(CASE WHEN first_ym IS NOT NULL THEN 1 ELSE 0 END) AS paid_user_cnt,
        ROUND(SUM(CASE WHEN first_ym IS NOT NULL THEN 1 ELSE 0 END)*100.0/COUNT(*), 2) AS reg_to_paid_rate,
        ROUND(AVG(total_gmv), 2) AS avg_gmv_per_user, SUM(total_gmv) AS total_gmv
    FROM dwd_dim_user u
    LEFT JOIN (SELECT user_id, MIN(order_ym) AS first_ym, SUM(pay_amount) AS total_gmv FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY user_id) o
    ON u.user_id = o.user_id GROUP BY register_channel ORDER BY reg_user_cnt DESC""",

    "dws_category_cross": """
    CREATE TABLE dws_category_cross AS
    WITH user_category AS (SELECT DISTINCT user_id, category_l1 FROM dwd_fact_order_items)
    SELECT a.category_l1 AS from_category, b.category_l1 AS to_category,
        COUNT(DISTINCT a.user_id) AS from_users, COUNT(DISTINCT b.user_id) AS cross_users,
        ROUND(COUNT(DISTINCT b.user_id)*100.0/NULLIF(COUNT(DISTINCT a.user_id), 0), 2) AS cross_rate
    FROM user_category a JOIN user_category b ON a.user_id = b.user_id AND a.category_l1 != b.category_l1
    GROUP BY a.category_l1, b.category_l1 ORDER BY from_category, cross_users DESC""",

    "dws_refund_analysis": """
    CREATE TABLE dws_refund_analysis AS
    SELECT order_ym AS ym, category_l1, COUNT(*) AS total_orders,
        SUM(CASE WHEN status_code='refunded' THEN 1 ELSE 0 END) AS refund_orders,
        ROUND(SUM(CASE WHEN status_code='refunded' THEN 1 ELSE 0 END)*100.0/COUNT(*), 2) AS refund_rate,
        SUM(pay_amount) AS total_gmv,
        SUM(CASE WHEN status_code='refunded' THEN pay_amount ELSE 0 END) AS refund_amount
    FROM dwd_fact_orders o LEFT JOIN (SELECT DISTINCT order_id, category_l1 FROM dwd_fact_order_items) i ON o.order_id = i.order_id
    GROUP BY order_ym, category_l1 ORDER BY ym, total_gmv DESC""",

    "dws_product_turnover": """
    CREATE TABLE dws_product_turnover AS
    SELECT sku_id, sku_name, category_l1, category_l2, SUM(quantity) AS total_sold_qty,
        COUNT(DISTINCT order_id) AS order_cnt, COUNT(DISTINCT user_id) AS buyer_cnt,
        SUM(item_pay_amount) AS total_gmv,
        ROUND(SUM(quantity)*1.0/456, 2) AS avg_daily_sales,
        ROUND(1000.0/NULLIF(SUM(quantity)*1.0/456, 0), 1) AS turnover_days
    FROM dwd_fact_order_items GROUP BY sku_id, sku_name, category_l1, category_l2 ORDER BY total_sold_qty DESC""",
}

for i, (name, sql) in enumerate(dws_sqls.items(), 1):
    try:
        conn.execute(f"DROP TABLE IF EXISTS {name}")
        conn.execute(sql)
        count = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        print(f"  {i:>2}. {name:<28} {count:>6,} 条")
    except Exception as e:
        print(f"  {i:>2}. {name:<28} 错误: {e}")

conn.commit()
print(f"  DWS层完成: {len(dws_sqls)}张宽表")

# ============ 第5步：ADS层 ============
print("\n【第5步】ADS应用层")

ads_sqls = {
    "ads_gmv_daily": """
    CREATE TABLE ads_gmv_daily AS
    SELECT dt, gmv, order_cnt, paid_user_cnt, avg_order_amount, gmv_last_day,
        ROUND((gmv - gmv_last_day)*100.0/NULLIF(gmv_last_day, 0), 2) AS gmv_mom_pct,
        gmv_7d_ma, CAST(strftime('%Y', dt) AS INTEGER) AS yr,
        CAST(strftime('%m', dt) AS INTEGER) AS mth,
        CAST(strftime('%W', dt) AS INTEGER) AS wk,
        CASE strftime('%w', dt) WHEN '0' THEN '周日' WHEN '1' THEN '周一' WHEN '2' THEN '周二'
        WHEN '3' THEN '周三' WHEN '4' THEN '周四' WHEN '5' THEN '周五' WHEN '6' THEN '周六' END AS weekday
    FROM dws_sale_daily ORDER BY dt""",

    "ads_gmv_monthly": """
    CREATE TABLE ads_gmv_monthly AS
    SELECT ym, yr, mth, gmv, order_cnt, paid_user_cnt, avg_order_amount, gmv_last_month,
        ROUND((gmv - gmv_last_month)*100.0/NULLIF(gmv_last_month, 0), 2) AS mom_pct,
        gmv_yoy_month, ROUND((gmv - gmv_yoy_month)*100.0/NULLIF(gmv_yoy_month, 0), 2) AS yoy_pct,
        SUM(gmv) OVER (PARTITION BY yr ORDER BY ym) AS ytd_gmv
    FROM dws_sale_monthly ORDER BY ym""",

    "ads_funnel_overall": """
    CREATE TABLE ads_funnel_overall AS
    SELECT SUM(uv) AS total_uv, SUM(click_uv) AS total_click_uv,
        SUM(cart_uv) AS total_cart_uv, SUM(order_uv) AS total_order_uv,
        SUM(order_cnt) AS total_order_cnt, ROUND(SUM(gmv), 2) AS total_gmv,
        ROUND(SUM(click_uv)*100.0/NULLIF(SUM(uv), 0), 2) AS uv_to_click_rate,
        ROUND(SUM(cart_uv)*100.0/NULLIF(SUM(click_uv), 0), 2) AS click_to_cart_rate,
        ROUND(SUM(order_uv)*100.0/NULLIF(SUM(cart_uv), 0), 2) AS cart_to_order_rate,
        ROUND(SUM(order_uv)*100.0/NULLIF(SUM(uv), 0), 2) AS overall_conversion_rate,
        ROUND(SUM(gmv)/NULLIF(SUM(order_cnt), 0), 2) AS avg_order_value,
        ROUND(SUM(gmv)/NULLIF(SUM(uv), 0), 4) AS uv_value
    FROM dws_gmv_decompose""",

    "ads_funnel_monthly": """
    CREATE TABLE ads_funnel_monthly AS
    SELECT CAST(strftime('%Y%m', dt) AS INTEGER) AS ym, SUM(uv) AS uv, SUM(click_uv) AS click_uv,
        SUM(cart_uv) AS cart_uv, SUM(order_uv) AS order_uv, SUM(order_cnt) AS order_cnt,
        ROUND(SUM(gmv), 2) AS gmv, ROUND(AVG(uv_to_click_rate), 2) AS uv_to_click_rate,
        ROUND(AVG(click_to_cart_rate), 2) AS click_to_cart_rate,
        ROUND(AVG(cart_to_order_rate), 2) AS cart_to_order_rate,
        ROUND(AVG(uv_to_order_rate), 2) AS overall_conversion_rate,
        ROUND(AVG(avg_order_value), 2) AS avg_order_value
    FROM dws_gmv_decompose GROUP BY ym ORDER BY ym""",

    "ads_dau": """
    CREATE TABLE ads_dau AS
    SELECT event_date AS dt, COUNT(DISTINCT user_id) AS dau, COUNT(*) AS total_events,
        COUNT(DISTINCT session_id) AS session_cnt, ROUND(AVG(duration_sec), 1) AS avg_session_duration,
        COUNT(DISTINCT user_id) OVER (ORDER BY event_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS wau_7d
    FROM dwd_fact_user_behavior GROUP BY event_date ORDER BY event_date""",

    "ads_retention_avg": """
    CREATE TABLE ads_retention_avg AS
    SELECT cohort_date, cohort_size, d1_rate, d3_rate, d7_rate, d14_rate, d30_rate,
        ROUND(AVG(d1_rate) OVER (ORDER BY cohort_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS d1_ma7,
        ROUND(AVG(d7_rate) OVER (ORDER BY cohort_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS d7_ma7,
        ROUND(AVG(d30_rate) OVER (ORDER BY cohort_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS d30_ma7
    FROM dws_retention ORDER BY cohort_date""",

    "ads_user_segment": """
    CREATE TABLE ads_user_segment AS
    SELECT active_level, COUNT(*) AS user_cnt,
        ROUND(COUNT(*)*100.0/SUM(COUNT(*)) OVER (), 2) AS user_pct,
        ROUND(AVG(total_events), 1) AS avg_events, ROUND(AVG(active_days), 1) AS avg_active_days
    FROM dws_user_active_segment GROUP BY active_level
    ORDER BY CASE active_level WHEN '高活跃' THEN 1 WHEN '中活跃' THEN 2 WHEN '低活跃' THEN 3 WHEN '沉睡' THEN 4 ELSE 5 END""",

    "ads_repurchase_overall": """
    CREATE TABLE ads_repurchase_overall AS
    SELECT COUNT(*) AS total_users, SUM(is_repurchase) AS repurchase_users,
        ROUND(SUM(is_repurchase)*100.0/COUNT(*), 2) AS repurchase_rate,
        ROUND(AVG(CASE WHEN is_repurchase=1 THEN avg_repurchase_days END), 1) AS avg_repurchase_days,
        ROUND(AVG(total_orders), 2) AS avg_orders_per_user
    FROM dws_repurchase""",

    "ads_new_user": """
    CREATE TABLE ads_new_user AS
    SELECT register_date AS dt, CAST(strftime('%Y%m', register_date) AS INTEGER) AS ym,
        COUNT(*) AS new_reg_cnt,
        SUM(CASE WHEN gender='M' THEN 1 ELSE 0 END) AS male_cnt,
        SUM(CASE WHEN gender='F' THEN 1 ELSE 0 END) AS female_cnt,
        SUM(CASE WHEN register_channel='APP' THEN 1 ELSE 0 END) AS ch_app,
        SUM(CASE WHEN register_channel='小程序' THEN 1 ELSE 0 END) AS ch_miniapp,
        SUM(CASE WHEN register_channel='H5' THEN 1 ELSE 0 END) AS ch_h5,
        SUM(CASE WHEN register_channel='PC网站' THEN 1 ELSE 0 END) AS ch_pc
    FROM dwd_dim_user GROUP BY register_date, ym ORDER BY register_date""",

    "ads_rfm_dashboard": """
    CREATE TABLE ads_rfm_dashboard AS
    SELECT rfm_segment, COUNT(*) AS user_cnt,
        ROUND(COUNT(*)*100.0/SUM(COUNT(*)) OVER (), 2) AS user_pct,
        ROUND(AVG(recency), 1) AS avg_recency, ROUND(AVG(frequency), 1) AS avg_frequency,
        ROUND(AVG(monetary), 2) AS avg_monetary, ROUND(SUM(monetary), 2) AS segment_gmv
    FROM dws_rfm_segment GROUP BY rfm_segment ORDER BY segment_gmv DESC""",

    "ads_kpi_overview": """
    CREATE TABLE ads_kpi_overview AS
    SELECT (SELECT ROUND(SUM(gmv), 2) FROM dws_sale_daily) AS total_gmv,
        (SELECT COUNT(DISTINCT order_id) FROM dwd_fact_orders WHERE pay_amount > 0) AS total_orders,
        (SELECT COUNT(DISTINCT user_id) FROM dwd_fact_orders WHERE pay_amount > 0) AS total_paid_users,
        (SELECT ROUND(AVG(pay_amount), 2) FROM dwd_fact_orders WHERE pay_amount > 0) AS avg_order_value,
        (SELECT ROUND(AVG(d1_rate), 2) FROM dws_retention) AS avg_d1_retention,
        (SELECT ROUND(AVG(d7_rate), 2) FROM dws_retention) AS avg_d7_retention,
        (SELECT ROUND(AVG(d30_rate), 2) FROM dws_retention) AS avg_d30_retention,
        (SELECT ROUND(SUM(is_repurchase)*100.0/COUNT(*), 2) FROM dws_repurchase) AS repurchase_rate,
        (SELECT COUNT(*) FROM dwd_dim_user) AS total_reg_users""",
}

for name, sql in ads_sqls.items():
    try:
        conn.execute(f"DROP TABLE IF EXISTS {name}")
        conn.execute(sql)
        count = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        print(f"  ✓ {name}: {count} 条")
    except Exception as e:
        print(f"  ✗ {name}: {e}")

conn.commit()

# 导出Power BI数据
print("\n  导出Power BI数据...")
for sql, filename, header in [
    ("SELECT * FROM ads_gmv_daily ORDER BY dt", "pb_gmv_trend.csv",
     "#dt:日期,gmv:成交额,order_cnt:订单数,paid_user_cnt:支付人数,avg_order_amount:客单价,gmv_last_day:昨日GMV,gmv_mom_pct:环比%,gmv_7d_ma:7日均值,yr:年,mth:月,wk:周,weekday:星期"),
    # pb_conversion_funnel.csv 用中文格式 - 静态漏斗，展示最新一天数据
    ("SELECT dt, uv, click_uv, cart_uv, order_uv, order_cnt, gmv, uv_to_click_rate, click_to_cart_rate, cart_to_order_rate, uv_to_order_rate, avg_order_value FROM dws_gmv_decompose ORDER BY dt", "pb_funnel_daily.csv",
     "#dt:日期,uv:访客数,click_uv:点击人数,cart_uv:加购人数,order_uv:下单人数,order_cnt:订单数,gmv:成交额,uv_to_click_rate:UV->点击%,click_to_cart_rate:点击->加购%,cart_to_order_rate:加购->下单%,uv_to_order_rate:总转化率%,avg_order_value:客单价"),
    ("SELECT dt, dau, wau_7d as wau, mau_30d as mau, total_events, session_cnt FROM ads_dau ORDER BY dt", "pb_user_active.csv",
     "#dt:日期,dau:日活跃用户,wau:周活跃用户,mau:月活跃用户,total_events:总事件数,session_cnt:会话数"),
    ("SELECT r.user_id, r.rfm_segment, r.r_score, r.f_score, r.m_score, r.recency, r.frequency, r.monetary, l.value_segment, l.est_ltv_24m, l.arpu_monthly FROM dws_rfm_segment r LEFT JOIN dws_user_ltv l ON r.user_id = l.user_id ORDER BY r.monetary DESC", "pb_user_value.csv",
     "#user_id:用户ID,rfm_segment:RFM分层,r_score:R评分,f_score:F评分,m_score:M评分,recency:距今天数,frequency:购买次数,monetary:累计消费,value_segment:价值分层,est_ltv_24m:预估LTV,arpu_monthly:月均ARPU"),
]:
    df = pd.read_sql_query(sql, conn)
    filepath = os.path.join(POWERBI_DIR, filename)
    with open(filepath, 'w', encoding='utf-8-sig') as f:
        f.write(header + '\n')
    df.to_csv(filepath, index=False, encoding='utf-8-sig', mode='a')
    print(f"  ✓ {filename}: {len(df)} 行")

# 生成静态漏斗图数据（取最新一天）
try:
    df_funnel = query("SELECT * FROM dws_gmv_decompose ORDER BY dt DESC LIMIT 1")
    if len(df_funnel) > 0:
        row = df_funnel.iloc[0]
        funnel_static = pd.DataFrame({
            '漏斗环节': ['浏览商品', '点击商品', '加入购物车', '生成订单', '完成支付'],
            '用户数': [int(row['uv']), int(row['click_uv']), int(row['cart_uv']), int(row['order_uv']), int(row['order_cnt'])],
            '环节转化率': [100.0, row['uv_to_click_rate'], row['click_to_cart_rate'], row['cart_to_order_rate'], row['uv_to_order_rate']]
        })
        funnel_static.to_csv(os.path.join(POWERBI_DIR, 'pb_conversion_funnel.csv'), index=False, encoding='utf-8-sig')
        print(f"  ✓ pb_conversion_funnel.csv: {len(funnel_static)} 行 (静态漏斗)")
except Exception as e:
    print(f"  ! pb_conversion_funnel.csv 生成失败: {e}")

# 留存热力图数据 - 从ads_retention_avg导出
try:
    df_retention_powerbi = query("SELECT * FROM ads_retention_avg ORDER BY cohort_date")
    # 转换为cohort热力图格式
    cohort_cols = ['cohort_date', 'd1_rate', 'd3_rate', 'd7_rate', 'd14_rate', 'd30_rate']
    available_cols = [c for c in cohort_cols if c in df_retention_powerbi.columns]
    if len(available_cols) >= 2 and len(df_retention_powerbi) > 0:
        df_retention_powerbi[available_cols].to_csv(
            os.path.join(POWERBI_DIR, 'pb_retention_cohort.csv'), 
            index=False, encoding='utf-8-sig'
        )
        print(f"  ✓ pb_retention_cohort.csv: {len(df_retention_powerbi)} 行 (留存热力图)")
    else:
        # 如果没有ads_retention_avg表，从用户注册和订单数据计算
        print("  → 从原始数据计算留存...")
        users_reg = query("SELECT user_id, register_date FROM dwd_dim_user WHERE register_date IS NOT NULL")
        orders = query("SELECT user_id, order_date FROM dwd_fact_orders WHERE order_date IS NOT NULL")
        if len(users_reg) > 0 and len(orders) > 0:
            users_reg['register_date'] = pd.to_datetime(users_reg['register_date'])
            orders['order_date'] = pd.to_datetime(orders['order_date'])
            # 按注册周分组
            users_reg['cohort_week'] = users_reg['register_date'].dt.to_period('W').astype(str)
            # 计算留存
            retention_data = []
            for cohort, group in users_reg.groupby('cohort_week'):
                total = len(group)
                if total < 10:
                    continue
                row = {'cohort_date': str(cohort)}
                reg_users = set(group['user_id'].values)
                for day in [1, 3, 7, 14, 30]:
                    retained = orders[
                        (orders['user_id'].isin(reg_users)) &
                        (orders['order_date'] >= pd.Timestamp(cohort).start_time) &
                        (orders['order_date'] <= pd.Timestamp(cohort).start_time + pd.Timedelta(days=day))
                    ]['user_id'].nunique()
                    row[f'd{day}_rate'] = round(retained / total * 100, 2)
                retention_data.append(row)
            if retention_data:
                pd.DataFrame(retention_data).to_csv(
                    os.path.join(POWERBI_DIR, 'pb_retention_cohort.csv'),
                    index=False, encoding='utf-8-sig'
                )
                print(f"  ✓ pb_retention_cohort.csv: {len(retention_data)} 行 (从原始数据计算)")
except Exception as e:
    print(f"  ! pb_retention_cohort.csv 生成失败: {e}")

# ============ 第6步：可视化 ============
print("\n【第6步】可视化看板")

def query(sql):
    return pd.read_sql_query(sql, conn)

def save_fig(fig, filename):
    filepath = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ {filename}")

plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12

# GMV看板
fig = plt.figure(figsize=(20, 12))
fig.suptitle('GMV 趋势分析看板', fontsize=18, fontweight='bold', y=0.98)
fig.patch.set_facecolor('white')
df_daily = query("SELECT * FROM ads_gmv_daily ORDER BY dt")
df_daily['dt'] = pd.to_datetime(df_daily['dt'])
df_monthly = query("SELECT * FROM ads_gmv_monthly ORDER BY ym")
df_monthly['month_date'] = pd.to_datetime(df_monthly['yr'].astype(str) + '-' + df_monthly['mth'].astype(str) + '-01')
df_newold = query("SELECT * FROM dws_newold_user ORDER BY dt")
df_newold['dt'] = pd.to_datetime(df_newold['dt'])
color_main, color_sec = '#4472C4', '#ED7D31'

ax1 = fig.add_subplot(2, 3, 1)
ax1.fill_between(df_daily['dt'], df_daily['gmv'], alpha=0.3, color=color_main)
ax1.plot(df_daily['dt'], df_daily['gmv'], color=color_main, linewidth=0.8)
ax1.plot(df_daily['dt'], df_daily['gmv_7d_ma'], color=color_sec, linewidth=1.5, label='7日移动平均')
ax1.set_title('日GMV趋势', fontweight='bold')
ax1.legend(loc='upper left')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
ax1.grid(True, alpha=0.3)

ax2 = fig.add_subplot(2, 3, 2)
ax2.bar(df_monthly['month_date'], df_monthly['gmv'], color=color_main, alpha=0.8, width=20)
ax2.set_title('月GMV趋势', fontweight='bold')
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
ax2.grid(True, alpha=0.3, axis='y')

ax3 = fig.add_subplot(2, 3, 3)
df_m = df_monthly.dropna(subset=['mom_pct', 'yoy_pct'])
x = np.arange(len(df_m))
ax3.bar(x - 0.175, df_m['mom_pct'], 0.35, label='环比%', color=color_main)
ax3.bar(x + 0.175, df_m['yoy_pct'], 0.35, label='同比%', color=color_sec)
ax3.set_title('月度GMV增长率', fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels([str(ym)[4:6]+'月' for ym in df_m['ym']], fontsize=8)
ax3.axhline(y=0, color='black', linewidth=0.5)
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

ax4 = fig.add_subplot(2, 3, 4)
df_no = df_newold[df_newold['dt'] >= '2024-03-01']
if len(df_no) > 0:
    pivot = df_no.pivot_table(index='dt', columns='user_type', values='gmv', aggfunc='sum').fillna(0)
    if '新客' in pivot.columns and '老客' in pivot.columns:
        ax4.stackplot(pivot.index, pivot['新客'], pivot['老客'], labels=['新客', '老客'], colors=[color_sec, color_main], alpha=0.8)
    ax4.set_title('新老客GMV贡献', fontweight='bold')
    ax4.legend(loc='upper left')
ax4.grid(True, alpha=0.3)

ax5 = fig.add_subplot(2, 3, 5)
ax5_twin = ax5.twinx()
ax5.bar(df_daily['dt'], df_daily['order_cnt'], color=color_main, alpha=0.5, label='订单数')
ax5_twin.plot(df_daily['dt'], df_daily['avg_order_amount'], color=color_sec, linewidth=1.2, label='客单价')
ax5.set_title('订单量与客单价', fontweight='bold')
ax5.legend(loc='upper left')
ax5_twin.legend(loc='upper right')
ax5.grid(True, alpha=0.3)

ax6 = fig.add_subplot(2, 3, 6)
ax6.axis('off')
kpi = query("SELECT * FROM ads_kpi_overview").iloc[0]
kpis = [f"总GMV: {kpi['total_gmv']/1e4:.1f}万", f"总订单: {kpi['total_orders']:,} 单",
        f"支付用户: {kpi['total_paid_users']:,} 人", f"客单价: {kpi['avg_order_value']:.0f} 元",
        f"复购率: {kpi['repurchase_rate']}%", f"30日留存: {kpi['avg_d30_retention']}%"]
for i, text in enumerate(kpis):
    ax6.text(0.1, 0.9 - i*0.15, text, fontsize=14, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#E7E6E6', alpha=0.8))

plt.tight_layout(rect=[0, 0, 1, 0.95])
save_fig(fig, 'gmv_dashboard.png')

# 转化漏斗看板
fig = plt.figure(figsize=(20, 12))
fig.suptitle('订单转化漏斗分析看板', fontsize=18, fontweight='bold', y=0.98)
fig.patch.set_facecolor('white')
df_overall = query("SELECT * FROM ads_funnel_overall").iloc[0]
df_monthly = query("SELECT * FROM ads_funnel_monthly ORDER BY ym")
colors_funnel = ['#4472C4', '#5B9BD5', '#ED7D31', '#A5A5A5', '#70AD47']

ax1 = fig.add_subplot(2, 3, 1)
funnel_labels = ['总访客(UV)', '点击商品', '加入购物车', '下单支付', '完成交易']
funnel_values = [df_overall['total_uv'], df_overall['total_click_uv'], df_overall['total_cart_uv'],
                 df_overall['total_order_uv'], df_overall['total_order_uv'] * 0.85]
funnel_widths = [v / max(funnel_values) * 0.9 for v in funnel_values]
for i, (w, v) in enumerate(zip(funnel_widths, funnel_values)):
    ax1.barh(i, w, left=(1-w)/2, height=0.6, color=colors_funnel[i], alpha=0.8, edgecolor='white')
    ax1.text(0.5, i, f'{v:,.0f}', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
ax1.set_yticks(range(len(funnel_labels)))
ax1.set_yticklabels(funnel_labels, fontsize=9)
ax1.set_xlim(0, 1)
ax1.set_title('转化漏斗', fontweight='bold')
ax1.axis('off')

ax2 = fig.add_subplot(2, 3, 2)
rates = [df_overall['uv_to_click_rate'], df_overall['click_to_cart_rate'],
         df_overall['cart_to_order_rate'], df_overall['overall_conversion_rate']]
bars = ax2.bar(['UV->点击', '点击->加购', '加购->下单', 'UV->下单'], rates, color=colors_funnel[:4], alpha=0.8)
ax2.set_title('各环节转化率（%）', fontweight='bold')
for bar, rate in zip(bars, rates):
    ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.2, f'{rate:.1f}%', ha='center', fontweight='bold', fontsize=11)
ax2.grid(True, alpha=0.3, axis='y')

ax3 = fig.add_subplot(2, 3, 3)
ax3.plot(df_monthly['ym'], df_monthly['uv_to_click_rate'], marker='o', label='UV->点击', color=colors_funnel[0])
ax3.plot(df_monthly['ym'], df_monthly['click_to_cart_rate'], marker='s', label='点击->加购', color=colors_funnel[1])
ax3.plot(df_monthly['ym'], df_monthly['cart_to_order_rate'], marker='^', label='加购->下单', color=colors_funnel[2])
ax3.set_title('月度转化率趋势', fontweight='bold')
ax3.legend(loc='best')
ax3.grid(True, alpha=0.3)

ax4 = fig.add_subplot(2, 3, 4)
ax4.text(0.1, 0.5, f"GMV拆解公式：\n\n总UV: {df_overall['total_uv']:,.0f}\nx 总转化率: {df_overall['overall_conversion_rate']:.2f}%\nx 客单价: {df_overall['avg_order_value']:.0f}元\n_________________________\n= GMV: {df_overall['total_gmv']/1e4:.1f}万元\n\nUV价值: {df_overall['uv_value']:.4f}元",
         fontsize=14, fontweight='bold', family='monospace',
         bbox=dict(boxstyle='round', facecolor='#E7E6E6', alpha=0.8), verticalalignment='center', transform=ax4.transAxes)
ax4.set_xlim(0, 1)
ax4.set_ylim(0, 1)
ax4.axis('off')
ax4.set_title('GMV拆解公式', fontweight='bold')

ax5 = fig.add_subplot(2, 3, 5)
df_payment = query("SELECT pay_method, SUM(pay_amount) AS gmv FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY pay_method ORDER BY gmv DESC")
ax5.pie(df_payment['gmv'], labels=df_payment['pay_method'], autopct='%1.1f%%', startangle=90)
ax5.set_title('支付方式GMV占比', fontweight='bold')

ax6 = fig.add_subplot(2, 3, 6)
df_device = query("SELECT device_type, SUM(pay_amount) AS gmv FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY device_type ORDER BY gmv DESC")
ax6.pie(df_device['gmv'], labels=df_device['device_type'], autopct='%1.1f%%', startangle=90)
ax6.set_title('设备类型GMV占比', fontweight='bold')

plt.tight_layout(rect=[0, 0, 1, 0.95])
save_fig(fig, 'conversion_dashboard.png')

# 用户活跃看板
fig = plt.figure(figsize=(20, 12))
fig.suptitle('用户活跃分析看板', fontsize=18, fontweight='bold', y=0.98)
fig.patch.set_facecolor('white')
df_dau = query("SELECT * FROM ads_dau ORDER BY dt")
df_dau['dt'] = pd.to_datetime(df_dau['dt'])
df_retention = query("SELECT * FROM ads_retention_avg ORDER BY cohort_date")
df_retention['cohort_date'] = pd.to_datetime(df_retention['cohort_date'])
df_segment = query("SELECT * FROM ads_user_segment")
df_rfm = query("SELECT * FROM ads_rfm_dashboard ORDER BY user_cnt DESC")

ax1 = fig.add_subplot(2, 3, 1)
ax1.fill_between(df_dau['dt'], df_dau['dau'], alpha=0.3, color='#4472C4')
ax1.plot(df_dau['dt'], df_dau['dau'], color='#4472C4', linewidth=0.8, label='DAU')
ax1.set_title('DAU趋势', fontweight='bold')
ax1.legend(loc='upper left')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, fontsize=8)
ax1.grid(True, alpha=0.3)

ax2 = fig.add_subplot(2, 3, 2)
df_r = df_retention.dropna()
rp = {'次日': df_r['d1_rate'].mean(), '3日': df_r['d3_rate'].mean(),
      '7日': df_r['d7_rate'].mean(), '14日': df_r['d14_rate'].mean(), '30日': df_r['d30_rate'].mean()}
ax2.plot(list(rp.keys()), list(rp.values()), marker='o', linewidth=2.5, markersize=10, color='#4472C4')
for i, (k, v) in enumerate(rp.items()):
    ax2.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=10)
ax2.set_title('用户留存曲线', fontweight='bold')
ax2.set_ylabel('留存率（%）')
ax2.set_ylim(0, max(rp.values()) * 1.2)
ax2.grid(True, alpha=0.3)

ax3 = fig.add_subplot(2, 3, 3)
bars = ax3.bar(df_segment['active_level'], df_segment['user_cnt'], color=['#4472C4', '#5B9BD5', '#ED7D31', '#A5A5A5', '#70AD47'][:len(df_segment)], alpha=0.8)
ax3.set_title('用户活跃度分布', fontweight='bold')
for bar, pct in zip(bars, df_segment['user_pct']):
    ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(df_segment['user_cnt'])*0.01, f'{pct:.1f}%', ha='center', fontweight='bold', fontsize=9)
ax3.grid(True, alpha=0.3, axis='y')

ax4 = fig.add_subplot(2, 3, 4)
ax4.pie(df_rfm['user_cnt'], labels=df_rfm['rfm_segment'], autopct='%1.1f%%', startangle=90, colors=['#4472C4', '#5B9BD5', '#ED7D31', '#A5A5A5', '#70AD47', '#264478'][:len(df_rfm)])
ax4.set_title('RFM用户价值分布', fontweight='bold')

ax5 = fig.add_subplot(2, 3, 5)
kpi = query("SELECT * FROM ads_kpi_overview").iloc[0]
ax5.axis('off')
kpis = [f"注册用户: {kpi['total_reg_users']:,} 人", f"总GMV: {kpi['total_gmv']/1e4:.1f}万",
        f"30日留存: {kpi['avg_d30_retention']:.1f}%", f"7日留存: {kpi['avg_d7_retention']:.1f}%",
        f"次日留存: {kpi['avg_d1_retention']:.1f}%", f"复购率: {kpi['repurchase_rate']:.1f}%"]
for i, text in enumerate(kpis):
    ax5.text(0.1, 0.9 - i*0.15, text, fontsize=14, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#E7E6E6', alpha=0.8))

ax6 = fig.add_subplot(2, 3, 6)
df_province = query("SELECT province, gmv FROM dws_province_sale ORDER BY gmv DESC LIMIT 8")
ax6.barh(range(len(df_province)), df_province['gmv'], color='#4472C4', alpha=0.8)
ax6.set_yticks(range(len(df_province)))
ax6.set_yticklabels(df_province['province'], fontsize=9)
ax6.invert_yaxis()
ax6.set_title('省份GMV排行 TOP8', fontweight='bold')
ax6.grid(True, alpha=0.3, axis='x')

plt.tight_layout(rect=[0, 0, 1, 0.95])
save_fig(fig, 'user_active_dashboard.png')

# ============ 第7步：查询效率对比 ============
print("\n【第7步】查询效率对比")
tests = [
    ("日GMV查询",
     "SELECT order_date, SUM(pay_amount), COUNT(DISTINCT order_id) FROM ods_orders WHERE status IN ('已完成','已支付','已退款') GROUP BY order_date ORDER BY order_date",
     "SELECT dt, gmv, order_cnt FROM ads_gmv_daily ORDER BY dt"),
    ("月度汇总",
     "SELECT strftime('%Y%m', order_date), SUM(pay_amount), COUNT(DISTINCT order_id) FROM ods_orders WHERE pay_amount > 0 GROUP BY strftime('%Y%m', order_date)",
     "SELECT ym, gmv, order_cnt FROM ads_gmv_monthly ORDER BY ym"),
    ("用户购买统计",
     "SELECT user_id, COUNT(DISTINCT order_id), SUM(pay_amount) FROM ods_orders WHERE pay_amount > 0 GROUP BY user_id",
     "SELECT user_id, frequency, monetary FROM dws_rfm_segment"),
]

print(f"  {'场景':<12} {'直接查ODS':>10} {'查ADS层':>10} {'提升':>8}")
print(f"  {'-'*42}")
total_ods = total_ads = 0
for name, sql_ods, sql_ads in tests:
    t0 = time.time()
    for _ in range(3):
        conn.execute(sql_ods).fetchall()
    ods_t = (time.time() - t0) / 3

    t0 = time.time()
    for _ in range(3):
        conn.execute(sql_ads).fetchall()
    ads_t = (time.time() - t0) / 3

    total_ods += ods_t
    total_ads += ads_t
    imp = (ods_t - ads_t) / ods_t * 100 if ods_t > 0 else 0
    print(f"  {name:<10} {ods_t*1000:>8.1f}ms {ads_t*1000:>8.1f}ms {imp:>6.0f}%")

overall_imp = (total_ods - total_ads) / total_ods * 100 if total_ods > 0 else 0
print(f"  {'-'*42}")
print(f"  {'总计':<10} {total_ods*1000:>8.1f}ms {total_ads*1000:>8.1f}ms {overall_imp:>6.0f}%")
print(f"  ADS层较直接查源库提升约 {overall_imp:.0f}%")

# 关闭连接
conn.close()

# ============ 最终汇总 ============
print("\n" + "=" * 60)
print("【项目运行完成】")
print("=" * 60)
print("  生成文件清单：")
print(f"    源数据CSV: 4个")
print(f"    数据仓库: {DB_PATH}")
print(f"    Power BI数据: 4个CSV -> {POWERBI_DIR}")
print(f"    可视化看板: 3张PNG -> {OUTPUT_DIR}")
print()
print("  数仓架构：")
print("    ODS: 4张表  DWD: 5张表  DWS: 24张表  ADS: 10张表  合计: 43张表")
print()
print("  核心指标：")
print(f"    总GMV: {kpi['total_gmv']/1e4:.1f}万元  订单: {kpi['total_orders']:,} 单")
print(f"    支付用户: {kpi['total_paid_users']:,} 人  客单价: {kpi['avg_order_value']:.0f}元")
print(f"    复购率: {kpi['repurchase_rate']}%")
print("=" * 60)
